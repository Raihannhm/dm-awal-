# %% [markdown]
# ## Seksi 8 - Prediksi Hierarkis & Inferensi
#
# Alur prediksi satu gambar:
#
# 1. **Leaf** - cari spesies terdekat (jarak minimum ke bank k prototipe di
#    ruang leaf). Bila jaraknya <= threshold kelas itu, keluarkan nama
#    spesies (`level = leaf`).
# 2. **Out-of-domain** - bila tidak lolos leaf dan jarak ke centroid root
#    melebihi threshold root, gambar dianggap bukan hewan
#    (`level = out_of_domain`, label **Non-Hewan**).
# 3. **Rute taksonomi** - selain itu, ambil `k` prototipe kelas known terdekat
#    di ruang rute lalu voting pada pohon taksonomi: sub-kelompok -> kelompok
#    -> vertebrata/invertebrata. Tingkat pertama yang porsi suaranya
#    >= `alpha` menjadi keluaran (`level = sub_cluster`); bila tidak ada,
#    keluaran **Hewan** (`level = root`).
#
# Setiap keluaran menyertakan jarak, threshold, leaf terdekat, porsi suara rute,
# dan jalur pohon taksonomi (`path`). `predict_image(path)` memuat artefak dari
# disk sehingga bisa dipakai tanpa variabel notebook.

# %%
# Fungsi bantu: muat semua artefak inferensi dari disk (tanpa variabel notebook).
def build_runtime():
    leaf_space = load_json(ART / "leaf_space.json")
    th = load_json(ART / "thresholds.json")
    classes = leaf_space["classes"]
    class_protos = np.load(ART / "class_prototypes.npy")
    return {
        "leaf_space": leaf_space, "route_space": load_json(ART / "route_space.json"),
        "classes": classes, "thresholds": th,
        "leaf_bank": np.load(ART / "class_prototype_bank.npy"),
        "tau_leaf": np.array([th["leaf"]["tau"][c] for c in classes]),
        "class_prototypes": class_protos,
        "root_centroid": root_centroid(class_protos),
        "tau_root": th["root"]["tau"],
        "taxonomy": build_taxonomy(load_json(Path(CFG["CONFIG_DIR"]) / "taxonomy.json")),
        "route_P": np.load(ART / "route_prototypes.npy"),
        "route_k": th["route"]["k"], "route_alpha": th["route"]["alpha"],
    }


def restrict_runtime(rt, known_classes):
    """Runtime yang hanya mengenal ``known_classes`` (bank, threshold, root, rute)."""
    idx = [rt["classes"].index(c) for c in known_classes]
    sub = dict(rt)
    sub["classes"] = list(known_classes)
    sub["leaf_bank"] = rt["leaf_bank"][idx]
    sub["tau_leaf"] = rt["tau_leaf"][idx]
    sub["root_centroid"] = root_centroid(rt["class_prototypes"][idx])
    sub["route_P"] = rt["route_P"][idx]
    return sub


# %%
# Fungsi bantu: prediksi hierarkis leaf -> Non-Hewan -> rute taksonomi.
def predict_batch(Z, R, rt):
    """Z: fitur ruang leaf, R: fitur ruang rute (satu baris per gambar)."""
    tax, classes = rt["taxonomy"], rt["classes"]
    Z = normalize(np.atleast_2d(Z))
    nearest, d1, is_leaf = leaf_decision(bank_distances(Z, rt["leaf_bank"]), rt["tau_leaf"])
    d_root = 1.0 - Z @ rt["root_centroid"]
    is_ood = ~is_leaf & (d_root > rt["tau_root"])
    need_route = ~is_leaf & ~is_ood
    route_node = np.full(len(Z), tax.root_id)
    share = np.full(len(Z), np.nan)
    if need_route.any():
        sims = normalize(np.atleast_2d(R)[need_route]) @ rt["route_P"].T
        route_node[need_route], share[need_route] = route_taxonomy(
            tax, sims, classes, k=rt["route_k"], alpha=rt["route_alpha"])
    records = []
    for i in range(len(Z)):
        leaf_class = classes[int(nearest[i])]
        rec = {"distance": float(d1[i]), "threshold": float(rt["tau_leaf"][nearest[i]]),
               "nearest_leaf": leaf_class, "nearest_leaf_distance": float(d1[i]),
               "route_share": float(share[i])}
        if is_leaf[i]:
            node_id = tax.leaf_of[leaf_class]
            rec.update(prediction=leaf_class, level="leaf")
        elif is_ood[i]:
            node_id = None
            rec.update(prediction=tax.out_label, level="out_of_domain",
                       distance=float(d_root[i]), threshold=float(rt["tau_root"]))
        else:
            node_id = int(route_node[i])
            rec.update(prediction=tax.nodes[node_id].label,
                       level="root" if node_id == tax.root_id else "sub_cluster")
        rec["node_id"] = -1 if node_id is None else int(node_id)
        rec["path"] = [] if node_id is None else path_to_root(tax, node_id)
        records.append(rec)
    return records


# %%
# Fungsi bantu: inferensi satu berkas gambar (ekstraksi fitur + predict_batch).
def predict_image(img_path, rt=None):
    from extract_features import encode_paths, load_model

    rt = rt or build_runtime()
    features = {}   # backbone -> fitur L2 (cukup sekali bila leaf & rute sama)
    for name in {rt["leaf_space"]["backbone"], rt["route_space"]["backbone"]}:
        model, transform, device, _ = load_model(name)
        features[name] = normalize(encode_paths(model, transform, device, [str(img_path)],
                                             batch_size=1))
    out = predict_batch(features[rt["leaf_space"]["backbone"]],
                        features[rt["route_space"]["backbone"]], rt)[0]
    out["image_path"] = str(img_path)
    return out


# %%
# Prediksi seluruh test.
RUNTIME = build_runtime()
test_records = predict_batch(Z_test, R_test, RUNTIME)
test_pred_df = pd.DataFrame(test_records)
test_pred_df.insert(0, "image_id", test_df.image_id.values)
print(test_pred_df["level"].value_counts())
display(test_pred_df[["image_id", "prediction", "level", "distance", "threshold",
                      "route_share"]].head())

# %%
# Uji asap: 2 train, 2 pseudo-unknown (class-fold 0), 2 test, 1 predict_image dari berkas.
# Pseudo-unknown memakai runtime yang HANYA mengenal kelas known fold 0, agar kelas
# yang ditahan benar-benar tidak ada di bank/threshold/root/prototipe rute.
KNOWN_FOLD0 = class_folds[0]["known_classes"]
RUNTIME_KNOWN0 = restrict_runtime(RUNTIME, KNOWN_FOLD0)
assert not set(RUNTIME_KNOWN0["classes"]) & set(class_folds[0]["unknown_classes"])
unknown_idx = np.flatnonzero(train_df.class_name.isin(class_folds[0]["unknown_classes"]))[:2]
smoke = []
for split, idxs, source_df, Z, R, rt in [
        ("train", [0, len(train_df) // 2], train_df, Z_train, R_train, RUNTIME),
        ("pseudo_unknown", unknown_idx, train_df, Z_train, R_train, RUNTIME_KNOWN0),
        ("test", [0, len(test_df) // 2], test_df, Z_test, R_test, RUNTIME)]:
    for rec, idx in zip(predict_batch(Z[idxs], R[idxs], rt), idxs):
        rec.update(image_id=source_df.image_id[idx], split=split,
                   true_class=source_df.class_name[idx])
        smoke.append(rec)
image_pred = predict_image(test_df.path[0], RUNTIME)
image_pred.update(image_id=test_df.image_id[0], split="predict_image", true_class=None)
smoke.append(image_pred)
save_json(smoke, TAB / "predict_smoke_test.json")

VALID_LEVELS = {"leaf", "sub_cluster", "root", "out_of_domain"}
assert all(rec["level"] in VALID_LEVELS for rec in smoke)
assert all((rec["node_id"] == -1) == (rec["level"] == "out_of_domain") for rec in smoke)
for key in ["prediction", "level", "node_id", "path"]:
    assert image_pred[key] == test_pred_df.iloc[0][key], f"predict_image != batch: {key}"
print(f"predict_image vs prediksi batch (gambar yang sama): {image_pred['prediction']} / "
      f"{test_pred_df.prediction[0]} (sama, level {image_pred['level']})")
display(pd.DataFrame(smoke)[["split", "image_id", "true_class", "prediction", "level",
                             "distance", "threshold", "route_share"]].round(4))

# %% [markdown]
# ### Temuan Seksi 8
#
# Prediksi test: 987 leaf, 1.173 sub-cluster, 133 root, 30 out-of-domain
# (total 2.323). Label sub-cluster terbanyak: Mamalia (480), Burung (220),
# Serangga (130), Ungulata (124). Uji asap mencatat jarak, threshold, porsi
# suara, dan jalur pohon; `predict_image` dari berkas memberi hasil yang sama
# dengan prediksi batch.
