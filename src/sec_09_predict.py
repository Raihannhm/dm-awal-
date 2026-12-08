# %% [markdown]
# ## Seksi 9 - Prediksi Hierarkis & Inferensi
#
# Alur prediksi satu gambar:
#
# 1. **Leaf** - cari spesies terdekat (jarak minimum ke bank k prototipe di
#    ruang final). Bila jaraknya <= threshold leaf kelas itu, keluarkan nama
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
import joblib

from hosr.features import l2norm
from hosr.taxonomy import Taxonomy

ART = Path(CFG["ARTIFACT_DIR"])


def build_runtime():
    """Muat artefak inferensi dari disk."""
    space = joblib.load(ART / "space_final.joblib")
    tree = load_json(ART / "tree.json")
    th = load_json(ART / "node_thresholds.json")
    P = np.load(ART / "class_prototypes.npy")
    classes = space["classes"]
    idx = {c: i for i, c in enumerate(classes)}
    root_id = int(tree["root_id"])
    leaves = sorted((n for n in tree["nodes"] if n["is_leaf"]), key=lambda n: n["node_id"])
    assert [n["class_name"] for n in leaves] == classes
    tau = {int(k): float(v) for k, v in th["thresholds"].items()}
    bank = np.load(ART / "class_prototype_bank.npy")
    return {
        "space": space, "classes": classes, "threshold_meta": th,
        # leaf: bank k prototipe per kelas (n_kelas, k, dim) + threshold leaf
        "leaf_bank": l2norm(bank.reshape(-1, bank.shape[-1])).reshape(bank.shape),
        "tau_leaf": np.array([tau[n["node_id"]] for n in leaves]),
        # root: centroid seluruh prototipe + threshold root (penolakan OOD)
        "root_centroid": l2norm(P[[idx[c] for c in classes]].mean(axis=0, keepdims=True))[0],
        "tau_root": tau[root_id],
        # rute taksonomi
        "taxonomy": Taxonomy.from_config(load_json(Path(CFG["CONFIG_DIR"]) / "taxonomy.json")),
        "route_space": load_json(ART / "route_space.json"),
        "route_P": np.load(ART / "route_prototypes.npy"),
        "route_k": int(th["route"]["k"]), "route_alpha": float(th["route"]["alpha"]),
        "margin": th.get("margin"),   # aturan margin leaf (Seksi 13), None = tidak dipakai
    }


def leaf_distances(Z, rt):
    """Jarak tiap sampel ke tiap kelas = min jarak cosine ke bank prototipe."""
    Z = l2norm(np.atleast_2d(Z))
    return 1.0 - np.einsum("nd,ckd->nck", Z, rt["leaf_bank"]).max(axis=2)


def predict_batch(Z, R, rt, s_leaf=1.0, alpha=None, margin=None):
    """Prediksi hierarkis banyak sampel sekaligus.

    Z: fitur ruang final (leaf/OOD); R: fitur ruang rute (taksonomi).
    s_leaf / alpha / margin untuk analisis sensitivitas & ablasi; default
    mengikuti artefak (margin=0 berarti paksa tanpa margin).
    """
    tax, classes = rt["taxonomy"], rt["classes"]
    alpha = rt["route_alpha"] if alpha is None else alpha
    margin = rt.get("margin") if margin is None else margin
    Z = l2norm(np.atleast_2d(Z))
    D = leaf_distances(Z, rt)
    order = np.argsort(D, axis=1)
    j1 = order[:, 0]
    d1 = D[np.arange(len(D)), j1]
    d2 = D[np.arange(len(D)), order[:, 1]] if D.shape[1] > 1 else np.ones(len(D))
    tau1 = rt["tau_leaf"][j1] * s_leaf
    leaf_ok = d1 <= tau1
    if margin is not None:
        leaf_ok &= (d2 - d1) >= margin
    d_root = 1.0 - Z @ rt["root_centroid"]
    ood = ~leaf_ok & (d_root > rt["tau_root"])
    need = ~leaf_ok & ~ood
    route_node = np.full(len(Z), tax.root_id)
    share = np.full(len(Z), np.nan)
    if need.any():
        S = l2norm(np.atleast_2d(R)[need]) @ rt["route_P"].T
        route_node[need], share[need] = tax.route(S, classes, k=rt["route_k"], alpha=alpha)

    out = []
    for i in range(len(Z)):
        leaf_cls = classes[int(j1[i])]
        base = {"distance": float(d1[i]), "threshold": float(tau1[i]),
                "nearest_leaf": leaf_cls, "nearest_leaf_distance": float(d1[i]),
                "route_share": float(share[i])}
        if leaf_ok[i]:
            nid = tax.leaf_of[leaf_cls]
            out.append({"prediction": leaf_cls, "level": "leaf", "node_id": int(nid),
                        "path": tax.path_to_root(nid), **base})
        elif ood[i]:
            out.append({"prediction": tax.out_label, "level": "out_of_domain",
                        "node_id": -1, "path": [], **base,
                        "distance": float(d_root[i]), "threshold": float(rt["tau_root"])})
        else:
            nid = int(route_node[i])
            out.append({"prediction": tax.nodes[nid].label,
                        "level": "root" if nid == tax.root_id else "sub_cluster",
                        "node_id": nid, "path": tax.path_to_root(nid), **base})
    return out


def predict_hierarchical(z, r, rt, margin=None):
    """Prediksi satu sampel (z = fitur ruang final, r = fitur ruang rute)."""
    return predict_batch(np.asarray(z)[None, :], np.asarray(r)[None, :], rt, margin=margin)[0]


RUNTIME = build_runtime()
print(f"Runtime dimuat: {len(RUNTIME['classes'])} kelas leaf, pohon taksonomi "
      f"{len(RUNTIME['taxonomy'].nodes)} node, rute {RUNTIME['route_space']['backbone']} "
      f"(k={RUNTIME['route_k']}, alpha={RUNTIME['route_alpha']}).")

# %%
# Prediksi seluruh test.
_test_results = predict_batch(Z_test, R_test, RUNTIME)
test_pred_df = pd.DataFrame(_test_results)
test_pred_df.insert(0, "image_id", test_df.image_id.values)
test_pred_df.to_pickle(Path(CFG["CACHE_DIR"]) / "test_predictions.pkl")
print(test_pred_df["level"].value_counts())
display(test_pred_df[["image_id", "prediction", "level", "distance", "threshold",
                      "route_share"]].head())

# %%
# predict_image: muat artefak dari disk lalu ekstrak fitur satu gambar.
def predict_image(img_path, rt=None):
    """Inferensi satu berkas gambar tanpa bergantung pada variabel notebook."""
    from extract_features import encode_paths, load_model

    rt = rt or build_runtime()
    feats = {}
    for role, name in [("leaf", rt["space"]["backbone"]),
                       ("route", rt["route_space"]["backbone"])]:
        if name not in feats:
            model, tf, device, _ = load_model(name)
            feats[name] = encode_paths(model, tf, device, [str(img_path)], batch_size=1)
    F = feats[rt["space"]["backbone"]]
    Z = l2norm(rt["space"]["pca_obj"].transform(l2norm(F))) if rt["space"]["pca"] else l2norm(F)
    R = l2norm(feats[rt["route_space"]["backbone"]])
    out = predict_hierarchical(Z[0], R[0], rt)
    out["image_path"] = str(img_path)
    return out


# %%
# Uji asap: 2 train, 2 pseudo-unknown (class-fold 0), 2 test, dan 1 predict_image
# langsung dari berkas gambar.
_smoke = []
for split, idxs, src_df, ZZ, RR in [
    ("train", [0, len(train_df) // 2], train_df, Z_train, R_train),
    ("pseudo_unknown",
     train_df.index[train_df.class_name.isin(class_folds[0]["unknown_classes"])].tolist()[:2],
     train_df, Z_train, R_train),
    ("test", [0, len(test_df) // 2], test_df, Z_test, R_test),
]:
    for idx in idxs:
        o = predict_hierarchical(ZZ[idx], RR[idx], RUNTIME)
        o.update({"image_id": src_df.iloc[idx].image_id, "split": split,
                  "true_class": src_df.iloc[idx].class_name if split != "test" else None})
        _smoke.append(o)

_img_pred = predict_image(test_df.iloc[0].path, RUNTIME)
_img_pred.update({"image_id": test_df.iloc[0].image_id, "split": "predict_image",
                  "true_class": None})
_smoke.append(_img_pred)
_same = _img_pred["prediction"] == test_pred_df.iloc[0].prediction
print(f"predict_image vs prediksi batch (gambar yang sama): "
      f"{'SAMA' if _same else 'BERBEDA'} -> {_img_pred['prediction']} / "
      f"{test_pred_df.iloc[0].prediction}")

save_json(_smoke, Path(CFG["TABLE_DIR"]) / "predict_smoke_test.json")
display(pd.DataFrame([{
    "split": s["split"], "image_id": s["image_id"], "true_class": s.get("true_class"),
    "prediction": s["prediction"], "level": s["level"],
    "distance": round(s["distance"], 4), "threshold": round(s["threshold"], 4),
    "route_share": round(s["route_share"], 3) if s["route_share"] == s["route_share"] else None,
    "path": " -> ".join(RUNTIME["taxonomy"].nodes[n].label for n in s["path"]),
} for s in _smoke]))

# %% [markdown]
# ### Temuan Seksi 9
#
# `predict_hierarchical` berjalan untuk seluruh test dan menghasilkan empat
# jenis keluaran: leaf (spesies), sub_cluster (nama dari pohon taksonomi),
# root (Hewan), dan out_of_domain (Non-Hewan). Uji asap memastikan jalur,
# jarak, threshold, dan porsi suara tercatat, dan `predict_image` memberi hasil
# yang sama dengan prediksi batch.

# %%
_lv = test_pred_df.level.value_counts()
_top = test_pred_df[test_pred_df.level == "sub_cluster"].prediction.value_counts().head(5)
display(Markdown(
    f"**Temuan.** Prediksi test: **{_lv.get('leaf', 0)}** leaf, "
    f"**{_lv.get('sub_cluster', 0)}** sub-cluster, **{_lv.get('root', 0)}** root, "
    f"**{_lv.get('out_of_domain', 0)}** out-of-domain (total {len(test_pred_df)} gambar). "
    f"Label sub-cluster terbanyak: "
    f"{', '.join(f'{k} ({v})' for k, v in _top.items()) if len(_top) else '-'}. "
    f"Uji asap tersimpan di `outputs/tables/predict_smoke_test.json`."
))
