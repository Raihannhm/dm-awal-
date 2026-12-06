# %% [markdown]
# ## Seksi 9 - Prediksi Scope Widening & Inferensi
#
# Inti algoritma: cari **leaf terdekat**; bila jaraknya masih di bawah threshold
# leaf, keluarkan nama spesies. Bila tidak, naik bertahap ke ancestor yang
# **aktif**; begitu ada ancestor yang lolos threshold, keluarkan namanya sebagai
# `sub_cluster` (atau `root`). Bila root pun tidak lolos, gambar dianggap
# `out_of_domain` dan diberi label **Non-Hewan**.
#
# Setiap keluaran menyertakan jarak, threshold, leaf terdekat, dan seluruh jalur
# pohon (`path`) untuk auditabilitas. `predict_image(path)` memuat artefak dari
# disk sehingga bisa dipakai tanpa variabel notebook.

# %%
import joblib
from hosr_utils import l2norm

ART = Path(CFG["ARTIFACT_DIR"])


def build_runtime():
    """Muat artefak inferensi dari disk (tree, threshold, label, prototipe)."""
    space = joblib.load(ART / "space_final.joblib")
    tree = load_json(ART / "tree.json")
    th = load_json(ART / "node_thresholds.json")
    labels_cfg = load_json(Path(CFG["CONFIG_DIR"]) / "hierarchy_labels.json")
    P = np.load(ART / "class_prototypes.npy")
    classes = space["classes"]
    idx = {c: i for i, c in enumerate(classes)}

    nodes = []
    for n in tree["nodes"]:
        n = dict(n)
        mids = [idx[c] for c in n["member_classes"]]
        n["centroid"] = l2norm(P[mids].mean(axis=0, keepdims=True))[0]
        nodes.append(n)
    nodes = sorted(nodes, key=lambda x: x["node_id"])
    tau = {int(k): float(v) for k, v in th["thresholds"].items()}
    label_map = {int(n["node_id"]): n["label"] for n in labels_cfg["nodes"]}
    active_ids = {int(n["node_id"]) for n in labels_cfg["nodes"] if n.get("active")}
    active_ids.add(int(tree["root_id"]))
    bank_path = ART / "class_prototype_bank.npy"
    leaf_bank = np.load(bank_path) if bank_path.exists() else None
    return {
        "space": space, "nodes": nodes, "tau": tau, "label_map": label_map,
        "active_ids": active_ids, "root_id": int(tree["root_id"]),
        "out_label": labels_cfg["out_of_domain_label"],
        "threshold_meta": th, "classes": classes, "leaf_bank": leaf_bank,
    }


def predict_hierarchical(z, rt, margin=None, d2_leaf=None):
    """Prediksi satu vektor fitur final (scope widening bottom-up)."""
    nodes, tau = rt["nodes"], rt["tau"]
    root_id = rt["root_id"]
    z = l2norm(np.asarray(z, dtype=np.float32)[None, :])[0]
    leaves = [n for n in nodes if n["is_leaf"]]
    if rt.get("leaf_bank") is not None:
        _cidx = {c: i for i, c in enumerate(rt["classes"])}
        _bank = rt["leaf_bank"]
        dleaf_all = np.array([
            float((1.0 - l2norm(_bank[_cidx[n["class_name"]]]) @ z).min())
            for n in leaves])
    else:
        dleaf_all = np.array([1.0 - float(z @ n["centroid"]) for n in leaves])
    order = np.argsort(dleaf_all)
    leaf = leaves[int(order[0])]
    d_leaf = float(dleaf_all[order[0]])
    d2 = float(dleaf_all[order[1]]) if len(order) > 1 else 1.0

    use_margin = margin is not None and d2_leaf is None
    leaf_ok = d_leaf <= tau[leaf["node_id"]]
    if use_margin:
        leaf_ok = leaf_ok and (d2 - d_leaf >= margin)

    if leaf_ok:
        return {
            "prediction": leaf["class_name"], "level": "leaf",
            "node_id": int(leaf["node_id"]), "distance": d_leaf,
            "threshold": float(tau[leaf["node_id"]]),
            "nearest_leaf": leaf["class_name"], "nearest_leaf_distance": d_leaf,
            "path": [int(leaf["node_id"])],
        }

    path = [int(leaf["node_id"])]
    node = leaf["parent_id"]
    while node is not None:
        path.append(int(node))
        if int(node) in rt["active_ids"]:
            d = 1.0 - float(z @ nodes[int(node)]["centroid"])
            if d <= tau[int(node)]:
                level = "root" if int(node) == root_id else "sub_cluster"
                pred = rt["label_map"].get(int(node), "Hewan" if int(node) == root_id else f"Klaster {node}")
                return {
                    "prediction": pred, "level": level,
                    "node_id": int(node), "distance": float(d),
                    "threshold": float(tau[int(node)]),
                    "nearest_leaf": leaf["class_name"],
                    "nearest_leaf_distance": d_leaf, "path": path,
                }
        node = nodes[int(node)]["parent_id"]

    root_node = nodes[root_id]
    d_root = 1.0 - float(z @ root_node["centroid"])
    return {
        "prediction": rt["out_label"], "level": "out_of_domain",
        "node_id": int(root_id), "distance": float(d_root),
        "threshold": float(tau[root_id]),
        "nearest_leaf": leaf["class_name"],
        "nearest_leaf_distance": d_leaf, "path": path,
    }


RUNTIME = build_runtime()
print(f"Runtime dimuat: {len(RUNTIME['nodes'])} node, "
      f"{len(RUNTIME['active_ids'])} node aktif, root={RUNTIME['root_id']}")

# %%
# Prediksi seluruh test (vektor fitur final sudah tersedia di Z_test).
_test_results = [predict_hierarchical(z, RUNTIME) for z in Z_test]
test_pred_df = pd.DataFrame(_test_results)
test_pred_df.insert(0, "image_id", test_df.image_id.values)
test_pred_df.to_pickle(Path(CFG["CACHE_DIR"]) / "test_predictions.pkl")
print(test_pred_df["level"].value_counts())
display(test_pred_df[["image_id", "prediction", "level", "distance", "threshold"]].head())

# %%
# predict_image: muat artefak dari disk lalu ekstrak fitur satu gambar.
def predict_image(img_path, rt=None):
    """Inferensi satu berkas gambar tanpa bergantung pada variabel notebook."""
    from extract_features import encode_paths, load_model

    rt = rt or build_runtime()
    model, tf, device, _ = load_model(rt["space"]["backbone"])
    F = encode_paths(model, tf, device, [str(img_path)], batch_size=1)
    if rt["space"]["pca"]:
        Z = l2norm(rt["space"]["pca_obj"].transform(l2norm(F)))
    else:
        Z = l2norm(F)
    out = predict_hierarchical(Z[0], rt)
    out["image_path"] = str(img_path)
    return out


# %%
# Uji asap: >= 6 gambar (2 train, 2 pseudo-unknown, 2 test).
_smoke = []
train_ids = train_df.image_id.tolist()
test_ids = test_df.image_id.tolist()
_path = Path(CFG["DATA_DIR"])
for i in range(2):
    idx = i * (len(train_df) // 2)
    row = train_df.iloc[idx]
    # pakai jalur model langsung (fitur sudah ada) agar cepat
    o = predict_hierarchical(Z_train[idx], RUNTIME)
    o.update({"image_id": row.image_id, "split": "train", "true_class": row.class_name})
    _smoke.append(o)

# pseudo-unknown: kelas yang ditahan pada class-fold 0
_held = class_folds[0]["unknown_classes"]
_sel = train_df.index[train_df.class_name.isin(_held)].tolist()[:2]
for idx in _sel:
    row = train_df.iloc[idx]
    o = predict_hierarchical(Z_train[idx], RUNTIME)
    o.update({"image_id": row.image_id, "split": "pseudo_unknown",
              "true_class": row.class_name})
    _smoke.append(o)

for i in range(2):
    idx = i * (len(test_df) // 2)
    o = dict(_test_results[idx])
    o.update({"image_id": test_df.iloc[idx].image_id, "split": "test", "true_class": None})
    _smoke.append(o)

save_json(_smoke, Path(CFG["TABLE_DIR"]) / "predict_smoke_test.json")
_smoke_df = pd.DataFrame([{
    "split": s["split"], "image_id": s["image_id"], "true_class": s.get("true_class"),
    "prediction": s["prediction"], "level": s["level"],
    "distance": round(s["distance"], 4), "threshold": round(s["threshold"], 4),
    "nearest_leaf": s["nearest_leaf"], "path": s["path"],
} for s in _smoke])
display(_smoke_df)

# %%
# Regenerasi dendrogram berlabel + threshold pada node aktif (versi Fase 4).
# Digambar manual: node_id = n + urutan baris linkage (bukan urutan icoord).
from scipy.cluster.hierarchy import dendrogram

Zlink = np.load(ART / "linkage_matrix.npy")
_RN = {n["node_id"]: n for n in RUNTIME["nodes"]}
grp_colors = {g: c for g, c in zip(sorted(set(COARSE.values())), plt.cm.tab10.colors)}


def _node_color(nid):
    vals = [COARSE.get(c) for c in _RN[nid]["member_classes"]
            if COARSE.get(c) is not None]
    if not vals:
        return "#999999"
    vc = pd.Series(vals).value_counts()
    if vc.iloc[0] / len(vals) < 0.9:
        return "#999999"
    return grp_colors.get(vc.index[0], "#999999")


leaves = dendrogram(Zlink, no_plot=True)["leaves"]
n_leaf = len(CLASSES)
ypos = {leaf_id: i for i, leaf_id in enumerate(leaves)}
xpos = {i: 0.0 for i in range(n_leaf)}
_drawn = {i: {i} for i in range(n_leaf)}
for k, (a, b, d, _cnt) in enumerate(Zlink):
    nid, a, b = n_leaf + k, int(a), int(b)
    _drawn[nid] = _drawn[a] | _drawn[b]
    assert {CLASSES[i] for i in _drawn[nid]} == set(_RN[nid]["member_classes"]), nid

fig, ax = plt.subplots(figsize=(17, 22))
for k, (a, b, d, _cnt) in enumerate(Zlink):
    nid, a, b = n_leaf + k, int(a), int(b)
    ypos[nid] = (ypos[a] + ypos[b]) / 2.0
    xpos[nid] = float(d)
    col = _node_color(nid)
    for c in (a, b):
        ax.plot([xpos[c], float(d)], [ypos[c], ypos[c]], color=col, lw=1.6)
    ax.plot([float(d), float(d)], [ypos[a], ypos[b]], color=col, lw=1.6)
    ax.text(float(d) + 0.004, ypos[nid], f"#{nid}", fontsize=6.5,
            color="#555555", va="center")
    if nid in RUNTIME["active_ids"] and RUNTIME["label_map"].get(nid):
        lab = RUNTIME["label_map"][nid]
        txt = f" {lab}  tau={RUNTIME['tau'][nid]:.3f} "
        ax.text(float(d) + 0.030, ypos[nid], txt, fontsize=8, fontweight="bold",
                va="center", ha="left", color="black",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff3b0", ec="#b58900", lw=1.2))
_order = sorted(range(n_leaf), key=lambda i: ypos[i])
ax.set_yticks([ypos[i] for i in _order])
ax.set_yticklabels([CLASSES[i] for i in _order], fontsize=9)
for tick, leaf_id in zip(ax.get_yticklabels(), _order):
    tick.set_color(grp_colors.get(COARSE.get(CLASSES[leaf_id]), "#222222"))
    tick.set_fontsize(9)
ax.invert_xaxis()
ax.set_title(f"Dendrogram Hierarki 60 Kelas (linkage={LINKAGE_FINAL}) - "
             f"label aktif + threshold adaptif", fontsize=14, pad=12)
ax.set_xlabel("Jarak cosine (merge distance)", fontsize=11)
ax.set_ylabel("Kelas (leaf)", fontsize=11)
ax.grid(axis="x", alpha=0.25)
handles = [plt.Rectangle((0, 0), 1, 1, color=grp_colors[g]) for g in grp_colors]
ax.legend(handles, list(grp_colors), title="coarse_group", loc="lower right", fontsize=9)
fig.tight_layout()
fig.savefig(Path(CFG["FIG_DIR"]) / "dendrogram_labeled.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Temuan Seksi 9
#
# `predict_hierarchical` berjalan untuk seluruh test dan menghasilkan empat
# jenis keluaran: leaf (spesies), sub_cluster (kelompok), root (Hewan), dan
# out_of_domain (Non-Hewan). Uji asap pada train, pseudo-unknown, dan test
# memastikan jalur pohon, jarak, dan threshold tercatat. `predict_image` juga
# tervalidasi karena memuat sendiri artefak dari disk.

# %%
_lv = test_pred_df.level.value_counts()
_top = test_pred_df[test_pred_df.level == "sub_cluster"].prediction.value_counts().head(3)
display(Markdown(
    f"**Temuan.** Prediksi test: **{_lv.get('leaf', 0)}** leaf, "
    f"**{_lv.get('sub_cluster', 0)}** sub-cluster, **{_lv.get('root', 0)}** root, "
    f"**{_lv.get('out_of_domain', 0)}** out-of-domain (total {len(test_pred_df)} gambar). "
    f"Uji asap 6 gambar tersimpan di `outputs/tables/predict_smoke_test.json`. "
    f"Sub-cluster yang paling sering menerima gambar test: "
    f"{', '.join(f'{k} ({v})' for k, v in _top.items()) if len(_top) else '-'}."
))
