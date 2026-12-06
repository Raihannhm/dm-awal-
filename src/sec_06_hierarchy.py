# %% [markdown]
# ## Seksi 6 - Hierarki Kelas (Class-Level Agglomerative Clustering)
#
# Prototipe tiap kelas dihitung sebagai rata-rata fitur train kelas itu lalu
# di-L2-normalisasi. Pada 60 prototipe inilah *agglomerative clustering*
# dijalankan; jadi setiap leaf mewakili satu kelas utuh dan dendrogram bersih.
#
# Tiga metode linkage dibandingkan:
# `average` (cosine), `complete` (cosine), dan `ward` (Euclidean pada vektor L2).
# Pemenang dipilih dari gabungan **cophenetic correlation** dan **taxonomic ARI**
# (kesesuaian potongan pohon dengan `coarse_group`). Centroid node internal =
# rata-rata prototipe kelas anggota (bobot sama per kelas), lalu L2.

# %%
from scipy.cluster.hierarchy import linkage

from hosr_utils import l2norm, prototypes

space = load_json(Path(CFG["ARTIFACT_DIR"]) / "space_final.json")
Z_train = np.load(Path(CFG["CACHE_DIR"]) / "Z_train.npy")
Z_test = np.load(Path(CFG["CACHE_DIR"]) / "Z_test.npy")
labels = train_df.class_name.values
CLASSES = space["classes"]
COARSE = dict(zip(taxonomy_df.class_name, taxonomy_df.coarse_group))

P_class, cls_order = prototypes(Z_train, labels, classes=CLASSES)
assert cls_order == CLASSES
print(f"Ruang final: {Z_train.shape}, {len(CLASSES)} prototipe kelas berdimensi {P_class.shape[1]}")


def build_class_hierarchy(class_protos, classes, method="average", linkage_matrix=None):
    """Bangun pohon biner penuh dari prototipe kelas.

    node_id 0..n-1 = leaf (urut `classes`); n..2n-2 = internal sesuai urutan
    merge scipy. Centroid internal = L2(rata-rata prototipe seluruh anggota).
    """
    protos = l2norm(class_protos)
    n = len(classes)
    if linkage_matrix is None:
        if method == "ward":
            linkage_matrix = linkage(protos, method="ward", metric="euclidean")
        else:
            linkage_matrix = linkage(protos, method=method, metric="cosine")

    nodes = []
    for i, c in enumerate(classes):
        nodes.append({
            "node_id": i, "parent_id": None, "children_ids": [], "is_leaf": True,
            "class_name": c, "depth": 0, "merge_distance": 0.0,
            "member_classes": [c], "centroid": protos[i].copy(),
        })
    for k, row in enumerate(linkage_matrix):
        nid = n + k
        a, b = int(row[0]), int(row[1])
        members = sorted(nodes[a]["member_classes"] + nodes[b]["member_classes"])
        member_idx = [classes.index(c) for c in members]
        centroid = l2norm(protos[member_idx].mean(axis=0, keepdims=True))[0]
        nodes.append({
            "node_id": nid, "parent_id": None, "children_ids": [a, b],
            "is_leaf": False, "class_name": None, "depth": 0,
            "merge_distance": float(row[2]), "member_classes": members,
            "centroid": centroid,
        })
        nodes[a]["parent_id"] = nid
        nodes[b]["parent_id"] = nid

    for node in nodes:
        depth, x = 0, node["node_id"]
        while nodes[x]["parent_id"] is not None:
            x = nodes[x]["parent_id"]
            depth += 1
        node["depth"] = depth
    return nodes, linkage_matrix


def _hierarchy_quality(P, classes, method):
    nodes, Zl = build_class_hierarchy(P, classes, method)
    coph = float(cophenet(Zl, pdist(P, metric="cosine"))[0])
    codes = pd.Categorical([COARSE[c] for c in classes]).codes
    cut = fcluster(Zl, t=len(set(COARSE.values())), criterion="maxclust")
    ari = float(adjusted_rand_score(codes, cut))
    return {"linkage": method, "cophenetic": coph, "taxonomic_ARI": ari}, nodes, Zl


_lin = []
for method in CFG["LINKAGES"]:
    res, nodes_m, Zl_m = _hierarchy_quality(P_class, CLASSES, method)
    _lin.append({**res, "nodes": nodes_m, "Z": Zl_m})
lin_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("nodes", "Z")} for r in _lin])
lin_df["skor_linkage"] = (_minmax(lin_df["cophenetic"]) + _minmax(lin_df["taxonomic_ARI"])) / 2
lin_df = lin_df.sort_values("skor_linkage", ascending=False).reset_index(drop=True)
lin_df.to_csv(Path(CFG["TABLE_DIR"]) / "linkage_comparison.csv", index=False)
display(lin_df.round(4))

# %%
LINKAGE_FINAL = str(lin_df.iloc[0]["linkage"])
CFG["LINKAGE_FINAL"] = LINKAGE_FINAL
_best = next(r for r in _lin if r["linkage"] == LINKAGE_FINAL)
tree_nodes = _best["nodes"]
linkage_matrix = _best["Z"]
root_id = max(n["node_id"] for n in tree_nodes)
print(f"LINKAGE_FINAL = {LINKAGE_FINAL} (root_id={root_id}, {len(tree_nodes)} node)")

# %%
# Ekspor tree.json persis sesuai format PLAN_ADDENDUM bagian D.
tree_json = {
    "root_id": int(root_id),
    "linkage": LINKAGE_FINAL,
    "nodes": [{
        "node_id": int(n["node_id"]),
        "parent_id": (None if n["parent_id"] is None else int(n["parent_id"])),
        "children_ids": [int(c) for c in n["children_ids"]],
        "is_leaf": bool(n["is_leaf"]),
        "class_name": n["class_name"],
        "depth": int(n["depth"]),
        "merge_distance": float(n["merge_distance"]),
        "member_classes": list(n["member_classes"]),
    } for n in tree_nodes],
}
save_json(tree_json, Path(CFG["ARTIFACT_DIR"]) / "tree.json")
np.save(Path(CFG["ARTIFACT_DIR"]) / "linkage_matrix.npy", linkage_matrix)

# Centroid node untuk dipakai seksi threshold (recompute dari P_class).
_cent = {int(n["node_id"]): n["centroid"] for n in tree_nodes}
np.savez(Path(CFG["ARTIFACT_DIR"]) / "node_centroids.npz",
         **{str(k): v for k, v in _cent.items()})
print(f"tree.json + linkage_matrix.npy + node_centroids.npz tersimpan.")

# %%
# Ringkasan struktur: kedalaman dan ukuran cluster besar.
_summary = pd.DataFrame([{
    "kedalaman_maks": max(n["depth"] for n in tree_nodes),
    "n_leaf": sum(n["is_leaf"] for n in tree_nodes),
    "n_internal": sum(not n["is_leaf"] for n in tree_nodes),
    "root_anggota": len(tree_nodes[root_id]["member_classes"]),
    "merge_pertama": float(linkage_matrix[0, 2]),
    "merge_terakhir": float(linkage_matrix[-1, 2]),
}])
display(_summary)

# %% [markdown]
# ### Temuan Seksi 6
#
# Pohon hierarki penuh 60 leaf + 59 node internal berhasil dibentuk pada ruang
# fitur final. Linkage terbaik dipilih dari gabungan cophenetic correlation dan
# kesesuaian taksonomi (ARI). Node internal menyimpan daftar anggota kelas dan
# centroid, menjadi dasar pemberian nama sub-cluster dan perhitungan threshold.

# %%
display(Markdown(
    f"**Temuan.** Linkage terpilih **{LINKAGE_FINAL}** "
    f"(cophenetic {lin_df.iloc[0]['cophenetic']:.3f}, ARI taksonomi {lin_df.iloc[0]['taxonomic_ARI']:.3f}). "
    f"Pohon memiliki **{len(tree_nodes)}** node (60 leaf + 59 internal), kedalaman maksimum "
    f"**{_summary.iloc[0]['kedalaman_maks']}**. Semua leaf mewakili tepat satu kelas, dan root memuat "
    f"seluruh {len(tree_nodes[root_id]['member_classes'])} kelas. Artefak disimpan di `outputs/artifacts/tree.json`."
))
