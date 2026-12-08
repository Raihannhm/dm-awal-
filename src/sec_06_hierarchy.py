# %% [markdown]
# ## Seksi 6 - Dua Pohon: Pohon Taksonomi (inferensi) & Pohon Clustering (analisis)
#
# **Pohon taksonomi** dibangun langsung dari `configs/taxonomy.json`:
# Hewan -> Vertebrata/Invertebrata -> kelompok (Mamalia, Burung, ...) ->
# sub-kelompok (Karnivora, Ungulata, ...) -> spesies. Pohon inilah yang
# menentukan **nama** setiap keluaran sub-cluster, sehingga labelnya selalu
# benar secara biologis.
#
# **Pohon clustering** tetap dibangun dari 60 prototipe kelas (agglomerative)
# karena dipakai untuk kalibrasi threshold leaf/root (Seksi 8) dan untuk
# analisis: apakah ruang fitur mengelompokkan hewan sesuai kekerabatan?
# Tiga metode linkage dibandingkan: `average` (cosine), `complete` (cosine),
# dan `ward` (Euclidean pada vektor L2), plus hierarki hibrida berbasis
# subgroup. Centroid node internal = L2(rata-rata prototipe kelas anggota).

# %%
from scipy.cluster.hierarchy import fcluster, linkage

from hosr.features import l2norm, prototypes
from hosr.taxonomy import Taxonomy
from hosr.tree import build_class_hierarchy, set_depths

space = load_json(Path(CFG["ARTIFACT_DIR"]) / "space_final.json")
Z_train = np.load(Path(CFG["CACHE_DIR"]) / "Z_train.npy")
Z_test = np.load(Path(CFG["CACHE_DIR"]) / "Z_test.npy")
labels = train_df.class_name.values
CLASSES = space["classes"]
COARSE = dict(zip(taxonomy_df.class_name, taxonomy_df.coarse_group))
SUB = dict(zip(taxonomy_df.class_name, taxonomy_df.subgroup))

# Urutan penggabungan subgroup -> coarse_group untuk hierarki hibrida.
HYBRID_GROUPS = {
    "Mamalia": ["Karnivora", "Ungulata", "Primata", "Rodentia_Insektivora",
                "Marsupial", "Mamalia_Laut"],
    "Burung": ["Burung_Pemangsa", "Burung_Air", "Burung_Lain"],
    "Reptil": ["Reptil"],
    "Ikan": ["Ikan"],
    "Arthropoda": ["Serangga", "Krustasea"],
    "Invertebrata": ["Moluska", "Cnidaria"],
}

P_class, cls_order = prototypes(Z_train, labels, classes=CLASSES)
assert cls_order == CLASSES
print(f"Ruang final: {Z_train.shape}, {len(CLASSES)} prototipe kelas berdimensi {P_class.shape[1]}")


def build_hybrid_hierarchy(class_protos, classes, subgroup_map, hybrid_groups):
    """Hierarki hibrida berbasis taksonomi: subgroup -> coarse_group -> root.

    Pohon tetap biner penuh dengan node_id 0..n-1 = leaf (urut `classes`) dan
    node internal berurutan sesuai urutan pembuatan. Subgroup bercabang tunggal
    tidak membuat node baru (langsung dipakai sebagai node coarse).
    """
    protos = l2norm(class_protos)
    n = len(classes)
    idx = {c: i for i, c in enumerate(classes)}
    nodes = []
    for i, c in enumerate(classes):
        nodes.append({
            "node_id": i, "parent_id": None, "children_ids": [], "is_leaf": True,
            "class_name": c, "depth": 0, "merge_distance": 0.0,
            "member_classes": [c], "centroid": protos[i].copy(),
        })
    zrows = []

    def _centroid(members):
        ii = [idx[c] for c in members]
        return l2norm(protos[ii].mean(axis=0, keepdims=True))[0]

    def _add(a, b, d):
        nid = len(nodes)
        members = sorted(nodes[a]["member_classes"] + nodes[b]["member_classes"])
        nodes.append({
            "node_id": nid, "parent_id": None, "children_ids": [a, b],
            "is_leaf": False, "class_name": None, "depth": 0,
            "merge_distance": float(d), "member_classes": members,
            "centroid": _centroid(members),
        })
        nodes[a]["parent_id"] = nid
        nodes[b]["parent_id"] = nid
        zrows.append([float(a), float(b), float(d), float(len(members))])
        return nid

    def _build_set(items, roots):
        if len(items) == 1:
            return roots[items[0]]
        Q = l2norm(np.stack([nodes[roots[x]]["centroid"] for x in items]))
        Zl = linkage(Q, method="average", metric="cosine")
        local = {i: roots[items[i]] for i in range(len(items))}
        for k, row in enumerate(Zl):
            a, b = int(row[0]), int(row[1])
            local[len(items) + k] = _add(local[a], local[b], float(row[2]))
        return local[len(items) + len(Zl) - 1]

    sub_members = {}
    for c in classes:
        sub_members.setdefault(subgroup_map.get(c, "Lain"), []).append(c)
    sub_roots = {s: _build_set(mem, {c: idx[c] for c in mem})
                 for s, mem in sub_members.items()}
    present = [(g, [s for s in subs if s in sub_roots]) for g, subs in hybrid_groups.items()]
    present = [(g, subs) for g, subs in present if subs]
    coarse_roots = {g: _build_set(subs, sub_roots) for g, subs in present}
    _build_set([g for g, _ in present], coarse_roots)  # root (urutan taksonomi)
    set_depths(nodes)
    return nodes, np.asarray(zrows, dtype=float)


def _purity_ge(nodes, level_map, thr=0.9, min_members=3):
    """Persentase node internal (>= min_members) dengan purity level >= thr."""
    internal = [n for n in nodes
                if (not n["is_leaf"]) and len(n["member_classes"]) >= min_members]
    if not internal:
        return 0.0
    hit = 0
    for n in internal:
        vals = [level_map.get(c) for c in n["member_classes"]
                if level_map.get(c) is not None]
        if not vals:
            continue
        vc = pd.Series(vals).value_counts()
        if vc.iloc[0] / len(n["member_classes"]) >= thr:
            hit += 1
    return hit / len(internal)


def _largest_cluster(Zl, k):
    lab = fcluster(Zl, t=k, criterion="maxclust")
    return int(pd.Series(lab).value_counts().max())


def _hierarchy_quality(P, classes, method):
    nodes, Zl = build_class_hierarchy(P, classes, method)
    coph = float(cophenet(Zl, pdist(P, metric="cosine"))[0])
    codes = pd.Categorical([COARSE[c] for c in classes]).codes
    cut = fcluster(Zl, t=len(set(COARSE.values())), criterion="maxclust")
    ari = float(adjusted_rand_score(codes, cut))
    return {"linkage": method, "cophenetic": coph, "taxonomic_ARI": ari,
            "node_purity_ge_0.9": _purity_ge(nodes, SUB),
            "largest_cluster_k6": _largest_cluster(Zl, 6),
            "largest_cluster_k12": _largest_cluster(Zl, 12)}, nodes, Zl


_lin = []
for method in CFG["LINKAGES"]:
    res, nodes_m, Zl_m = _hierarchy_quality(P_class, CLASSES, method)
    _lin.append({**res, "nodes": nodes_m, "Z": Zl_m})

# Kandidat hierarki hibrida (berbasis subgroup taksonomi).
_h_nodes, _h_Z = build_hybrid_hierarchy(P_class, CLASSES, SUB, HYBRID_GROUPS)
_h_codes = pd.Categorical([COARSE[c] for c in CLASSES]).codes
_lin.append({
    "linkage": "hybrid",
    "cophenetic": float(cophenet(_h_Z, pdist(P_class, metric="cosine"))[0]),
    "taxonomic_ARI": float(adjusted_rand_score(
        _h_codes, fcluster(_h_Z, t=len(set(COARSE.values())), criterion="maxclust"))),
    "node_purity_ge_0.9": _purity_ge(_h_nodes, SUB),
    "largest_cluster_k6": _largest_cluster(_h_Z, 6),
    "largest_cluster_k12": _largest_cluster(_h_Z, 12),
    "nodes": _h_nodes, "Z": _h_Z,
})

lin_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("nodes", "Z")} for r in _lin])
lin_df["skor_linkage"] = (
    _minmax(lin_df["cophenetic"])
    + _minmax(lin_df["node_purity_ge_0.9"])
    + _minmax(1.0 - lin_df["largest_cluster_k6"] / 60.0)
) / 3.0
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
def _to_tree_json(node_list, root, linkage_name):
    return {
        "root_id": int(root),
        "linkage": linkage_name,
        "nodes": [{
            "node_id": int(n["node_id"]),
            "parent_id": (None if n["parent_id"] is None else int(n["parent_id"])),
            "children_ids": [int(c) for c in n["children_ids"]],
            "is_leaf": bool(n["is_leaf"]),
            "class_name": n["class_name"],
            "depth": int(n["depth"]),
            "merge_distance": float(n["merge_distance"]),
            "member_classes": list(n["member_classes"]),
        } for n in node_list],
    }

tree_json = _to_tree_json(tree_nodes, root_id, LINKAGE_FINAL)
save_json(tree_json, Path(CFG["ARTIFACT_DIR"]) / "tree.json")
np.save(Path(CFG["ARTIFACT_DIR"]) / "linkage_matrix.npy", linkage_matrix)

# Versi visual murni (hibrida taksonomi) selalu disimpan terpisah.
_h_root = max(n["node_id"] for n in _h_nodes)
save_json(_to_tree_json(_h_nodes, _h_root, "hybrid"),
          Path(CFG["ARTIFACT_DIR"]) / "tree_visual.json")
print("tree.json + tree_visual.json + linkage_matrix.npy tersimpan.")

# Centroid node untuk dipakai seksi threshold (recompute dari P_class).
_cent = {int(n["node_id"]): n["centroid"] for n in tree_nodes}
np.savez(Path(CFG["ARTIFACT_DIR"]) / "node_centroids.npz",
         **{str(k): v for k, v in _cent.items()})
print(f"tree.json + linkage_matrix.npy + node_centroids.npz tersimpan.")

# %%
# Pohon taksonomi (dipakai inferensi): node, tingkat, label, anggota.
TAXO = Taxonomy.from_config(TAX_CFG)
taxonomy_tree_json = {
    "root_id": TAXO.root_id,
    "out_of_domain_label": TAXO.out_label,
    "nodes": [{
        "node_id": n.node_id, "label": n.label, "level": n.level,
        "parent_id": n.parent_id, "depth": n.depth,
        "children_ids": list(n.children_ids), "member_classes": list(n.member_classes),
    } for n in TAXO.nodes],
}
save_json(taxonomy_tree_json, Path(CFG["ARTIFACT_DIR"]) / "taxonomy_tree.json")
_tax_nodes = pd.DataFrame([{"node_id": n.node_id, "tingkat": n.level, "label": n.label,
                            "n_kelas": len(n.member_classes)}
                           for n in TAXO.nodes if not n.is_leaf])
print(f"taxonomy_tree.json: {len(TAXO.nodes)} node ({(~_tax_nodes.tingkat.eq('root')).sum()} "
      f"node internal + root, {len(TAXO.leaf_of)} spesies), kedalaman {TAXO.height}.")
display(_tax_nodes.sort_values(["tingkat", "n_kelas"], ascending=[True, False])
        .reset_index(drop=True))

# %% [markdown]
# ### 6.1 Gambar Pohon Taksonomi (pohon BARU, dipakai untuk label kelompok)
#
# Baca dari kiri (umum) ke kanan (spesies). Kotak = label yang bisa keluar untuk
# gambar unknown. Gambar unknown diberi label kotak paling kanan yang disepakati
# (>= alpha) oleh tetangga terdekatnya di ruang CLIP; bila tidak ada kesepakatan
# ia naik ke kotak di kirinya, sampai "Hewan". Bandingkan dengan dendrogram
# pohon clustering LAMA di Seksi 7.

# %%
# Gambar pohon taksonomi (pohon yang DIPAKAI untuk memberi label kelompok).
# Kiri = umum (Hewan), kanan = spesies. Kotak = label yang bisa keluar sebagai
# prediksi sub_cluster untuk gambar unknown.
_coarse_list = sorted({n.label for n in TAXO.nodes if n.level == "coarse_group"})
_tax_col = {g: c for g, c in zip(_coarse_list, plt.cm.tab10.colors)}


def _coarse_of(nid):
    for x in TAXO.path_to_root(nid):
        if TAXO.nodes[x].level == "coarse_group":
            return TAXO.nodes[x].label
    return None


_ty, _tx, _leaf_rows = {}, {}, []


def _place(nid):
    nd = TAXO.nodes[nid]
    kids = sorted(nd.children_ids, key=lambda c: (TAXO.nodes[c].is_leaf, TAXO.nodes[c].label))
    if nd.is_leaf:
        _ty[nid] = len(_leaf_rows); _tx[nid] = TAXO.height
        _leaf_rows.append(nid)
    else:
        for c in kids:
            _place(c)
        _ty[nid] = (min(_ty[c] for c in kids) + max(_ty[c] for c in kids)) / 2
        _tx[nid] = nd.depth


_place(TAXO.root_id)
fig, ax = plt.subplots(figsize=(14, 20))
for nd in TAXO.nodes:
    if nd.parent_id is None:
        continue
    col = _tax_col.get(_coarse_of(nd.node_id), "#777777")
    px, py = _tx[nd.parent_id], _ty[nd.parent_id]
    ax.plot([px, px, _tx[nd.node_id]], [py, _ty[nd.node_id], _ty[nd.node_id]], color=col, lw=1.4)
for nd in TAXO.nodes:
    col = _tax_col.get(_coarse_of(nd.node_id), "#555555")
    if nd.is_leaf:
        ax.text(_tx[nd.node_id] + 0.05, _ty[nd.node_id], nd.label, va="center",
                fontsize=9, color=col)
    else:
        ax.text(_tx[nd.node_id], _ty[nd.node_id], f" {nd.label} ", va="center", ha="center",
                fontsize=9 if nd.level != "root" else 11, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=col, lw=1.4))
ax.set_xticks(range(TAXO.height + 1))
ax.set_xticklabels(["root", "vertebrata /\ninvertebrata", "kelompok", "sub-kelompok",
                    "spesies\n(known)"], fontsize=10)
ax.set_xlim(-0.4, TAXO.height + 0.9)
ax.set_ylim(len(_leaf_rows) - 0.5, -0.5)
ax.set_yticks([])
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
ax.grid(axis="x", alpha=0.2)
ax.set_title("POHON TAKSONOMI (dipakai untuk label kelompok)\nUnknown diberi label kotak "
             "paling kanan yang disepakati tetangga terdekatnya", fontsize=14, pad=12)
fig.tight_layout()
fig.savefig(Path(CFG["FIG_DIR"]) / "taxonomy_tree.png", bbox_inches="tight")
plt.show()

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
# Pohon taksonomi memberi nama yang pasti benar untuk setiap kelompok. Pohon
# clustering dibandingkan dengan taksonomi lewat cophenetic dan ARI: kecocokan
# yang tidak sempurna menunjukkan bahwa ruang fitur juga mengelompokkan hewan
# menurut tampilan/latar (mis. hewan air bersama), bukan hanya kekerabatan.
# Karena itu pohon clustering tidak lagi dipakai untuk memberi nama.

# %%
display(Markdown(
    f"**Temuan.** Pohon taksonomi: **{len(TAXO.nodes)}** node, "
    f"{(_tax_nodes.tingkat == 'subgroup').sum()} sub-kelompok, "
    f"{(_tax_nodes.tingkat == 'coarse_group').sum()} kelompok, kedalaman {TAXO.height} "
    f"(`outputs/artifacts/taxonomy_tree.json`). Pohon clustering (analisis + threshold): "
    f"linkage **{LINKAGE_FINAL}** (cophenetic {lin_df.iloc[0]['cophenetic']:.3f}, "
    f"ARI taksonomi {lin_df.iloc[0]['taxonomic_ARI']:.3f}), **{len(tree_nodes)}** node, "
    f"kedalaman maksimum **{_summary.iloc[0]['kedalaman_maks']}** (`tree.json`)."
))
