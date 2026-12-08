# %% [markdown]
# ## Seksi 6 - Pohon Taksonomi & Ruang Rute
#
# Label kelompok untuk gambar yang tidak dikenali diambil dari **pohon
# taksonomi biologis** yang dibangun langsung dari `configs/taxonomy.json`:
#
# Hewan → Vertebrata/Invertebrata → kelompok (Mamalia, Burung, ...) →
# sub-kelompok (Karnivora, Ungulata, ...) → spesies.
#
# Strukturnya tetap dan tidak bergantung pada fitur, sehingga setiap label
# kelompok yang keluar pasti benar secara biologis bagi anggotanya.
# Sub-kelompok yang namanya sama dengan kelompoknya (mis. Serangga, Ikan,
# Reptil) tidak dibuat node terpisah. Pohon disimpan ke
# `outputs/artifacts/taxonomy_tree.json`.
#
# **Rute taksonomi** (dipakai untuk gambar yang tidak lolos leaf): ambil `k`
# prototipe kelas known paling mirip, beri suara berbobot kemiripan, lalu
# periksa tingkat dari yang paling spesifik (sub-kelompok → kelompok →
# vertebrata/invertebrata). Tingkat pertama dengan porsi suara >= `alpha`
# menjadi label; bila tidak ada, label = "Hewan". Ini voting k-tetangga
# terdekat (modul klasifikasi) di atas hierarki.

# %%
# Fungsi bantu: bangun pohon taksonomi dari config (struktur graf memakai networkx).
from types import SimpleNamespace

import networkx as nx


def build_taxonomy(tax_cfg):
    """Pohon (SimpleNamespace): nodes[i] punya node_id, label, level, parent_id,
    depth, member_classes, children_ids. Juga leaf_of, node_of_label, route_labels, dan
    graph (networkx, tak berarah) dengan node tambahan "OOD" sebagai anak root."""
    vs_label = tax_cfg["label_vertebrate_status"]
    entries = sorted(tax_cfg["classes"].items())
    nodes, child_of = [], {}

    def add_node(parent, label, level, members):
        node = SimpleNamespace(node_id=len(nodes), label=label, level=level, parent_id=parent,
                               depth=0 if parent is None else nodes[parent].depth + 1,
                               member_classes=members, children_ids=[])
        nodes.append(node)
        if parent is not None:
            nodes[parent].children_ids.append(node.node_id)
        return node.node_id

    def child(parent, label, level):
        if (parent, label) not in child_of:
            child_of[(parent, label)] = add_node(parent, label, level, [])
        return child_of[(parent, label)]

    add_node(None, tax_cfg.get("root_label", "Hewan"), "root", [c for c, _ in entries])
    leaf_of = {}
    for cls, info in entries:
        parent = child(0, vs_label[info["vertebrate_status"]], "vertebrate_status")
        parent = child(parent, info["coarse_group"], "coarse_group")
        if info["subgroup"] != info["coarse_group"]:
            parent = child(parent, info["subgroup"], "subgroup")
        leaf_of[cls] = add_node(parent, cls, "leaf", [cls])
        while parent != 0:                       # catat kelas di semua nenek moyang
            nodes[parent].member_classes.append(cls)
            parent = nodes[parent].parent_id
    graph = nx.Graph([(n.parent_id, n.node_id) for n in nodes if n.parent_id is not None])
    graph.add_edge("OOD", 0)                     # Non-Hewan diperlakukan sebagai anak root
    node_of_label = {n.label: n.node_id for n in nodes if n.level != "leaf"}
    assert len(node_of_label) == sum(n.level != "leaf" for n in nodes), "label internal harus unik"
    return SimpleNamespace(
        nodes=nodes, graph=graph, root_id=0, height=max(n.depth for n in nodes),
        classes=[c for c, _ in entries],
        out_label=tax_cfg.get("out_of_domain_label", "Non-Hewan"), leaf_of=leaf_of,
        node_of_label=node_of_label,
        route_labels={c: (e["subgroup"], e["coarse_group"], vs_label[e["vertebrate_status"]])
                      for c, e in entries})


# %%
# Fungsi bantu: navigasi pohon dan rute voting k-tetangga.
def path_to_root(tax, node_id):
    """Daftar node dari ``node_id`` naik sampai root (inklusif)."""
    return [int(x) for x in nx.shortest_path(tax.graph, int(node_id), tax.root_id)]


def ancestor_labels(tax, class_name):
    """Label nenek moyang (tanpa root) sebuah kelas known, spesifik -> umum."""
    return [tax.nodes[x].label for x in path_to_root(tax, tax.leaf_of[class_name])[1:-1]]


def route_taxonomy(tax, sims, known_classes, k=5, alpha=0.6):
    """Rute voting: sims (n, len(known_classes)) = kemiripan cosine ke prototipe.

    Mengembalikan (node_ids, shares): node taksonomi tingkat paling spesifik
    yang porsi suaranya >= alpha (atau root), dan porsi suara itu (NaN di root).
    """
    sims = np.atleast_2d(np.asarray(sims, dtype=np.float64))
    top = np.argsort(-sims, axis=1)[:, :min(k, sims.shape[1])]
    nodes = np.full(len(sims), tax.root_id, dtype=int)
    shares = np.full(len(sims), np.nan)
    for i, neighbors in enumerate(top):
        weights = np.maximum(sims[i, neighbors], 0.0) + 1e-9
        weights = weights / weights.sum()
        for level in range(3):          # sub-kelompok -> kelompok -> vertebrata/invertebrata
            votes = {}
            for j, w in zip(neighbors, weights):
                label = tax.route_labels[known_classes[j]][level]
                votes[label] = votes.get(label, 0.0) + w
            label, share = max(votes.items(), key=lambda kv: kv[1])
            if share >= alpha:
                nodes[i], shares[i] = tax.node_of_label[label], share
                break
    return nodes, shares


# %%
TAXO = build_taxonomy(TAX_CFG)
save_json({"source": "configs/taxonomy.json", "root_id": TAXO.root_id,
           "out_of_domain_label": TAXO.out_label, "nodes": [vars(n) for n in TAXO.nodes]},
          ART / "taxonomy_tree.json")
tax_nodes_df = pd.DataFrame([{"node_id": n.node_id, "tingkat": n.level, "label": n.label,
                              "n_spesies": len(n.member_classes)}
                             for n in TAXO.nodes if n.level != "leaf"])
print(f"Pohon taksonomi: {len(TAXO.nodes)} node ({len(tax_nodes_df)} internal, "
      f"{len(TAXO.leaf_of)} spesies), kedalaman {TAXO.height}.")
display(tax_nodes_df.sort_values(["tingkat", "n_spesies"], ascending=[True, False])
        .reset_index(drop=True))

# %% [markdown]
# ### 6.1 Gambar pohon taksonomi
#
# Baca dari kiri (umum) ke kanan (spesies). Kotak = label yang bisa keluar
# untuk gambar unknown. Gambar unknown diberi label kotak paling kanan yang
# disepakati (porsi suara >= alpha) oleh tetangga terdekatnya di ruang rute;
# bila tidak ada kesepakatan ia naik ke kotak di kirinya, sampai "Hewan".

# %%
# Tata letak: daun berurutan dari atas, node internal di tengah anak-anaknya.
def tree_layout(tax):
    x_pos, y_pos, leaf_order = {}, {}, []

    def place(node_id):
        node = tax.nodes[node_id]
        if node.level == "leaf":
            x_pos[node_id], y_pos[node_id] = tax.height, len(leaf_order)
            leaf_order.append(node_id)
            return
        kids = sorted(node.children_ids,
                      key=lambda c: (tax.nodes[c].level == "leaf", tax.nodes[c].label))
        for c in kids:
            place(c)
        x_pos[node_id] = node.depth
        y_pos[node_id] = (min(y_pos[c] for c in kids) + max(y_pos[c] for c in kids)) / 2

    place(tax.root_id)
    return x_pos, y_pos, len(leaf_order)


def coarse_group_of(tax, node_id):
    return next((tax.nodes[x].label for x in path_to_root(tax, node_id)
                 if tax.nodes[x].level == "coarse_group"), None)


# %%
x_pos, y_pos, n_leaves = tree_layout(TAXO)
coarse_color = dict(zip(sorted(n.label for n in TAXO.nodes if n.level == "coarse_group"),
                        plt.cm.tab10.colors))
fig, ax = plt.subplots(figsize=(14, 20))
for node in TAXO.nodes:
    color = coarse_color.get(coarse_group_of(TAXO, node.node_id), "#777777")
    if node.parent_id is not None:
        px, py = x_pos[node.parent_id], y_pos[node.parent_id]
        ax.plot([px, px, x_pos[node.node_id]], [py, y_pos[node.node_id], y_pos[node.node_id]],
                color=color, lw=1.4)
    if node.level == "leaf":
        ax.text(x_pos[node.node_id] + 0.05, y_pos[node.node_id], node.label, va="center",
                fontsize=9, color=color)
    else:
        ax.text(x_pos[node.node_id], y_pos[node.node_id], f" {node.label} ", va="center",
                ha="center", fontsize=11 if node.level == "root" else 9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, lw=1.4), zorder=3)
ax.set_xticks(range(TAXO.height + 1), ["root", "vertebrata /\ninvertebrata", "kelompok",
                                       "sub-kelompok", "spesies\n(known)"])
ax.set_xlim(-0.4, TAXO.height + 0.9); ax.set_ylim(n_leaves - 0.5, -0.5); ax.set_yticks([])
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
ax.set_title("POHON TAKSONOMI (dipakai untuk label kelompok)\nUnknown diberi label kotak "
             "paling kanan yang disepakati tetangga terdekatnya", fontsize=14, pad=12)
fig.tight_layout(); fig.savefig(FIG / "taxonomy_tree.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 6.2 Ruang rute taksonomi (M6)
#
# Backbone untuk rute dipilih dengan **M6 leave-one-class-out**: setiap kelas
# bergantian dianggap unknown (prototipenya dibuang), lalu dihitung proporsi
# gambarnya yang dirute ke kelompok taksonomi yang **benar**. Hanya train
# berlabel yang dipakai.

# %%
def route_loco_score(R, k=5, alpha=0.6):
    """M6: rute leave-one-class-out pada fitur L2 sebuah backbone."""
    P, _ = prototypes(R, labels, classes=CLASSES)
    S = R @ P.T
    outcomes = []
    for j, c in enumerate(CLASSES):
        known = CLASSES[:j] + CLASSES[j + 1:]
        nodes, _ = route_taxonomy(TAXO, np.delete(S[labels == c], j, axis=1), known, k, alpha)
        correct = set(ancestor_labels(TAXO, c))
        outcomes += ["root" if n == TAXO.root_id else
                     "tepat" if TAXO.nodes[n].label in correct else "salah" for n in nodes]
    share = pd.Series(outcomes).value_counts(normalize=True)
    return {f"M6_rute_{o}": float(share.get(o, 0)) for o in ["tepat", "salah", "root"]}


route_bb_df = (pd.DataFrame([{"backbone": b, **route_loco_score(load_features(b)[0])}
                             for b in BACKBONES_OK])
               .sort_values(["M6_rute_tepat", "M6_rute_salah"], ascending=[False, True])
               .reset_index(drop=True))
route_bb_df.to_csv(TAB / "route_backbone_comparison.csv", index=False)
ROUTE_BACKBONE = str(route_bb_df.backbone[0])
display(route_bb_df.round(4))

# %%
# Ruang rute = fitur L2 backbone rute; prototipe kelas disimpan untuk inferensi.
R_train, R_test = load_features(ROUTE_BACKBONE)
P_route, _ = prototypes(R_train, labels, classes=CLASSES)
np.save(ART / "route_prototypes.npy", P_route)
save_json({"backbone": ROUTE_BACKBONE, "classes": CLASSES, "dim": int(R_train.shape[1])},
          ART / "route_space.json")
print(f"ROUTE_BACKBONE = {ROUTE_BACKBONE}; R_train {R_train.shape}, R_test {R_test.shape}")

# %% [markdown]
# ### Temuan Seksi 6
#
# Pohon taksonomi memiliki 81 node: 2 status vertebrata, 6 kelompok, 12
# sub-kelompok, dan 60 spesies (kedalaman 4). Kelas unknown dari ordo tanpa
# wakil known (mis. kelelawar) paling jauh dilabeli kelompoknya (Mamalia).
# Ruang rute: **clip_vitb16** (M6 tepat 87,8%, salah cabang 7,5%), jauh di
# atas dinov2_vits14 (83,3%) yang unggul untuk leaf.
