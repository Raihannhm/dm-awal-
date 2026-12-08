# %% [markdown]
# ## Seksi 6 - Pohon Taksonomi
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
# `outputs/artifacts/taxonomy_tree.json` untuk inferensi.

# %%
taxonomy_tree_json = {
    "source": "configs/taxonomy.json",
    "root_id": TAXO.root_id,
    "out_of_domain_label": TAXO.out_label,
    "nodes": [{"node_id": n.node_id, "label": n.label, "level": n.level,
               "parent_id": n.parent_id, "depth": n.depth,
               "children_ids": list(n.children_ids), "member_classes": list(n.member_classes)}
              for n in TAXO.nodes],
}
save_json(taxonomy_tree_json, Path(CFG["ARTIFACT_DIR"]) / "taxonomy_tree.json")

tax_nodes_df = pd.DataFrame([{"node_id": n.node_id, "tingkat": n.level, "label": n.label,
                              "n_spesies": len(n.member_classes)}
                             for n in TAXO.nodes if not n.is_leaf])
print(f"Pohon taksonomi: {len(TAXO.nodes)} node ({len(tax_nodes_df)} node internal, "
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


# %% [markdown]
# ### Temuan Seksi 6

# %%
_n_level = tax_nodes_df.tingkat.value_counts()
display(Markdown(
    f"**Temuan.** Pohon taksonomi memiliki **{len(TAXO.nodes)}** node: "
    f"{_n_level.get('vertebrate_status', 0)} status vertebrata, "
    f"{_n_level.get('coarse_group', 0)} kelompok, {_n_level.get('subgroup', 0)} sub-kelompok, "
    f"dan {len(TAXO.leaf_of)} spesies (kedalaman {TAXO.height}). Gambar unknown paling "
    f"spesifik bisa dilabeli sub-kelompok; kelas unknown dari ordo yang tidak punya "
    f"wakil known (mis. kelelawar) paling jauh dilabeli kelompoknya (Mamalia)."
))
