# %% [markdown]
# ## Seksi 7 - Penamaan Sub-Cluster (Draft Otomatis dari Taksonomi)
#
# Karena pengerjaan berjalan otonom, nama sub-cluster diisi otomatis sebagai
# **draft** dari taksonomi, lalu pengguna bisa mengedit
# `configs/hierarchy_labels.json` dan menjalankan ulang seksi ini.
#
# Algoritma `auto_label_nodes`:
# 1. Untuk tiap node internal, cari tingkat taksonomi **paling spesifik dulu**
#    (`coarse_group` -> `class` -> `vertebrate_status`) yang mayoritasnya
#    (>= 0.90) satu nilai; label = nama Indonesia nilai tersebut.
# 2. Node **aktif** jika `n_anggota >= 3`, punya label, dan labelnya berbeda
#    dari parent (rantai label sama: hanya yang paling atas aktif), atau node
#    adalah root.
# 3. Root selalu aktif berlabel **Hewan**; label di luar domain **Non-Hewan**.
# 4. Node tanpa label (purity rendah) tidak aktif sehingga scope widening
#    melompatinya.
#
# Penamaan **tidak** memengaruhi threshold dan tidak memakai label test.

# %%
tree = load_json(Path(CFG["ARTIFACT_DIR"]) / "tree.json")
nodes = {int(n["node_id"]): n for n in tree["nodes"]}
root_id = int(tree["root_id"])

_IND = {
    # coarse_group (sudah Indonesia) + kelas Linnaean + status vertebrata
    "Mamalia": "Mamalia", "Burung": "Burung", "Reptil": "Reptil",
    "Ikan": "Ikan", "Serangga": "Serangga", "Invertebrata Laut": "Invertebrata Laut",
    "Mammalia": "Mamalia", "Aves": "Burung", "Reptilia": "Reptil",
    "Actinopterygii": "Ikan Bersirip", "Chondrichthyes": "Ikan Bertulang Rawan",
    "Insecta": "Serangga", "Scyphozoa": "Ubur-ubur", "Malacostraca": "Krustasea",
    "Cephalopoda": "Sefalopoda", "Bivalvia": "Kerang",
    "vertebrate": "Vertebrata", "invertebrate": "Invertebrata",
}

tax_lookup = taxonomy_df.set_index("class_name")[["coarse_group", "class",
                                                  "vertebrate_status"]].to_dict("index")
LEVELS = ["coarse_group", "class", "vertebrate_status"]


def auto_label_nodes(tree_nodes, taxonomy_lookup, levels=LEVELS,
                     purity_min=0.90, min_members=3):
    """Isi label & aktif untuk tiap node internal (draft taksonomi)."""
    by_id = {int(n["node_id"]): n for n in tree_nodes}
    out = {}
    for nid, node in by_id.items():
        if node["is_leaf"]:
            continue
        members = node["member_classes"]
        label, level_used, purity = None, None, 0.0
        for lv in levels:
            vals = [taxonomy_lookup.get(c, {}).get(lv) for c in members]
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            vc = pd.Series(vals).value_counts()
            top, cnt = vc.index[0], int(vc.iloc[0])
            p = cnt / len(vals)
            if p >= purity_min:
                label, level_used, purity = _IND.get(top, str(top)), lv, float(p)
                break
        out[nid] = {"label": label, "label_source": level_used, "purity": purity}
    # root selalu aktif
    out[root_id].update({"label": "Hewan", "label_source": "root", "purity": 1.0})

    for nid, info in out.items():
        node = by_id[nid]
        label = info["label"]
        pid = node["parent_id"]
        parent_label = out.get(pid, {}).get("label") if pid is not None else None
        if nid == root_id:
            active = True
        else:
            active = (len(node["member_classes"]) >= min_members and label is not None
                      and label != parent_label)
        info["active"] = bool(active)
    return out


auto = auto_label_nodes(tree["nodes"], tax_lookup)

# Konsistensi taksonomi: node aktif berlabel Burung tidak boleh memuat reptil,
# dan node aktif berlabel Mamalia tidak boleh memuat kelas non-Mamalia.
for _nid, _info in auto.items():
    if not _info.get("active"):
        continue
    _members = nodes[_nid]["member_classes"]
    if _info.get("label") == "Burung":
        assert "lizard" not in _members, f"node {_nid} Burung memuat lizard"
    if _info.get("label") == "Mamalia":
        _non = [c for c in _members if COARSE.get(c) != "Mamalia"]
        assert not _non, f"node {_nid} Mamalia memuat non-Mamalia: {_non}"

# %%
# Tulis configs/hierarchy_labels.json (kecuali sudah reviewed:true).
lab_path = Path(CFG["CONFIG_DIR"]) / "hierarchy_labels.json"
_write = True
if lab_path.exists():
    try:
        _existing = load_json(lab_path)
        _write = not bool(_existing.get("reviewed", False))
    except Exception:
        _write = True

lab_nodes = []
for nid in sorted(n for n in nodes if not nodes[n]["is_leaf"]):
    info = auto[nid]
    lab_nodes.append({
        "node_id": int(nid),
        "member_classes": list(nodes[nid]["member_classes"]),
        "n_anggota": len(nodes[nid]["member_classes"]),
        "label": info["label"],
        "active": info["active"],
        "label_source": f"auto_draft_taxonomy:{info['label_source']}",
        "purity": round(float(info["purity"]), 4),
    })

if _write:
    save_json({
        "root_id": root_id, "out_of_domain_label": "Non-Hewan", "reviewed": False,
        "nodes": lab_nodes,
    }, lab_path)
    print(f"hierarchy_labels.json ditulis (draft otomatis): {lab_path}")
else:
    print("hierarchy_labels.json sudah reviewed:true -> tidak ditimpa.")

preview = pd.DataFrame([{
    "node_id": r["node_id"], "n_anggota": r["n_anggota"],
    "anggota": ", ".join(r["member_classes"][:6]) + (" ..." if len(r["member_classes"]) > 6 else ""),
    "label": r["label"], "aktif": r["active"], "purity": r["purity"],
    "sumber": r["label_source"],
} for r in lab_nodes])
preview.to_csv(Path(CFG["TABLE_DIR"]) / "hierarchy_labels_preview.csv", index=False)

active_rows = preview[preview.aktif].sort_values("n_anggota", ascending=False)
print(f"Node aktif: {len(active_rows)}")
print("Tabel node aktif (id, label, jumlah anggota, purity):")
display(active_rows[["node_id", "label", "n_anggota", "purity"]].reset_index(drop=True))

# %%
# Dendrogram horizontal besar berlabel, DIGAMBAR MANUAL dari matriks linkage.
# Urutan icoord scipy BUKAN urutan merge, sehingga node_id tidak boleh ditebak
# dari indeks icoord. Di sini node_id = n + urutan baris linkage (benar), dan
# geometri diverifikasi terhadap tree.json sebelum digambar.
from scipy.cluster.hierarchy import dendrogram

grp_colors = {g: c for g, c in zip(sorted(set(COARSE.values())), plt.cm.tab10.colors)}


def node_color(nid):
    """Warna = coarse_group mayoritas node; abu-abu bila purity < 0.9."""
    members = nodes[nid]["member_classes"]
    vals = [COARSE.get(c) for c in members if COARSE.get(c) is not None]
    if not vals:
        return "#999999"
    vc = pd.Series(vals).value_counts()
    purity = int(vc.iloc[0]) / len(vals)
    if purity < 0.9:
        return "#999999"
    return grp_colors.get(vc.index[0], "#999999")


leaves = dendrogram(linkage_matrix, no_plot=True)["leaves"]
n = len(CLASSES)
ypos = {leaf_id: i for i, leaf_id in enumerate(leaves)}
xpos = {i: 0.0 for i in range(n)}

# Verifikasi: himpunan daun di bawah tiap node yang digambar == tree.json.
_drawn = {i: {i} for i in range(n)}
for k, (a, b, d, _cnt) in enumerate(linkage_matrix):
    nid, a, b = n + k, int(a), int(b)
    _drawn[nid] = _drawn[a] | _drawn[b]
    member_drawn = {CLASSES[i] for i in _drawn[nid]}
    assert member_drawn == set(nodes[nid]["member_classes"]), (
        f"node {nid}: geometri {sorted(member_drawn)} != "
        f"tree {sorted(nodes[nid]['member_classes'])}")

fig, ax = plt.subplots(figsize=(17, 22))
for k, (a, b, d, _cnt) in enumerate(linkage_matrix):
    nid, a, b = n + k, int(a), int(b)
    ypos[nid] = (ypos[a] + ypos[b]) / 2.0
    xpos[nid] = float(d)
    col = node_color(nid)
    for c in (a, b):
        ax.plot([xpos[c], d], [ypos[c], ypos[c]], color=col, lw=1.6)
    ax.plot([d, d], [ypos[a], ypos[b]], color=col, lw=1.6)
    ax.text(d + 0.004, ypos[nid], f"#{nid}", fontsize=6.5, color="#555555", va="center")
    info = auto.get(nid)
    if info and info["active"] and info["label"]:
        ax.text(d + 0.030, ypos[nid], f" {info['label']} ", fontsize=8.5, fontweight="bold",
                va="center", ha="left", color="black",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff3b0", ec="#b58900", lw=1.2))

# yticks = posisi daun dengan nama kelas, diwarnai per coarse_group.
_order = sorted(range(n), key=lambda i: ypos[i])
ax.set_yticks([ypos[i] for i in _order])
ax.set_yticklabels([CLASSES[i] for i in _order], fontsize=9)
for tick, leaf_id in zip(ax.get_yticklabels(), _order):
    tick.set_color(grp_colors.get(COARSE.get(CLASSES[leaf_id]), "#222222"))
    tick.set_fontsize(9)
ax.invert_xaxis()
ax.set_title(f"Dendrogram Hierarki 60 Kelas (linkage={LINKAGE_FINAL}) - "
             f"label sub-cluster aktif (draft taksonomi)", fontsize=14, pad=12)
ax.set_xlabel("Jarak cosine (merge distance)", fontsize=11)
ax.set_ylabel("Kelas (leaf)", fontsize=11)
ax.grid(axis="x", alpha=0.25)
handles = [plt.Rectangle((0, 0), 1, 1, color=grp_colors[g]) for g in grp_colors]
ax.legend(handles, list(grp_colors), title="coarse_group", loc="lower right",
          frameon=True, fontsize=9)
fig.tight_layout()
fig.savefig(Path(CFG["FIG_DIR"]) / "dendrogram_labeled.png", bbox_inches="tight")
plt.show()

# Verifikasi cepat: cetak anggota node kunci yang diminta.
for _nid in [65, 72, 106, 112]:
    if _nid in nodes:
        print(f"#{_nid}: {', '.join(nodes[_nid]['member_classes'])}")

# %%
# Tabel ringkas kelompok rapi vs campur: purity node aktif terendah.
_diag = active_rows.copy()
_diag["anggota"] = _diag["anggota"].str.slice(0, 70)
print("Node aktif paling 'campur' (purity terendah):")
display(_diag.sort_values("purity").head(6).reset_index(drop=True))

# %% [markdown]
# ### Temuan Seksi 7
#
# Setiap node internal memperoleh draft nama. Node yang anggotanya didominasi
# satu `coarse_group` mendapat nama kelompok (mis. Burung/Serangga), sedangkan
# node campuran yang belum mencapai purity 0.90 diberi label pada tingkat
# Linnaean atau status vertebrata. Hanya node yang makna-nya cukup jelas yang
# ditandai `active`, sehingga output scope widening tidak memaksa pengguna
# membaca node perantara yang tidak informatif.

# %%
display(Markdown(
    f"**Temuan.** Dari **{len(lab_nodes)}** node internal, **{len(active_rows)}** ditandai aktif "
    f"(termasuk root berlabel **Hewan**). Label paling umum: "
    f"{', '.join(active_rows.label.value_counts().head(6).index)}. "
    f"Rata-rata purity node aktif **{active_rows.purity.mean():.2f}**; node terendah "
    f"(purity {active_rows.purity.min():.2f}) menandakan campuran taksonomi yang wajar dan "
    f"akan dilompati bila tidak stabil. Draft dapat diedit di `configs/hierarchy_labels.json` "
    f"(`reviewed: false`)."
))
