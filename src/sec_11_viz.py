# %% [markdown]
# ## Seksi 11 - Visualisasi Lengkap
#
# Visualisasi di seksi ini menjawab pertanyaan inti: **gambar yang tidak dikenal
# masuk ke mana?** Distribusi jarak dan threshold menunjukkan mengapa sebuah
# gambar berhenti di leaf, naik ke sub-cluster/root, atau ditolak sebagai
# out-of-domain. UMAP/t-SNE dan galeri memberi gambaran visual data test.
#
# Semua figur disimpan ke `outputs/figures/` dan ditampilkan inline.

# %%
FIG = Path(CFG["FIG_DIR"])
from PIL import Image


def _img(path):
    return Image.open(path).convert("RGB")


def _path_names(path_ids):
    out = []
    for nid in path_ids:
        n = RUNTIME["nodes"][int(nid)]
        if n["is_leaf"]:
            out.append(n["class_name"])
        elif int(nid) == RUNTIME["root_id"]:
            out.append("Hewan")
        else:
            lab = RUNTIME["label_map"].get(int(nid))
            out.append(lab if lab else f"#{nid}")
    return " -> ".join(out)


# %% [markdown]
# ### 11.1 Distribusi jarak relatif terhadap threshold per level
#
# Rasio `jarak / threshold` di bawah 1 berarti lolos pada level tersebut. Known
# seharusnya menumpuk di kiri (lolos leaf), pseudo-unknown bergeser ke kanan.

# %%
leaf_known, leaf_unk = [], []
sub_known, sub_unk = [], []
root_known, root_unk = [], []
for fe in fold_eval:
    nodes, tau = fe["nodes"], fe["tau"]
    n_leaf, root, ood = fe["n_leaf"], fe["root"], fe["ood_idx"]
    for pack, preds, tgt in [
        (fe["pack_k"], fe["pred_k"], "known"),
        (fe["pack_u"], fe["pred_u"], "unk"),
    ]:
        P, Dp = pack["P"], pack["Dp"]
        for row, p in enumerate(preds):
            # jarak ke node prediksi: cari posisi p di jalur
            col = np.where(P[row] == p)[0]
            if len(col) == 0:
                continue
            dist = Dp[row, col[0]]
            ratio = dist / max(tau[int(p)], 1e-9)
            if p < n_leaf:
                (leaf_known if tgt == "known" else leaf_unk).append(ratio)
            elif p == ood:
                continue
            elif p == root:
                (root_known if tgt == "known" else root_unk).append(ratio)
            else:
                (sub_known if tgt == "known" else sub_unk).append(ratio)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, (kn, un, title) in zip(axes, [
        (leaf_known, leaf_unk, "Level Leaf"), (sub_known, sub_unk, "Level Sub-Cluster"),
        (root_known, root_unk, "Level Root")]):
    bins = np.linspace(0, 2.0, 40)
    ax.hist(np.clip(kn, 0, 2), bins=bins, alpha=0.6, label="Known", color="#2a9d8f")
    ax.hist(np.clip(un, 0, 2), bins=bins, alpha=0.6, label="Pseudo-unknown", color="#e76f51")
    ax.axvline(1.0, color="black", ls="--", lw=1.5, label="d = tau")
    ax.set_title(f"Rasio Jarak/Threshold - {title}")
    ax.set_xlabel("jarak / threshold (dipotong di 2)")
    ax.set_ylabel("Jumlah sampel")
    ax.legend(); ax.grid(alpha=0.25)
fig.suptitle("Known vs Pseudo-Unknown di Tiap Level Scope Widening", fontsize=13)
fig.tight_layout(); fig.savefig(FIG / "distance_distributions.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 11.2 Distribusi level: known val, pseudo-unknown, dan test

# %%
def _level_of(pred, n_leaf, root, ood):
    if pred < n_leaf:
        return "leaf"
    if pred == ood:
        return "out_of_domain"
    if pred == root:
        return "root"
    return "sub_cluster"


_lv_order = ["leaf", "sub_cluster", "root", "out_of_domain"]
known_lv = pd.Series([_level_of(p, fe["n_leaf"], fe["root"], fe["ood_idx"])
                      for fe in fold_eval for p in fe["pred_k"]]).value_counts(normalize=True)
unk_lv = pd.Series([_level_of(r["pred"], fe["n_leaf"], fe["root"], fe["ood_idx"])
                    for fe in fold_eval for r in pu_records if r["fold"] == fe["fold"]]
                   ).value_counts(normalize=True)
test_lv = test_pred_df.level.value_counts(normalize=True)

fig, ax = plt.subplots(figsize=(10, 5))
xlabels = ["Known val", "Pseudo-unknown", "Test"]
bottoms = np.zeros(3)
colors = {"leaf": "#264653", "sub_cluster": "#2a9d8f", "root": "#e9c46a",
          "out_of_domain": "#e76f51"}
for lv in _lv_order:
    vals = np.array([known_lv.get(lv, 0), unk_lv.get(lv, 0), test_lv.get(lv, 0)])
    ax.bar(xlabels, vals, bottom=bottoms, label=lv, color=colors[lv])
    bottoms += vals
ax.set_ylabel("Proporsi")
ax.set_title("Distribusi Level Prediksi: Known, Pseudo-Unknown, dan Test")
ax.legend(title="level", bbox_to_anchor=(1.01, 1), loc="upper left")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout(); fig.savefig(FIG / "level_distribution.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 11.3 UMAP/t-SNE ruang fitur final
#
# UMAP dipakai bila tersedia; jika tidak, t-SNE pada 50 komponen PCA menjadi
# fallback resmi. Warna panel kiri = level prediksi test; panel kanan = nama
# sub-cluster.

# %%
_rng = np.random.RandomState(SEED)
_n_tr = min(1200, len(Z_train))
_tr_idx = _rng.choice(len(Z_train), _n_tr, replace=False)
Z_embed_in = np.vstack([Z_train[_tr_idx], Z_test])
from sklearn.decomposition import PCA as _PCA
from sklearn.manifold import TSNE

_Zp = _PCA(n_components=min(50, Z_embed_in.shape[1]), random_state=SEED).fit_transform(Z_embed_in)
_used = "t-SNE (PCA 50D)"
try:
    import umap
    emb = umap.UMAP(n_components=2, random_state=SEED, n_neighbors=15, min_dist=0.1).fit_transform(_Zp)
    _used = "UMAP"
except Exception:
    try:
        emb = TSNE(n_components=2, perplexity=30, random_state=SEED,
                   init="pca", max_iter=750, learning_rate="auto").fit_transform(_Zp)
    except TypeError:
        emb = TSNE(n_components=2, perplexity=30, random_state=SEED,
                   init="pca", n_iter=750).fit_transform(_Zp)

emb_tr, emb_te = emb[:_n_tr], emb[_n_tr:]
fig, axes = plt.subplots(1, 2, figsize=(17, 7))
axes[0].scatter(emb_tr[:, 0], emb_tr[:, 1], s=5, c="#cccccc", label="Train", alpha=0.5)
for lv in _lv_order:
    m = (test_pred_df.level == lv).values
    axes[0].scatter(emb_te[m, 0], emb_te[m, 1], s=8, color=colors[lv], label=f"Test: {lv}", alpha=0.8)
axes[0].set_title(f"Ruang Fitur Final ({_used}) - Level Prediksi Test")
axes[0].legend(markerscale=2, fontsize=8); axes[0].grid(alpha=0.2)

_sub = test_pred_df.level == "sub_cluster"
_top_labels = test_pred_df[_sub].prediction.value_counts().head(8).index.tolist()
palette = plt.cm.tab10.colors
for i, lab in enumerate(_top_labels):
    m = (_sub & (test_pred_df.prediction == lab)).values
    axes[1].scatter(emb_te[m, 0], emb_te[m, 1], s=10, color=palette[i % 10], label=lab, alpha=0.8)
_other = (_sub & ~test_pred_df.prediction.isin(_top_labels)).values
axes[1].scatter(emb_te[_other, 0], emb_te[_other, 1], s=6, c="#bbbbbb", label="sub-cluster lain", alpha=0.5)
axes[1].set_title("Test diwarnai Nama Sub-Cluster Terbanyak")
axes[1].legend(markerscale=2, fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
axes[1].grid(alpha=0.2)
fig.tight_layout(); fig.savefig(FIG / "umap_levels.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 11.4 Contoh scope widening pada gambar test
#
# Tiap baris memperlihatkan gambar, level, rasio jarak/threshold, dan jalur pohon
# dari leaf terdekat sampai node tempat ia berhenti.

# %%
_examples = []
for lv in _lv_order:
    sub = test_pred_df[test_pred_df.level == lv]
    if len(sub):
        _examples += sub.sample(min(3, len(sub)), random_state=SEED).index.tolist()
_examples = _examples[:12]
ncol = 4; nrow = int(np.ceil(len(_examples) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(18, 4.2 * nrow))
axes = np.atleast_1d(axes).ravel()
for ax, idx in zip(axes, _examples):
    row = test_pred_df.loc[idx]
    p = test_df.iloc[int(idx)].path
    ax.imshow(_img(p)); ax.axis("off")
    ratio = row["distance"] / max(row["threshold"], 1e-9)
    ax.set_title(f"{row['prediction']} [{row['level']}]\nd/tau={ratio:.2f}\n"
                 f"{_path_names(row['path'])[:70]}", fontsize=8.5)
for ax in axes[len(_examples):]:
    ax.axis("off")
fig.suptitle("Contoh Scope Widening pada Data Test (leaf -> sub-cluster -> root -> OOD)",
             fontsize=14)
fig.tight_layout(); fig.savefig(FIG / "scope_widening_examples.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 11.5 Contoh pseudo-unknown: kelas asli vs tempat mendarat

# %%
_pu = pd.DataFrame(pu_records)
_ex = []
for lv in ["tepat", "terlalu_umum", "salah_cabang", "mislabel"]:
    sub = _pu[_pu.level == lv]
    if len(sub):
        _ex += sub.sample(min(3, len(sub)), random_state=SEED).index.tolist()
_ex = _ex[:12]
ncol = 4; nrow = int(np.ceil(len(_ex) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(18, 4.2 * nrow))
axes = np.atleast_1d(axes).ravel()
for ax, idx in zip(axes, _ex):
    r = _pu.loc[idx]
    path = train_df[train_df.image_id == r["image_id"]].path.iloc[0]
    ax.imshow(_img(path)); ax.axis("off")
    ax.set_title(f"Asli: {r['true_class']} ({r['coarse_group']})\n"
                 f"Mendarat: {r['prediction']} [{r['level']}]\n"
                 f"d/tau={r['d1']:.2f}/{RUNTIME['tau'].get(int(r['pred']), np.nan):.2f}",
                 fontsize=8.5)
for ax in axes[len(_ex):]:
    ax.axis("off")
fig.suptitle("Contoh Pseudo-Unknown: Kelas Asli dan Tempat Mendaratnya", fontsize=14)
fig.tight_layout(); fig.savefig(FIG / "pseudo_unknown_examples.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 11.6 Galeri per sub-cluster aktif
#
# Galeri memuat contoh gambar test untuk sub-cluster yang menerima paling banyak
# gambar, sehingga isi tiap kategori bisa diperiksa secara visual.

# %%
_labels = (test_pred_df[test_pred_df.level == "sub_cluster"]
           .prediction.value_counts())
_labels = [l for l in _labels.index if _labels[l] >= 8][:6]
nrow = max(1, len(_labels))
fig, axes = plt.subplots(nrow, 8, figsize=(20, 3.3 * nrow))
axes = np.atleast_2d(axes)
for r, lab in enumerate(_labels):
    sub = test_pred_df[(test_pred_df.level == "sub_cluster") & (test_pred_df.prediction == lab)]
    sub = sub.sample(min(8, len(sub)), random_state=SEED)
    for c in range(8):
        ax = axes[r, c]; ax.axis("off")
        if c < len(sub):
            idx = sub.index[c]
            ax.imshow(_img(test_df.iloc[int(idx)].path))
        if c == 0:
            ax.set_ylabel(lab, fontsize=11, rotation=0, labelpad=45, va="center")
fig.suptitle("Galeri Gambar Test per Sub-Cluster Aktif", fontsize=14)
fig.tight_layout(); fig.savefig(FIG / "gallery_levels.png", bbox_inches="tight")
plt.show()
print(f"Sub-cluster yang digalerikan: {_labels}")

# %% [markdown]
# ### Temuan Seksi 11
#
# Distribusi jarak relatif menegaskan mekanisme: known val mayoritas berada di
# bawah `d/tau < 1` pada leaf, sedangkan pseudo-unknown bergeser ke rasio lebih
# besar dan berhenti di sub-cluster/root. Level distribution memperlihatkan
# pergeseran yang konsisten dari known ke pseudo-unknown lalu test. Gambar
# contoh dan galeri menunjukkan bahwa label sub-cluster memang menampung
# kerabat visual yang masuk akal.

# %%
display(Markdown(
    f"**Temuan.** Visualisasi tersimpan: `distance_distributions.png`, "
    f"`level_distribution.png`, `umap_levels.png` ({_used}), "
    f"`scope_widening_examples.png`, `pseudo_unknown_examples.png`, dan "
    f"`gallery_levels.png` ({len(_labels)} sub-cluster). Known val didominasi "
    f"**{known_lv.get('leaf',0):.1%}** leaf, pseudo-unknown **{unk_lv.get('leaf',0):.1%}** leaf "
    f"dan **{unk_lv.get('sub_cluster',0)+unk_lv.get('root',0):.1%}** naik scope, "
    f"test **{test_lv.get('leaf',0):.1%}** leaf."
))
