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
    """Jalur node taksonomi -> teks 'lion -> Karnivora -> Mamalia -> ...'."""
    if len(path_ids) == 0:
        return RUNTIME["taxonomy"].out_label
    return " -> ".join(RUNTIME["taxonomy"].nodes[int(n)].label for n in path_ids)


# %% [markdown]
# ### 11.1 Dua keputusan: lolos leaf? lalu seberapa yakin rutenya?
#
# Panel kiri: rasio `jarak leaf / threshold leaf`; di bawah 1 berarti tetap
# menjadi spesies. Known seharusnya menumpuk di kiri, pseudo-unknown di kanan.
# Panel kanan: untuk gambar yang naik, porsi suara pemenang pada rute
# taksonomi (garis putus-putus = alpha). Porsi tinggi = tetangga terdekatnya
# kompak berasal dari kelompok yang sama.

# %%
ratio_known, ratio_unk, share_known, share_unk = [], [], [], []
for fe in fold_eval:
    for pack, shares, rk, sk in [(fe["pack_k"], fe["share_k"], ratio_known, share_known),
                                 (fe["pack_u"], fe["share_u"], ratio_unk, share_unk)]:
        P0 = pack["P"][:, 0]
        rk.extend(pack["Dp"][:, 0] / np.maximum(fe["tau"][P0], 1e-9))
        sk.extend(shares[~np.isnan(shares)])

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
bins = np.linspace(0, 2.0, 40)
axes[0].hist(np.clip(ratio_known, 0, 2), bins=bins, alpha=0.6, label="Known", color="#2a9d8f")
axes[0].hist(np.clip(ratio_unk, 0, 2), bins=bins, alpha=0.6, label="Pseudo-unknown",
             color="#e76f51")
axes[0].axvline(1.0, color="black", ls="--", lw=1.5, label="d = tau")
axes[0].set_title("Leaf: jarak / threshold (dipotong di 2)")
bins = np.linspace(0, 1.0, 26)
axes[1].hist(share_known, bins=bins, alpha=0.6, label="Known yang naik", color="#2a9d8f")
axes[1].hist(share_unk, bins=bins, alpha=0.6, label="Pseudo-unknown", color="#e76f51")
axes[1].axvline(ROUTE_ALPHA, color="black", ls="--", lw=1.5, label=f"alpha = {ROUTE_ALPHA:g}")
axes[1].set_title("Rute taksonomi: porsi suara pemenang")
for ax in axes:
    ax.set_ylabel("Jumlah sampel"); ax.legend(); ax.grid(alpha=0.25)
fig.suptitle("Known vs Pseudo-Unknown pada Dua Tahap Keputusan", fontsize=13)
fig.tight_layout(); fig.savefig(FIG / "distance_distributions.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 11.2 Distribusi level: known val, pseudo-unknown, dan test

# %%
_lv_order = ["leaf", "sub_cluster", "root", "out_of_domain"]
known_lv = pd.Series(np.concatenate([fe["lv_k"] for fe in fold_eval])).value_counts(normalize=True)
unk_lv = pd.Series(np.concatenate([fe["lv_u"] for fe in fold_eval])).value_counts(normalize=True)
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
    ax.set_title(f"{row['prediction']} [{row['level']}]\nd/tau leaf={ratio:.2f}\n"
                 f"{_path_names(row['path'])[:70]}", fontsize=8.5)
for ax in axes[len(_examples):]:
    ax.axis("off")
fig.suptitle("Contoh Prediksi Test (leaf -> sub-cluster taksonomi -> root -> OOD)",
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
                 f"d/tau leaf={r['d1']:.2f}/{r['tau_leaf']:.2f}",
                 fontsize=8.5)
for ax in axes[len(_ex):]:
    ax.axis("off")
fig.suptitle("Contoh Pseudo-Unknown: Kelas Asli dan Tempat Mendaratnya", fontsize=14)
fig.tight_layout(); fig.savefig(FIG / "pseudo_unknown_examples.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 11.6 Galeri per label taksonomi
#
# Galeri memuat contoh gambar test untuk label sub-cluster yang menerima paling
# banyak gambar, sehingga isi tiap kategori bisa diperiksa secara visual.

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
fig.suptitle("Galeri Gambar Test per Label Taksonomi (sub-cluster)", fontsize=14)
fig.tight_layout(); fig.savefig(FIG / "gallery_levels.png", bbox_inches="tight")
plt.show()
print(f"Sub-cluster yang digalerikan: {_labels}")

# %% [markdown]
# ### Temuan Seksi 11
#
# Rasio jarak/threshold menegaskan tahap pertama: known mayoritas berada di
# bawah `d/tau < 1` pada leaf, sedangkan pseudo-unknown bergeser ke kanan.
# Porsi suara rute menunjukkan tahap kedua: makin kompak tetangga terdekatnya,
# makin spesifik label taksonomi yang diberikan. Galeri memperlihatkan isi
# tiap label secara visual.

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
