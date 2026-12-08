# %% [markdown]
# ## Seksi 2 - EDA & Deteksi Duplikat
#
# Tujuan seksi ini ada dua. Pertama, memahami karakteristik data (keseimbangan
# kelas, resolusi, rasio aspek, kecerahan) antara train dan test. Kedua,
# mendeteksi duplikat dan near-duplicate pada train dengan gabungan **MD5**
# (identik) dan **pHash** (Hamming <= 6). Kelompok duplikat (`dup_group`) nanti
# dipakai agar gambar kembar tidak terpecah antara train dan validasi.
#
# Pasangan near-duplicate lintas train-test hanya disimpan sebagai *sanity
# probe* diagnostik, **tidak** dipakai untuk tuning.

# %%
# Distribusi kelas.
class_counts = train_df.groupby("class_name").size().sort_values(ascending=False)
imbalance = class_counts.max() / class_counts.min()

fig, ax = plt.subplots(figsize=(15, 5))
ax.bar(range(len(class_counts)), class_counts.values, color="#3b6ea5")
ax.set_xticks(range(len(class_counts)))
ax.set_xticklabels(class_counts.index, rotation=90, fontsize=8)
ax.set_title("Distribusi Jumlah Gambar per Kelas (Train)")
ax.set_xlabel("Kelas"); ax.set_ylabel("Jumlah gambar")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "eda_class_distribution.png", bbox_inches="tight")
plt.show()
print(f"Imbalance ratio (max/min): {imbalance:.2f} | median: {class_counts.median():.0f}")

# %%
# Resolusi, rasio aspek, kecerahan: train vs test.
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
for df, name, color in [(train_df, "Train", "#2a9d8f"), (test_df, "Test", "#e76f51")]:
    axes[0].hist(df.width, bins=30, alpha=0.6, label=name, color=color)
    axes[1].hist(df.aspect.clip(0.2, 3.0), bins=40, alpha=0.6, label=name, color=color)
    axes[2].hist(df.brightness, bins=30, alpha=0.6, label=name, color=color)
axes[0].set_title("Sebaran Lebar Gambar"); axes[0].set_xlabel("piksel")
axes[1].set_title("Sebaran Rasio Aspek"); axes[1].set_xlabel("lebar / tinggi")
axes[2].set_title("Sebaran Kecerahan"); axes[2].set_xlabel("rata-rata intensitas (0-1)")
for ax in axes:
    ax.legend(); ax.grid(alpha=0.3)
fig.suptitle("Perbandingan Statistik Dasar Train vs Test", fontsize=13)
fig.tight_layout(); fig.savefig(FIG / "eda_train_test_stats.png", bbox_inches="tight")
plt.show()

# %%
# Fungsi bantu: grup duplikat (komponen terhubung graf) dan near-duplicate test-train.
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist, pdist, squareform


def hamming64(a, b):
    return int((int(a) ^ int(b)).bit_count())


def phash_bits(phashes):
    """pHash 64-bit (int) -> matriks bit (n, 64) untuk jarak Hamming scipy."""
    as_bytes = np.array([int(h).to_bytes(8, "big") for h in phashes], dtype="S8")
    return np.unpackbits(as_bytes.view(np.uint8).reshape(-1, 8), axis=1).astype(bool)


def build_dup_groups(df, phash_thr=6):
    """Nomor grup per baris: MD5 identik atau pHash Hamming <= thr digabung.

    Setiap pasangan duplikat menjadi sisi graf; grup = komponen terhubung."""
    bits = phash_bits(df["phash"].values)
    close = squareform(pdist(bits, "hamming") * bits.shape[1] <= phash_thr)
    md5 = df["md5"].to_numpy(dtype=str)
    same_md5 = (md5[:, None] == md5[None, :]) & (md5[:, None] != "")
    graph = coo_matrix(close | same_md5)
    _, group = connected_components(graph, directed=False)
    return group   # nomor grup urut kemunculan baris pertamanya


def cross_duplicates(train, test, phash_thr=6):
    """Indeks test yang near-duplicate (pHash) dengan salah satu gambar train."""
    train_bits, test_bits = phash_bits(train["phash"].values), phash_bits(test["phash"].values)
    hamming = cdist(test_bits, train_bits, "hamming") * train_bits.shape[1]
    return np.flatnonzero((hamming <= phash_thr).any(axis=1)).tolist()


# %%
# Deteksi duplikat -> kolom dup_group (test = -1), simpan ke cache.
train_df["dup_group"] = build_dup_groups(train_df, phash_thr=6)
dup_sizes = train_df.groupby("dup_group").size()
n_dup_groups = int((dup_sizes > 1).sum())
cross_dup_idx = cross_duplicates(train_df, test_df, phash_thr=6)
save_json({"cross_dup_test_idx": [int(i) for i in cross_dup_idx], "phash_thr": 6,
           "n_train": int(len(train_df)), "n_test": int(len(test_df))},
          Path(CFG["CACHE_DIR"]) / "dup_info.json")
dup_of_image = dict(zip(train_df.image_id, train_df.dup_group))
meta_df["dup_group"] = [int(dup_of_image.get(x, -1)) for x in meta_df.image_id]
meta_df.to_pickle(meta_path)

print(f"Grup duplikat: {train_df.dup_group.nunique()} (dari {len(train_df)} gambar), "
      f"{n_dup_groups} grup berisi >1 gambar")
print(f"Test near-duplicate dengan train (sanity probe): {len(cross_dup_idx)}")

# %%
fig, ax = plt.subplots(figsize=(8, 4))
size_counts = dup_sizes.value_counts().sort_index()
ax.bar(size_counts.index.astype(str), size_counts.values, color="#8e7cc3")
ax.set_title("Ukuran Grup Duplikat (MD5 + pHash <= 6)")
ax.set_xlabel("Jumlah gambar dalam grup (jika >1 berarti duplikat)")
ax.set_ylabel("Jumlah grup")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "eda_duplicate_groups.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Temuan Seksi 2
#
# Imbalance ratio kelas 2,46 (median 45 gambar/kelas); train dan test mirip
# pada resolusi dan kecerahan. Ada 336 grup duplikat berisi lebih dari satu
# gambar; `dup_group` menjaga split validasi bebas kebocoran. 200 gambar test
# near-duplicate dengan train menjadi *sanity probe*: gambar seperti ini
# seharusnya tetap mendarat di leaf.
