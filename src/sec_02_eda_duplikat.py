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
FIG = Path(CFG["FIG_DIR"])
TAB = Path(CFG["TABLE_DIR"])

# --- distribusi kelas ---
counts = train_df.groupby("class_name").size().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(15, 5))
ax.bar(range(len(counts)), counts.values, color="#3b6ea5")
ax.set_xticks(range(len(counts)))
ax.set_xticklabels(counts.index, rotation=90, fontsize=8)
ax.set_title("Distribusi Jumlah Gambar per Kelas (Train)")
ax.set_xlabel("Kelas"); ax.set_ylabel("Jumlah gambar")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "eda_class_distribution.png", bbox_inches="tight")
plt.show()

imbalance = counts.max() / counts.min()
print(f"Imbalance ratio (max/min): {imbalance:.2f} | median: {counts.median():.0f}")

# %%
# --- resolusi, rasio aspek, kecerahan: train vs test ---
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
# --- deteksi duplikat pada train ---
train_df["dup_group"] = build_dup_groups(train_df, phash_thr=6)
n_groups = train_df.dup_group.nunique()
dup_sizes = train_df.groupby("dup_group").size()
n_dup_rows = int((dup_sizes > 1).sum())
cross_idx = cross_duplicates(train_df, test_df, phash_thr=6)

print(f"Grup duplikat: {n_groups} (dari {len(train_df)} gambar)")
print(f"Grup berisi >1 gambar: {n_dup_rows}")
print(f"Test near-duplicate dengan train (sanity probe): {len(cross_idx)}")

save_json({"cross_dup_test_idx": [int(i) for i in cross_idx],
           "phash_thr": 6, "n_train": int(len(train_df)),
           "n_test": int(len(test_df))},
          Path(CFG["CACHE_DIR"]) / "dup_info.json")

# Simpan kembali meta dengan kolom dup_group (test = -1)
meta_df = meta_df.copy()
_dup_map = dict(zip(train_df.image_id, train_df.dup_group))
meta_df["dup_group"] = [int(_dup_map.get(x, -1)) for x in meta_df.image_id]
meta_df.to_pickle(Path(CFG["CACHE_DIR"]) / "meta.pkl")

# %%
# --- visual ringkas ukuran grup duplikat ---
fig, ax = plt.subplots(figsize=(8, 4))
vc = dup_sizes.value_counts().sort_index()
ax.bar(vc.index.astype(str), vc.values, color="#8e7cc3")
ax.set_title("Ukuran Grup Duplikat (MD5 + pHash <= 6)")
ax.set_xlabel("Jumlah gambar dalam grup (jika >1 berarti duplikat)")
ax.set_ylabel("Jumlah grup")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "eda_duplicate_groups.png", bbox_inches="tight")
plt.show()

train_df[["image_id", "class_name", "dup_group", "md5", "phash"]].head()

# %% [markdown]
# ### Temuan Seksi 2
#
# Keseimbangan kelas cukup wajar (rasio maks/min di bawah dua kali lipat untuk
# sebagian besar kelas), dan train/test mirip pada resolusi serta kecerahan.
# Duplikat visual sudah dikelompokkan sehingga split validasi nanti bebas
# kebocoran. Jumlah test yang near-duplicate dengan train menjadi patokan
# *sanity probe*: gambar seperti ini seharusnya tetap mendarat di leaf.

# %%
from IPython.display import Markdown, display

display(Markdown(
    f"**Temuan.** Imbalance ratio kelas **{imbalance:.2f}** (median {int(counts.median())} gambar/kelas). "
    f"Resolusi train dan test serupa (median lebar train {int(train_df.width.median())} px, "
    f"test {int(test_df.width.median())} px). Ditemukan **{n_dup_rows}** grup duplikat berisi lebih dari satu gambar, "
    f"dipakai sebagai `dup_group` pada split. Ada **{len(cross_idx)}** gambar test yang near-duplicate dengan train "
    f"dan akan dipakai sebagai *sanity probe*."
))
