# %% [markdown]
# ## Seksi 1 - Discovery Dataset & Metadata
#
# Seksi ini memindai seluruh berkas gambar pada `train/<kelas>/` dan `test/`,
# lalu menghitung metadata satu kali: resolusi, rasio aspek, mode warna, ukuran
# berkas, kecerahan, ketajaman, MD5, dan pHash 64-bit. Hasilnya disimpan ke
# `outputs/cache/meta.pkl` agar seksi berikutnya tidak membaca ulang gambar.
#
# Taksonomi 60 kelas known juga dimuat di sini dari `configs/taxonomy.json`
# (satu-satunya sumber). Taksonomi menentukan nama kelompok yang bisa keluar
# untuk gambar unknown; ia tidak pernah memakai label test.

# %%
DATA_DIR = find_dataset(ROOT)
CFG["DATA_DIR"] = str(DATA_DIR)
print(f"Dataset terdeteksi di: {DATA_DIR}")

meta_path = Path(CFG["CACHE_DIR"]) / "meta.pkl"
meta_df = scan_images(DATA_DIR, cache_path=meta_path, force=False)
print(f"Metadata: {len(meta_df)} gambar (cache: {meta_path})")
meta_df.head(3)

# %%
train_df = meta_df[meta_df.split == "train"].reset_index(drop=True)
test_df = meta_df[meta_df.split == "test"].reset_index(drop=True)
classes = sorted(train_df.class_name.unique())

print(f"Train: {len(train_df)} gambar, {train_df.class_name.nunique()} kelas")
print(f"Test : {len(test_df)} gambar (tanpa label)")
n_err = int((meta_df["mode"] == "ERROR").sum())
print(f"Gambar rusak/tak terbaca: {n_err}")
if n_err:
    display(meta_df[meta_df.mode == "ERROR"][["image_id", "error"]].head(10))

# %%
# Taksonomi 60 kelas dibaca dari configs/taxonomy.json (satu-satunya sumber).
# coarse_group = kategori luas, subgroup = tingkat antara (ordo/kelompok),
# class = kelas Linnaean, vertebrate_status = status vertebrata, uncertain =
# penempatan subgroup yang paling bisa diperdebatkan.
TAX_CFG = load_json(Path(CFG["CONFIG_DIR"]) / "taxonomy.json")
taxonomy_df = (pd.DataFrame([{"class_name": c, **v} for c, v in TAX_CFG["classes"].items()])
               .sort_values("class_name").reset_index(drop=True))
taxonomy_df = taxonomy_df[["class_name", "coarse_group", "subgroup", "class",
                           "vertebrate_status", "uncertain"]]
_missing = sorted(set(classes) - set(taxonomy_df.class_name))
assert not _missing, f"Kelas belum punya taksonomi di configs/taxonomy.json: {_missing}"
taxonomy_df = taxonomy_df[taxonomy_df.class_name.isin(classes)].reset_index(drop=True)
assert len(taxonomy_df) == len(classes) == 60
assert taxonomy_df.notna().all().all()

tax_path = Path(CFG["TABLE_DIR"]) / "taxonomy.csv"
taxonomy_df.to_csv(tax_path, index=False)
print(f"Taksonomi disimpan: {tax_path} ({len(taxonomy_df)} kelas)")

# Objek pohon taksonomi (dipakai rute, evaluasi, dan inferensi).
from hosr.taxonomy import Taxonomy  # noqa: E402

TAXO = Taxonomy.from_config(TAX_CFG)
CLASSES = list(classes)
labels = train_df.class_name.values
COARSE = dict(zip(taxonomy_df.class_name, taxonomy_df.coarse_group))
print(taxonomy_df.subgroup.value_counts().to_string())
taxonomy_df.head(8)

# %%
# Ringkasan cepat per kelompok (bukan EDA lengkap; EDA ada di Seksi 2).
_grp = (train_df.merge(taxonomy_df, on="class_name")
        .groupby("coarse_group")
        .agg(n_kelas=("class_name", "nunique"), n_gambar=("image_id", "size"))
        .reset_index())
_grp["rata2_per_kelas"] = (_grp.n_gambar / _grp.n_kelas).round(1)
display(_grp.sort_values("n_gambar", ascending=False).reset_index(drop=True))

# %% [markdown]
# ### Temuan Seksi 1
#
# Seluruh gambar berhasil diindeks dan sebuah taksonomi lengkap untuk 60 kelas
# tersedia. Distribusi kelas tidak seimbang namun tidak ekstrem; test berisi
# lebih dari dua ribu gambar tanpa label sehingga semua evaluasi pada test
# bersifat **observasi**, bukan akurasi.

# %%
from IPython.display import Markdown, display

_rata = train_df.groupby("class_name").size()
display(Markdown(
    f"**Temuan.** Dataset: **{len(train_df)}** gambar train pada **{len(classes)} kelas known** "
    f"dan **{len(test_df)}** gambar test tanpa label. Jumlah gambar per kelas berkisar "
    f"**{_rata.min()}–{_rata.max()}** (median {int(_rata.median())}). "
    f"Taksonomi memakai {taxonomy_df.coarse_group.nunique()} kelompok luas "
    f"({', '.join(sorted(taxonomy_df.coarse_group.unique()))}). "
    f"Gambar rusak: **{n_err}**."
))
