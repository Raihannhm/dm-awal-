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
# Fungsi bantu: lokasi dataset dan MD5 isi berkas.
import hashlib

from PIL import Image
from scipy.fft import dctn
from scipy.ndimage import laplace

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_dataset(root):
    """Folder yang berisi train/ dan test/ (dicari otomatis, tidak di-hardcode)."""
    for base in [Path(root) / "data", Path(root) / "dataset", Path(root)]:
        if (base / "train").is_dir():
            return base
    for p in Path(root).rglob("train"):
        if p.is_dir() and (p.parent / "test").is_dir():
            return p.parent
    raise FileNotFoundError("Folder dataset berisi train/ dan test/ tidak ditemukan")


def md5_file(path):
    """MD5 isi berkas (dibaca per 1 MB)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# %%
# Fungsi bantu: perceptual hash (pHash) untuk mendeteksi near-duplicate.
def compute_phash(img, hash_size=8, highfreq_factor=4):
    """pHash 64-bit: DCT gambar abu-abu, bit = koefisien > median."""
    size = hash_size * highfreq_factor
    gray = np.asarray(img.convert("L").resize((size, size), Image.LANCZOS), dtype=np.float64)
    bits = dctn(gray, norm="ortho")[:hash_size, :hash_size]
    bits = bits > np.median(bits[1:, :])
    value = 0
    for b in bits.flatten():
        value = (value << 1) | int(bool(b))
    return value


# %%
# Fungsi bantu: metadata satu gambar dan scan seluruh dataset (dengan cache).
def image_record(path, dataset_dir, split, class_name):
    """Metadata satu gambar; gambar rusak dicatat (mode = ERROR), bukan crash."""
    rec = {"image_id": str(path.relative_to(dataset_dir)).replace("\\", "/"), "split": split,
           "class_name": class_name, "path": str(path), "file_size": path.stat().st_size}
    try:
        with Image.open(path) as im:
            im.load()
            small = im.convert("RGB").resize((64, 64))
            gray = np.asarray(small.convert("L"), dtype=np.float32) / 255.0
            rec.update(width=im.size[0], height=im.size[1], aspect=im.size[0] / im.size[1],
                       mode=im.mode, brightness=float((np.asarray(small, np.float32) / 255.0).mean()),
                       sharpness=float(laplace(gray).var()), md5=md5_file(path),
                       phash=compute_phash(im))
    except Exception as e:
        rec.update(width=np.nan, height=np.nan, aspect=np.nan, mode="ERROR", brightness=np.nan,
                   sharpness=np.nan, md5="", phash=0, error=str(e)[:200])
    return rec


def scan_images(dataset_dir, cache_path):
    """Scan train/<kelas>/* dan test/* -> DataFrame metadata (di-cache ke pickle)."""
    if Path(cache_path).exists():
        df = pd.read_pickle(cache_path)
        df["path"] = [str(dataset_dir / iid) for iid in df["image_id"]]   # path portabel
        return df
    rows = [image_record(f, dataset_dir, "train", d.name)
            for d in sorted(p for p in (dataset_dir / "train").iterdir() if p.is_dir())
            for f in sorted(d.iterdir()) if f.suffix.lower() in IMG_EXTS]
    rows += [image_record(f, dataset_dir, "test", None)
             for f in sorted((dataset_dir / "test").iterdir()) if f.suffix.lower() in IMG_EXTS]
    df = pd.DataFrame(rows)
    df.to_pickle(cache_path)
    return df


# %%
DATA_DIR = find_dataset(ROOT)
meta_path = Path(CFG["CACHE_DIR"]) / "meta.pkl"
meta_df = scan_images(DATA_DIR, meta_path)

train_df = meta_df[meta_df.split == "train"].reset_index(drop=True)
test_df = meta_df[meta_df.split == "test"].reset_index(drop=True)
CLASSES = sorted(train_df.class_name.unique())
labels = train_df.class_name.values
n_broken = int((meta_df["mode"] == "ERROR").sum())
print(f"Dataset: {DATA_DIR}")
print(f"Train: {len(train_df)} gambar, {len(CLASSES)} kelas | Test: {len(test_df)} gambar "
      f"(tanpa label) | rusak: {n_broken}")
display(meta_df.head(3))

# %%
# Taksonomi 60 kelas (configs/taxonomy.json): coarse_group = kategori luas,
# subgroup = tingkat antara (ordo/kelompok), uncertain = penempatan yang paling
# bisa diperdebatkan.
TAX_CFG = load_json(Path(CFG["CONFIG_DIR"]) / "taxonomy.json")
taxonomy_df = (pd.DataFrame([{"class_name": c, **v} for c, v in TAX_CFG["classes"].items()])
               .sort_values("class_name").reset_index(drop=True)
               [["class_name", "coarse_group", "subgroup", "class", "vertebrate_status",
                 "uncertain"]])
assert list(taxonomy_df.class_name) == CLASSES and taxonomy_df.notna().all().all()
taxonomy_df.to_csv(TAB / "taxonomy.csv", index=False)
COARSE = dict(zip(taxonomy_df.class_name, taxonomy_df.coarse_group))

group_summary = (train_df.merge(taxonomy_df, on="class_name").groupby("coarse_group")
                 .agg(n_kelas=("class_name", "nunique"), n_gambar=("image_id", "size"))
                 .sort_values("n_gambar", ascending=False))
display(group_summary)

# %% [markdown]
# ### Temuan Seksi 1
#
# 2.598 gambar train pada 60 kelas known (24-59 gambar per kelas, median 45)
# dan 2.323 gambar test tanpa label; tidak ada gambar rusak. Taksonomi
# lengkap tersedia untuk ke-60 kelas (6 kelompok luas). Karena test tidak
# berlabel, angka pada test sebelum Seksi 14 bersifat **observasi**, bukan
# akurasi.
