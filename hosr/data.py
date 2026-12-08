"""Seed, deteksi dataset, scan metadata gambar, dan deteksi duplikat."""
from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path

import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def find_dataset(root: Path) -> Path:
    """Cari folder yang berisi train/ dan test/ secara otomatis (tidak hardcode)."""
    root = Path(root)
    candidates = [root / "data", root / "dataset", root]
    for base in candidates:
        if (base / "train").is_dir():
            return base
    for p in root.rglob("train"):
        if p.is_dir() and (p.parent / "test").is_dir():
            return p.parent
    raise FileNotFoundError("Folder dataset berisi train/ dan test/ tidak ditemukan")


def md5_file(path: Path) -> str:
    """MD5 isi berkas (dibaca per 1 MB)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_phash(img, hash_size: int = 8, highfreq_factor: int = 4) -> int:
    """pHash 64-bit memakai DCT (tanpa dependency imagehash)."""
    from PIL import Image
    from scipy.fft import dctn

    size = hash_size * highfreq_factor
    im = img.convert("L").resize((size, size), Image.LANCZOS)
    arr = np.asarray(im, dtype=np.float64)
    dct = dctn(arr, norm="ortho")[:hash_size, :hash_size]
    med = np.median(dct[1:, :])
    bits = dct > med
    value = 0
    for b in bits.flatten():
        value = (value << 1) | int(bool(b))
    return value


def scan_images(dataset_dir: Path, cache_path: Path | None = None, force: bool = False):
    """Scan train/<kelas>/*.jpg dan test/*.jpg -> DataFrame metadata.

    Metadata: image_id, split, class_name, path, width, height, aspect, mode,
    file_size, brightness, sharpness, md5, phash.
    """
    import pandas as pd
    from PIL import Image
    from scipy.ndimage import laplace

    dataset_dir = Path(dataset_dir)
    if cache_path is not None and Path(cache_path).exists() and not force:
        df = pd.read_pickle(cache_path)
        # Cache bisa dibuat di mesin lain (mis. path Windows): susun ulang path
        # dari image_id agar portabel.
        df["path"] = [str(dataset_dir / iid) for iid in df["image_id"]]
        return df

    rows = []
    train_dir = dataset_dir / "train"
    test_dir = dataset_dir / "test"

    def _scan(path: Path, split: str, cls: str | None):
        try:
            with Image.open(path) as im:
                im.load()
                w, h = im.size
                mode = im.mode
                rgb = im.convert("RGB")
                small = rgb.resize((64, 64))
                arr = np.asarray(small, dtype=np.float32) / 255.0
                brightness = float(arr.mean())
                gray = np.asarray(small.convert("L"), dtype=np.float32) / 255.0
                sharpness = float(laplace(gray).var())
                ph = compute_phash(im)
            rows.append(dict(
                image_id=str(path.relative_to(dataset_dir)).replace("\\", "/"),
                split=split, class_name=cls, path=str(path),
                width=w, height=h, aspect=w / h if h else np.nan, mode=mode,
                file_size=path.stat().st_size, brightness=brightness,
                sharpness=sharpness, md5=md5_file(path), phash=ph,
            ))
        except Exception as e:  # gambar rusak dilaporkan, bukan crash
            rows.append(dict(
                image_id=str(path.relative_to(dataset_dir)).replace("\\", "/"),
                split=split, class_name=cls, path=str(path),
                width=np.nan, height=np.nan, aspect=np.nan, mode="ERROR",
                file_size=path.stat().st_size, brightness=np.nan,
                sharpness=np.nan, md5="", phash=0, error=str(e)[:200],
            ))

    if train_dir.is_dir():
        for cdir in sorted([d for d in train_dir.iterdir() if d.is_dir()]):
            for f in sorted(cdir.iterdir()):
                if f.suffix.lower() in IMG_EXTS:
                    _scan(f, "train", cdir.name)
    if test_dir.is_dir():
        for f in sorted(test_dir.iterdir()):
            if f.suffix.lower() in IMG_EXTS:
                _scan(f, "test", None)

    df = pd.DataFrame(rows)
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(cache_path)
    return df


def hamming64(a: int, b: int) -> int:
    return int((int(a) ^ int(b)).bit_count())


def build_dup_groups(train_df, phash_thr: int = 6):
    """Union-find grup duplikat: MD5 identik atau pHash Hamming <= thr.

    Mengembalikan array dup_group untuk baris train_df (urut sesuai indeks).
    Hanya membandingkan pasangan dengan MD5 sama atau pHash dekat; dataset
    ~2.6k sehingga O(n^2) dengan filter tetap wajar.
    """
    n = len(train_df)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    md5s = list(train_df["md5"].values)
    phashes = [int(x) for x in train_df["phash"].values]
    by_md5 = {}
    for i, m in enumerate(md5s):
        if m:
            if m in by_md5:
                union(i, by_md5[m])
            else:
                by_md5[m] = i
    for i in range(n):
        pi = phashes[i]
        for j in range(i + 1, n):
            if hamming64(pi, phashes[j]) <= phash_thr:
                union(i, j)
    roots = {}
    groups = np.empty(n, dtype=int)
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        groups[i] = roots[r]
    return groups


def cross_duplicates(train_df, test_df, phash_thr: int = 6):
    """Indeks test yang near-duplicate dengan train (sanity probe, bukan tuning)."""
    if test_df is None or len(test_df) == 0:
        return []
    tph = [int(x) for x in test_df["phash"].values]
    trph = [int(x) for x in train_df["phash"].values]
    out = []
    for i, p in enumerate(tph):
        for q in trph:
            if hamming64(p, q) <= phash_thr:
                out.append(i)
                break
    return out


# MD5 resmi tiap batch CIFAR-10 (sama dengan daftar torchvision). Batch hanya
# di-unpickle bila MD5-nya cocok, sehingga arsip rusak/asing tidak dieksekusi.
CIFAR10_MD5 = {
    "data_batch_1": "c99cafc152244af753f735de768cd75f",
    "data_batch_2": "d4bba439e000b95fd0a9bffe97cbabec",
    "data_batch_3": "54ebc095f3ab1f0389bbae665268c751",
    "data_batch_4": "634d18415352ddfa80567beed471001a",
    "data_batch_5": "482c414d41f54cd18b22e5b47cb7c3cb",
    "test_batch": "40351d587109b95175f43aff81a1287e",
}
CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]


def load_cifar10_images(tar_path, class_names, per_class=100, seed=42):
    """Ambil ``per_class`` gambar (32x32 RGB uint8) tiap kelas CIFAR-10.

    Dibaca dari arsip resmi ``cifar-10-python.tar.gz``; batch pertama yang utuh
    (MD5 cocok) dipakai, sehingga arsip yang terpotong pun tetap bisa dipakai
    selama satu batch lengkap. Mengembalikan ``(images, names)`` atau
    ``(None, alasan)`` bila tidak ada batch yang valid.
    """
    import pickle
    import tarfile

    batch = None
    try:
        with tarfile.open(tar_path, "r:gz") as tar:
            for member in tar:
                name = Path(member.name).name
                if name not in CIFAR10_MD5:
                    continue
                raw = tar.extractfile(member).read()
                if hashlib.md5(raw).hexdigest() == CIFAR10_MD5[name]:
                    batch = pickle.loads(raw, encoding="bytes")
                    break
    except (OSError, EOFError, tarfile.TarError):
        pass   # arsip terpotong: pakai batch yang sempat terbaca utuh
    if batch is None:
        return None, f"tidak ada batch CIFAR-10 utuh di {tar_path}"
    data = np.asarray(batch[b"data"]).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    y = np.asarray(batch[b"labels"])
    rng = np.random.default_rng(seed)
    images, names = [], []
    for cname in class_names:
        idx = np.flatnonzero(y == CIFAR10_CLASSES.index(cname))
        for i in rng.choice(idx, size=min(per_class, len(idx)), replace=False):
            images.append(data[i])
            names.append(cname)
    return np.stack(images), names
