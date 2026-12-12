"""Bantu baca gambar OOD dan cache fiturnya agar OOD/UMAP tidak mengulang ekstraksi.

Kategori mengikuti nama folder asli di ``data/ood/`` persis. Fitur disimpan di
``outputs/cache/features/ood/`` bersama daftar path agar cache hanya dipakai bila
urutan gambarnya masih sama.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OOD_ROOT = ROOT / "data" / "ood"
CACHE_DIR = ROOT / "outputs" / "cache" / "features" / "ood"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CATEGORIES = ["Food", "Human", "Plant", "Room And Street", "Vehicle"]


def slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()


def category_paths(category):
    """Daftar berkas gambar dalam satu kategori (urut, deterministik)."""
    folder = OOD_ROOT / category
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def available_categories():
    return [c for c in CATEGORIES if (OOD_ROOT / c).is_dir()]


def _cache_files(backbone, category):
    stem = f"{backbone}_{slug(category)}"
    return CACHE_DIR / f"{stem}.npy", CACHE_DIR / f"{stem}.paths.json"


def load_or_encode(backbone, category, paths, encode):
    """Fitur L2 ``paths`` untuk ``backbone``; pakai cache bila path sama persis.

    ``encode`` adalah callable ``paths -> np.ndarray`` yang memuat model di luar
    fungsi ini sehingga model tidak dimuat ulang per kategori.
    """
    feat_path, meta_path = _cache_files(backbone, category)
    path_strings = [str(p) for p in paths]
    if feat_path.exists() and meta_path.exists():
        try:
            cached = json.loads(meta_path.read_text(encoding="utf-8"))
            if cached == path_strings:
                return np.load(feat_path)
        except Exception:
            pass
    features = np.asarray(encode(paths), dtype=np.float32)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(feat_path, features)
    meta_path.write_text(json.dumps(path_strings, ensure_ascii=False), encoding="utf-8")
    return features
