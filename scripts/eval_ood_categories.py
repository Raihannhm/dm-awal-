#!/usr/bin/env python
"""Tingkat penolakan Non-Hewan per kategori di data/ood/<kategori>/*.jpg.

Membaca enam kategori (orang, makanan, tanaman, ruangan, boneka, kartun), lalu
menjalankan tahap prediksi yang sama dengan inferensi (artefak di
outputs/artifacts/). Hasil per kategori ditulis ke
outputs/tables/table_ood_categories.csv. Skrip tidak membuat/mengunduh gambar;
folder yang tidak ada dilewati dengan pesan jelas.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from src_loader import load_helpers  # noqa: E402

CATEGORIES = ["orang", "makanan", "tanaman", "ruangan", "boneka", "kartun"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
OUT_TABLE = ROOT / "outputs" / "tables" / "table_ood_categories.csv"


def load_runtime():
    H = load_helpers("sec_00_setup.py", "sec_05_backbone_selection.py",
                     "sec_06_taxonomy.py", "sec_07_thresholds.py",
                     "sec_08_predict.py")
    g = H.build_runtime.__globals__
    g["ART"] = ROOT / "outputs" / "artifacts"
    g["CFG"] = {"CONFIG_DIR": str(ROOT / "configs")}
    return H, H.build_runtime()


def image_paths(folder):
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def encode(H, extract_features, backbone, paths):
    model, transform, device, _ = extract_features.load_model(backbone)
    return H.normalize(extract_features.encode_paths(
        model, transform, device, [str(p) for p in paths], batch_size=32))


def main():
    data_root = ROOT / "data" / "ood"
    if not data_root.is_dir():
        print(f"Dilewati: folder {data_root} tidak ada.")
        return 0

    available = [(c, data_root / c) for c in CATEGORIES if (data_root / c).is_dir()]
    missing = [c for c in CATEGORIES if c not in {a for a, _ in available}]
    if missing:
        print(f"Kategori tidak ditemukan (dilewati): {', '.join(missing)}")
    if not available:
        subdirs = sorted(p.name for p in data_root.iterdir() if p.is_dir())
        print(f"Dilewati: tidak ada folder kategori {CATEGORIES} di {data_root}.")
        if subdirs:
            print(f"Subfolder yang ada: {', '.join(subdirs)} (bukan kategori yang diminta).")
        return 0

    try:
        import extract_features
        H, rt = load_runtime()
    except Exception as exc:
        print(f"Dilewati: runtime/backbone tidak dapat dimuat: {exc}")
        return 0

    leaf_bb = rt["leaf_space"]["backbone"]
    route_bb = rt["route_space"]["backbone"]
    rows = []
    for category, folder in available:
        paths = image_paths(folder)
        if not paths:
            print(f"Kategori {category} dilewati: tidak ada gambar di {folder}.")
            continue
        try:
            Z = encode(H, extract_features, leaf_bb, paths)
            R = encode(H, extract_features, route_bb, paths)
            records = H.predict_batch(Z, R, rt)
        except Exception as exc:
            print(f"Kategori {category} dilewati: gagal memproses gambar: {exc}")
            continue
        levels = pd.Series([r["level"] for r in records]).value_counts()
        row = {"kategori": category, "n": len(records)}
        for level in ["leaf", "sub_cluster", "root", "out_of_domain"]:
            row[level] = int(levels.get(level, 0))
        row["rejection_rate"] = row["out_of_domain"] / row["n"]
        rows.append(row)
        print(f"{category}: {row['out_of_domain']}/{row['n']} ditolak "
              f"({row['rejection_rate']:.1%})")

    if not rows:
        print("Tidak ada kategori yang bisa dievaluasi; tabel tidak ditulis.")
        return 0
    table = pd.DataFrame(rows)
    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_TABLE, index=False)
    print(f"Tabel ditulis: {OUT_TABLE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
