#!/usr/bin/env python
"""Tingkat penolakan Non-Hewan per kategori di data/ood/<kategori>/*.jpg.

Kategori mengikuti nama folder asli di data/ood/ persis: Food, Human, Plant,
Room And Street, Vehicle. Boneka/kartun tidak dites karena foldernya tidak ada.
Skrip menjalankan tahap prediksi yang sama dengan inferensi (artefak di
outputs/artifacts/) dan menulis:

- outputs/tables/table_ood_categories.csv
- outputs/figures/ood_rejection_by_category.png

Fitur OOD di-cache di outputs/cache/features/ood/ supaya skrip OOD dan UMAP
tidak mengekstrak ulang. Skrip tidak membuat/mengunduh gambar; folder yang
tidak ada dilewati dengan pesan jelas.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ood_features import (CATEGORIES, OOD_ROOT, available_categories,  # noqa: E402
                          category_paths, load_or_encode)
from src_loader import load_helpers  # noqa: E402

OUT_TABLE = ROOT / "outputs" / "tables" / "table_ood_categories.csv"
OUT_FIG = ROOT / "outputs" / "figures" / "ood_rejection_by_category.png"
LEVELS = ["leaf", "sub_cluster", "root", "out_of_domain"]


def load_runtime():
    H = load_helpers("sec_00_setup.py", "sec_05_backbone_selection.py",
                     "sec_06_taxonomy.py", "sec_07_thresholds.py",
                     "sec_08_predict.py")
    g = H.build_runtime.__globals__
    g["ART"] = ROOT / "outputs" / "artifacts"
    g["CFG"] = {"CONFIG_DIR": str(ROOT / "configs")}
    return H, H.build_runtime()


def make_encoder(H, extract_features, backbone, models):
    """Callable paths -> fitur L2; model backbone dimuat sekali lalu dipakai ulang."""
    def encode(paths):
        if backbone not in models:
            models[backbone] = extract_features.load_model(backbone)
        model, transform, device, _ = models[backbone]
        return H.normalize(extract_features.encode_paths(
            model, transform, device, [str(p) for p in paths], batch_size=32))
    return encode


def plot_rejection(table):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = table["rejection_rate"].to_numpy()
    bars = ax.bar(table["kategori"], y, color="#e76f51")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Tingkat penolakan Non-Hewan")
    ax.set_title("Tingkat Penolakan Non-Hewan per Kategori OOD")
    ax.grid(axis="y", alpha=0.25)
    for bar, val, n in zip(bars, y, table["n"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                f"{val:.1%}\n(n={n})", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)


def main():
    if not OOD_ROOT.is_dir():
        print(f"Dilewati: folder {OOD_ROOT} tidak ada.")
        return 0

    available = [(c, OOD_ROOT / c) for c in available_categories()]
    missing = [c for c in CATEGORIES if c not in {a for a, _ in available}]
    if missing:
        print(f"Kategori tidak ditemukan (dilewati): {', '.join(missing)}")
    if not available:
        subdirs = sorted(p.name for p in OOD_ROOT.iterdir() if p.is_dir())
        print(f"Dilewati: tidak ada folder kategori {CATEGORIES} di {OOD_ROOT}.")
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
    models, encoders = {}, {}
    rows = []
    for category, folder in available:
        paths = category_paths(category)
        if not paths:
            print(f"Kategori {category} dilewati: tidak ada gambar di {folder}.")
            continue
        try:
            if leaf_bb not in encoders:
                encoders[leaf_bb] = make_encoder(H, extract_features, leaf_bb, models)
            Z = load_or_encode(leaf_bb, category, paths, encoders[leaf_bb])
            if route_bb == leaf_bb:
                R = Z
            else:
                if route_bb not in encoders:
                    encoders[route_bb] = make_encoder(H, extract_features, route_bb, models)
                R = load_or_encode(route_bb, category, paths, encoders[route_bb])
            records = H.predict_batch(Z, R, rt)
        except Exception as exc:
            print(f"Kategori {category} dilewati: gagal memproses gambar: {exc}")
            continue
        counts = pd.Series([r["level"] for r in records]).value_counts()
        row = {"kategori": category, "n": len(records)}
        for level in LEVELS:
            row[level] = int(counts.get(level, 0))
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
    plot_rejection(table)
    print(f"Tabel ditulis: {OUT_TABLE}")
    print(f"Grafik ditulis: {OUT_FIG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
