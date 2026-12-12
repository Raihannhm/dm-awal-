#!/usr/bin/env python
"""Simpan beberapa contoh heatmap SHAP per level dan ukur waktunya.

Level dan contoh diambil dari outputs/results_test.csv (prediksi yang sudah ada,
tidak diubah). Untuk tiap gambar dihitung partition SHAP dengan image masker
blur memakai model yang sudah dimuat. Hasil:

- outputs/figures/shap_<level>_<n>.png
- outputs/tables/shap_timing.csv  (detik per gambar di mesin ini)

Skrip tidak mengubah model, threshold, artefak, atau results_test.csv.
"""
from pathlib import Path
import argparse
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.explain import ShapExplainer  # noqa: E402
from app.inference import HosrEngine  # noqa: E402

LEVELS = ["leaf", "sub_cluster", "root", "out_of_domain"]
OUT_FIG = ROOT / "outputs" / "figures"
OUT_TABLE = ROOT / "outputs" / "tables" / "shap_timing.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-level", type=int, default=2)
    ap.add_argument("--max-evals", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    results = pd.read_csv(ROOT / "outputs" / "results_test.csv")
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    print("Memuat runtime dan backbone (sekali)...")
    engine = HosrEngine()
    explainer = ShapExplainer(engine)

    rows = []
    for level in LEVELS:
        subset = results[results.level == level]
        n = min(args.per_level, len(subset))
        if n == 0:
            print(f"Level {level}: tidak ada contoh, dilewati.")
            continue
        sample = subset.sample(n, random_state=args.seed)
        for i, (_, row) in enumerate(sample.iterrows(), start=1):
            image_path = ROOT / "data" / row.image_id
            if not image_path.exists():
                print(f"Dilewati (gambar tidak ada): {image_path}")
                continue
            start = time.perf_counter()
            out = explainer.explain_path(image_path, max_evals=args.max_evals)
            wall = time.perf_counter() - start
            out_name = f"shap_{level}_{i}.png"
            out["heatmap"].save(OUT_FIG / out_name)
            rows.append({
                "level": level, "prediction": row.prediction,
                "image_id": row.image_id, "max_evals": args.max_evals,
                "shap_seconds": out["seconds"], "wall_seconds": wall,
                "base_value": out["base_value"], "figure": out_name,
            })
            print(f"{level} #{i}: {row.image_id} -> {row.prediction} "
                  f"({out['seconds']:.1f}s SHAP, {wall:.1f}s total)")

    if not rows:
        print("Tidak ada contoh SHAP yang bisa dihitung.")
        return 0
    table = pd.DataFrame(rows)
    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_TABLE, index=False)
    print("\nRata-rata waktu SHAP per gambar (detik):")
    print(table.groupby("level")["shap_seconds"].mean().round(2).to_string())
    print(f"Semua level: {table.shap_seconds.mean():.2f}s (n={len(table)}, "
          f"max_evals={args.max_evals})")
    print(f"Tabel waktu ditulis: {OUT_TABLE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
