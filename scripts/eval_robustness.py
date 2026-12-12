#!/usr/bin/env python
"""Laporan ketahanan prediksi terhadap blur, gelap, crop, dan rotasi.

Sampel gambar diambil dari data/test dengan seed tetap. Tiap gambar diubah lalu
diprediksi dengan artefak yang sama; skrip melaporkan persentase prediksi yang
berubah dibanding gambar aslinya ke outputs/tables/robustness_report.csv.
Ini laporan (bukan pass/fail); tidak ada parameter model yang diubah.
"""
from argparse import ArgumentParser
from pathlib import Path
import random
import sys
import tempfile

import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from src_loader import load_helpers  # noqa: E402

SEED = 42
OUT_TABLE = ROOT / "outputs" / "tables" / "robustness_report.csv"


def load_runtime():
    H = load_helpers("sec_00_setup.py", "sec_05_backbone_selection.py",
                     "sec_06_taxonomy.py", "sec_07_thresholds.py",
                     "sec_08_predict.py")
    g = H.build_runtime.__globals__
    g["ART"] = ROOT / "outputs" / "artifacts"
    g["CFG"] = {"CONFIG_DIR": str(ROOT / "configs")}
    return H, H.build_runtime()


def perturb(name, image, index):
    if name == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=2.0))
    if name == "gelap":
        return ImageEnhance.Brightness(image).enhance(0.35)
    if name == "crop":
        rng = random.Random(SEED + index)
        w, h = image.size
        scale = rng.uniform(0.65, 0.85)
        nw, nh = max(2, int(w * scale)), max(2, int(h * scale))
        x = rng.randint(0, w - nw)
        y = rng.randint(0, h - nh)
        return image.crop((x, y, x + nw, y + nh)).resize((w, h), Image.BICUBIC)
    if name == "rotasi":
        return image.rotate(20, resample=Image.BICUBIC, expand=False,
                            fillcolor=(128, 128, 128))
    raise ValueError(name)


def main():
    parser = ArgumentParser()
    parser.add_argument("--sample", type=int, default=30, help="jumlah gambar sampel")
    args = parser.parse_args()

    test_dir = ROOT / "data" / "test"
    images = sorted(test_dir.glob("*.jpg")) if test_dir.is_dir() else []
    if not images:
        print(f"Dilewati: tidak ada data/test/*.jpg di {test_dir}.")
        return 0

    rng = random.Random(SEED)
    sample = sorted(rng.sample(images, min(args.sample, len(images))))
    try:
        import extract_features
        H, rt = load_runtime()
        leaf_bb = rt["leaf_space"]["backbone"]
        route_bb = rt["route_space"]["backbone"]
        leaf_model = extract_features.load_model(leaf_bb)
        route_model = extract_features.load_model(route_bb)
    except Exception as exc:
        print(f"Dilewati: runtime/backbone tidak dapat dimuat: {exc}")
        return 0

    def encode(model_info, paths):
        model, transform, device, _ = model_info
        return H.normalize(extract_features.encode_paths(
            model, transform, device, [str(p) for p in paths], batch_size=32))

    def predict(paths):
        return H.predict_batch(encode(leaf_model, paths), encode(route_model, paths), rt)

    baseline = predict(sample)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for condition in ["blur", "gelap", "crop", "rotasi"]:
            paths = []
            for i, source in enumerate(sample):
                with Image.open(source) as img:
                    altered = perturb(condition, img.convert("RGB"), i)
                path = tmp / f"{condition}_{i:04d}.png"
                altered.save(path)
                paths.append(path)
            predictions = predict(paths)
            changed_pred = sum(a["prediction"] != b["prediction"]
                               for a, b in zip(baseline, predictions))
            changed_level = sum(a["level"] != b["level"]
                                for a, b in zip(baseline, predictions))
            rows.append({"kondisi": condition, "n": len(paths),
                         "prediction_changed": changed_pred,
                         "prediction_changed_pct": changed_pred / len(paths),
                         "level_changed": changed_level,
                         "level_changed_pct": changed_level / len(paths)})
            print(f"{condition}: prediksi berubah {changed_pred}/{len(paths)} "
                  f"({changed_pred / len(paths):.1%})")

    table = pd.DataFrame(rows)
    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_TABLE, index=False)
    print(f"Tabel ditulis: {OUT_TABLE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
