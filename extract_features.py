#!/usr/bin/env python
"""
Ekstraksi fitur backbone yang dapat dilanjutkan (resumable) dan di-cache.

Pemakaian:
    python extract_features.py --backbone NAME [--limit N] [--batch-size B]

Cache final: outputs/cache/features/<NAME>/{F_train.npy,F_test.npy,order_hash.txt}
--limit N hanya untuk uji; hasil TIDAK ditulis ke cache final.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
META = ROOT / "outputs" / "cache" / "meta.pkl"
FEAT_DIR = ROOT / "outputs" / "cache" / "features"
LOG_DIR = ROOT / "outputs" / "logs"

TORCHVISION_MODELS = {
    "resnet50": ("resnet50", "IMAGENET1K_V2"),
    "efficientnet_b0": ("efficientnet_b0", "IMAGENET1K_V1"),
}
TIMM_MODELS = {
    "clip_vitb16": "vit_base_patch16_clip_224.openai",
    "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
    "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m",
}
OPENCLIP_MODELS = {
    "bioclip": "hf-hub:imageomics/bioclip",
    "bioclip2": "hf-hub:imageomics/bioclip-2",
}
ALL_BACKBONES = list(TORCHVISION_MODELS) + list(TIMM_MODELS) + list(OPENCLIP_MODELS)


def order_hash(ids):
    h = hashlib.sha256()
    for x in ids:
        h.update(str(x).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


class AspectResizePad:
    """Resize sisi terpanjang ke `size`, pad ke size x size dengan warna abu."""

    def __init__(self, size=224, fill=128):
        self.size = size
        self.fill = fill

    def __call__(self, img):
        from PIL import Image

        w, h = img.size
        scale = self.size / max(w, h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        img = img.resize((nw, nh), Image.BICUBIC)
        canvas = Image.new("RGB", (self.size, self.size), (self.fill, self.fill, self.fill))
        canvas.paste(img, ((self.size - nw) // 2, (self.size - nh) // 2))
        return canvas


def _build_transform(mean, std, size=224):
    from torchvision import transforms

    return transforms.Compose([
        AspectResizePad(size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def load_model(name):
    """Kembalikan (model, transform, device, deskripsi)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if name in TORCHVISION_MODELS:
        import torchvision.models as tvm
        fn = getattr(tvm, name)
        model = fn(weights=TORCHVISION_MODELS[name][1])
        if name == "resnet50":
            model.fc = torch.nn.Identity()
        else:
            model.classifier = torch.nn.Identity()
        model.eval().to(device)
        tf = _build_transform((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        return model, tf, device, f"torchvision/{name}"
    if name in TIMM_MODELS:
        import timm
        model = timm.create_model(TIMM_MODELS[name], pretrained=True, num_classes=0)
        model.eval().to(device)
        cfg = timm.data.resolve_data_config({}, model=model)
        size = int(cfg.get("input_size", (3, 224, 224))[-1])
        tf = _build_transform(cfg["mean"], cfg["std"], size=size)
        return model, tf, device, f"timm/{TIMM_MODELS[name]} (input {size})"
    if name in OPENCLIP_MODELS:
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms(OPENCLIP_MODELS[name])
        model.eval().to(device)
        mean, std = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
        for t in preprocess.transforms:
            if type(t).__name__ == "Normalize":
                mean, std = tuple(t.mean), tuple(t.std)
        tf = _build_transform(mean, std)
        return model, tf, device, f"open_clip/{OPENCLIP_MODELS[name]}"
    raise ValueError(f"backbone tidak dikenal: {name}")


@torch.no_grad()
def encode_paths(model, tf, device, paths, batch_size=32):
    from PIL import Image

    feats = []
    for i in range(0, len(paths), batch_size):
        chunk = paths[i:i + batch_size]
        imgs = []
        for p in chunk:
            with Image.open(p) as im:
                imgs.append(tf(im.convert("RGB")))
        batch = torch.stack(imgs).to(device)
        if hasattr(model, "encode_image"):
            out = model.encode_image(batch)
        else:
            out = model(batch)
        if isinstance(out, (tuple, list)):
            out = out[0]
        out = out.float()
        out = torch.nn.functional.normalize(out, dim=1)
        feats.append(out.cpu().numpy())
    return np.concatenate(feats, axis=0) if feats else np.zeros((0, 1), np.float32)


def find_dataset(root):
    """Folder yang berisi train/ dan test/ (sama dengan Seksi 1 notebook)."""
    for base in [root / "data", root / "dataset", root]:
        if (base / "train").is_dir():
            return base
    for p in root.rglob("train"):
        if p.is_dir() and (p.parent / "test").is_dir():
            return p.parent
    raise SystemExit("Folder dataset berisi train/ dan test/ tidak ditemukan")


def load_meta():
    if not META.exists():
        raise SystemExit("meta.pkl tidak ada. Jalankan Seksi 1 notebook dulu.")
    df = pd.read_pickle(META)
    # meta.pkl bisa berasal dari mesin lain: susun ulang path dari image_id.
    data_dir = find_dataset(ROOT)
    df["path"] = [str(data_dir / iid) for iid in df["image_id"]]
    train = df[df.split == "train"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    return train, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=ALL_BACKBONES)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    a = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    train, test = load_meta()
    out_dir = FEAT_DIR / a.backbone
    out_dir.mkdir(parents=True, exist_ok=True)
    h = order_hash(list(train.image_id) + list(test.image_id))

    if a.limit == 0:
        done = all((out_dir / f).exists() for f in ("F_train.npy", "F_test.npy", "order_hash.txt"))
        if done and (out_dir / "order_hash.txt").read_text().strip() == h:
            print(f"[{a.backbone}] cache lengkap dan hash cocok, dilewati.")
            return 0
        if done:
            print(f"[{a.backbone}] hash berbeda -> ekstrak ulang.")

    model, tf, device, desc = load_model(a.backbone)
    print(f"[{a.backbone}] model={desc} device={device}")

    tr_paths = list(train.path)
    te_paths = list(test.path)
    if a.limit > 0:
        tr_paths = tr_paths[:a.limit]
        te_paths = te_paths[:a.limit]

    t0 = time.time()
    Ftr = encode_paths(model, tf, device, tr_paths, a.batch_size)
    t_tr = time.time() - t0
    t1 = time.time()
    Fte = encode_paths(model, tf, device, te_paths, a.batch_size)
    t_te = time.time() - t1

    n = len(tr_paths) + len(te_paths)
    dt = (t_tr + t_te) / max(n, 1)
    print(f"[{a.backbone}] train {Ftr.shape} dalam {t_tr:.1f}s | test {Fte.shape} dalam {t_te:.1f}s")
    print(f"[{a.backbone}] rata-rata {dt*1000:.1f} ms/gambar")

    if a.limit > 0:
        bench = FEAT_DIR / "_bench"
        bench.mkdir(parents=True, exist_ok=True)
        np.save(bench / f"{a.backbone}_F_train.npy", Ftr)
        np.save(bench / f"{a.backbone}_F_test.npy", Fte)
        with open(LOG_DIR / "extract_bench.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"backbone": a.backbone, "n": n, "detik": t_tr + t_te,
                                "ms_per_gambar": dt * 1000, "dim": int(Ftr.shape[1])}) + "\n")
        print(f"[{a.backbone}] mode uji: tidak menulis cache final.")
        return 0

    if Ftr.shape[0] != len(train) or Fte.shape[0] != len(test):
        raise SystemExit("jumlah fitur tidak cocok dengan jumlah gambar")
    np.save(out_dir / "F_train.npy", Ftr.astype(np.float32))
    np.save(out_dir / "F_test.npy", Fte.astype(np.float32))
    (out_dir / "order_hash.txt").write_text(h, encoding="utf-8")
    with open(out_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump({"backbone": a.backbone, "model": desc, "dim": int(Ftr.shape[1]),
                   "n_train": int(len(train)), "n_test": int(len(test)),
                   "device": device, "order_hash": h}, f, indent=2)
    print(f"[{a.backbone}] cache final tersimpan di {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
