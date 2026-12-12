#!/usr/bin/env python
"""EKSPERIMEN (Tahap 1): gerbang hewan vs non-hewan dengan CLIP ViT-B/16 zero-shot.

Tidak dipasang ke pipeline. Skrip hanya mengukur:

- sebelum: penolakan Non-Hewan pipeline sekarang pada bagian UJI data/ood;
- sesudah: pipeline sekarang OR gerbang zero-shot (margin hewan - non-hewan);
- persentase hewan yang salah ditolak (train known, GT known, GT unknown).

Data OOD dibagi 50/50 per kategori dengan seed tetap. Duplikat (MD5 identik
atau pHash Hamming <= 6) tidak pernah terpisah antara kalibrasi dan uji.
Threshold dipilih dari margin hewan train + OOD kalibrasi, dengan syarat
minimal 99% hewan train lolos. ``animals/`` hanya dipakai untuk evaluasi
(GT known/unknown), tidak untuk memilih threshold.

Bobot yang dipakai: open_clip ``ViT-B-16`` / ``openai`` dengan
``force_quick_gelu=True``. Ini pasangan image+text OpenAI CLIP ViT-B/16 yang
sama dengan backbone rute timm ``vit_base_patch16_clip_224.openai``; text
encoder dan image encoder berasal dari bobot yang sama.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import open_clip
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ood_features import available_categories, category_paths, slug  # noqa: E402
from src_loader import load_helpers  # noqa: E402

SEED = 42
CLIP_MODEL = "ViT-B-16"
CLIP_PRETRAINED = "openai"
CACHE = ROOT / "outputs" / "cache" / "features" / "clip_openai_zeroshot"
OUT_OOD = ROOT / "outputs" / "tables" / "table_clip_animal_gate_ood.csv"
OUT_ANIMALS = ROOT / "outputs" / "tables" / "table_clip_animal_gate_animals.csv"
OUT_SPLIT = ROOT / "outputs" / "tables" / "table_clip_animal_gate_split.csv"
OUT_CONFIG = ROOT / "outputs" / "tables" / "clip_animal_gate_config.json"

PROMPTS = {
    "animal": ["a photo of an animal", "a photo of a wild animal",
               "a close-up photo of an animal", "a photo of a pet"],
    "human": ["a photo of a person", "a photo of a human", "a photo of people",
              "a portrait of a person"],
    "food": ["a photo of food", "a photo of a meal", "a photo of a dish",
             "a photo of something to eat"],
    "plant": ["a photo of a plant", "a photo of a flower", "a photo of a tree",
              "a photo of leaves"],
    "room": ["a photo of a room", "a photo of an indoor scene",
             "a photo of furniture indoors", "a photo of a bedroom or living room"],
    "street": ["a photo of a street", "a photo of an outdoor street scene",
               "a photo of a road", "a photo of a city street"],
    "vehicle": ["a photo of a vehicle", "a photo of a car", "a photo of a train",
                "a photo of a boat or airplane"],
}


# --------------------------------------------------------------------- cache
def cached_embedding(tag, paths, encoder, batch_size=32):
    """Embedding L2 untuk ``paths``; simpan/gunakan cache bila urutannya sama."""
    CACHE.mkdir(parents=True, exist_ok=True)
    feat_path = CACHE / f"{tag}.npy"
    meta_path = CACHE / f"{tag}.paths.json"
    path_strings = [str(p) for p in paths]
    if feat_path.exists() and meta_path.exists():
        try:
            if json.loads(meta_path.read_text(encoding="utf-8")) == path_strings:
                return np.load(feat_path)
        except Exception:
            pass
    print(f"  ekstraksi embedding CLIP: {tag} ({len(paths)} gambar)...")
    features = encoder(paths, batch_size=batch_size)
    np.save(feat_path, features.astype(np.float32))
    meta_path.write_text(json.dumps(path_strings, ensure_ascii=False), encoding="utf-8")
    return features


@torch.no_grad()
def encode_paths_openclip(model, preprocess, paths, batch_size=32):
    feats = []
    for start in range(0, len(paths), batch_size):
        chunk = paths[start:start + batch_size]
        images = []
        for path in chunk:
            with Image.open(path) as img:
                images.append(preprocess(img.convert("RGB")))
        batch = torch.stack(images)
        out = model.encode_image(batch).float()
        out = torch.nn.functional.normalize(out, dim=1)
        feats.append(out.cpu().numpy())
        if start and start % (batch_size * 10) == 0:
            print(f"    {start}/{len(paths)}")
    return np.concatenate(feats, axis=0)


def text_matrix(model, tokenizer):
    names, vectors = [], []
    with torch.no_grad():
        for name, prompts in PROMPTS.items():
            tokens = tokenizer(prompts)
            emb = model.encode_text(tokens).float()
            emb = torch.nn.functional.normalize(emb, dim=1).cpu().numpy()
            vec = emb.mean(axis=0)
            vec = vec / np.linalg.norm(vec)
            names.append(name)
            vectors.append(vec)
    return names, np.stack(vectors)


def margins(image_emb, names, texts):
    sims = image_emb @ texts.T
    animal = sims[:, names.index("animal")]
    nonanimal = sims[:, [i for i, n in enumerate(names) if n != "animal"]].max(axis=1)
    return animal - nonanimal, sims


# ------------------------------------------------------------------- hashing
def phash_bits(phashes):
    as_bytes = np.array([int(h).to_bytes(8, "big") for h in phashes], dtype="S8")
    return np.unpackbits(as_bytes.view(np.uint8).reshape(-1, 8), axis=1).astype(bool)


def duplicate_groups(md5, phash, thr=6):
    """Union-find: MD5 identik atau pHash Hamming <= thr digabung."""
    n = len(md5)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    bits = phash_bits(phash)
    for i in range(n):
        for j in range(i + 1, n):
            same_md5 = md5[i] != "" and md5[i] == md5[j]
            if same_md5 or int((bits[i] != bits[j]).sum()) <= thr:
                union(i, j)
    return np.array([find(i) for i in range(n)])


def ood_hash_table(helpers):
    """MD5 + pHash semua OOD (cache CSV agar uji ulang tidak membaca ulang)."""
    cache_path = CACHE / "ood_hashes.csv"
    rows = []
    cats = available_categories()
    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        if set(cached.kategori) == set(cats) and len(cached) == sum(
                len(category_paths(c)) for c in cats):
            cached["phash"] = cached["phash_hex"].map(lambda x: int(x, 16))
            return cached.drop(columns="phash_hex")
    for cat in cats:
        print(f"  hash OOD: {cat}...")
        for path in category_paths(cat):
            with Image.open(path) as img:
                img.load()
                phash = helpers.compute_phash(img)
            rows.append({"kategori": cat, "path": str(path),
                         "md5": helpers.md5_file(path), "phash": phash})
    table = pd.DataFrame(rows)
    CACHE.mkdir(parents=True, exist_ok=True)
    save = table.copy()
    save["phash_hex"] = save["phash"].map(lambda x: f"{int(x):016x}")
    save.drop(columns="phash").to_csv(cache_path, index=False)
    return table


def split_ood(table):
    """50/50 per kategori, grup duplikat utuh (GroupShuffleSplit)."""
    table = table.copy()
    table["group"] = ""
    table["bagian"] = ""
    for cat, sub in table.groupby("kategori", sort=False):
        groups = duplicate_groups(sub.md5.to_numpy(dtype=str), sub.phash.to_numpy(), thr=6)
        group_ids = np.array([f"{slug(cat)}_{g}" for g in groups])
        table.loc[sub.index, "group"] = group_ids
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
        cal_idx, test_idx = next(splitter.split(sub, groups=group_ids))
        table.loc[sub.index[cal_idx], "bagian"] = "kalibrasi"
        table.loc[sub.index[test_idx], "bagian"] = "uji"
    for cat, sub in table.groupby("kategori"):
        for group, part in sub.groupby("group").bagian.unique().items():
            assert len(part) == 1, f"grup duplikat terpisah: {cat}/{group}"
    return table


# ------------------------------------------------------------------ pipeline
def load_runtime():
    H = load_helpers("sec_00_setup.py", "sec_05_backbone_selection.py",
                     "sec_06_taxonomy.py", "sec_07_thresholds.py",
                     "sec_08_predict.py")
    g = H.build_runtime.__globals__
    g["ART"] = ROOT / "outputs" / "artifacts"
    g["CFG"] = {"CONFIG_DIR": str(ROOT / "configs")}
    return H, H.build_runtime()


def add_before_rejection(ood, H, rt):
    """Isi kolom level pipeline sekarang untuk bagian uji OOD."""
    import extract_features
    from ood_features import load_or_encode
    models = {}

    def encoder(backbone):
        def encode(paths, batch_size=32):
            if backbone not in models:
                models[backbone] = extract_features.load_model(backbone)
            model, transform, device, _ = models[backbone]
            return H.normalize(extract_features.encode_paths(
                model, transform, device, [str(p) for p in paths], batch_size=batch_size))
        return encode

    leaf_bb = rt["leaf_space"]["backbone"]
    route_bb = rt["route_space"]["backbone"]
    ood["before_level"] = ""
    for cat, sub in ood.groupby("kategori", sort=False):
        paths = [Path(p) for p in sub.path]
        Z = load_or_encode(leaf_bb, cat, paths, encoder(leaf_bb))
        R = Z if route_bb == leaf_bb else load_or_encode(route_bb, cat, paths, encoder(route_bb))
        records = H.predict_batch(Z, R, rt)
        ood.loc[sub.index, "before_level"] = [r["level"] for r in records]
    return ood


def select_threshold(train_margins, cal_margins, min_pass=0.99):
    """Ambang tertinggi yang masih membuat >= ``min_pass`` hewan train lolos.

    Rejection non-hewan naik monoton terhadap threshold, jadi dengan batas
    animal-pass mengikat pilihan optimum ada di margin hewan train ke-``k``
    (k = ceil(min_pass x n)). Memakai nilai urutan ini aman terhadap tie dan
    tidak terjebak pada ``nextafter`` ketika banyak margin bernilai sama.
    OOD kalibrasi dipakai untuk memeriksa rejection pada ambang itu.
    """
    train_margins = np.asarray(train_margins)
    need = int(np.ceil(min_pass * len(train_margins)))
    threshold = float(np.sort(train_margins)[::-1][need - 1])
    assert np.mean(train_margins >= threshold) >= min_pass
    return threshold


def main():
    print("Memuat CLIP zero-shot (ViT-B-16/openai, force_quick_gelu=True)...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL, pretrained=CLIP_PRETRAINED, force_quick_gelu=True)
    model.eval()
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
    names, texts = text_matrix(model, tokenizer)

    helpers = load_helpers("sec_01_discovery.py")

    # ---------------------------------------------------------------- OOD split
    print("Menyiapkan split OOD 50/50 (duplikat dikelompokkan)...")
    ood = ood_hash_table(helpers)
    ood = split_ood(ood)
    split_counts = (ood.groupby(["kategori", "bagian"]).size()
                    .unstack(fill_value=0).reset_index())
    split_counts["n"] = split_counts["kalibrasi"] + split_counts["uji"]
    OUT_SPLIT.parent.mkdir(parents=True, exist_ok=True)
    split_counts.to_csv(OUT_SPLIT, index=False)
    print(split_counts.to_string(index=False))

    # --------------------------------------------- embedding CLIP (train/OOD/test)
    meta = pd.read_pickle(ROOT / "outputs" / "cache" / "meta.pkl")
    train = meta[meta.split == "train"].reset_index(drop=True)
    test = meta[meta.split == "test"].reset_index(drop=True)
    train_paths = [ROOT / "data" / iid for iid in train.image_id]
    test_paths = [ROOT / "data" / iid for iid in test.image_id]

    def encoder(paths, batch_size=32):
        return encode_paths_openclip(model, preprocess, paths, batch_size=batch_size)

    print("Embedding CLIP untuk train hewan...")
    train_emb = cached_embedding("train", train_paths, encoder)
    train_margins, _ = margins(train_emb, names, texts)

    print("Embedding CLIP untuk test (evaluasi GT)...")
    test_emb = cached_embedding("test", test_paths, encoder)
    test_margins, _ = margins(test_emb, names, texts)
    test_margin_by_id = dict(zip(test.image_id, test_margins))

    ood_margins = np.zeros(len(ood))
    for cat, sub in ood.groupby("kategori", sort=False):
        paths = [Path(p) for p in sub.path]
        emb = cached_embedding(f"ood_{slug(cat)}", paths, encoder)
        mar, _ = margins(emb, names, texts)
        ood_margins[sub.index.to_numpy()] = mar
    ood["margin"] = ood_margins

    cal = ood[ood.bagian == "kalibrasi"]
    threshold = select_threshold(train_margins, cal.margin.to_numpy(), min_pass=0.99)
    train_pass = float(np.mean(train_margins >= threshold))
    cal_rejection = float(np.mean(cal.margin < threshold))
    print(f"Threshold margin = {threshold:.4f}; train animal pass = {train_pass:.2%}; "
          f"OOD kalibrasi ditolak = {cal_rejection:.1%}")

    # ------------------------------------------------ sebelum/sesudah pada uji OOD
    H, rt = load_runtime()
    ood = add_before_rejection(ood, H, rt)
    ood["before_reject"] = ood.before_level.eq("out_of_domain")
    ood["gate_reject"] = ood.margin < threshold
    ood["after_reject"] = ood.before_reject | ood.gate_reject

    test_ood = ood[ood.bagian == "uji"].copy()
    rows = []
    for cat in [c for c in ood.kategori.unique()]:
        sub = test_ood[test_ood.kategori == cat]
        rows.append({
            "kategori": cat, "n": len(sub),
            "before_reject": int(sub.before_reject.sum()),
            "before_rate": float(sub.before_reject.mean()),
            "gate_reject": int(sub.gate_reject.sum()),
            "gate_rate": float(sub.gate_reject.mean()),
            "after_reject": int(sub.after_reject.sum()),
            "after_rate": float(sub.after_reject.mean()),
            "new_catches": int((sub.after_reject & ~sub.before_reject).sum()),
        })
    table_ood = pd.DataFrame(rows)
    table_ood.to_csv(OUT_OOD, index=False)
    print("\nRejection Non-Hewan pada bagian UJI OOD:")
    print(table_ood.round(4).to_string(index=False))

    # ------------------------------------------------- hewan yang salah ditolak
    gt_root = ROOT / "animals"
    gt_rows = []
    if gt_root.is_dir():
        class_of_md5 = {}
        for class_dir in sorted(d for d in gt_root.iterdir() if d.is_dir()):
            for f in sorted(p for p in class_dir.iterdir() if p.is_file()):
                class_of_md5.setdefault(helpers.md5_file(f), class_dir.name)
        train_md5 = set(train.md5.astype(str))
        gt_map = pd.DataFrame({"image_id": test.image_id,
                               "true_class": test.md5.map(class_of_md5)})
        gt_map = gt_map[~test.md5.isin(train_md5) & gt_map.true_class.notna()]
        gt_unknown = set(json.loads(
            (ROOT / "configs" / "gt_unknown_taxonomy.json").read_text(
                encoding="utf-8"))["classes"])
        results = pd.read_csv(ROOT / "outputs" / "results_test.csv")
        gt = gt_map.merge(results[["image_id", "level"]], on="image_id", how="left")
        gt["margin"] = gt.image_id.map(test_margin_by_id)
        gt["before_reject"] = gt.level.eq("out_of_domain")
        gt["gate_reject"] = gt.margin < threshold
        gt["after_reject"] = gt.before_reject | gt.gate_reject
        gt["grup"] = np.where(gt.true_class.isin(gt_unknown), "GT unknown", "GT known")

        animal_rows = [
            {"kelompok": "train known (kalibrasi)", "n": len(train),
             "before_ood_rate": np.nan,
             "gate_false_reject_rate": float(np.mean(train_margins < threshold)),
             "after_ood_rate": np.nan},
        ]
        for name, sub in gt.groupby("grup"):
            animal_rows.append({
                "kelompok": name, "n": len(sub),
                "before_ood_rate": float(sub.before_reject.mean()),
                "gate_false_reject_rate": float(sub.gate_reject.mean()),
                "after_ood_rate": float(sub.after_reject.mean()),
            })
        animal_rows.append({
            "kelompok": "GT semua", "n": len(gt),
            "before_ood_rate": float(gt.before_reject.mean()),
            "gate_false_reject_rate": float(gt.gate_reject.mean()),
            "after_ood_rate": float(gt.after_reject.mean()),
        })
        gt_rows = animal_rows
        print("\nHewan yang salah ditolak (gate/after):")
        print(pd.DataFrame(animal_rows).round(4).to_string(index=False))
    else:
        print("GT animals/ tidak ada: evaluasi GT known/unknown dilewati.")

    table_animals = pd.DataFrame(gt_rows)
    table_animals.to_csv(OUT_ANIMALS, index=False)

    # --------------------------------------------------------- simpan konfigurasi
    config = {
        "clip_model": CLIP_MODEL, "clip_pretrained": CLIP_PRETRAINED,
        "force_quick_gelu": True, "seed": SEED,
        "threshold_margin": threshold, "min_train_animal_pass": 0.99,
        "train_animal_pass": train_pass, "calibration_ood_rejection": cal_rejection,
        "train_animal_auroc_vs_cal_ood": float(roc_auc_score(
            np.r_[np.ones(len(train_margins)), np.zeros(len(cal))],
            np.r_[train_margins, cal.margin.to_numpy()])),
        "test_ood_auroc_vs_train": float(roc_auc_score(
            np.r_[np.ones(len(train_margins)), np.zeros(len(test_ood))],
            np.r_[train_margins, test_ood.margin.to_numpy()])),
        "prompts": PROMPTS,
        "split": "50/50 per kategori, GroupShuffleSplit, duplikat MD5/pHash<=6 utuh",
        "note": "Eksperimen Tahap 1; tidak dipasang ke pipeline.",
    }
    OUT_CONFIG.write_text(json.dumps(config, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    print(f"\nTabel ditulis: {OUT_OOD}")
    print(f"Tabel hewan: {OUT_ANIMALS}")
    print(f"Split: {OUT_SPLIT}")
    print(f"Config: {OUT_CONFIG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
