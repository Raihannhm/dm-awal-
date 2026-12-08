"""Protokol validasi: 5-fold grouped dan class-fold pseudo-unknown berulang."""
from __future__ import annotations

import random

import numpy as np


def make_grouped_splits(train_df, groups, n_splits: int = 5, seed: int = 42):
    from sklearn.model_selection import StratifiedGroupKFold

    y = train_df["class_name"].values
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = []
    for tr, va in sgkf.split(np.zeros(len(y)), y, groups=groups):
        splits.append({"train_idx": tr.tolist(), "val_idx": va.tolist()})
    return splits


def make_class_folds_repeated(train_df, taxonomy, n_folds: int = 12,
                              held_size: int = 18, seed: int = 42):
    """Class-fold BERULANG (overlap) yang lebih menyerupai test nyata.

    Tiap fold menahan 15-20 kelas dari 60 (default 18) sebagai pseudo-unknown,
    distratifikasi menurut `subgroup`. Tiap fold dijamin memuat:
    - >=1 kelas dari subgroup yang masih punya kerabat di known (split subgroup),
    - >=1 kelas dari subgroup yang seluruhnya ditahan (tanpa kerabat di known).
    Karena berulang, satu kelas bisa menjadi unknown di beberapa fold.
    """
    classes = sorted(train_df["class_name"].unique())
    sub_map = dict(zip(taxonomy["class_name"], taxonomy["subgroup"])) \
        if "subgroup" in taxonomy.columns else {}
    by_sub = {}
    for c in classes:
        by_sub.setdefault(sub_map.get(c, "Lain"), []).append(c)
    small = [s for s, cl in by_sub.items() if 1 <= len(cl) <= 3]
    big = [s for s, cl in by_sub.items() if len(cl) >= 4]
    out = []
    for k in range(n_folds):
        rng = random.Random(seed * 100 + k)
        held = set()
        if small:
            s_full = rng.choice(small)
            held |= set(by_sub[s_full])
        if big:
            s_split = rng.choice(big)
            n_split = rng.randint(1, len(by_sub[s_split]) - 1)
            held |= set(rng.sample(by_sub[s_split], n_split))
        remaining = [c for c in classes if c not in held]
        rng.shuffle(remaining)
        need = max(0, held_size - len(held))
        held |= set(remaining[:need])
        held = sorted(held)
        known = sorted(c for c in classes if c not in set(held))
        out.append({"fold": k, "unknown_classes": held, "known_classes": known,
                    "held_size": len(held), "seed": seed * 100 + k})
    # Jamin semua kelas pernah menjadi unknown minimal sekali (cakupan penuh).
    covered = {c for f in out for c in f["unknown_classes"]}
    j = 0
    for c in classes:
        if c in covered:
            continue
        for _ in range(n_folds):
            k = j % n_folds
            j += 1
            if len(out[k]["unknown_classes"]) < 20:
                out[k]["unknown_classes"] = sorted(
                    set(out[k]["unknown_classes"]) | {c})
                out[k]["known_classes"] = sorted(
                    set(classes) - set(out[k]["unknown_classes"]))
                out[k]["held_size"] = len(out[k]["unknown_classes"])
                covered.add(c)
                break
    return out


def class_fold_indices(fold, labels, grouped_splits):
    """Indeks satu class-fold untuk kalibrasi & evaluasi pseudo-unknown.

    - ``fit``   : gambar kelas known untuk membangun prototipe/threshold.
    - ``probe`` : gambar kelas known yang DITAHAN dari ``fit`` (validasi
      grouped fold ke-``fold % n``), dipakai mengukur retention secara jujur.
    - ``unk``   : seluruh gambar kelas yang ditahan (pseudo-unknown).
    """
    labels = np.asarray(labels)
    known = list(fold["known_classes"])
    is_known = np.isin(labels, known)
    val = np.asarray(grouped_splits[fold["fold"] % len(grouped_splits)]["val_idx"])
    probe = val[is_known[val]]
    fit = np.setdiff1d(np.flatnonzero(is_known), probe)
    unk = np.flatnonzero(np.isin(labels, fold["unknown_classes"]))
    return known, fit, probe, unk
