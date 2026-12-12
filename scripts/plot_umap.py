#!/usr/bin/env python
"""Visualisasi UMAP dan PCA (2D) ruang fitur HOSR.

- Ruang leaf: fitur train DINOv2 (dinov2_vits14), metric cosine, seed tetap.
- Ruang rute: fitur train CLIP (clip_vitb16), metric cosine, seed tetap.
- Warna berdasarkan kelompok taksonomi (coarse_group).
- Plot tambahan: known train vs data/ood per kategori di ruang DINOv2.

PCA 2D dibuat dari data yang sama sebagai pembanding. **UMAP dan PCA hanya
visualisasi; keduanya tidak dipakai untuk prediksi.** Skrip tidak mengubah
model, threshold, artefak, maupun results_test.csv.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.preprocessing import normalize  # noqa: E402
from umap import UMAP  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ood_features import (CATEGORIES, available_categories, category_paths,  # noqa: E402
                          load_or_encode)

SEED = 42
FIG = ROOT / "outputs" / "figures"
FEAT = ROOT / "outputs" / "cache" / "features"
LEAF_BACKBONE = "dinov2_vits14"
ROUTE_BACKBONE = "clip_vitb16"
FOOTNOTE = ("UMAP dan PCA hanya visualisasi 2D; keduanya TIDAK dipakai untuk "
            "prediksi, threshold, atau artefak.")


def load_train():
    meta = pd.read_pickle(ROOT / "outputs" / "cache" / "meta.pkl")
    train = meta[meta.split == "train"].reset_index(drop=True)
    labels = train.class_name.to_numpy()
    return labels


def load_train_features(backbone):
    return normalize(np.load(FEAT / backbone / "F_train.npy"))


def taxonomy_groups():
    import json
    cfg = json.loads((ROOT / "configs" / "taxonomy.json").read_text(encoding="utf-8"))
    return {cls: info["coarse_group"] for cls, info in cfg["classes"].items()}


def embed_umap(X):
    return UMAP(n_components=2, metric="cosine", n_neighbors=15, min_dist=0.1,
                random_state=SEED, n_jobs=1, compatibility_layout=True).fit_transform(X)


def embed_pca(X):
    return PCA(n_components=2, random_state=SEED).fit_transform(X)


def group_palette(groups):
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(groups), 1)))
    return dict(zip(sorted(groups), colors))


def scatter_by_group(ax, coords, labels, class_group, palette, title):
    for group in sorted(palette):
        mask = np.array([class_group[c] == group for c in labels])
        ax.scatter(coords[mask, 0], coords[mask, 1], s=10, alpha=0.75,
                   color=palette[group], label=f"{group} ({mask.sum()})",
                   linewidths=0)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(markerscale=2, fontsize=8, loc="best", frameon=True)


def save_space_plots(backbone, space_name, labels, palette, class_group):
    X = load_train_features(backbone)
    coords_umap = embed_umap(X)
    coords_pca = embed_pca(X)

    for method, coords in [("umap", coords_umap), ("pca", coords_pca)]:
        fig, ax = plt.subplots(figsize=(9, 7))
        scatter_by_group(ax, coords, labels, class_group, palette,
                         f"{method.upper()} 2D - ruang {space_name} ({backbone})")
        fig.suptitle(f"Ruang {space_name}: {backbone} - warna per kelompok taksonomi",
                     fontsize=13)
        fig.text(0.5, 0.01, FOOTNOTE, ha="center", fontsize=8.5, color="#555555")
        fig.tight_layout(rect=(0, 0.03, 1, 0.97))
        out = FIG / f"{method}_{space_name}_{backbone}.png"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(f"Ditulis: {out}")
    return coords_umap, coords_pca


def ood_dinov2(model_cache):
    """Gabungkan fitur OOD DINOv2 per kategori (cache dari eval OOD bila ada)."""
    import extract_features

    blocks, tags = [], []
    for category in available_categories():
        paths = category_paths(category)
        if not paths:
            continue

        def encode(paths=paths):
            if LEAF_BACKBONE not in model_cache:
                model_cache[LEAF_BACKBONE] = extract_features.load_model(LEAF_BACKBONE)
            model, transform, device, _ = model_cache[LEAF_BACKBONE]
            return normalize(extract_features.encode_paths(
                model, transform, device, [str(p) for p in paths], batch_size=32))

        features = load_or_encode(LEAF_BACKBONE, category, paths, encode)
        blocks.append(normalize(features))
        tags += [category] * len(features)
    if not blocks:
        return None, None
    return np.vstack(blocks), np.array(tags)


def plot_known_vs_ood(labels, dim=384):
    X_known = load_train_features(LEAF_BACKBONE)
    ood, ood_tags = ood_dinov2({})
    if ood is None:
        print("Dilewati: tidak ada gambar OOD untuk plot known vs OOD.")
        return
    X = np.vstack([X_known, ood])
    tags = np.r_[np.full(len(X_known), "known (train)"), ood_tags]
    cats = ["known (train)"] + [c for c in CATEGORIES if c in set(ood_tags)]
    colors = {"known (train)": "#b0b0b0"}
    palette = plt.cm.tab10(np.linspace(0, 1, max(len(cats) - 1, 1)))
    for i, c in enumerate(c for c in cats if c != "known (train)"):
        colors[c] = palette[i]

    for method, embed in [("umap", embed_umap), ("pca", embed_pca)]:
        coords = embed(X)
        fig, ax = plt.subplots(figsize=(10, 7.5))
        for tag in cats:
            mask = tags == tag
            ax.scatter(coords[mask, 0], coords[mask, 1],
                       s=6 if tag == "known (train)" else 10,
                       alpha=0.35 if tag == "known (train)" else 0.7,
                       color=colors[tag], label=f"{tag} ({mask.sum()})", linewidths=0)
        ax.set_title(f"{method.upper()} 2D ruang DINOv2 - known train vs OOD per kategori")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(markerscale=2, fontsize=8, loc="best", frameon=True)
        fig.suptitle("Known vs Data OOD per Kategori (DINOv2, leaf space)", fontsize=13)
        fig.text(0.5, 0.01, FOOTNOTE, ha="center", fontsize=8.5, color="#555555")
        fig.tight_layout(rect=(0, 0.03, 1, 0.97))
        out = FIG / f"known_vs_ood_{method}_dinov2.png"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(f"Ditulis: {out}")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    labels = load_train()
    class_group = taxonomy_groups()
    palette = group_palette({class_group[c] for c in labels})

    save_space_plots(LEAF_BACKBONE, "leaf", labels, palette, class_group)
    save_space_plots(ROUTE_BACKBONE, "route", labels, palette, class_group)
    plot_known_vs_ood(labels)
    print("Selesai. Semua figur ada di", FIG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
