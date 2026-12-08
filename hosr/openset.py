"""Dua keputusan open-set di ruang fitur final.

1. **Leaf**: apakah gambar cukup dekat dengan salah satu spesies known?
   Jarak ke kelas = jarak cosine minimum ke bank ``k`` prototipe kelas itu.
   Lolos bila ``d1 <= tau[kelas terdekat]`` dan selisih ke kelas kedua
   ``d2 - d1 >= margin``.
2. **Root**: apakah gambar masih "hewan"? Bila jarak ke centroid seluruh kelas
   melebihi ``tau_root``, gambar ditolak sebagai Non-Hewan.

Threshold leaf per kelas diturunkan dari jarak **out-of-fold** sampel kelas
itu ke bank prototipenya sendiri, memakai salah satu formula di ``FORMULAS``.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from hosr.features import class_prototype_bank, l2norm

# Formula threshold dari distribusi jarak positif ``d`` satu kelas.
FORMULAS = {
    "A": lambda d, q: np.quantile(d, q),                                    # kuantil
    "B": lambda d, beta: np.median(d) + beta * 1.4826 * np.median(np.abs(d - np.median(d))),
    "C": lambda d, gamma: d.mean() + gamma * d.std(),                       # mean + std
}


def normalize_bank(bank):
    """L2-normalisasi tiap prototipe pada bank (n_kelas, k, dim)."""
    return l2norm(bank.reshape(-1, bank.shape[-1])).reshape(bank.shape)


def bank_distances(Z, bank):
    """Jarak (n, n_kelas): min jarak cosine tiap sampel ke bank prototipe kelas."""
    return 1.0 - np.einsum("nd,ckd->nck", l2norm(Z), normalize_bank(bank)).max(axis=2)


def leaf_decision(D, tau, margin=0.0):
    """Kelas terdekat, jaraknya, dan apakah lolos sebagai leaf.

    D: (n, n_kelas) dari ``bank_distances``; tau: (n_kelas,).
    """
    order = np.argsort(D, axis=1)
    rows = np.arange(len(D))
    nearest, d1 = order[:, 0], D[rows, order[:, 0]]
    d2 = D[rows, order[:, 1]] if D.shape[1] > 1 else np.ones(len(D))
    ok = (d1 <= tau[nearest]) & ((d2 - d1) >= margin)
    return nearest, d1, ok


def leaf_thresholds(d_own, y, classes, formula, param):
    """tau per kelas dari jarak positif out-of-fold (``d_own``)."""
    return np.array([FORMULAS[formula](d_own[y == c], param) for c in classes])


def oof_own_distances(Z, y, groups, classes, k, n_splits=3, seed=42):
    """Jarak out-of-fold tiap sampel ke bank prototipe kelasnya sendiri.

    Bank dibangun tanpa sampel itu (grouped k-fold agar duplikat tidak bocor),
    sehingga jaraknya realistis untuk gambar baru.
    """
    cidx = {c: i for i, c in enumerate(classes)}
    d_own = np.zeros(len(Z), dtype=np.float32)
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in folds.split(Z, y, groups):
        D = bank_distances(Z[va], class_prototype_bank(Z[tr], y[tr], classes, k, seed=seed))
        d_own[va] = D[np.arange(len(va)), [cidx[c] for c in y[va]]]
    return d_own


def root_centroid(class_protos):
    """Centroid root = L2(rata-rata prototipe semua kelas known)."""
    return l2norm(np.asarray(class_protos).mean(axis=0, keepdims=True))[0]


def oof_root_distances(Z, y, groups, classes, n_splits=3, seed=42):
    """Jarak out-of-fold tiap sampel ke centroid root (dibangun tanpa sampel itu)."""
    from hosr.features import prototypes

    d = np.zeros(len(Z), dtype=np.float32)
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in folds.split(Z, y, groups):
        P, _ = prototypes(Z[tr], y[tr], classes=classes)
        d[va] = 1.0 - l2norm(Z[va]) @ root_centroid(P)
    return d
