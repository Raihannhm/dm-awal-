"""Operasi ruang fitur: normalisasi L2, jarak cosine, dan prototipe kelas."""
from __future__ import annotations

import numpy as np


def l2norm(x):
    """Normalisasi L2 per baris (vektor nol dibiarkan nol)."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def cosine_distance_matrix(A, B):
    """Matriks 1 - cosine antara baris A dan baris B."""
    return 1.0 - l2norm(A) @ l2norm(B).T


def prototypes(Z, labels, classes=None):
    """Prototipe kelas = L2(rata-rata fitur kelas). Mengembalikan (P, classes)."""
    if classes is None:
        classes = sorted(np.unique(labels))
    idx = {c: i for i, c in enumerate(classes)}
    acc = np.zeros((len(classes), Z.shape[1]), dtype=np.float64)
    cnt = np.zeros(len(classes))
    for z, lab in zip(Z, labels):
        j = idx[lab]
        acc[j] += z
        cnt[j] += 1
    cnt[cnt == 0] = 1
    return l2norm(acc / cnt[:, None]).astype(np.float32), list(classes)


def class_prototype_bank(Z, y, classes, k, seed=42):
    """Bank k prototipe per kelas (KMeans pada fitur kelas itu).

    k=1 (atau sampel < k) memakai rata-rata biasa. Hasil berbentuk
    (n_kelas, k, dim); belum dinormalisasi.
    """
    from sklearn.cluster import KMeans

    bank = np.zeros((len(classes), k, Z.shape[1]), dtype=np.float32)
    for i, c in enumerate(classes):
        X = Z[y == c]
        if len(X) == 0:
            continue
        if k == 1 or len(X) < k:
            bank[i] = X.mean(axis=0)
        else:
            bank[i] = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(X).cluster_centers_
    return bank
