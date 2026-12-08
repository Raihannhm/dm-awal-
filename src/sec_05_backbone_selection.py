# %% [markdown]
# ## Seksi 5 - Pemilihan Backbone Ruang Leaf
#
# Ruang leaf dipakai untuk keputusan "spesies known atau bukan". Semua
# backbone beku (tanpa fine-tuning) dan dibandingkan dengan tiga metrik dari
# train berlabel:
#
# - **M1** closed-set: macro-F1 nearest-prototype (5-fold grouped)
# - **M2** open-set: AUROC & FPR95 known vs pseudo-unknown (12 class-fold)
# - **M3** keterpisahan: rasio jarak antar-kelas / dalam-kelas
#
# Skor komposit = rata-rata nilai ternormalisasi (min-max) ketiganya.
# **Anti-kebocoran:** pada M2, prototipe hanya dibangun dari gambar `fit`
# kelas known; gambar `probe` dan pseudo-unknown tidak pernah ikut.
# Ruang leaf memakai fitur mentah L2 **tanpa PCA** (PCA tidak memberi
# AUROC yang lebih baik, jadi dipilih yang paling sederhana).

# %%
# Fungsi bantu: normalisasi L2, jarak cosine, prototipe kelas.
def l2norm(x):
    """Normalisasi L2 per baris (vektor nol dibiarkan nol)."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def cosine_distance_matrix(A, B):
    """Matriks 1 - cosine antara baris A dan baris B."""
    return 1.0 - l2norm(A) @ l2norm(B).T


def prototypes(Z, y, classes=None):
    """Prototipe kelas = L2(rata-rata fitur kelas). Mengembalikan (P, classes)."""
    classes = sorted(np.unique(y)) if classes is None else classes
    sums = np.zeros((len(classes), Z.shape[1]), dtype=np.float64)
    counts = np.zeros(len(classes))
    index_of = {c: i for i, c in enumerate(classes)}
    for z, label in zip(Z, y):
        sums[index_of[label]] += z
        counts[index_of[label]] += 1
    counts[counts == 0] = 1
    return l2norm(sums / counts[:, None]).astype(np.float32), list(classes)


def load_features(backbone):
    """Fitur train & test (L2) sebuah backbone dari cache Seksi 4."""
    return (l2norm(np.load(FEAT_DIR / backbone / "F_train.npy")),
            l2norm(np.load(FEAT_DIR / backbone / "F_test.npy")))


# %%
# Fungsi bantu: metrik M1-M3.
from scipy.spatial.distance import pdist
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def closed_set_scores(Z):
    """Akurasi & macro-F1 nearest-prototype per fold grouped."""
    rows = []
    for s in grouped_splits:
        P, cls = prototypes(Z[s["train_idx"]], labels[s["train_idx"]])
        pred = np.array(cls)[np.argmin(cosine_distance_matrix(Z[s["val_idx"]], P), axis=1)]
        rows.append({"accuracy": accuracy_score(labels[s["val_idx"]], pred),
                     "macro_f1": f1_score(labels[s["val_idx"]], pred, average="macro",
                                          zero_division=0)})
    return pd.DataFrame(rows)


def open_set_scores(Z):
    """M2: AUROC & FPR95 jarak-ke-prototipe-terdekat, known probe vs pseudo-unknown."""
    aucs, fprs = [], []
    for f in class_folds:
        known, fit, probe, unk = class_fold_indices(f, labels, grouped_splits)
        P, _ = prototypes(Z[fit], labels[fit], classes=known)
        d_known = cosine_distance_matrix(Z[probe], P).min(axis=1)
        d_unk = cosine_distance_matrix(Z[unk], P).min(axis=1)
        aucs.append(roc_auc_score(np.r_[np.zeros(len(d_known)), np.ones(len(d_unk))],
                                  np.r_[d_known, d_unk]))
        fprs.append(float(np.mean(d_known > np.quantile(d_unk, 0.05))))
    return float(np.mean(aucs)), float(np.mean(fprs))


def separation_ratio(Z):
    """M3: rata-rata jarak antar prototipe / rata-rata jarak sampel ke prototipenya."""
    P, _ = prototypes(Z, labels, classes=CLASSES)
    own = P[[CLASSES.index(c) for c in labels]]
    within = float(np.mean(1.0 - np.sum(Z * own, axis=1)))
    return float(np.mean(pdist(P, metric="cosine"))) / within


# %%
# Bandingkan semua backbone yang cache-nya valid -> pilih skor komposit tertinggi.
def minmax(s):
    span = s.max() - s.min()
    return (s - s.min()) / span if span > 1e-12 else s * 0 + 1.0


backbone_rows = []
for name in BACKBONES_OK:
    Z_candidate = load_features(name)[0]
    auroc, fpr95 = open_set_scores(Z_candidate)
    backbone_rows.append({"backbone": name, "dim": Z_candidate.shape[1],
                          "M1_macroF1": closed_set_scores(Z_candidate).macro_f1.mean(),
                          "M2_auroc": auroc, "M2_fpr95": fpr95,
                          "M3_separation": separation_ratio(Z_candidate)})
METRICS = ["M1_macroF1", "M2_auroc", "M3_separation"]
bb_df = pd.DataFrame(backbone_rows)
bb_df["skor_komposit"] = sum(minmax(bb_df[m]) for m in METRICS) / len(METRICS)
bb_df = bb_df.sort_values("skor_komposit", ascending=False).reset_index(drop=True)
bb_df.to_csv(TAB / "backbone_comparison.csv", index=False)
BACKBONE_FINAL = str(bb_df.backbone[0])
display(bb_df.round(4))

# %%
# Visual: metrik ternormalisasi + skor komposit.
fig, axes = plt.subplots(1, 2, figsize=(14, max(3.5, 0.6 * len(bb_df))),
                         gridspec_kw={"width_ratios": [2, 1.1]})
normalized = np.column_stack([minmax(bb_df[m]) for m in METRICS])
im = axes[0].imshow(normalized, cmap="YlGnBu", aspect="auto", vmin=0, vmax=1)
axes[0].set_xticks(range(len(METRICS)), ["M1 macro-F1", "M2 AUROC", "M3 keterpisahan"])
axes[0].set_yticks(range(len(bb_df)), bb_df.backbone)
axes[0].set_title("Metrik ternormalisasi per backbone (makin terang makin baik)")
for i, j in np.ndindex(normalized.shape):
    axes[0].text(j, i, f"{normalized[i, j]:.2f}", ha="center", va="center", fontsize=8,
                 color="black" if normalized[i, j] > 0.55 else "white")
fig.colorbar(im, ax=axes[0], fraction=0.03)
axes[1].barh(bb_df.backbone[::-1], bb_df.skor_komposit[::-1], color="#2a9d8f")
axes[1].set_title("Skor komposit"); axes[1].grid(axis="x", alpha=0.3)
fig.suptitle(f"Perbandingan Backbone Ruang Leaf - terpilih: {BACKBONE_FINAL}", fontsize=13)
fig.tight_layout(); fig.savefig(FIG / "backbone_comparison.png", bbox_inches="tight")
plt.show()

# %%
# Kunci ruang leaf final (fitur mentah L2, tanpa PCA) dan simpan untuk inferensi.
Z_train, Z_test = load_features(BACKBONE_FINAL)
save_json({"backbone": BACKBONE_FINAL, "classes": CLASSES, "dim": int(Z_train.shape[1])},
          ART / "leaf_space.json")
print(f"Ruang leaf: {BACKBONE_FINAL}, tanpa PCA, dimensi {Z_train.shape[1]}")

# %% [markdown]
# ### Temuan Seksi 5
#
# Ruang leaf: **dinov2_vits14** (skor komposit 0,961; macro-F1 0,962;
# AUROC 0,945), dipakai tanpa PCA.
