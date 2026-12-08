# %% [markdown]
# ## Seksi 5 - Pemilihan Backbone & Ruang Fitur
#
# Sistem memakai **dua ruang fitur**, keduanya dari backbone beku (tanpa
# fine-tuning):
#
# 1. **Ruang leaf** untuk keputusan "spesies known atau bukan". Backbone
#    dibandingkan dengan tiga metrik, semuanya dari train berlabel:
#    - **M1** closed-set: macro-F1 nearest-prototype (5-fold grouped)
#    - **M2** open-set: AUROC & FPR95 known vs pseudo-unknown (12 class-fold)
#    - **M3** keterpisahan: rasio jarak antar-kelas / dalam-kelas
#
#    Skor komposit = rata-rata nilai ternormalisasi (min-max) ketiganya.
# 2. **Ruang rute** untuk memilih kelompok taksonomi gambar yang tidak lolos
#    leaf, dipilih dengan metrik **M6** (leave-one-class-out).
#
# **Anti-kebocoran.** Pada M2, prototipe (dan PCA pada ablation) hanya
# dibangun dari gambar `fit` kelas known; gambar `probe` known dan seluruh
# pseudo-unknown tidak pernah ikut dipakai membangunnya.

# %%
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, roc_auc_score
from scipy.spatial.distance import pdist

from hosr.features import cosine_distance_matrix, l2norm, prototypes
from hosr.splits import class_fold_indices

FEAT_DIR = Path(CFG["CACHE_DIR"]) / "features"


def load_features(backbone):
    """Fitur mentah train & test sebuah backbone (cache Seksi 4)."""
    return (np.load(FEAT_DIR / backbone / "F_train.npy"),
            np.load(FEAT_DIR / backbone / "F_test.npy"))


def fit_pca(F_fit, dim, whiten):
    """PCA opsional yang di-fit hanya pada ``F_fit``; mengembalikan fungsi transform."""
    if dim is None:
        return lambda F: l2norm(F)
    pca = PCA(n_components=dim, whiten=whiten, random_state=SEED).fit(l2norm(F_fit))
    return lambda F: l2norm(pca.transform(l2norm(F)))


def m1_closed_set(F, dim=None, whiten=False):
    """Macro-F1 nearest-prototype pada 5-fold grouped."""
    f1s = []
    for s in grouped_splits:
        tr, va = np.array(s["train_idx"]), np.array(s["val_idx"])
        transform = fit_pca(F[tr], dim, whiten)
        P, cls = prototypes(transform(F[tr]), labels[tr])
        pred = np.array(cls)[np.argmin(cosine_distance_matrix(transform(F[va]), P), axis=1)]
        f1s.append(f1_score(labels[va], pred, average="macro", zero_division=0))
    return float(np.mean(f1s))


def m2_open_set(F, dim=None, whiten=False):
    """AUROC & FPR95 jarak-ke-prototipe-terdekat: known probe vs pseudo-unknown."""
    aucs, fprs = [], []
    for f in class_folds:
        known, fit, probe, unk = class_fold_indices(f, labels, grouped_splits)
        transform = fit_pca(F[fit], dim, whiten)
        P, _ = prototypes(transform(F[fit]), labels[fit], classes=known)
        d_known = cosine_distance_matrix(transform(F[probe]), P).min(axis=1)
        d_unk = cosine_distance_matrix(transform(F[unk]), P).min(axis=1)
        is_unk = np.r_[np.zeros(len(d_known)), np.ones(len(d_unk))]
        aucs.append(roc_auc_score(is_unk, np.r_[d_known, d_unk]))
        fprs.append(float(np.mean(d_known > np.quantile(d_unk, 0.05))))
    return float(np.mean(aucs)), float(np.mean(fprs))


def m3_separation(F):
    """Rata-rata jarak antar prototipe / rata-rata jarak sampel ke prototipenya."""
    Z = l2norm(F)
    P, _ = prototypes(Z, labels, classes=CLASSES)
    own = P[[CLASSES.index(c) for c in labels]]
    within = float(np.mean(1.0 - np.sum(Z * own, axis=1)))
    return float(np.mean(pdist(P, metric="cosine"))) / within


def minmax(s):
    s = pd.Series(s, dtype=float)
    span = s.max() - s.min()
    return (s - s.min()) / span if span > 1e-12 else pd.Series(1.0, index=s.index)


# %%
# Bandingkan semua backbone yang cache-nya valid (fitur mentah L2, tanpa PCA).
_rows = []
for name in BACKBONES_OK:
    F, _ = load_features(name)
    auc, fpr = m2_open_set(F)
    _rows.append({"backbone": name, "dim": int(F.shape[1]), "M1_macroF1": m1_closed_set(F),
                  "M2_auroc": auc, "M2_fpr95": fpr, "M3_separation": m3_separation(F)})
    print(f"  {name:18s} M1 {_rows[-1]['M1_macroF1']:.3f}  M2 {auc:.3f}  "
          f"M3 {_rows[-1]['M3_separation']:.2f}")

bb_df = pd.DataFrame(_rows)
METRICS = ["M1_macroF1", "M2_auroc", "M3_separation"]
bb_df["skor_komposit"] = sum(minmax(bb_df[m]) for m in METRICS) / len(METRICS)
bb_df = bb_df.sort_values("skor_komposit", ascending=False).reset_index(drop=True)
bb_df.to_csv(Path(CFG["TABLE_DIR"]) / "backbone_comparison.csv", index=False)
BACKBONE_FINAL = str(bb_df.iloc[0]["backbone"])
CFG["BACKBONE_FINAL"] = BACKBONE_FINAL
print(f"BACKBONE_FINAL = {BACKBONE_FINAL}")
display(bb_df.round(4))

# %%
# Visual: metrik ternormalisasi + skor komposit.
fig, axes = plt.subplots(1, 2, figsize=(14, max(3.5, 0.6 * len(bb_df))),
                         gridspec_kw={"width_ratios": [2, 1.1]})
mat = np.column_stack([minmax(bb_df[m]) for m in METRICS])
im = axes[0].imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=1)
axes[0].set_xticks(range(len(METRICS)))
axes[0].set_xticklabels(["M1 macro-F1", "M2 AUROC", "M3 keterpisahan"])
axes[0].set_yticks(range(len(bb_df)))
axes[0].set_yticklabels(bb_df.backbone)
axes[0].set_title("Metrik ternormalisasi per backbone (makin terang makin baik)")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        axes[0].text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                     color="black" if mat[i, j] > 0.55 else "white")
fig.colorbar(im, ax=axes[0], fraction=0.03)
axes[1].barh(bb_df.backbone[::-1], bb_df.skor_komposit[::-1], color="#2a9d8f")
axes[1].set_title("Skor komposit")
axes[1].grid(axis="x", alpha=0.3)
fig.suptitle(f"Perbandingan Backbone Ruang Leaf - terpilih: {BACKBONE_FINAL}", fontsize=13)
fig.tight_layout()
fig.savefig(Path(CFG["FIG_DIR"]) / "backbone_comparison.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Ablation PCA pada backbone terpilih
#
# PCA di-fit **di dalam tiap fold** (hanya pada gambar `fit`), sehingga tidak
# pernah melihat kelas pseudo-unknown. Bila beberapa konfigurasi berselisih
# AUROC kurang dari 0.005, dipilih yang paling sederhana (tanpa PCA lebih
# sederhana dari PCA; tanpa whitening lebih sederhana dari whitening).

# %%
F_train_bb, F_test_bb = load_features(BACKBONE_FINAL)
PCA_CONFIGS = [(None, False)] + [(d, w) for d in [64, 128, 256] for w in [False, True]]
_rows = []
for order, (dim, whiten) in enumerate(PCA_CONFIGS):
    auc, fpr = m2_open_set(F_train_bb, dim, whiten)
    _rows.append({"dim": "tanpa" if dim is None else dim, "whiten": whiten,
                  "M1_macroF1": m1_closed_set(F_train_bb, dim, whiten),
                  "M2_auroc": auc, "M2_fpr95": fpr, "kesederhanaan": order})
pca_df = pd.DataFrame(_rows)
_near_best = pca_df[pca_df.M2_auroc >= pca_df.M2_auroc.max() - 0.005]
_best_pca = _near_best.sort_values("kesederhanaan").iloc[0]
PCA_DIM = None if _best_pca["dim"] == "tanpa" else int(_best_pca["dim"])
PCA_WHITEN = bool(_best_pca["whiten"])
pca_df["terpilih"] = pca_df.index == _best_pca.name
pca_df = pca_df.drop(columns="kesederhanaan")
pca_df.to_csv(Path(CFG["TABLE_DIR"]) / "pca_ablation.csv", index=False)
display(pca_df.round(4))

# %%
# Kunci ruang leaf final: L2 -> PCA (fit seluruh train, bila dipakai) -> L2.
import joblib

pca_obj = None
if PCA_DIM is None:
    Z_train, Z_test = l2norm(F_train_bb), l2norm(F_test_bb)
else:
    pca_obj = PCA(n_components=PCA_DIM, whiten=PCA_WHITEN, random_state=SEED)
    Z_train = l2norm(pca_obj.fit_transform(l2norm(F_train_bb)))
    Z_test = l2norm(pca_obj.transform(l2norm(F_test_bb)))

joblib.dump({"backbone": BACKBONE_FINAL, "pca": PCA_DIM is not None, "dim": PCA_DIM,
             "whiten": PCA_WHITEN, "dim_out": int(Z_train.shape[1]), "classes": CLASSES,
             "pca_obj": pca_obj},
            Path(CFG["ARTIFACT_DIR"]) / "space_final.joblib")
print(f"Ruang leaf: {BACKBONE_FINAL}, "
      f"{'tanpa PCA' if PCA_DIM is None else f'PCA {PCA_DIM}'}"
      f"{' + whiten' if PCA_WHITEN else ''}, dimensi {Z_train.shape[1]}")

# %% [markdown]
# ### Ruang rute taksonomi (M6)
#
# Gambar yang tidak lolos leaf diberi label kelompok lewat voting prototipe
# kelas terdekat (Seksi 7-8). Backbone terbaik untuk tugas ini dipilih dengan
# **M6 leave-one-class-out**: setiap kelas bergantian dianggap unknown
# (prototipenya dibuang), lalu dihitung proporsi gambarnya yang dirute ke
# kelompok taksonomi yang **benar**. Hanya train berlabel yang dipakai.

# %%
def route_loco_score(F, k=5, alpha=0.6):
    """M6: rute leave-one-class-out pada fitur mentah L2 sebuah backbone."""
    Z = l2norm(F)
    P, _ = prototypes(Z, labels, classes=CLASSES)
    S = Z @ P.T
    hasil = []
    for j, c in enumerate(CLASSES):
        known = CLASSES[:j] + CLASSES[j + 1:]
        nodes, _ = TAXO.route(np.delete(S[labels == c], j, axis=1), known, k=k, alpha=alpha)
        benar = set(TAXO.ancestor_labels(c))
        hasil += ["root" if n == TAXO.root_id else
                  "tepat" if TAXO.nodes[n].label in benar else "salah" for n in nodes]
    vc = pd.Series(hasil).value_counts(normalize=True)
    return {"M6_rute_tepat": float(vc.get("tepat", 0)),
            "M6_rute_salah": float(vc.get("salah", 0)),
            "M6_rute_root": float(vc.get("root", 0))}


route_bb_df = (pd.DataFrame([{"backbone": b, **route_loco_score(load_features(b)[0])}
                             for b in BACKBONES_OK])
               .sort_values(["M6_rute_tepat", "M6_rute_salah"], ascending=[False, True])
               .reset_index(drop=True))
route_bb_df.to_csv(Path(CFG["TABLE_DIR"]) / "route_backbone_comparison.csv", index=False)
ROUTE_BACKBONE = str(route_bb_df.iloc[0]["backbone"])
CFG["ROUTE_BACKBONE"] = ROUTE_BACKBONE
display(route_bb_df.round(4))

# Ruang rute = fitur mentah L2 (tanpa PCA); prototipe kelas disimpan untuk inferensi.
R_train, R_test = (l2norm(F) for F in load_features(ROUTE_BACKBONE))
P_route, _ = prototypes(R_train, labels, classes=CLASSES)
np.save(Path(CFG["ARTIFACT_DIR"]) / "route_prototypes.npy", P_route)
save_json({"backbone": ROUTE_BACKBONE, "classes": CLASSES, "dim": int(R_train.shape[1])},
          Path(CFG["ARTIFACT_DIR"]) / "route_space.json")
print(f"ROUTE_BACKBONE = {ROUTE_BACKBONE}; R_train {R_train.shape}, R_test {R_test.shape}")

# %% [markdown]
# ### Temuan Seksi 5

# %%
_top = bb_df.iloc[0]
display(Markdown(
    f"**Temuan.** Ruang leaf: **{BACKBONE_FINAL}** (skor komposit {_top.skor_komposit:.3f}; "
    f"macro-F1 {_top.M1_macroF1:.3f}, AUROC {_top.M2_auroc:.3f}). Ablation PCA yang adil "
    f"memberi AUROC {pca_df.M2_auroc.min():.3f}-{pca_df.M2_auroc.max():.3f}, sehingga dipilih "
    f"**{'tanpa PCA' if PCA_DIM is None else f'PCA {PCA_DIM}'}"
    f"{' + whitening' if PCA_WHITEN else ''}** (paling sederhana di antara yang setara). "
    f"Ruang rute: **{ROUTE_BACKBONE}** (M6 tepat {route_bb_df.iloc[0].M6_rute_tepat:.1%}, "
    f"salah cabang {route_bb_df.iloc[0].M6_rute_salah:.1%}); {BACKBONE_FINAL} hanya "
    f"{route_bb_df.set_index('backbone').loc[BACKBONE_FINAL, 'M6_rute_tepat']:.1%}."
))
