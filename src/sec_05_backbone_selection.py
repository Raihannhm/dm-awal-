# %% [markdown]
# ## Seksi 5 - Pemilihan Backbone, Ablation PCA, & Ruang Fitur Final
#
# Backbone dibandingkan dengan lima kelompok metrik yang semuanya dihitung
# **hanya dari train berlabel** (dan protokol class-fold pseudo-unknown):
#
# - **M1** closed-set: akurasi & macro-F1 nearest-prototype cosine (5-fold grouped)
# - **M2** open-set: AUROC & FPR95 known vs pseudo-unknown
# - **M3** hierarki: cophenetic correlation + taxonomic ARI (pohon 60 kelas)
# - **M4** keterpisahan: rasio jarak between/within antar kelas
# - **M5** tujuan akhir: Hierarchical Appropriateness scope widening default
#
# Skor komposit = rata-rata berbobot (M1 0.15, M2 0.20, M3 0.25, M4 0.10,
# M5 0.30). Setelah backbone terpilih, dilakukan ablation PCA
# `{tanpa, 64, 128, 256} x whiten {ya, tidak}` dan dipilih dengan rata-rata
# (M2, ARI taksonomi, M5). Hasilnya dikunci sebagai **satu ruang fitur final**
# untuk keputusan leaf/OOD.
#
# Di akhir seksi, backbone kedua untuk **rute taksonomi** dipilih terpisah
# dengan metrik **M6** (lihat subbagian terakhir). Semua backbone beku; tidak
# ada fine-tuning.

# %%
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, adjusted_rand_score, f1_score,
                             roc_auc_score)
from scipy.cluster.hierarchy import cophenet, fcluster
from scipy.spatial.distance import pdist

from hosr.features import cosine_distance_matrix, l2norm, prototypes
from hosr.tree import (
    build_class_hierarchy, lca_ideal_node, node_thresholds_default, predict_node,
    tree_distance, tree_height,
)

CLASSES = sorted(train_df.class_name.unique())
LABELS = train_df.class_name.values
COARSE = dict(zip(taxonomy_df.class_name, taxonomy_df.coarse_group))
N_CLASS = len(CLASSES)


def fit_feature_space(Ftr, Fte, dim=None, whiten=False):
    """L2 -> PCA (fit train saja) -> L2. PCA tidak pernah melihat test."""
    Ztr = l2norm(Ftr)
    Zte = l2norm(Fte) if Fte is not None else None
    pca = None
    if dim is not None:
        pca = PCA(n_components=dim, whiten=whiten, random_state=SEED)
        Ztr = pca.fit_transform(Ztr)
        if Zte is not None:
            Zte = pca.transform(Zte)
    return l2norm(Ztr), (l2norm(Zte) if Zte is not None else None), pca


def _oof_distances(Z, labels, splits):
    """Jarak out-of-fold tiap sampel ke prototipe semua kelas (n x n_kelas)."""
    cls_idx = {c: i for i, c in enumerate(CLASSES)}
    D = np.full((len(Z), N_CLASS), np.nan, dtype=np.float32)
    for s in splits:
        tr, va = Z[s["train_idx"]], Z[s["val_idx"]]
        P, cls = prototypes(tr, labels[s["train_idx"]])
        cols = [cls_idx[c] for c in cls]
        D[np.ix_(s["val_idx"], cols)] = cosine_distance_matrix(va, P)
    return D


def evaluate_space(Ztr, labels=LABELS, with_m5=True):
    """Hitung M1..M5 untuk satu ruang fitur (fitur sudah final/L2)."""
    # ---- M1 closed-set ----
    accs, f1s = [], []
    for s in grouped_splits:
        P, cls = prototypes(Ztr[s["train_idx"]], labels[s["train_idx"]])
        pred = np.array(cls)[np.argmin(cosine_distance_matrix(Ztr[s["val_idx"]], P), axis=1)]
        gt = labels[s["val_idx"]]
        accs.append(accuracy_score(gt, pred))
        f1s.append(f1_score(gt, pred, average="macro", zero_division=0))
    m1_acc, m1_f1 = float(np.mean(accs)), float(np.mean(f1s))

    # ---- M2 open-set (class-fold pseudo-unknown) ----
    D_oof = _oof_distances(Ztr, labels, grouped_splits)
    cls_idx = {c: i for i, c in enumerate(CLASSES)}
    aucs, fprs = [], []
    for f in class_folds:
        known, unk = f["known_classes"], f["unknown_classes"]
        kcols = [cls_idx[c] for c in known]
        known_mask = np.isin(labels, known)
        d_known = np.nanmin(D_oof[np.ix_(known_mask, kcols)], axis=1)
        Pk, _ = prototypes(Ztr[np.isin(labels, known)],
                           labels[np.isin(labels, known)], classes=known)
        unk_mask = np.isin(labels, unk)
        d_unk = np.min(cosine_distance_matrix(Ztr[unk_mask], Pk), axis=1)
        y = np.r_[np.zeros(len(d_known)), np.ones(len(d_unk))]
        sc = np.r_[d_known, d_unk]
        aucs.append(roc_auc_score(y, sc))
        tau = np.quantile(d_unk, 0.05)
        fprs.append(float(np.mean(d_known > tau)))
    m2_auc, m2_fpr = float(np.mean(aucs)), float(np.mean(fprs))

    # ---- M3 kualitas hierarki (pohon 60 kelas) ----
    P, cls = prototypes(Ztr, labels)
    nodes_full, Zlink = build_class_hierarchy(P, cls, method="average")
    m3_coph = float(cophenet(Zlink, pdist(P, metric="cosine"))[0])
    coarse_codes = pd.Categorical([COARSE[c] for c in cls]).codes
    cut = fcluster(Zlink, t=len(set(COARSE.values())), criterion="maxclust")
    m3_ari = float(adjusted_rand_score(coarse_codes, cut))

    # ---- M4 keterpisahan ----
    true_proto = np.vstack([P[cls_idx[c]] for c in labels])
    within = float(np.mean(1.0 - np.sum(Ztr * true_proto, axis=1)))
    between = float(np.mean(pdist(P, metric="cosine")))
    m4_ratio = between / within if within > 0 else 0.0

    # ---- M5 HA scope widening default ----
    m5 = np.nan
    if with_m5:
        has = []
        for f in class_folds:
            known, unk = f["known_classes"], f["unknown_classes"]
            kmask = np.isin(labels, known)
            Pk, cls_k = prototypes(Ztr[kmask], labels[kmask], classes=known)
            nodes_k, _ = build_class_hierarchy(Pk, cls_k, method="average")
            tau = node_thresholds_default(Ztr[kmask], labels[kmask], nodes_k,
                                          cls_k, q=0.95)
            root_id = max(n["node_id"] for n in nodes_k)
            h = tree_height(nodes_k); d_max = 2 * h + 1
            unk_mask = np.isin(labels, unk)
            vals = []
            for z, uc in zip(Ztr[unk_mask], labels[unk_mask]):
                pred = predict_node(z, nodes_k, tau, root_id)
                ideal = lca_ideal_node(nodes_k, cls_k, uc, COARSE)
                vals.append(1.0 - tree_distance(nodes_k, pred, ideal, root_id) / d_max)
            has.append(float(np.mean(vals)))
        m5 = float(np.mean(has))

    return {
        "M1_accuracy": m1_acc, "M1_macroF1": m1_f1,
        "M2_auroc": m2_auc, "M2_fpr95": m2_fpr,
        "M3_cophenetic": m3_coph, "M3_taxonomic_ARI": m3_ari,
        "M4_between_within": m4_ratio, "M5_HA": m5,
    }


print("Fungsi metrik siap. Menghitung perbandingan backbone...")

# %%
# Hitung metrik untuk setiap backbone valid (fitur mentah L2, tanpa PCA).
_backbone_rows = []
for name in BACKBONES_OK:
    d = FEAT_ROOT / name
    Ftr = np.load(d / "F_train.npy")
    res = evaluate_space(l2norm(Ftr), with_m5=True)
    res["backbone"] = name
    res["dim_mentah"] = int(Ftr.shape[1])
    _backbone_rows.append(res)
    print(f"  {name:18s} M1f1={res['M1_macroF1']:.3f} M2auc={res['M2_auroc']:.3f} "
          f"ARI={res['M3_taxonomic_ARI']:.3f} M5={res['M5_HA']:.3f}")

bb_df = pd.DataFrame(_backbone_rows)

# %%
# Skor komposit: normalisasi min-max tiap metrik (semakin tinggi semakin baik).
def _minmax(s):
    s = pd.Series(s, dtype=float)
    lo, hi = s.min(), s.max()
    return pd.Series(np.ones(len(s)) if hi - lo < 1e-12 else (s - lo) / (hi - lo), index=s.index)


WEIGHTS = {"M1_macroF1": 0.15, "M2_auroc": 0.20,
           "M3_cophenetic": 0.10, "M3_taxonomic_ARI": 0.15,
           "M4_between_within": 0.10, "M5_HA": 0.30}
bb_df["skor_komposit"] = sum(WEIGHTS[k] * _minmax(bb_df[k]) for k in WEIGHTS)
for k in WEIGHTS:
    bb_df[f"norm_{k}"] = _minmax(bb_df[k]).round(4)
for k, asc in [("M1_macroF1", False), ("M2_auroc", False), ("M3_cophenetic", False),
               ("M3_taxonomic_ARI", False), ("M4_between_within", False), ("M5_HA", False)]:
    bb_df[f"rank_{k}"] = bb_df[k].rank(ascending=asc, method="min").astype(int)

bb_df = bb_df.sort_values("skor_komposit", ascending=False).reset_index(drop=True)
BACKBONE_FINAL = str(bb_df.iloc[0]["backbone"])
CFG["BACKBONE_FINAL"] = BACKBONE_FINAL

cols = ["backbone", "dim_mentah", "M1_accuracy", "M1_macroF1", "M2_auroc", "M2_fpr95",
        "M3_cophenetic", "M3_taxonomic_ARI", "M4_between_within", "M5_HA", "skor_komposit"]
bb_df[cols].to_csv(Path(CFG["TABLE_DIR"]) / "backbone_comparison.csv", index=False)
print(f"BACKBONE_FINAL = {BACKBONE_FINAL}")
display(bb_df[cols + [f"rank_{k}" for k in WEIGHTS]].round(4))

# %%
# Visual: heatmap metrik ternormalisasi + skor komposit.
fig, axes = plt.subplots(1, 2, figsize=(16, max(3.5, 0.6 * len(bb_df))),
                         gridspec_kw={"width_ratios": [3, 1.1]})
norm_cols = [f"norm_{k}" for k in WEIGHTS]
mat = bb_df[norm_cols].values
im = axes[0].imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=1)
axes[0].set_xticks(range(len(norm_cols)))
axes[0].set_xticklabels(["M1 F1", "M2 AUROC", "M3 coph", "M3 ARI", "M4 sep", "M5 HA"],
                        rotation=30, ha="right")
axes[0].set_yticks(range(len(bb_df)))
axes[0].set_yticklabels(bb_df.backbone)
axes[0].set_title("Metrik Ternormalisasi per Backbone (makin terang makin baik)")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        axes[0].text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                     color="black" if mat[i, j] > 0.55 else "white")
fig.colorbar(im, ax=axes[0], fraction=0.03)

axes[1].barh(bb_df.backbone[::-1], bb_df.skor_komposit[::-1], color="#2a9d8f")
axes[1].set_title("Skor Komposit")
axes[1].set_xlabel("skor (0-1, makin tinggi makin baik)")
axes[1].grid(axis="x", alpha=0.3)
fig.suptitle(f"Perbandingan Backbone - terpilih: {BACKBONE_FINAL}", fontsize=13)
fig.tight_layout(); fig.savefig(Path(CFG["FIG_DIR"]) / "backbone_comparison.png",
                                bbox_inches="tight")
plt.show()

# %%
# ---- Ablation PCA pada backbone terpilih ----
Ftr_bb = np.load(FEAT_ROOT / BACKBONE_FINAL / "F_train.npy")
Fte_bb = np.load(FEAT_ROOT / BACKBONE_FINAL / "F_test.npy")
configs = [(None, False)] + [(d, w) for d in [64, 128, 256] for w in [False, True]]
rows_pca = []
for dim, whiten in configs:
    Ztr_c, _, _ = fit_feature_space(Ftr_bb, None, dim=dim, whiten=whiten)
    res = evaluate_space(Ztr_c, with_m5=True)
    res.update({"dim": ("tanpa" if dim is None else dim), "whiten": whiten,
                "dim_num": (10**9 if dim is None else dim)})
    rows_pca.append(res)
    print(f"  PCA dim={dim} whiten={whiten} M2={res['M2_auroc']:.3f} "
          f"ARI={res['M3_taxonomic_ARI']:.3f} M5={res['M5_HA']:.3f}")

pca_df = pd.DataFrame(rows_pca)
pca_df["skor_ablation"] = (_minmax(pca_df["M2_auroc"])
                           + _minmax(pca_df["M3_taxonomic_ARI"])
                           + _minmax(pca_df["M5_HA"])) / 3.0
pca_df = pca_df.sort_values("skor_ablation", ascending=False).reset_index(drop=True)
pca_df.to_csv(Path(CFG["TABLE_DIR"]) / "pca_ablation.csv", index=False)
best_pca = pca_df.iloc[0]
PCA_DIM = None if best_pca["dim"] == "tanpa" else int(best_pca["dim"])
PCA_WHITEN = bool(best_pca["whiten"])
CFG["PCA_FINAL"] = {"dim": PCA_DIM, "whiten": PCA_WHITEN}
display(pca_df[["dim", "whiten", "M2_auroc", "M3_taxonomic_ARI", "M5_HA", "skor_ablation"]].round(4))

# %%
# ---- Kunci ruang fitur final: L2 -> PCA (fit train) -> L2 ----
Z_train, Z_test, pca_obj = fit_feature_space(Ftr_bb, Fte_bb, dim=PCA_DIM, whiten=PCA_WHITEN)
np.save(Path(CFG["CACHE_DIR"]) / "Z_train.npy", Z_train.astype(np.float32))
np.save(Path(CFG["CACHE_DIR"]) / "Z_test.npy", Z_test.astype(np.float32))

space_final = {
    "backbone": BACKBONE_FINAL, "pca": (PCA_DIM is not None),
    "dim": PCA_DIM, "whiten": PCA_WHITEN, "dim_out": int(Z_train.shape[1]),
    "classes": CLASSES, "pca_obj": pca_obj,
}
try:
    import joblib
    joblib.dump(space_final, Path(CFG["ARTIFACT_DIR"]) / "space_final.joblib")
except Exception:
    import pickle
    with open(Path(CFG["ARTIFACT_DIR"]) / "space_final.joblib", "wb") as f:
        pickle.dump(space_final, f)

# Simpan juga prototipe kelas di ruang final untuk dipakai seksi berikutnya.
P_final, cls_final = prototypes(Z_train, LABELS, classes=CLASSES)
np.save(Path(CFG["ARTIFACT_DIR"]) / "class_prototypes.npy", P_final)
save_json({"backbone": BACKBONE_FINAL, "pca_dim": PCA_DIM, "whiten": PCA_WHITEN,
           "dim_out": int(Z_train.shape[1]), "classes": CLASSES},
          Path(CFG["ARTIFACT_DIR"]) / "space_final.json")

print(f"Ruang final: backbone={BACKBONE_FINAL}, PCA={PCA_DIM}, whiten={PCA_WHITEN}, "
      f"dimensi={Z_train.shape[1]}")
print(f"Z_train {Z_train.shape}, Z_test {Z_test.shape}")

# %% [markdown]
# ### Backbone kedua untuk rute taksonomi (M6)
#
# Keputusan "spesies yang dikenal atau bukan" memakai ruang final di atas. Untuk
# gambar yang **tidak** lolos leaf, kelompoknya ditentukan lewat **rute
# taksonomi** (Seksi 8-9): voting 5 prototipe kelas known terdekat pada pohon
# taksonomi biologis. Ruang fitur terbaik untuk tugas ini belum tentu sama,
# jadi dipilih terpisah dengan metrik **M6 (leave-one-class-out)**: setiap kelas
# bergantian dianggap unknown (kolomnya dibuang), lalu dihitung proporsi
# gambarnya yang dirute ke nenek moyang taksonomi yang **benar** (bukan root).
# Hanya train berlabel yang dipakai.

# %%
from hosr.taxonomy import Taxonomy

TAXO = Taxonomy.from_config(TAX_CFG)
ROUTE_K_DEFAULT, ROUTE_ALPHA_DEFAULT = 5, 0.6


def route_loco_score(F, k=ROUTE_K_DEFAULT, alpha=ROUTE_ALPHA_DEFAULT):
    """M6: rute leave-one-class-out pada fitur mentah L2 sebuah backbone."""
    Fl = l2norm(F)
    P, _ = prototypes(Fl, LABELS, classes=CLASSES)
    S = Fl @ P.T
    hasil = []
    for j, c in enumerate(CLASSES):
        rows = LABELS == c
        known = [x for x in CLASSES if x != c]
        nodes, _ = TAXO.route(np.delete(S[rows], j, axis=1), known, k=k, alpha=alpha)
        benar = set(TAXO.ancestor_labels(c))
        for nid in nodes:
            hasil.append("root" if nid == TAXO.root_id
                         else ("tepat" if TAXO.nodes[nid].label in benar else "salah"))
    vc = pd.Series(hasil).value_counts(normalize=True)
    return {"M6_rute_tepat": float(vc.get("tepat", 0)),
            "M6_rute_salah": float(vc.get("salah", 0)),
            "M6_rute_root": float(vc.get("root", 0))}


_route_rows = []
for name in BACKBONES_OK:
    r = route_loco_score(np.load(FEAT_ROOT / name / "F_train.npy"))
    r["backbone"] = name
    _route_rows.append(r)
route_bb_df = (pd.DataFrame(_route_rows)
               .sort_values(["M6_rute_tepat", "M6_rute_salah"], ascending=[False, True])
               .reset_index(drop=True))
route_bb_df.to_csv(Path(CFG["TABLE_DIR"]) / "route_backbone_comparison.csv", index=False)
ROUTE_BACKBONE = str(route_bb_df.iloc[0]["backbone"])
CFG["ROUTE_BACKBONE"] = ROUTE_BACKBONE
display(route_bb_df.round(4))

# Ruang rute = fitur mentah L2 (tanpa PCA) + prototipe kelas.
R_train = l2norm(np.load(FEAT_ROOT / ROUTE_BACKBONE / "F_train.npy"))
R_test = l2norm(np.load(FEAT_ROOT / ROUTE_BACKBONE / "F_test.npy"))
P_route, _ = prototypes(R_train, LABELS, classes=CLASSES)
np.save(Path(CFG["ARTIFACT_DIR"]) / "route_prototypes.npy", P_route)
save_json({"backbone": ROUTE_BACKBONE, "classes": CLASSES, "dim": int(R_train.shape[1])},
          Path(CFG["ARTIFACT_DIR"]) / "route_space.json")
print(f"ROUTE_BACKBONE = {ROUTE_BACKBONE}; R_train {R_train.shape}, R_test {R_test.shape}")

# %%
display(Markdown(
    f"**Temuan.** Backbone terpilih **{BACKBONE_FINAL}** dengan skor komposit "
    f"**{bb_df.iloc[0]['skor_komposit']:.3f}** (M1-F1 {bb_df.iloc[0]['M1_macroF1']:.3f}, "
    f"M2-AUROC {bb_df.iloc[0]['M2_auroc']:.3f}, ARI taksonomi {bb_df.iloc[0]['M3_taxonomic_ARI']:.3f}, "
    f"M5-HA {bb_df.iloc[0]['M5_HA']:.3f}). Ablation PCA memilih "
    f"**{'tanpa PCA' if PCA_DIM is None else f'PCA {PCA_DIM} dimensi'}**"
    f"{' + whitening' if PCA_WHITEN else ''} (skor ablation {best_pca['skor_ablation']:.3f}). "
    f"Ruang fitur final berdimensi **{Z_train.shape[1]}** dikunci di `outputs/cache/Z_train.npy` "
    f"dan `Z_test.npy` dan dipakai untuk keputusan leaf/OOD. Untuk rute taksonomi, M6 "
    f"memilih **{ROUTE_BACKBONE}** (unknown dirute tepat "
    f"{route_bb_df.iloc[0]['M6_rute_tepat']:.1%}, salah cabang "
    f"{route_bb_df.iloc[0]['M6_rute_salah']:.1%}); {BACKBONE_FINAL} mendapat "
    f"{route_bb_df.set_index('backbone').loc[BACKBONE_FINAL, 'M6_rute_tepat']:.1%}."
))
