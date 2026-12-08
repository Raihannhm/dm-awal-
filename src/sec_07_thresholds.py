# %% [markdown]
# ## Seksi 7 - Kalibrasi Threshold & Rute Taksonomi
#
# Tiga hal dikalibrasi di sini, seluruhnya dari train berlabel:
#
# 1. **Threshold leaf** per kelas: kapan gambar boleh disebut spesies known.
#    `tau_kelas = formula(jarak out-of-fold sampel kelas itu ke bank
#    prototipenya) x s_leaf`, ditambah syarat opsional `margin`
#    (`d2 - d1 >= margin`). Formula: **A** kuantil q, **B** median +
#    beta x 1.4826 x MAD, **C** mean + gamma x std. Bank berisi `k` prototipe
#    per kelas (KMeans).
# 2. **Threshold root**: gambar yang lebih jauh dari centroid semua kelas
#    daripada 99% gambar train (jarak out-of-fold) ditolak sebagai Non-Hewan.
# 3. **Rute taksonomi** (`k`, `alpha`) untuk memberi label kelompok.
#
# **Protokol jujur.** Pada tiap dari 12 class-fold, threshold & prototipe
# hanya dibangun dari gambar `fit`. Retention diukur pada gambar `probe`
# (known yang ditahan dari `fit`), mislabeling pada pseudo-unknown. Kalibrasi
# lama mengukur retention pada gambar yang ikut membangun prototipe, sehingga
# melaporkan retention 0.90 padahal di data GT hanya 0.81.
#
# **Aturan pilih threshold leaf:** retention probe >= 0.85, lalu mislabeling
# serendah mungkin (seri: retention tertinggi).

# %%
from hosr.features import class_prototype_bank
from hosr.openset import (bank_distances, leaf_decision, leaf_thresholds,
                          oof_own_distances, oof_root_distances, root_centroid)

RETENTION_MIN = 0.85
ROOT_QUANTILE = 0.99
K_GRID = [1, 2, 3]
FORMULA_GRID = ([("A", q) for q in [0.90, 0.925, 0.95, 0.975, 0.99]]
                + [("B", b) for b in [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]]
                + [("C", g) for g in [1.0, 1.5, 2.0, 2.5, 3.0]])
SCALE_GRID = [0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15]
MARGIN_GRID = [0.0, 0.05, 0.10]
groups = train_df.dup_group.values


def prepare_fold(f):
    """Semua jarak yang dibutuhkan kalibrasi & evaluasi untuk satu class-fold."""
    known, fit, probe, unk = class_fold_indices(f, labels, grouped_splits)
    P_fit, _ = prototypes(Z_train[fit], labels[fit], classes=known)
    centroid = root_centroid(P_fit)
    fold = {
        "fold": f["fold"], "known": known, "fit": fit, "probe": probe, "unk": unk,
        "probe_class": np.array([known.index(c) for c in labels[probe]]),
        # root: threshold dari jarak OOF gambar fit, lalu jarak probe & unknown
        "tau_root": float(np.quantile(oof_root_distances(
            Z_train[fit], labels[fit], groups[fit], known, seed=SEED), ROOT_QUANTILE)),
        "d_root_probe": 1.0 - Z_train[probe] @ centroid,
        "d_root_unk": 1.0 - Z_train[unk] @ centroid,
        "by_k": {},
    }
    for k in K_GRID:
        bank = class_prototype_bank(Z_train[fit], labels[fit], known, k, seed=SEED)
        fold["by_k"][k] = {
            "d_own": oof_own_distances(Z_train[fit], labels[fit], groups[fit], known, k,
                                       seed=SEED),
            "D_probe": bank_distances(Z_train[probe], bank),
            "D_unk": bank_distances(Z_train[unk], bank),
        }
    return fold


FOLDS = [prepare_fold(f) for f in class_folds]
print(f"Jarak {len(FOLDS)} class-fold siap (k = {K_GRID}).")

# %%
# Grid kalibrasi threshold leaf: k x formula x s_leaf x margin, per class-fold.
_rows = []
for fold in FOLDS:
    for k, dist in fold["by_k"].items():
        for formula, param in FORMULA_GRID:
            base = leaf_thresholds(dist["d_own"], labels[fold["fit"]], fold["known"],
                                   formula, param)
            for s_leaf in SCALE_GRID:
                for margin in MARGIN_GRID:
                    nearest, _, ok_k = leaf_decision(dist["D_probe"], base * s_leaf, margin)
                    _, _, ok_u = leaf_decision(dist["D_unk"], base * s_leaf, margin)
                    _rows.append({"fold": fold["fold"], "k": k, "formula": formula,
                                  "param": param, "s_leaf": s_leaf, "margin": margin,
                                  "retention": float(np.mean(ok_k & (nearest == fold["probe_class"]))),
                                  "mislabel": float(np.mean(ok_u))})

CONFIG_COLS = ["k", "formula", "param", "s_leaf", "margin"]
leaf_rows = pd.DataFrame(_rows)   # per fold; dipakai juga evaluasi nested Seksi 9


def aggregate_leaf_grid(rows):
    """Rata-rata metrik per konfigurasi threshold leaf lintas fold."""
    return (rows.groupby(CONFIG_COLS, as_index=False)
            .agg(retention=("retention", "mean"), retention_std=("retention", "std"),
                 mislabel=("mislabel", "mean"), mislabel_std=("mislabel", "std")))


def select_leaf_config(rows):
    """Aturan pilih: retention >= RETENTION_MIN, lalu mislabel minimum."""
    grid = aggregate_leaf_grid(rows)
    feasible = grid[grid.retention >= RETENTION_MIN]
    if len(feasible):
        return (feasible.sort_values(["mislabel", "retention"], ascending=[True, False]).iloc[0],
                f"mislabel minimum dengan retention >= {RETENTION_MIN}")
    return (grid.sort_values("retention", ascending=False).iloc[0],
            f"tidak ada retention >= {RETENTION_MIN}; dipilih retention tertinggi")


cal_grid = aggregate_leaf_grid(leaf_rows)
cal_grid.to_csv(Path(CFG["TABLE_DIR"]) / "threshold_calibration_grid.csv", index=False)
best, leaf_objective = select_leaf_config(leaf_rows)
_feasible = cal_grid[cal_grid.retention >= RETENTION_MIN]

K_FINAL, FORMULA_FINAL = int(best.k), str(best.formula)
PARAM_FINAL, S_LEAF_FINAL, MARGIN_FINAL = float(best.param), float(best.s_leaf), float(best.margin)
print(f"Terpilih: k={K_FINAL}, formula {FORMULA_FINAL}({PARAM_FINAL:g}), "
      f"s_leaf={S_LEAF_FINAL:g}, margin={MARGIN_FINAL:g}")
print(f"Proxy: retention {best.retention:.3f}, mislabel {best.mislabel:.3f} ({leaf_objective})")

# Konfigurasi terbaik per formula & per margin (dipakai juga di Seksi 12).
_by_quality = _feasible.sort_values(["mislabel", "retention"], ascending=[True, False])
best_per_formula = _by_quality.groupby("formula", as_index=False).first()
best_per_margin = _by_quality.groupby("margin", as_index=False).first()
best_per_formula.to_csv(Path(CFG["TABLE_DIR"]) / "threshold_formula_comparison.csv",
                        index=False)
display(best_per_formula.round(4))

# %%
# Kurva trade-off: tiap titik = satu konfigurasi (rata-rata 12 class-fold).
fig, ax = plt.subplots(figsize=(9, 6))
for (formula, sub), color in zip(cal_grid.groupby("formula"), ["#1f77b4", "#ff7f0e", "#2ca02c"]):
    ax.scatter(sub.retention, sub.mislabel, s=8, alpha=0.3, color=color,
               label=f"Formula {formula}")
ax.scatter([best.retention], [best.mislabel], s=220, marker="*", color="red",
           edgecolor="black", zorder=5, label="Terpilih")
ax.axvline(RETENTION_MIN, color="gray", ls="--", lw=1.2, label=f"Retention {RETENTION_MIN}")
ax.set_xlabel("Known retention (probe, rata-rata 12 class-fold)")
ax.set_ylabel("Mislabeling pseudo-unknown")
ax.set_title("Trade-off: makin longgar threshold, makin banyak known dikenali\n"
             "tetapi makin banyak unknown dicap spesies yang salah")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(Path(CFG["FIG_DIR"]) / "tradeoff_curve.png", bbox_inches="tight")
plt.show()

# %%
# Threshold final dari seluruh train (jarak out-of-fold, 5 split grouped).
d_own_full = oof_own_distances(Z_train, labels, groups, CLASSES, K_FINAL, n_splits=5,
                               seed=SEED)
tau_leaf = leaf_thresholds(d_own_full, labels, CLASSES, FORMULA_FINAL, PARAM_FINAL) * S_LEAF_FINAL
bank_full = class_prototype_bank(Z_train, labels, CLASSES, K_FINAL, seed=SEED)
np.save(Path(CFG["ARTIFACT_DIR"]) / "class_prototype_bank.npy", bank_full)

P_leaf, _ = prototypes(Z_train, labels, classes=CLASSES)
np.save(Path(CFG["ARTIFACT_DIR"]) / "class_prototypes.npy", P_leaf)   # -> centroid root
d_root_oof = oof_root_distances(Z_train, labels, groups, CLASSES, n_splits=5, seed=SEED)
tau_root = float(np.quantile(d_root_oof, ROOT_QUANTILE))

thresholds = {
    "leaf": {"k": K_FINAL, "formula": FORMULA_FINAL, "param": PARAM_FINAL,
             "s_leaf": S_LEAF_FINAL, "margin": MARGIN_FINAL, "objective": leaf_objective,
             "tau": {c: float(t) for c, t in zip(CLASSES, tau_leaf)}},
    "root": {"quantile": ROOT_QUANTILE, "tau": tau_root},
}
print(f"tau leaf: min {tau_leaf.min():.3f}, median {np.median(tau_leaf):.3f}, "
      f"max {tau_leaf.max():.3f} | tau root {tau_root:.3f}")

# %% [markdown]
# ### Kalibrasi rute taksonomi (`k`, `alpha`)
#
# Untuk tiap class-fold, gambar pseudo-unknown dirute memakai prototipe kelas
# **known saja** di ruang rute (Seksi 5), lalu dinilai: **tepat** (label =
# nenek moyang asli kelasnya), **salah cabang**, atau **root**. Aturan pilih:
# salah cabang rata-rata <= 5%, lalu tepat tertinggi (seri: label lebih
# spesifik).

# %%
ROUTE_K_GRID = [3, 5, 7]
ROUTE_ALPHA_GRID = [0.5, 0.6, 0.7, 0.8, 0.9]
ROUTE_MAX_SALAH = 0.05

_rows = []
for fold in FOLDS:
    P_route_fit, _ = prototypes(R_train[fold["fit"]], labels[fold["fit"]], classes=fold["known"])
    S_unk = R_train[fold["unk"]] @ P_route_fit.T
    benar = [set(TAXO.ancestor_labels(c)) for c in labels[fold["unk"]]]
    for k in ROUTE_K_GRID:
        for alpha in ROUTE_ALPHA_GRID:
            nodes, _ = TAXO.route(S_unk, fold["known"], k=k, alpha=alpha)
            hasil = np.array(["root" if n == TAXO.root_id else
                              "tepat" if TAXO.nodes[n].label in b else "salah"
                              for n, b in zip(nodes, benar)])
            is_sub = np.array([TAXO.nodes[n].level == "subgroup" for n in nodes])
            _rows.append({"fold": fold["fold"], "k": k, "alpha": alpha,
                          "tepat": float(np.mean(hasil == "tepat")),
                          "salah_cabang": float(np.mean(hasil == "salah")),
                          "root": float(np.mean(hasil == "root")),
                          "tepat_subgroup": float(np.mean((hasil == "tepat") & is_sub))})
route_rows = pd.DataFrame(_rows)   # per fold; dipakai juga evaluasi nested Seksi 9


def select_route_config(rows):
    """Aturan pilih: salah cabang <= ROUTE_MAX_SALAH, lalu tepat maksimum."""
    grid = rows.groupby(["k", "alpha"], as_index=False).mean(numeric_only=True).drop(columns="fold")
    ok = grid[grid.salah_cabang <= ROUTE_MAX_SALAH]
    if len(ok):
        return (ok.sort_values(["tepat", "tepat_subgroup"], ascending=False).iloc[0],
                f"tepat maksimum dengan salah cabang <= {ROUTE_MAX_SALAH:.0%}", grid)
    return (grid.sort_values(["salah_cabang", "tepat"], ascending=[True, False]).iloc[0],
            "tidak ada yang memenuhi batas salah cabang; dipilih salah cabang terkecil", grid)


route_best, route_objective, route_cal = select_route_config(route_rows)
route_cal.to_csv(Path(CFG["TABLE_DIR"]) / "route_calibration_grid.csv", index=False)
ROUTE_K, ROUTE_ALPHA = int(route_best.k), float(route_best.alpha)
thresholds["route"] = {"backbone": ROUTE_BACKBONE, "k": ROUTE_K, "alpha": ROUTE_ALPHA,
                       "objective": route_objective}
save_json(thresholds, Path(CFG["ARTIFACT_DIR"]) / "thresholds.json")
print(f"Rute terpilih: k={ROUTE_K}, alpha={ROUTE_ALPHA:g} ({route_objective})")
display(route_cal.pivot(index="alpha", columns="k", values="tepat").round(3)
        .rename_axis(columns="tepat per k"))
display(route_cal.pivot(index="alpha", columns="k", values="salah_cabang").round(3)
        .rename_axis(columns="salah cabang per k"))

# %% [markdown]
# ### Temuan Seksi 7

# %%
display(Markdown(
    f"**Temuan.** Threshold leaf: k={K_FINAL} prototipe, formula **{FORMULA_FINAL}** "
    f"({PARAM_FINAL:g}), s_leaf {S_LEAF_FINAL:g}, margin {MARGIN_FINAL:g} → retention probe "
    f"**{best.retention:.3f}**, mislabeling **{best.mislabel:.3f}** ({leaf_objective}). "
    f"Threshold root = kuantil {ROOT_QUANTILE} jarak OOF ({tau_root:.3f}). "
    f"Rute taksonomi: **k={ROUTE_K}, alpha={ROUTE_ALPHA:g}** (tepat {route_best.tepat:.1%}, "
    f"salah cabang {route_best.salah_cabang:.1%}, root {route_best.root:.1%}). "
    f"Semua tersimpan di `outputs/artifacts/thresholds.json`."
))
