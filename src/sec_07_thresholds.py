# %% [markdown]
# ## Seksi 7 - Kalibrasi Threshold & Rute Taksonomi
#
# Tiga hal dikalibrasi di sini, seluruhnya dari train berlabel:
#
# 1. **Threshold leaf** per kelas: kapan gambar boleh disebut spesies known.
#    Tiap kelas diwakili bank `k` prototipe hasil **KMeans** pada fitur kelas
#    itu (modul clustering), sehingga kelas yang tampilannya beragam (mis.
#    anjing) punya beberapa pusat. Jarak gambar ke kelas = jarak cosine
#    minimum ke bank prototipenya. Threshold memakai **deteksi anomali
#    z-score** (modul deteksi anomali): dari jarak *out-of-fold* sampel kelas
#    itu ke bank-nya sendiri,
#
#    `tau_kelas = mean(jarak) + gamma x std(jarak)`,
#
#    artinya gambar dianggap anomali bagi kelas itu bila z-score jaraknya
#    melebihi `gamma`. Gambar disebut spesies terdekatnya bila jaraknya
#    <= `tau` kelas itu.
# 2. **Threshold root**: gambar yang lebih jauh dari centroid semua kelas
#    daripada 99% gambar train (jarak out-of-fold) ditolak sebagai Non-Hewan.
# 3. **Rute taksonomi** (`k`, `alpha`) untuk memberi label kelompok.
#
# **Protokol jujur.** Pada tiap dari 12 class-fold, threshold & prototipe
# hanya dibangun dari gambar `fit`. Retention diukur pada gambar `probe`
# (known yang ditahan dari `fit`), mislabeling pada pseudo-unknown.
#
# **Aturan pilih threshold leaf** (grid `k` x `gamma`): retention probe
# >= 0.85, lalu mislabeling serendah mungkin (seri: retention tertinggi).

# %%
# Fungsi bantu: bank prototipe KMeans dan jarak ke bank.
from sklearn.cluster import KMeans


def class_prototype_bank(Z, y, classes, k, seed=42):
    """Bank (n_kelas, k, dim): k pusat KMeans per kelas (k=1 -> rata-rata)."""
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


def bank_distances(Z, bank):
    """Jarak (n, n_kelas): jarak cosine minimum tiap sampel ke bank prototipe kelas."""
    unit_bank = normalize(bank.reshape(-1, bank.shape[-1])).reshape(bank.shape)
    return 1.0 - np.einsum("nd,ckd->nck", normalize(Z), unit_bank).max(axis=2)


def leaf_decision(D, tau):
    """Kelas terdekat, jaraknya, dan apakah lolos leaf (jarak <= tau kelas itu)."""
    nearest = np.argmin(D, axis=1)
    d1 = D[np.arange(len(D)), nearest]
    return nearest, d1, d1 <= tau[nearest]


# %%
# Fungsi bantu: threshold z-score dari jarak out-of-fold.
def leaf_thresholds(d_own, y, classes, gamma):
    """tau per kelas = mean + gamma x std jarak positif out-of-fold kelas itu."""
    return np.array([d_own[y == c].mean() + gamma * d_own[y == c].std() for c in classes])


def oof_own_distances(Z, y, groups, classes, k, n_splits=3, seed=42):
    """Jarak tiap sampel ke bank kelasnya sendiri, dengan bank yang dibangun TANPA
    sampel itu (grouped k-fold agar duplikat tidak bocor)."""
    class_index = {c: i for i, c in enumerate(classes)}
    d_own = np.zeros(len(Z), dtype=np.float32)
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in folds.split(Z, y, groups):
        D = bank_distances(Z[va], class_prototype_bank(Z[tr], y[tr], classes, k, seed=seed))
        d_own[va] = D[np.arange(len(va)), [class_index[c] for c in y[va]]]
    return d_own


def root_centroid(class_protos):
    """Centroid root = L2(rata-rata prototipe semua kelas known)."""
    return normalize(np.asarray(class_protos).mean(axis=0, keepdims=True))[0]


def oof_root_distances(Z, y, groups, classes, n_splits=3, seed=42):
    """Jarak out-of-fold tiap sampel ke centroid root (dibangun tanpa sampel itu)."""
    d = np.zeros(len(Z), dtype=np.float32)
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in folds.split(Z, y, groups):
        d[va] = 1.0 - normalize(Z[va]) @ root_centroid(prototypes(Z[tr], y[tr], classes)[0])
    return d


# %%
# Jarak per class-fold (dihitung sekali; dipakai kalibrasi dan evaluasi Seksi 9).
RETENTION_MIN = 0.85
ROOT_QUANTILE = 0.99
K_GRID = [1, 2, 3]
GAMMA_GRID = [1.0, 1.5, 2.0, 2.5, 3.0]
groups = train_df.dup_group.values


def prepare_fold(f):
    known, fit, probe, unk = class_fold_indices(f, labels, grouped_splits)
    centroid = root_centroid(prototypes(Z_train[fit], labels[fit], classes=known)[0])
    d_root_fit = oof_root_distances(Z_train[fit], labels[fit], groups[fit], known, seed=SEED)
    fold = {"fold": f["fold"], "known": known, "fit": fit, "probe": probe, "unk": unk,
            "probe_class": np.array([known.index(c) for c in labels[probe]]),
            "tau_root": float(np.quantile(d_root_fit, ROOT_QUANTILE)),
            "d_root_probe": 1.0 - Z_train[probe] @ centroid,
            "d_root_unk": 1.0 - Z_train[unk] @ centroid, "by_k": {}}
    for k in K_GRID:
        bank = class_prototype_bank(Z_train[fit], labels[fit], known, k, seed=SEED)
        fold["by_k"][k] = {
            "d_own": oof_own_distances(Z_train[fit], labels[fit], groups[fit], known, k, seed=SEED),
            "D_probe": bank_distances(Z_train[probe], bank),
            "D_unk": bank_distances(Z_train[unk], bank)}
    return fold


FOLDS = [prepare_fold(f) for f in class_folds]
print(f"Jarak {len(FOLDS)} class-fold siap (k = {K_GRID}).")

# %%
# Grid kalibrasi threshold leaf: k x gamma, per class-fold.
leaf_records = []
for fold in FOLDS:
    for k, dist in fold["by_k"].items():
        for gamma in GAMMA_GRID:
            tau = leaf_thresholds(dist["d_own"], labels[fold["fit"]], fold["known"], gamma)
            nearest, _, ok_probe = leaf_decision(dist["D_probe"], tau)
            _, _, ok_unk = leaf_decision(dist["D_unk"], tau)
            leaf_records.append({
                "fold": fold["fold"], "k": k, "gamma": gamma,
                "retention": float(np.mean(ok_probe & (nearest == fold["probe_class"]))),
                "mislabel": float(np.mean(ok_unk))})
leaf_rows = pd.DataFrame(leaf_records)   # per fold; dipakai juga evaluasi nested Seksi 9

# %%
# Fungsi bantu: agregasi grid lintas fold dan aturan pilih konfigurasi leaf.
def aggregate_leaf_grid(rows):
    """Rata-rata (dan std) metrik per konfigurasi (k, gamma) lintas fold."""
    return (rows.groupby(["k", "gamma"], as_index=False)
            .agg(retention=("retention", "mean"), retention_std=("retention", "std"),
                 mislabel=("mislabel", "mean"), mislabel_std=("mislabel", "std")))


def select_leaf_config(rows, retention_min=RETENTION_MIN):
    """Aturan pilih: retention >= retention_min, lalu mislabel minimum."""
    grid = aggregate_leaf_grid(rows)
    feasible = grid[grid.retention >= retention_min]
    if len(feasible):
        return feasible.sort_values(["mislabel", "retention"], ascending=[True, False]).iloc[0]
    return grid.sort_values("retention", ascending=False).iloc[0]


# %%
cal_grid = aggregate_leaf_grid(leaf_rows)
cal_grid.to_csv(TAB / "threshold_calibration_grid.csv", index=False)
best = select_leaf_config(leaf_rows)
K_FINAL, GAMMA_FINAL = int(best.k), float(best.gamma)
leaf_objective = f"mislabel minimum dengan retention >= {RETENTION_MIN}"
print(f"Terpilih: k={K_FINAL}, gamma={GAMMA_FINAL:g} -> retention {best.retention:.3f}, "
      f"mislabel {best.mislabel:.3f} ({leaf_objective})")
display(cal_grid.round(4))

# %%
# Kurva trade-off: tiap titik = satu (k, gamma), rata-rata 12 class-fold.
fig, ax = plt.subplots(figsize=(9, 6))
for k, sub in cal_grid.groupby("k"):
    ax.plot(sub.retention, sub.mislabel, "o-", label=f"k = {k} prototipe")
    for r in sub.itertuples():
        ax.annotate(f"γ={r.gamma:g}", (r.retention, r.mislabel), fontsize=7,
                    textcoords="offset points", xytext=(4, -8))
ax.scatter([best.retention], [best.mislabel], s=220, marker="*", color="red",
           edgecolor="black", zorder=5, label="Terpilih")
ax.axvline(RETENTION_MIN, color="gray", ls="--", lw=1.2, label=f"Retention {RETENTION_MIN}")
ax.set_xlabel("Known retention (probe, rata-rata 12 class-fold)")
ax.set_ylabel("Mislabeling pseudo-unknown")
ax.set_title("Trade-off: gamma makin besar = threshold makin longgar\n"
             "(lebih banyak known dikenali, lebih banyak unknown dicap spesies)")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "tradeoff_curve.png", bbox_inches="tight")
plt.show()

# %%
# Threshold final dari seluruh train (jarak out-of-fold, 5 split grouped).
d_own_full = oof_own_distances(Z_train, labels, groups, CLASSES, K_FINAL, n_splits=5, seed=SEED)
tau_leaf = leaf_thresholds(d_own_full, labels, CLASSES, GAMMA_FINAL)
np.save(ART / "class_prototype_bank.npy",
        class_prototype_bank(Z_train, labels, CLASSES, K_FINAL, seed=SEED))
P_leaf, _ = prototypes(Z_train, labels, classes=CLASSES)
np.save(ART / "class_prototypes.npy", P_leaf)   # -> centroid root
d_root_oof = oof_root_distances(Z_train, labels, groups, CLASSES, n_splits=5, seed=SEED)
tau_root = float(np.quantile(d_root_oof, ROOT_QUANTILE))
thresholds = {
    "leaf": {"k": K_FINAL, "formula": "mean+gamma*std", "gamma": GAMMA_FINAL,
             "objective": leaf_objective, "tau": dict(zip(CLASSES, map(float, tau_leaf)))},
    "root": {"quantile": ROOT_QUANTILE, "tau": tau_root},
}
print(f"tau leaf: min {tau_leaf.min():.3f}, median {np.median(tau_leaf):.3f}, "
      f"max {tau_leaf.max():.3f} | tau root {tau_root:.3f}")

# %% [markdown]
# ### Kalibrasi rute taksonomi (`k`, `alpha`)
#
# Untuk tiap class-fold, gambar pseudo-unknown dirute memakai prototipe kelas
# **known saja** di ruang rute (Seksi 6), lalu dinilai: **tepat** (label =
# nenek moyang asli kelasnya), **salah cabang**, atau **root**. Aturan pilih:
# salah cabang rata-rata <= 5%, lalu tepat tertinggi (seri: label lebih
# spesifik).

# %%
ROUTE_K_GRID = [3, 5, 7]
ROUTE_ALPHA_GRID = [0.5, 0.6, 0.7, 0.8, 0.9]
ROUTE_MAX_SALAH = 0.05

route_records = []
for fold in FOLDS:
    P_route_fit, _ = prototypes(R_train[fold["fit"]], labels[fold["fit"]], classes=fold["known"])
    sims_unk = R_train[fold["unk"]] @ P_route_fit.T
    correct = [set(ancestor_labels(TAXO, c)) for c in labels[fold["unk"]]]
    for k in ROUTE_K_GRID:
        for alpha in ROUTE_ALPHA_GRID:
            nodes, _ = route_taxonomy(TAXO, sims_unk, fold["known"], k=k, alpha=alpha)
            outcome = np.array(["root" if n == TAXO.root_id else
                                "tepat" if TAXO.nodes[n].label in ok else "salah"
                                for n, ok in zip(nodes, correct)])
            is_sub = np.array([TAXO.nodes[n].level == "subgroup" for n in nodes])
            route_records.append({"fold": fold["fold"], "k": k, "alpha": alpha,
                                  "tepat": np.mean(outcome == "tepat"),
                                  "salah_cabang": np.mean(outcome == "salah"),
                                  "root": np.mean(outcome == "root"),
                                  "tepat_subgroup": np.mean((outcome == "tepat") & is_sub)})
route_rows = pd.DataFrame(route_records)   # per fold; dipakai juga evaluasi nested Seksi 9

# %%
def select_route_config(rows):
    """Aturan pilih: salah cabang <= ROUTE_MAX_SALAH, lalu tepat maksimum."""
    grid = rows.groupby(["k", "alpha"], as_index=False).mean(numeric_only=True).drop(columns="fold")
    ok = grid[grid.salah_cabang <= ROUTE_MAX_SALAH]
    if len(ok):
        return ok.sort_values(["tepat", "tepat_subgroup"], ascending=False).iloc[0], grid
    return grid.sort_values(["salah_cabang", "tepat"], ascending=[True, False]).iloc[0], grid


route_best, route_cal = select_route_config(route_rows)
route_cal.to_csv(TAB / "route_calibration_grid.csv", index=False)
ROUTE_K, ROUTE_ALPHA = int(route_best.k), float(route_best.alpha)
thresholds["route"] = {"backbone": ROUTE_BACKBONE, "k": ROUTE_K, "alpha": ROUTE_ALPHA,
                       "objective": f"tepat maksimum dengan salah cabang <= {ROUTE_MAX_SALAH:.0%}"}
save_json(thresholds, ART / "thresholds.json")
print(f"Rute terpilih: k={ROUTE_K}, alpha={ROUTE_ALPHA:g} (tepat {route_best.tepat:.1%}, "
      f"salah cabang {route_best.salah_cabang:.1%}, root {route_best.root:.1%})")
display(route_cal.pivot(index="alpha", columns="k", values="tepat").round(3)
        .rename_axis(columns="tepat per k"))

# %% [markdown]
# ### Temuan Seksi 7
#
# Threshold leaf terpilih: **k = 3 prototipe, gamma = 1,0** (retention probe
# 0,853, mislabeling 0,074). Gamma lebih besar menaikkan retention sekaligus
# mislabeling; pada setiap gamma, k = 3 memberi retention tertinggi.
# Threshold root = kuantil 0,99 jarak OOF (0,993). Rute taksonomi: **k = 5,
# alpha = 0,8** (tepat 74,2%, salah cabang 2,8%, root 23,0%). Semua tersimpan
# di `outputs/artifacts/thresholds.json`.
