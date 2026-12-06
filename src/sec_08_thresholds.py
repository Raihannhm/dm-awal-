# %% [markdown]
# ## Seksi 8 - Adaptive Threshold Otomatis per Node
#
# Threshold tiap node diturunkan dari **jarak out-of-fold**, bukan jarak
# in-sample. Untuk tiap fold dari 5-fold grouped, prototipe/centroid dibangun
# dari bagian train fold itu, lalu jarak sampel **validasi** ke centroid node
# dihitung. Menggunakan jarak in-sample akan terlalu optimistis (sampel ikut
# membentuk prototipe) sehingga threshold terlalu ketat.
#
# Tiga formula diuji:
# - **A**: kuantil $q$ dari distribusi jarak,
# - **B**: median + beta * 1.4826 * MAD,
# - **C**: mean + gamma * std.
#
# Ditambah dua skala global `s_leaf` dan `s_int` (leaf dan node internal boleh
# punya kekencangan berbeda). Threshold dibuat **monoton** bottom-up
# (`tau_parent >= max(tau_children)`).
#
# Kalibrasi memakai 6 class-fold pseudo-unknown: known probe = validasi dari
# kelas known, pseudo-unknown = seluruh gambar kelas yang ditahan. Objektif:
# **maksimalkan HA pseudo-unknown dengan kendala known leaf retention >= 0.90**.

# %%
from sklearn.model_selection import StratifiedGroupKFold

tree = load_json(Path(CFG["ARTIFACT_DIR"]) / "tree.json")
_tree_nodes = {int(n["node_id"]): n for n in tree["nodes"]}
_full_nodes = [tree["nodes"][i] for i in range(len(tree["nodes"]))]
# lengkapi centroid full tree dari class_prototypes
_P_class = np.load(Path(CFG["ARTIFACT_DIR"]) / "class_prototypes.npy")
_cidx = {c: i for i, c in enumerate(CLASSES)}
for n in _full_nodes:
    idx = [_cidx[c] for c in n["member_classes"]]
    n["centroid"] = l2norm(_P_class[idx].mean(axis=0, keepdims=True))[0]
_root_full = int(tree["root_id"])
_n_full = len(CLASSES)

Q_GRID = [0.90, 0.925, 0.95, 0.975, 0.99]
BETA_GRID = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
GAMMA_GRID = [1.0, 1.5, 2.0, 2.5, 3.0]
SCALE_GRID = [0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15]


def node_centroids_from_protos(protos, classes, nodes):
    """Centroid tiap node = L2(rata-rata prototipe kelas anggota)."""
    idx = {c: i for i, c in enumerate(classes)}
    cents = np.zeros((len(nodes), protos.shape[1]), dtype=np.float32)
    for n in nodes:
        ids = [idx[c] for c in n["member_classes"] if c in idx]
        cents[n["node_id"]] = l2norm(protos[ids].mean(axis=0, keepdims=True))[0]
    return cents


def oof_node_distances(Z, y, groups, classes, nodes, n_inner=3):
    """Kumpulkan jarak out-of-fold tiap sampel ke centroid node anggotanya."""
    Dv = {n["node_id"]: [] for n in nodes}
    sgkf = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=SEED)
    for tr, va in sgkf.split(Z, y, groups):
        Ptr, cls_tr = prototypes(Z[tr], y[tr], classes=classes)
        C = node_centroids_from_protos(Ptr, cls_tr, nodes)
        Dva = cosine_distance_matrix(Z[va], C)
        for row, lab in zip(range(len(va)), y[va]):
            for n in nodes:
                if lab in n["member_classes"]:
                    Dv[n["node_id"]].append(float(Dva[row, n["node_id"]]))
    return {k: np.asarray(v, dtype=float) for k, v in Dv.items()}


def _base_stats(Dv, nodes):
    n_nodes = len(nodes)
    qstats = np.zeros((len(Q_GRID), n_nodes))
    med = np.zeros(n_nodes); mad = np.zeros(n_nodes)
    mean = np.zeros(n_nodes); std = np.zeros(n_nodes)
    for n in nodes:
        d = Dv[n["node_id"]]
        if d.size == 0:
            d = np.array([0.0])
        qstats[:, n["node_id"]] = [np.quantile(d, q) for q in Q_GRID]
        med[n["node_id"]] = np.median(d)
        mad[n["node_id"]] = np.median(np.abs(d - med[n["node_id"]]))
        mean[n["node_id"]] = d.mean(); std[n["node_id"]] = d.std()
    return qstats, med, mad, mean, std


def _monotonic(tau, nodes):
    # children selalu punya node_id lebih kecil dari parent
    for n in nodes:
        if n["children_ids"]:
            tau[n["node_id"]] = max(tau[n["node_id"]],
                                    max(tau[c] for c in n["children_ids"]))
    return tau


def _path_matrices(Z, nodes):
    C = np.stack([nodes[i]["centroid"] for i in range(len(nodes))])
    Dn = cosine_distance_matrix(Z, C)
    leaves = [n["node_id"] for n in nodes if n["is_leaf"]]
    H = tree_height(nodes) + 1
    P = np.full((len(Z), H), -1, dtype=int)
    Dp = np.full((len(Z), H), np.inf)
    for i in range(len(Z)):
        node = nodes[int(np.argmin(Dn[i, leaves]))]["node_id"]
        k = 0
        while node is not None:
            P[i, k] = node; Dp[i, k] = Dn[i, node]
            node = nodes[node]["parent_id"]; k += 1
    return P, Dp, nodes[leaves[0]]["parent_id"] if leaves else None


def _distance_matrix(nodes, root_id):
    n = len(nodes); ood = n
    M = np.zeros((n + 1, n + 1), dtype=np.float32)
    ids = [x["node_id"] for x in nodes]
    for a in ids:
        for b in ids:
            M[a, b] = tree_distance(nodes, a, b, root_id)
        M[a, ood] = M[ood, a] = tree_distance(nodes, a, "OOD", root_id)
    M[ood, ood] = 0
    return M


def _predict_from_path(P, Dp, tau, ood_idx):
    T = np.where(P >= 0, tau[np.clip(P, 0, None)], -np.inf)
    passing = Dp <= T
    any_pass = passing.any(axis=1)
    idx = passing.argmax(axis=1)
    rows = np.arange(len(P))
    pred = np.where(any_pass, P[rows, idx], ood_idx)
    return pred


def _eval_config(tau, Pk, Dpk, true_leaf, Pu, Dpu, ideal_idx, distM, d_max,
                 ood_idx, n_leaf):
    pk = _predict_from_path(Pk, Dpk, tau, ood_idx)
    pu = _predict_from_path(Pu, Dpu, tau, ood_idx)
    retention = float(np.mean(pk == true_leaf))
    mislabel = float(np.mean(pu < n_leaf))
    ha = float(np.mean(1.0 - distM[pu, ideal_idx] / d_max))
    return retention, mislabel, ha


print("Helper kalibrasi siap. Mulai menghitung jarak OOF per class-fold...")

# %%
# ---- Kalibrasi pada 6 class-fold ----
cal_rows = []
for f in class_folds:
    known, unk = f["known_classes"], f["unknown_classes"]
    kmask = np.isin(labels, known)
    Zk, yk = Z_train[kmask], labels[kmask]
    gk = train_df.dup_group.values[kmask]
    Pk_class, cls_k = prototypes(Zk, yk, classes=known)
    nodes_k, _ = build_class_hierarchy(Pk_class, cls_k, method=LINKAGE_FINAL)
    n_leaf_fold = len(known)
    root_k = max(n["node_id"] for n in nodes_k)
    d_max = 2 * tree_height(nodes_k) + 1
    distM = _distance_matrix(nodes_k, root_k)
    ood_idx = len(nodes_k)

    Dv = oof_node_distances(Zk, yk, gk, known, nodes_k, n_inner=3)
    qstats, med, mad, mean, std = _base_stats(Dv, nodes_k)
    leaf_mask = np.array([n["is_leaf"] for n in nodes_k])

    # known probe: validasi dari fold grouped (restricted ke kelas known)
    gsel = grouped_splits[f["fold"] % len(grouped_splits)]
    va_global = train_df.iloc[gsel["val_idx"]]
    sel = va_global.class_name.isin(known).values
    Zk_probe = Z_train[gsel["val_idx"]][sel]
    yk_probe = labels[gsel["val_idx"]][sel]
    true_leaf = np.array([n["node_id"] for n in nodes_k if n["is_leaf"]])[
        [cls_k.index(c) for c in yk_probe]]
    Pk, Dpk, _ = _path_matrices(Zk_probe, nodes_k)

    # pseudo-unknown probe: seluruh gambar kelas yang ditahan
    umask = np.isin(labels, unk)
    Zu = Z_train[umask]; yu = labels[umask]
    Pu, Dpu, _ = _path_matrices(Zu, nodes_k)
    ideal_idx = np.array([lca_ideal_node(nodes_k, cls_k, c, COARSE) for c in yu])

    def _run(formula, param, base_tau):
        out = []
        for s_leaf in SCALE_GRID:
            for s_int in SCALE_GRID:
                tau = base_tau.copy()
                tau[leaf_mask] *= s_leaf
                tau[~leaf_mask] *= s_int
                tau = _monotonic(tau, nodes_k)
                r, m, h = _eval_config(tau, Pk, Dpk, true_leaf, Pu, Dpu,
                                       ideal_idx, distM, d_max, ood_idx, n_leaf_fold)
                out.append({"fold": f["fold"], "formula": formula, "param": param,
                            "s_leaf": s_leaf, "s_int": s_int,
                            "retention": r, "mislabel": m, "HA": h})
        return out

    for qi, q in enumerate(Q_GRID):
        cal_rows += _run("A", q, qstats[qi].copy())
    for bi, beta in enumerate(BETA_GRID):
        base = med + beta * 1.4826 * mad
        cal_rows += _run("B", beta, base.astype(float))
    for gi, gamma in enumerate(GAMMA_GRID):
        base = mean + gamma * std
        cal_rows += _run("C", gamma, base.astype(float))
    print(f"  class-fold {f['fold']}: {len(known)} known / {len(unk)} unknown selesai")

cal_df = pd.DataFrame(cal_rows)
print(f"Total baris kalibrasi (per fold): {len(cal_df)}")

# %%
# Agregasi lintas fold: rata-rata & std metrik per konfigurasi.
agg = (cal_df.groupby(["formula", "param", "s_leaf", "s_int"], as_index=False)
       .agg(retention=("retention", "mean"), mislabel=("mislabel", "mean"),
            HA=("HA", "mean"), HA_std=("HA", "std"),
            retention_std=("retention", "std")))
agg.to_csv(Path(CFG["TABLE_DIR"]) / "threshold_calibration_grid.csv", index=False)

# Pilih: HA maksimum dengan retention >= 0.90; jika tidak ada, retention tertinggi.
feasible = agg[agg.retention >= 0.90]
if len(feasible):
    best = feasible.sort_values(["HA", "mislabel"], ascending=[False, True]).iloc[0]
    objective_note = "HA maksimum dengan retention >= 0.90"
else:
    best = agg.sort_values(["retention", "HA"], ascending=[False, False]).iloc[0]
    objective_note = "tidak ada konfigurasi retention >= 0.90; dipilih retention tertinggi"

FORMULA_FINAL = str(best["formula"])
PARAM_FINAL = float(best["param"])
S_LEAF_FINAL = float(best["s_leaf"])
S_INT_FINAL = float(best["s_int"])
print(f"Terpilih: formula {FORMULA_FINAL}, param {PARAM_FINAL}, "
      f"s_leaf {S_LEAF_FINAL}, s_int {S_INT_FINAL}")
print(f"Retention {best['retention']:.3f}, mislabel {best['mislabel']:.3f}, HA {best['HA']:.3f}")

# %%
# Tabel terbaik per formula.
best_per_formula = (agg.sort_values(["HA", "mislabel"], ascending=[False, True])
                    .groupby("formula", as_index=False).first())
best_per_formula.to_csv(Path(CFG["TABLE_DIR"]) / "threshold_formula_comparison.csv", index=False)
display(best_per_formula.round(4))

# %%
# ---- Threshold final pada pohon penuh memakai D_v OOF seluruh train ----
Dv_full = oof_node_distances(Z_train, labels, train_df.dup_group.values,
                             CLASSES, _full_nodes, n_inner=5)
qf, medf, madf, meanf, stdf = _base_stats(Dv_full, _full_nodes)
if FORMULA_FINAL == "A":
    base_full = qf[Q_GRID.index(PARAM_FINAL)].copy()
elif FORMULA_FINAL == "B":
    base_full = medf + PARAM_FINAL * 1.4826 * madf
else:
    base_full = meanf + PARAM_FINAL * stdf
leaf_mask_full = np.array([n["is_leaf"] for n in _full_nodes])
tau_full = base_full.astype(float)
tau_full[leaf_mask_full] *= S_LEAF_FINAL
tau_full[~leaf_mask_full] *= S_INT_FINAL
tau_full = _monotonic(tau_full, _full_nodes)

node_thresholds = {
    "formula": FORMULA_FINAL,
    "params": {"q": PARAM_FINAL if FORMULA_FINAL == "A" else None,
               "beta": PARAM_FINAL if FORMULA_FINAL == "B" else None,
               "gamma": PARAM_FINAL if FORMULA_FINAL == "C" else None,
               "s_leaf": S_LEAF_FINAL, "s_int": S_INT_FINAL,
               "objective": objective_note},
    "thresholds": {str(n["node_id"]): float(tau_full[n["node_id"]]) for n in _full_nodes},
}
save_json(node_thresholds, Path(CFG["ARTIFACT_DIR"]) / "node_thresholds.json")
CFG["THRESHOLD_FINAL"] = node_thresholds["params"]
print(f"node_thresholds.json tersimpan ({len(_full_nodes)} node).")

# %%
# ---- Kurva trade-off retention vs mislabeling ----
fig, ax = plt.subplots(figsize=(9, 6))
colors = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c"}
for form, sub in agg.groupby("formula"):
    ax.scatter(sub.retention, sub.mislabel, s=10, alpha=0.35,
               color=colors[form], label=f"Formula {form}")
ax.scatter([best["retention"]], [best["mislabel"]], s=220, marker="*",
           color="red", edgecolor="black", zorder=5,
           label=f"Terpilih ({FORMULA_FINAL})")
ax.axvline(0.90, color="gray", ls="--", lw=1.2, label="Retention 0.90")
ax.set_xlabel("Known leaf retention (rata-rata 6 class-fold)")
ax.set_ylabel("Mislabeling rate pseudo-unknown")
ax.set_title("Trade-off Retention vs Mislabeling untuk 3 Formula Threshold")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(Path(CFG["FIG_DIR"]) / "tradeoff_curve.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Temuan Seksi 8
#
# Kalibrasi memilih konfigurasi threshold yang memaksimalkan HA pseudo-unknown
# selama known leaf retention tetap tinggi. Threshold final dihitung dari
# distribusi jarak out-of-fold seluruh train pada pohon penuh, lalu diskalakan
# terpisah untuk leaf dan node internal serta dibuat monoton dari daun ke akar.
# Ini memastikan scope widening selalu boleh melebar, tidak pernah menyempit.

# %%
display(Markdown(
    f"**Temuan.** Formula terpilih **{FORMULA_FINAL}** (param {PARAM_FINAL:g}, "
    f"s_leaf {S_LEAF_FINAL:g}, s_int {S_INT_FINAL:g}) dengan retention "
    f"**{best['retention']:.3f}** dan mislabeling **{best['mislabel']:.3f}**, "
    f"HA pseudo-unknown **{best['HA']:.3f}** ({objective_note}). "
    f"Threshold final monoton untuk seluruh {len(_full_nodes)} node dan tersimpan di "
    f"`outputs/artifacts/node_thresholds.json`."
))
