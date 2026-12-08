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
# Kalibrasi memakai 12 class-fold pseudo-unknown: known probe = validasi dari
# kelas known, pseudo-unknown = seluruh gambar kelas yang ditahan. Objektif:
# **maksimalkan HA pseudo-unknown dengan kendala known leaf retention >= 0.90**.
#
# Dari threshold ini, metode final hanya memakai **threshold leaf** (spesies
# dikenal atau bukan) dan **threshold root** (hewan atau bukan). Penentuan
# kelompok untuk gambar yang naik memakai **rute taksonomi**, yang parameternya
# (`k`, `alpha`) dikalibrasi di bagian akhir seksi ini.

# %%
from sklearn.model_selection import StratifiedGroupKFold

from hosr.features import class_prototype_bank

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
K_GRID = [1, 2, 3]


def _leaf_bank_distances(Z, nodes, classes, bank):
    """Matriks jarak ke leaf memakai min atas k prototipe tiap kelas."""
    cidx = {c: i for i, c in enumerate(classes)}
    dim = bank.shape[-1]
    flat = l2norm(bank.reshape(-1, dim))
    out = {}
    for n in nodes:
        if not n["is_leaf"]:
            continue
        ci = cidx.get(n["class_name"])
        if ci is None:
            continue
        cols = flat[ci * bank.shape[1]:(ci + 1) * bank.shape[1]]
        out[n["node_id"]] = cosine_distance_matrix(Z, cols).min(axis=1)
    return out


def node_centroids_from_protos(protos, classes, nodes):
    """Centroid tiap node = L2(rata-rata prototipe kelas anggota)."""
    idx = {c: i for i, c in enumerate(classes)}
    cents = np.zeros((len(nodes), protos.shape[1]), dtype=np.float32)
    for n in nodes:
        ids = [idx[c] for c in n["member_classes"] if c in idx]
        cents[n["node_id"]] = l2norm(protos[ids].mean(axis=0, keepdims=True))[0]
    return cents


def oof_node_distances(Z, y, groups, classes, nodes, n_inner=3, k=1):
    """Kumpulkan jarak out-of-fold positif (kelas anggota) dan negatif.

    Positif dipakai untuk statistik threshold; negatif dipakai sebagai batas
    atas agar node tidak menerima hampir semua sampel (tau terlalu jenuh).
    Untuk leaf, jarak = min ke k prototipe kelas (k=1 berarti centroid biasa).
    """
    Dv = {n["node_id"]: [] for n in nodes}
    Dneg = {n["node_id"]: [] for n in nodes}
    leaves = [n for n in nodes if n["is_leaf"]]
    sgkf = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=SEED)
    for tr, va in sgkf.split(Z, y, groups):
        Ptr, cls_tr = prototypes(Z[tr], y[tr], classes=classes)
        C = node_centroids_from_protos(Ptr, cls_tr, nodes)
        Dva = cosine_distance_matrix(Z[va], C)
        if k > 1:
            bank = class_prototype_bank(Z[tr], y[tr], classes, k, seed=SEED)
            leaf_d = _leaf_bank_distances(Z[va], leaves, classes, bank)
            for nid, d in leaf_d.items():
                Dva[:, nid] = d
        for row, lab in zip(range(len(va)), y[va]):
            for n in nodes:
                d = float(Dva[row, n["node_id"]])
                if lab in n["member_classes"]:
                    Dv[n["node_id"]].append(d)
                else:
                    Dneg[n["node_id"]].append(d)
    pos = {k: np.asarray(v, dtype=float) for k, v in Dv.items()}
    neg = {k: np.asarray(v, dtype=float) for k, v in Dneg.items()}
    return pos, neg


def _upper_bounds(Dneg, nodes, q=0.99):
    """Batas atas tau_v = kuantil q jarak sampel BUKAN anggota v."""
    caps = np.full(len(nodes), np.inf)
    for n in nodes:
        d = Dneg[n["node_id"]]
        if d.size:
            caps[n["node_id"]] = float(np.quantile(d, q))
    return caps


def _apply_cap(tau, caps, nodes):
    """Terapkan batas atas, lalu jaga monotonisitas dengan menurunkan anak.

    Jika batas atas sebuah induk lebih kecil daripada tau anak, tau anak
    diturunkan mengikuti induk (top-down). Dengan begitu batas atas tetap
    dihormati dan invariant `parent >= child` selalu benar.
    """
    tau = _monotonic(tau.copy(), nodes)          # rapikan dulu dari daun ke akar
    tau = np.minimum(tau, caps)                  # batas atas per node
    for n in sorted(nodes, key=lambda x: x["depth"]):
        p = n.get("parent_id")
        if p is not None:
            tau[n["node_id"]] = min(tau[n["node_id"]], tau[p])
    return tau


def _monotonic_violations(tau, nodes):
    bad = []
    for n in nodes:
        for c in n["children_ids"]:
            if tau[n["node_id"]] + 1e-9 < tau[c]:
                bad.append((n["node_id"], c))
    return bad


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


def _path_matrices(Z, nodes, leaf_bank=None):
    C = np.stack([nodes[i]["centroid"] for i in range(len(nodes))])
    Dn = cosine_distance_matrix(Z, C)
    if leaf_bank is not None:
        classes_b, bank = leaf_bank
        leaf_d = _leaf_bank_distances(
            Z, [n for n in nodes if n["is_leaf"]], classes_b, bank)
        for nid, d in leaf_d.items():
            Dn[:, nid] = d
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
# ---- Kalibrasi pada 12 class-fold berulang ----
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
    leaf_mask = np.array([n["is_leaf"] for n in nodes_k])

    # known probe: validasi dari fold grouped (restricted ke kelas known)
    gsel = grouped_splits[f["fold"] % len(grouped_splits)]
    va_global = train_df.iloc[gsel["val_idx"]]
    sel = va_global.class_name.isin(known).values
    Zk_probe = Z_train[gsel["val_idx"]][sel]
    yk_probe = labels[gsel["val_idx"]][sel]
    true_leaf = np.array([n["node_id"] for n in nodes_k if n["is_leaf"]])[
        [cls_k.index(c) for c in yk_probe]]

    # pseudo-unknown probe: seluruh gambar kelas yang ditahan
    umask = np.isin(labels, unk)
    Zu = Z_train[umask]; yu = labels[umask]
    ideal_idx = np.array([lca_ideal_node(nodes_k, cls_k, c, COARSE) for c in yu])

    for kk in K_GRID:
        Dv, Dv_neg = oof_node_distances(Zk, yk, gk, known, nodes_k,
                                        n_inner=3, k=kk)
        caps_k = _upper_bounds(Dv_neg, nodes_k)
        qstats, med, mad, mean, std = _base_stats(Dv, nodes_k)
        bank_k = class_prototype_bank(Zk, yk, known, kk, seed=SEED)
        Pk, Dpk, _ = _path_matrices(Zk_probe, nodes_k, (known, bank_k))
        Pu, Dpu, _ = _path_matrices(Zu, nodes_k, (known, bank_k))

        def _run(formula, param, base_tau):
            out = []
            for s_leaf in SCALE_GRID:
                for s_int in SCALE_GRID:
                    tau = base_tau.copy()
                    tau[leaf_mask] *= s_leaf
                    tau[~leaf_mask] *= s_int
                    tau = _apply_cap(tau, caps_k, nodes_k)
                    r, m, h = _eval_config(tau, Pk, Dpk, true_leaf, Pu, Dpu,
                                           ideal_idx, distM, d_max, ood_idx,
                                           n_leaf_fold)
                    out.append({"fold": f["fold"], "formula": formula, "param": param,
                                "k": kk, "s_leaf": s_leaf, "s_int": s_int,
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
agg = (cal_df.groupby(["k", "formula", "param", "s_leaf", "s_int"], as_index=False)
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
K_FINAL = int(best["k"])
S_LEAF_FINAL = float(best["s_leaf"])
S_INT_FINAL = float(best["s_int"])
print(f"Terpilih: formula {FORMULA_FINAL}, param {PARAM_FINAL}, k {K_FINAL}, "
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
Dv_full, Dv_neg_full = oof_node_distances(
    Z_train, labels, train_df.dup_group.values, CLASSES, _full_nodes, n_inner=5,
    k=K_FINAL)
caps_full = _upper_bounds(Dv_neg_full, _full_nodes)
bank_full = class_prototype_bank(Z_train, labels, CLASSES, K_FINAL, seed=SEED)
np.save(Path(CFG["ARTIFACT_DIR"]) / "class_prototype_bank.npy", bank_full)
qf, medf, madf, meanf, stdf = _base_stats(Dv_full, _full_nodes)
if FORMULA_FINAL == "A":
    base_full = qf[Q_GRID.index(PARAM_FINAL)].copy()
elif FORMULA_FINAL == "B":
    base_full = medf + PARAM_FINAL * 1.4826 * madf
else:
    base_full = meanf + PARAM_FINAL * stdf
leaf_mask_full = np.array([n["is_leaf"] for n in _full_nodes])
_tau_scaled = base_full.astype(float)
_tau_scaled[leaf_mask_full] *= S_LEAF_FINAL
_tau_scaled[~leaf_mask_full] *= S_INT_FINAL
tau_before_cap = _monotonic(_tau_scaled.copy(), _full_nodes)
tau_full = _apply_cap(_tau_scaled, caps_full, _full_nodes)
_viol = _monotonic_violations(tau_full, _full_nodes)
_capped = int(np.sum(tau_full < tau_before_cap - 1e-12))

# Tabel tau node aktif sebelum vs sesudah batas atas.
_tau_rows = []
for _nid, _info in auto.items():
    if not _info.get("active"):
        continue
    _tau_rows.append({
        "node_id": int(_nid), "label": _info.get("label"),
        "tau_sebelum": float(tau_before_cap[_nid]),
        "tau_sesudah": float(tau_full[_nid]),
        "kena_batas": bool(tau_full[_nid] < tau_before_cap[_nid] - 1e-12),
    })
print(f"Node yang kena batas atas tau: {_capped}; "
      f"pelanggaran monotonisitas setelah batas: {len(_viol)}")
display(pd.DataFrame(_tau_rows).round(4))
if _viol:
    with open(Path(CFG["OUT_DIR"]) / "ISSUES.md", "a", encoding="utf-8") as _f:
        _f.write(f"\n- Batas atas tau diutamakan atas monotonisitas pada "
                 f"{len(_viol)} pasangan parent-child: {_viol[:8]}\n")

node_thresholds = {
    "formula": FORMULA_FINAL,
    "params": {"q": PARAM_FINAL if FORMULA_FINAL == "A" else None,
               "beta": PARAM_FINAL if FORMULA_FINAL == "B" else None,
               "gamma": PARAM_FINAL if FORMULA_FINAL == "C" else None,
               "k": K_FINAL,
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
ax.set_xlabel("Known leaf retention (rata-rata 12 class-fold)")
ax.set_ylabel("Mislabeling rate pseudo-unknown")
ax.set_title("Trade-off Retention vs Mislabeling untuk 3 Formula Threshold")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(Path(CFG["FIG_DIR"]) / "tradeoff_curve.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Kalibrasi rute taksonomi (`k`, `alpha`)
#
# Untuk tiap class-fold, seluruh gambar kelas yang ditahan dirute memakai
# prototipe **kelas known saja** (ruang rute dari Seksi 5). Hasilnya dinilai:
# **tepat** (label = nenek moyang asli kelas itu), **salah cabang**, atau
# **root**. Aturan pilih: salah cabang rata-rata <= 5%, lalu tepat tertinggi;
# bila seri, pilih yang labelnya lebih spesifik. Tidak ada data test/GT yang
# dipakai.

# %%
ROUTE_K_GRID = [3, 5, 7]
ROUTE_ALPHA_GRID = [0.5, 0.6, 0.7, 0.8, 0.9]
ROUTE_MAX_SALAH = 0.05
_P_route_cls = {}
_rc_rows = []
for f in class_folds:
    known, unk = f["known_classes"], f["unknown_classes"]
    Pk_r, _ = prototypes(R_train[np.isin(labels, known)], labels[np.isin(labels, known)],
                         classes=known)
    umask = np.isin(labels, unk)
    S_u = R_train[umask] @ Pk_r.T
    yu = labels[umask]
    benar = [set(TAXO.ancestor_labels(c)) for c in yu]
    for kk in ROUTE_K_GRID:
        for al in ROUTE_ALPHA_GRID:
            nodes_r, _ = TAXO.route(S_u, known, k=kk, alpha=al)
            hasil = np.array(["root" if nid == TAXO.root_id else
                              ("tepat" if TAXO.nodes[nid].label in b else "salah")
                              for nid, b in zip(nodes_r, benar)])
            sub = np.array([TAXO.nodes[nid].level == "subgroup" for nid in nodes_r])
            _rc_rows.append({"fold": f["fold"], "k": kk, "alpha": al,
                             "tepat": float(np.mean(hasil == "tepat")),
                             "salah_cabang": float(np.mean(hasil == "salah")),
                             "root": float(np.mean(hasil == "root")),
                             "tepat_subgroup": float(np.mean((hasil == "tepat") & sub))})
route_cal = (pd.DataFrame(_rc_rows).groupby(["k", "alpha"], as_index=False)
             .mean(numeric_only=True).drop(columns="fold"))
route_cal.to_csv(Path(CFG["TABLE_DIR"]) / "route_calibration_grid.csv", index=False)
_feas = route_cal[route_cal.salah_cabang <= ROUTE_MAX_SALAH]
if len(_feas):
    _rbest = _feas.sort_values(["tepat", "tepat_subgroup"], ascending=False).iloc[0]
    route_note = f"tepat maksimum dengan salah cabang <= {ROUTE_MAX_SALAH:.0%}"
else:
    _rbest = route_cal.sort_values(["salah_cabang", "tepat"], ascending=[True, False]).iloc[0]
    route_note = "tidak ada konfigurasi memenuhi batas salah cabang; dipilih salah cabang terkecil"
ROUTE_K = int(_rbest["k"])
ROUTE_ALPHA = float(_rbest["alpha"])
node_thresholds["route"] = {"backbone": ROUTE_BACKBONE, "k": ROUTE_K, "alpha": ROUTE_ALPHA,
                            "objective": route_note}
save_json(node_thresholds, Path(CFG["ARTIFACT_DIR"]) / "node_thresholds.json")
CFG["ROUTE_FINAL"] = node_thresholds["route"]
print(f"Rute terpilih: k={ROUTE_K}, alpha={ROUTE_ALPHA} ({route_note})")
display(route_cal.pivot(index="alpha", columns="k", values="tepat").round(3)
        .rename_axis(columns="tepat per k"))
display(route_cal.pivot(index="alpha", columns="k", values="salah_cabang").round(3)
        .rename_axis(columns="salah cabang per k"))

# %% [markdown]
# ### Temuan Seksi 8
#
# Threshold leaf dan root dihitung dari jarak out-of-fold dan dikalibrasi agar
# known leaf retention tetap tinggi. Parameter rute taksonomi dipilih terpisah
# dengan batas salah cabang, sehingga gambar unknown lebih memilih naik ke
# kategori umum yang benar daripada masuk ke kelompok yang salah.

# %%
display(Markdown(
    f"**Temuan.** Formula threshold terpilih **{FORMULA_FINAL}** (param {PARAM_FINAL:g}, "
    f"k-prototipe {K_FINAL}, s_leaf {S_LEAF_FINAL:g}, s_int {S_INT_FINAL:g}) dengan retention "
    f"**{best['retention']:.3f}** dan mislabeling **{best['mislabel']:.3f}** ({objective_note}). "
    f"Rute taksonomi: **k={ROUTE_K}, alpha={ROUTE_ALPHA:g}** "
    f"(tepat {_rbest['tepat']:.1%}, salah cabang {_rbest['salah_cabang']:.1%}, "
    f"root {_rbest['root']:.1%} pada pseudo-unknown; {route_note}). "
    f"Semua tersimpan di `outputs/artifacts/node_thresholds.json`."
))
