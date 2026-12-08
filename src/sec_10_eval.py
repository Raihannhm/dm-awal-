# %% [markdown]
# ## Seksi 10 - Evaluasi Komprehensif (Tabel A-E, C2, C3)
#
# Evaluasi dipisahkan menurut sumber data dan status klaimnya:
#
# - **Tabel A** closed-set (5-fold grouped, val berlabel) - hasil sah.
# - **Tabel B** anti-mislabeling (12 class-fold pseudo-unknown) - proxy.
# - **Tabel C** ke mana pseudo-unknown mendarat (metode final vs pohon
#   clustering lama), **C2** per kelas yang ditahan, **C3** seberapa spesifik
#   label yang tepat - proxy.
# - **Tabel D** out-of-domain (probe sintetis non-hewan) - diagnostik.
# - **Tabel E** observasi test tanpa label (bukan akurasi) + sensitivitas.
#
# Penilaian pseudo-unknown memakai pohon taksonomi: **tepat** = label keluaran
# adalah nenek moyang asli kelas itu; **salah cabang** = label kelompok lain;
# **terlalu umum** = naik sampai Hewan; **mislabel** = dipaksa jadi spesies lain;
# **ood** = ditolak sebagai Non-Hewan. HA dihitung pada pohon taksonomi:
# `1 - jarak(prediksi, node ideal) / jarak maksimum`, dengan node ideal = node
# taksonomi terdalam yang memuat kerabat known kelas tersebut.
#
# Semua angka berasal dari keluaran yang benar-benar dijalankan notebook ini.

# %%
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from hosr.features import cosine_distance_matrix, l2norm, prototypes
from hosr.taxonomy import judge_unknown
from hosr.tree import lca_ideal_node, tree_height as _tree_h

SPACE_BB = RUNTIME["space"]["backbone"]

# Evaluasi ulang probe pada konfigurasi threshold final, per class-fold.
def _tau_from_Dv(Dv, nodes, caps=None):
    qs, med, mad, mean, std = _base_stats(Dv, nodes)
    if FORMULA_FINAL == "A":
        base = qs[Q_GRID.index(PARAM_FINAL)].copy()
    elif FORMULA_FINAL == "B":
        base = (med + PARAM_FINAL * 1.4826 * mad).astype(float)
    else:
        base = (mean + PARAM_FINAL * std).astype(float)
    leafmask = np.array([n["is_leaf"] for n in nodes])
    tau = base.astype(float)
    tau[leafmask] *= S_LEAF_FINAL
    tau[~leafmask] *= S_INT_FINAL
    if caps is not None:
        return _apply_cap(tau, caps, nodes)
    return _monotonic(tau, nodes)


def _probe_pack(Z, nodes, true_leaf=None, ideal=None, leaf_bank=None):
    C = np.stack([nodes[i]["centroid"] for i in range(len(nodes))])
    Dn = cosine_distance_matrix(Z, C)
    if leaf_bank is not None:
        classes_b, bank = leaf_bank
        leaf_d = _leaf_bank_distances(
            Z, [n for n in nodes if n["is_leaf"]], classes_b, bank)
        for nid, d in leaf_d.items():
            Dn[:, nid] = d
    leaves = [n["node_id"] for n in nodes if n["is_leaf"]]
    Dl = Dn[:, leaves]
    d1 = Dl.min(axis=1)
    d2 = np.sort(Dl, axis=1)[:, 1] if Dl.shape[1] > 1 else np.ones(len(Z))
    P, Dp, _ = _path_matrices(Z, nodes, leaf_bank)
    return {"P": P, "Dp": Dp, "d1": d1, "d2": d2,
            "true_leaf": true_leaf, "ideal": ideal, "Dn": Dn}


def _pred_margin(pack, tau, ood_idx, margin=None):
    P, Dp = pack["P"], pack["Dp"]
    T = np.where(P >= 0, tau[np.clip(P, 0, None)], -np.inf)
    passing = Dp <= T
    if margin is not None:
        passing[:, 0] &= (pack["d2"] - pack["d1"] >= margin)
    any_pass = passing.any(axis=1)
    idx = passing.argmax(axis=1)
    rows = np.arange(len(P))
    return np.where(any_pass, P[rows, idx], ood_idx)


TAX_DMAX = 2 * TAXO.height


def _final_levels(pack, tau, root_k, cls_k, R_probe, Pk_r, known):
    """Metode final pada probe: leaf & OOD dari threshold, sisanya rute taksonomi."""
    P0 = pack["P"][:, 0]
    leaf_ok = pack["Dp"][:, 0] <= tau[P0]
    ood = ~leaf_ok & (pack["Dn"][:, root_k] > tau[root_k])
    node = np.full(len(P0), TAXO.root_id)
    share = np.full(len(P0), np.nan)
    need = ~leaf_ok & ~ood
    if need.any():
        node[need], share[need] = TAXO.route(R_probe[need] @ Pk_r.T, known,
                                             k=ROUTE_K, alpha=ROUTE_ALPHA)
    lv, lab, tnode = [], [], []
    for p, lk, oo, n in zip(P0, leaf_ok, ood, node):
        if lk:
            lv.append("leaf"); lab.append(cls_k[int(p)]); tnode.append(TAXO.leaf_of[cls_k[int(p)]])
        elif oo:
            lv.append("out_of_domain"); lab.append(TAXO.out_label); tnode.append("OOD")
        else:
            lv.append("root" if n == TAXO.root_id else "sub_cluster")
            lab.append(TAXO.nodes[int(n)].label); tnode.append(int(n))
    return np.array(lv), lab, tnode, share


fold_eval = []
pu_records = []
kv_records = []
for f in class_folds:
    known, unk = f["known_classes"], f["unknown_classes"]
    kmask = np.isin(labels, known)
    Zk, yk = Z_train[kmask], labels[kmask]
    Pk_class, cls_k = prototypes(Zk, yk, classes=known)
    nodes_k, _ = build_class_hierarchy(Pk_class, cls_k, method=LINKAGE_FINAL)
    root_k = max(n["node_id"] for n in nodes_k)
    n_leaf = len(known)
    ood_idx = len(nodes_k)
    d_max = 2 * _tree_h(nodes_k) + 1
    distM = _distance_matrix(nodes_k, root_k)
    Dv, Dv_neg = oof_node_distances(Zk, yk, train_df.dup_group.values[kmask],
                                    known, nodes_k, n_inner=3, k=K_FINAL)
    caps = _upper_bounds(Dv_neg, nodes_k)
    tau = _tau_from_Dv(Dv, nodes_k, caps)
    bank_k = class_prototype_bank(Zk, yk, known, K_FINAL, seed=SEED)
    leaf_ids = [n["node_id"] for n in nodes_k if n["is_leaf"]]

    gsel = grouped_splits[f["fold"] % len(grouped_splits)]
    va = train_df.iloc[gsel["val_idx"]]
    sel = va.class_name.isin(known).values
    Zk_probe = Z_train[gsel["val_idx"]][sel]
    yk_probe = labels[gsel["val_idx"]][sel]
    true_leaf = np.array(leaf_ids)[[cls_k.index(c) for c in yk_probe]]
    pack_k = _probe_pack(Zk_probe, nodes_k, true_leaf=true_leaf,
                         leaf_bank=(known, bank_k))

    umask = np.isin(labels, unk)
    Zu, yu = Z_train[umask], labels[umask]
    ideal = np.array([lca_ideal_node(nodes_k, cls_k, c, COARSE) for c in yu])
    pack_u = _probe_pack(Zu, nodes_k, ideal=ideal, leaf_bank=(known, bank_k))

    pred_k = _pred_margin(pack_k, tau, ood_idx)
    pred_u = _pred_margin(pack_u, tau, ood_idx)

    # Metode final (rute taksonomi) pada probe yang sama.
    Pk_r, _ = prototypes(R_train[kmask], yk, classes=known)
    R_kprobe = R_train[gsel["val_idx"]][sel]
    lv_k, lab_k, tn_k, sh_k = _final_levels(pack_k, tau, root_k, cls_k, R_kprobe, Pk_r, known)
    lv_u, lab_u, tn_u, sh_u = _final_levels(pack_u, tau, root_k, cls_k, R_train[umask], Pk_r,
                                            known)
    ideal_tax_u = [TAXO.ideal_node(TAXO.ancestor_labels(c), known) for c in yu]
    ha_tax_u = np.array([1.0 - TAXO.distance(t, i) / TAX_DMAX
                         for t, i in zip(tn_u, ideal_tax_u)])
    fold_eval.append({
        "fold": f["fold"], "known": known, "unk": unk, "nodes": nodes_k,
        "cls_k": cls_k, "root": root_k, "n_leaf": n_leaf, "ood_idx": ood_idx,
        "tau": tau, "distM": distM, "d_max": d_max,
        "pack_k": pack_k, "pack_u": pack_u, "pred_k": pred_k, "pred_u": pred_u,
        "yu": yu, "lv_k": lv_k, "lv_u": lv_u, "share_k": sh_k, "share_u": sh_u,
        "ha_tax_u": ha_tax_u,
    })
    # catatan per gambar untuk visualisasi & C2
    for i in range(len(yk_probe)):
        kv_records.append({"fold": f["fold"], "image_id": va.image_id.values[sel][i],
                           "true_class": yk_probe[i], "pred": int(pred_k[i])})
    for i in range(len(yu)):
        p = int(pred_u[i])
        if p < n_leaf:
            level = "mislabel"; name = cls_k[p]
        elif p == ood_idx:
            level = "ood"; name = "Non-Hewan"
        elif p == root_k:
            level = "terlalu_umum"; name = "Hewan"
        else:
            # "tepat" ketat: node harus murni (purity coarse_group >= 0.9) DAN
            # coarse_group dominannya sama dengan coarse_group kelas unknown.
            # Node campuran yang kebetulan memuat kerabat dianggap salah_cabang.
            _cg = [COARSE.get(c) for c in nodes_k[p]["member_classes"]
                   if COARSE.get(c) is not None]
            _vc = pd.Series(_cg).value_counts()
            _purity = float(_vc.iloc[0] / len(_cg)) if len(_cg) else 0.0
            _dominant = str(_vc.index[0]) if len(_vc) else f"#{p}"
            exact = (_purity >= 0.90 and _dominant == COARSE.get(yu[i]))
            level = "tepat" if exact else "salah_cabang"
            name = _dominant
        _lvl_map = {"leaf": "leaf", "sub_cluster": "sub_cluster", "root": "root",
                    "out_of_domain": "out_of_domain"}
        new_out = judge_unknown(_lvl_map[lv_u[i]], lab_u[i], TAXO.ancestor_labels(yu[i]))
        tn = tn_u[i]
        pu_records.append({"fold": f["fold"], "image_id": train_df[umask].image_id.values[i],
                           "true_class": yu[i], "coarse_group": COARSE.get(yu[i]),
                           "level": new_out, "prediction": lab_u[i],
                           "tingkat": (TAXO.nodes[tn].level if tn != "OOD" else "ood"),
                           "route_share": float(sh_u[i]), "HA": float(ha_tax_u[i]),
                           "level_lama": level, "prediction_lama": name,
                           "d1": float(pack_u["d1"][i]), "d2": float(pack_u["d2"][i]),
                           "tau_leaf": float(tau[int(pack_u["P"][i, 0])])})

print(f"Evaluasi probe selesai untuk {len(fold_eval)} class-fold.")

# %%
# ---------- Tabel A: closed-set (5-fold grouped) + leaf retention ----------
accs, f1s = [], []
for s in grouped_splits:
    P, cls = prototypes(Z_train[s["train_idx"]], labels[s["train_idx"]])
    pred = np.array(cls)[np.argmin(cosine_distance_matrix(Z_train[s["val_idx"]], P), axis=1)]
    gt = labels[s["val_idx"]]
    accs.append(accuracy_score(gt, pred))
    f1s.append(f1_score(gt, pred, average="macro", zero_division=0))

# leaf retention dari probe known class-fold (setiap kelas known di 5 fold)
correct = {}; total = {}
for fe in fold_eval:
    pk = fe["pred_k"]; tl = fe["pack_k"]["true_leaf"]
    for tp, pp in zip(tl, pk):
        c = fe["cls_k"][int(tp)]
        total[c] = total.get(c, 0) + 1
        correct[c] = correct.get(c, 0) + int(pp == tp)
sample_retention = sum(correct.values()) / sum(total.values())
class_ret = {c: correct[c] / total[c] for c in total}
LRR = float(np.mean([v >= 0.90 for v in class_ret.values()]))

table_A = pd.DataFrame([{
    "metrik": "Closed-set accuracy (5-fold)", "nilai": float(np.mean(accs)),
    "std": float(np.std(accs)), "status": "hasil sah"},
    {"metrik": "Closed-set macro-F1 (5-fold)", "nilai": float(np.mean(f1s)),
     "std": float(np.std(f1s)), "status": "hasil sah"},
    {"metrik": "Leaf retention sample-level", "nilai": float(sample_retention),
     "std": float(np.std([np.mean(fe["pred_k"] == fe["pack_k"]["true_leaf"])
                          for fe in fold_eval])), "status": "proxy class-fold"},
    {"metrik": "Leaf Retention Rate (class, >=0.90)", "nilai": LRR,
     "std": np.nan, "status": "proxy class-fold"},
])
table_A.to_csv(Path(CFG["TABLE_DIR"]) / "table_A_closed_set.csv", index=False)
display(table_A.round(4))

# %%
# ---------- Tabel B: anti-mislabeling (proxy) ----------
B_rows = []
for fe in fold_eval:
    pk, pu = fe["pred_k"], fe["pred_u"]
    ret = float(np.mean(pk == fe["pack_k"]["true_leaf"]))
    mis = float(np.mean(pu < fe["n_leaf"]))
    ha_lama = float(np.mean(1.0 - fe["distM"][pu, fe["pack_u"]["ideal"]] / fe["d_max"]))
    ha = float(np.mean(fe["ha_tax_u"]))
    dk = fe["pack_k"]["d1"]; du = fe["pack_u"]["d1"]
    y = np.r_[np.zeros(len(dk)), np.ones(len(du))]
    auc = roc_auc_score(y, np.r_[dk, du])
    tau_leaf_dist = np.quantile(du, 0.05)
    fpr = float(np.mean(dk > tau_leaf_dist))
    B_rows.append({"fold": fe["fold"], "retention": ret, "mislabeling": mis,
                   "HA": ha, "HA_pohon_lama": ha_lama, "AUROC": auc, "FPR95": fpr})
B = pd.DataFrame(B_rows)
table_B = pd.DataFrame([{
    "metrik": m, "mean": B[m].mean(), "std": B[m].std(), "status": "proxy kelas-fold"
} for m in ["retention", "mislabeling", "HA", "HA_pohon_lama", "AUROC", "FPR95"]])
table_B.to_csv(Path(CFG["TABLE_DIR"]) / "table_B_anti_mislabeling.csv", index=False)
display(table_B.round(4))

# %%
# ---------- Tabel C: ke mana pseudo-unknown mendarat (final vs lama) ----------
pu_df = pd.DataFrame(pu_records)
_OUT = ["tepat", "salah_cabang", "terlalu_umum", "mislabel", "ood"]
_counts = pu_df.level.value_counts()
_counts_lama = pu_df.level_lama.value_counts()
C = pd.DataFrame([{"hasil": k, "jumlah": int(_counts.get(k, 0)),
                   "proporsi": float(_counts.get(k, 0) / len(pu_df)),
                   "proporsi_pohon_lama": float(_counts_lama.get(k, 0) / len(pu_df)),
                   "status": "proxy"} for k in _OUT])
C.to_csv(Path(CFG["TABLE_DIR"]) / "table_C_scope_widening.csv", index=False)
display(C.round(4))

# C3: label yang tepat itu setingkat apa? (makin spesifik makin informatif)
_tp = pu_df[pu_df.level == "tepat"]
C3 = pd.DataFrame([{"tingkat": t, "proporsi_dari_semua_unknown":
                    float((_tp.tingkat == t).sum() / len(pu_df))}
                   for t in ["subgroup", "coarse_group", "vertebrate_status"]])
C3.to_csv(Path(CFG["TABLE_DIR"]) / "table_C3_specificity.csv", index=False)
display(C3.round(4))

# C2: untuk tiap kelas yang ditahan, hasil modal (level, label node)
_c2_rows = []
for c, sub in pu_df.groupby("true_class"):
    modal = sub.groupby(["level", "prediction"]).size().sort_values(ascending=False)
    (lvl, name), cnt = modal.index[0], int(modal.iloc[0])
    _c2_rows.append({"held_out_class": c, "coarse_group": sub.coarse_group.iloc[0],
                     "n": len(sub), "modal_level": lvl, "modal_prediction": name,
                     "proportion": cnt / len(sub)})
C2 = pd.DataFrame(_c2_rows).sort_values("proportion", ascending=False)
C2.to_csv(Path(CFG["TABLE_DIR"]) / "table_C2_per_class_landing.csv", index=False)
display(C2.head(12).round(3))

# %%
# ---------- Tabel D: OOD sanity dengan probe sintetis ----------
# CIFAR-10 tidak tersedia lokal; sebagai pengganti resmi dipakai 300 gambar
# non-hewan sintetis: noise Gaussian, gradien/tekstur acak, dan blok warna.
from PIL import Image
from extract_features import encode_paths, load_model

_ood_dir = Path(CFG["CACHE_DIR"]) / "ood_synthetic"
_ood_dir.mkdir(parents=True, exist_ok=True)
_paths, _kinds = [], []
_rng = np.random.default_rng(SEED)
for i in range(100):
    arr = np.clip(_rng.normal(127, 60, (224, 224, 3)), 0, 255).astype(np.uint8)
    p = _ood_dir / f"noise_{i:03d}.png"; Image.fromarray(arr).save(p)
    _paths.append(p); _kinds.append("noise")
for i in range(100):
    gy, gx = np.mgrid[0:224, 0:224].astype(np.float32)
    ang = _rng.uniform(0, 2 * np.pi)
    base = 127 + 80 * np.sin(0.03 * gx * np.cos(ang) + 0.03 * gy * np.sin(ang)
                             + _rng.uniform(0, 10))
    tint = _rng.uniform(0.5, 1.2, 3)
    arr = np.clip(base[..., None] * tint, 0, 255).astype(np.uint8)
    p = _ood_dir / f"texture_{i:03d}.png"; Image.fromarray(arr).save(p)
    _paths.append(p); _kinds.append("texture")
for i in range(100):
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    for _ in range(int(_rng.integers(3, 9))):
        y0, x0 = int(_rng.integers(0, 180)), int(_rng.integers(0, 180))
        h, w = int(_rng.integers(20, 100)), int(_rng.integers(20, 100))
        arr[y0:y0 + h, x0:x0 + w] = _rng.integers(0, 256, 3)
    p = _ood_dir / f"blocks_{i:03d}.png"; Image.fromarray(arr).save(p)
    _paths.append(p); _kinds.append("blocks")

_try_d = True
try:
    _model, _tf, _device, _ = load_model(SPACE_BB)
    F_ood = encode_paths(_model, _tf, _device, [str(p) for p in _paths], batch_size=32)
    Z_ood = l2norm(F_ood)
    if RUNTIME["space"]["pca"]:
        Z_ood = l2norm(RUNTIME["space"]["pca_obj"].transform(Z_ood))
    _rm, _rtf, _rdev, _ = load_model(ROUTE_BACKBONE)
    R_ood = l2norm(encode_paths(_rm, _rtf, _rdev, [str(p) for p in _paths], batch_size=32))
    ood_pred = predict_batch(Z_ood, R_ood, RUNTIME)
    _d_rows = pd.DataFrame({
        "jenis": _kinds,
        "level": [o["level"] for o in ood_pred],
        "prediction": [o["prediction"] for o in ood_pred],
    })
    _lv = _d_rows.groupby(["jenis", "level"]).size().unstack(fill_value=0)
    _table_D = _lv.reset_index()
    _tot = _d_rows.groupby("jenis").size()
    _table_D["n"] = _table_D["jenis"].map(_tot)
    _table_D["ood_rejection_rate"] = (
        _table_D.get("out_of_domain", 0) / _table_D["n"]).round(4)
    _table_D.to_csv(Path(CFG["TABLE_DIR"]) / "table_D_ood_sanity.csv", index=False)
    display(_table_D)
    _overall = float((_d_rows.level == "out_of_domain").mean())
    print(f"OOD rejection sintetis keseluruhan: {_overall:.3f} "
          f"({int((_d_rows.level == 'out_of_domain').sum())}/{len(_d_rows)})")
    _note = ("- Tabel D memakai probe OOD SINTETIS (100 noise + 100 gradien/tekstur "
             "+ 100 blok warna) karena CIFAR-10 tidak tersedia; bukan benchmark OOD "
             "nyata, hanya sanity check.\n")
    _iss = (Path(CFG["OUT_DIR"]) / "ISSUES.md").read_text(encoding="utf-8")
    if "probe OOD SINTETIS" not in _iss:
        with open(Path(CFG["OUT_DIR"]) / "ISSUES.md", "a", encoding="utf-8") as f:
            f.write(_note)
except Exception as e:
    print(f"Tabel D sintetis gagal: {type(e).__name__}: {str(e)[:200]}")
    with open(Path(CFG["OUT_DIR"]) / "ISSUES.md", "a", encoding="utf-8") as f:
        f.write(f"\n- Tabel D sintetis gagal: {type(e).__name__}: {str(e)[:200]}\n")

# %%
# ---------- Tabel E: observasi test tanpa label ----------
test_lv = test_pred_df.level.value_counts()
E_rows = [{"aspek": f"level_{k}", "nilai": int(test_lv.get(k, 0)),
           "proporsi": float(test_lv.get(k, 0) / len(test_pred_df))}
          for k in ["leaf", "sub_cluster", "root", "out_of_domain"]]

# sanity probe: test near-duplicate dengan train seharusnya mendarat di leaf
cross_idx = json.loads((Path(CFG["CACHE_DIR"]) / "dup_info.json").read_text())["cross_dup_test_idx"]
if len(cross_idx):
    sanity = float(np.mean(test_pred_df.iloc[cross_idx].level == "leaf"))
else:
    sanity = np.nan
E_rows.append({"aspek": "sanity_probe_leaf_fraction", "nilai": sanity, "proporsi": np.nan})

# sensitivitas: skala threshold leaf (+/- 20%) x alpha rute
sens_rows = []
for fl in [0.8, 0.9, 1.0, 1.1, 1.2]:
    for al in [0.5, 0.6, 0.7, 0.8, 0.9]:
        _lv_s = pd.Series([o["level"] for o in predict_batch(Z_test, R_test, RUNTIME,
                                                             s_leaf=fl, alpha=al)])
        _vc = _lv_s.value_counts(normalize=True)
        sens_rows.append({"s_leaf_factor": fl, "alpha": al,
                          **{k: float(_vc.get(k, 0)) for k in
                             ["leaf", "sub_cluster", "root", "out_of_domain"]}})
E_sens = pd.DataFrame(sens_rows)
E_sens.to_csv(Path(CFG["TABLE_DIR"]) / "table_E_sensitivity.csv", index=False)
E_rows.append({"aspek": "sensitivitas_leaf_min", "nilai": float(E_sens.leaf.min()), "proporsi": np.nan})
E_rows.append({"aspek": "sensitivitas_leaf_max", "nilai": float(E_sens.leaf.max()), "proporsi": np.nan})
table_E = pd.DataFrame(E_rows)
table_E.to_csv(Path(CFG["TABLE_DIR"]) / "table_E_test_observation.csv", index=False)
display(table_E)

print("\nSensitivitas level test (cuplikan):")
display(E_sens.iloc[::3].round(3))
print("\n10 sub-cluster penerima gambar test terbanyak:")
display(test_pred_df[test_pred_df.level == "sub_cluster"].prediction.value_counts().head(10))

# %% [markdown]
# ### Temuan Seksi 10
#
# Tabel A memberi gambaran closed-set. Tabel B/C menunjukkan bahwa sebagian
# besar pseudo-unknown tidak dipaksa menjadi leaf, dan dengan rute taksonomi
# jauh lebih banyak yang mendarat di kelompok yang benar dibanding pohon
# clustering lama. Tabel C3 memperlihatkan seberapa spesifik label yang tepat.
# Tabel E adalah observasi test tanpa klaim akurasi.

# %%
display(Markdown(
    f"**Temuan.** Closed-set accuracy **{np.mean(accs):.3f}** / macro-F1 **{np.mean(f1s):.3f}** "
    f"(5-fold grouped). Pseudo-unknown: retention known **{B.retention.mean():.3f}**, "
    f"mislabeling **{B.mislabeling.mean():.3f}**, AUROC **{B.AUROC.mean():.3f}**, "
    f"FPR95 **{B.FPR95.mean():.3f}**, HA taksonomi **{B.HA.mean():.3f}**. Mendarat: "
    + ", ".join(f"{k.replace('_', ' ')} {_counts.get(k, 0) / len(pu_df):.1%} "
                f"(lama {_counts_lama.get(k, 0) / len(pu_df):.1%})" for k in _OUT)
    + f". Tepat sampai sub-kelompok: {C3.iloc[0].proporsi_dari_semua_unknown:.1%}. "
    f"Observasi test: " + ", ".join(f"{k} {test_lv.get(k, 0)}"
                                    for k in ['leaf', 'sub_cluster', 'root', 'out_of_domain'])
    + f"; sanity probe leaf {sanity:.1%}."
))
