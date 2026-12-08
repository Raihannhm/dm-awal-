# %% [markdown]
# ## Seksi 9 - Evaluasi (Tabel A-E)
#
# Evaluasi dipisahkan menurut sumber data dan status klaimnya:
#
# - **Tabel A** closed-set (5-fold grouped) + leaf retention - hasil sah.
# - **Tabel B** anti-mislabeling (12 class-fold pseudo-unknown) - proxy.
# - **Tabel C** ke mana pseudo-unknown mendarat; **C2** per kelas yang
#   ditahan; **C3** seberapa spesifik label yang tepat - proxy.
# - **Tabel D** out-of-domain: foto non-hewan nyata (CIFAR-10: pesawat,
#   mobil, kapal, truk) + probe sintetis - diagnostik.
# - **Tabel E** observasi test tanpa label (bukan akurasi) + sensitivitas.
#
# Hasil untuk pseudo-unknown: **tepat** = label adalah nenek moyang asli
# kelasnya; **salah cabang** = label kelompok lain; **terlalu umum** = naik
# sampai Hewan; **mislabel** = dicap spesies lain; **ood** = ditolak sebagai
# Non-Hewan. HA = `1 - jarak(prediksi, node ideal) / jarak maksimum` di pohon
# taksonomi; node ideal = node terdalam yang benar dan memuat kelas known.
#
# **Evaluasi nested (tanpa intip).** Seksi 7 memilih threshold & parameter
# rute dari 12 class-fold. Bila fold yang sama dipakai lagi untuk menilai,
# angkanya optimistis. Karena itu tiap fold `f` dinilai dengan konfigurasi
# yang dipilih **hanya dari 11 fold lainnya** (aturan pilih sama persis).
# Angka B/C di bawah adalah angka nested ini. Artefak final tetap memakai
# pilihan dari ke-12 fold. Evaluasi pada 30 kelas unknown nyata ada di Seksi 15.

# %%
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from hosr.taxonomy import judge_unknown

HA_DMAX = 2 * TAXO.height


def run_pipeline_on_fold(fold, idx, D, d_root, tau, margin, P_route_fit, route_k, route_alpha):
    """Jalankan metode final (leaf -> OOD -> rute) pada gambar ``idx`` satu fold."""
    known = fold["known"]
    nearest, d1, is_leaf = leaf_decision(D, tau, margin)
    is_ood = ~is_leaf & (d_root > fold["tau_root"])
    node = np.full(len(idx), TAXO.root_id)
    share = np.full(len(idx), np.nan)
    need = ~is_leaf & ~is_ood
    if need.any():
        node[need], share[need] = TAXO.route(R_train[idx][need] @ P_route_fit.T, known,
                                             k=route_k, alpha=route_alpha)
    rows = []
    for i in range(len(idx)):
        if is_leaf[i]:
            level, pred = "leaf", known[nearest[i]]
            tax_node = TAXO.leaf_of[pred]
        elif is_ood[i]:
            level, pred, tax_node = "out_of_domain", TAXO.out_label, "OOD"
        else:
            tax_node = int(node[i])
            pred = TAXO.nodes[tax_node].label
            level = "root" if tax_node == TAXO.root_id else "sub_cluster"
        rows.append({"fold": fold["fold"], "image_id": train_df.image_id.values[idx[i]],
                     "true_class": labels[idx[i]], "level": level, "prediction": pred,
                     "tax_node": tax_node, "route_share": float(share[i]),
                     "d1": float(d1[i]), "tau_leaf": float(tau[nearest[i]])})
    return rows


known_records, unk_records, fold_stats, nested_params = [], [], [], []
for fold in FOLDS:
    # Pilih konfigurasi TANPA fold ini (aturan pilih sama dengan Seksi 7).
    leaf_cfg, _ = select_leaf_config(leaf_rows[leaf_rows.fold != fold["fold"]])
    route_cfg, _, _ = select_route_config(route_rows[route_rows.fold != fold["fold"]])
    nested_params.append({"fold": fold["fold"], **leaf_cfg[CONFIG_COLS].to_dict(),
                          "route_k": int(route_cfg.k), "route_alpha": float(route_cfg.alpha)})

    dist = fold["by_k"][int(leaf_cfg.k)]
    tau = leaf_thresholds(dist["d_own"], labels[fold["fit"]], fold["known"],
                          leaf_cfg.formula, float(leaf_cfg.param)) * float(leaf_cfg.s_leaf)
    P_route_fit, _ = prototypes(R_train[fold["fit"]], labels[fold["fit"]], classes=fold["known"])
    params = (float(leaf_cfg.margin), P_route_fit, int(route_cfg.k), float(route_cfg.alpha))
    kr = run_pipeline_on_fold(fold, fold["probe"], dist["D_probe"], fold["d_root_probe"],
                              tau, *params)
    ur = run_pipeline_on_fold(fold, fold["unk"], dist["D_unk"], fold["d_root_unk"],
                              tau, *params)
    for r in ur:
        truth = TAXO.ancestor_labels(r["true_class"])
        ideal = TAXO.ideal_node(truth, fold["known"])
        r["coarse_group"] = COARSE[r["true_class"]]
        r["hasil"] = judge_unknown(r["level"], r["prediction"], truth)
        r["tingkat"] = ("ood" if r["tax_node"] == "OOD" else TAXO.nodes[r["tax_node"]].level)
        r["HA"] = 1.0 - TAXO.distance(r["tax_node"], ideal) / HA_DMAX
    known_records += kr
    unk_records += ur
    d1_k = np.array([r["d1"] for r in kr]); d1_u = np.array([r["d1"] for r in ur])
    fold_stats.append({
        "fold": fold["fold"],
        "retention": np.mean([r["level"] == "leaf" and r["prediction"] == r["true_class"]
                              for r in kr]),
        "mislabeling": np.mean([r["level"] == "leaf" for r in ur]),
        "HA": np.mean([r["HA"] for r in ur]),
        "AUROC": roc_auc_score(np.r_[np.zeros(len(d1_k)), np.ones(len(d1_u))], np.r_[d1_k, d1_u]),
        "FPR95": float(np.mean(d1_k > np.quantile(d1_u, 0.05))),
        "ood_known": np.mean([r["level"] == "out_of_domain" for r in kr]),
        "ood_unknown": np.mean([r["level"] == "out_of_domain" for r in ur]),
    })

known_df = pd.DataFrame(known_records)
pu_df = pd.DataFrame(unk_records)
B = pd.DataFrame(fold_stats)
nested_params_df = pd.DataFrame(nested_params)
print(f"Evaluasi nested {len(B)} class-fold: {len(known_df)} known probe, "
      f"{len(pu_df)} pseudo-unknown.")
print("Konfigurasi yang terpilih per fold (dari 11 fold lain):")
display(nested_params_df)

# %%
# ---------- Tabel A: closed-set (5-fold grouped) + leaf retention ----------
accs, f1s = [], []
for s in grouped_splits:
    P, cls = prototypes(Z_train[s["train_idx"]], labels[s["train_idx"]])
    pred = np.array(cls)[np.argmin(cosine_distance_matrix(Z_train[s["val_idx"]], P), axis=1)]
    accs.append(accuracy_score(labels[s["val_idx"]], pred))
    f1s.append(f1_score(labels[s["val_idx"]], pred, average="macro", zero_division=0))

known_df["leaf_benar"] = (known_df.level == "leaf") & (known_df.prediction == known_df.true_class)
sample_retention = float(known_df.leaf_benar.mean())
class_retention = known_df.groupby("true_class").leaf_benar.mean()
LRR = float((class_retention >= 0.90).mean())

table_A = pd.DataFrame([
    {"metrik": "Closed-set accuracy (5-fold)", "nilai": np.mean(accs), "std": np.std(accs),
     "status": "hasil sah"},
    {"metrik": "Closed-set macro-F1 (5-fold)", "nilai": np.mean(f1s), "std": np.std(f1s),
     "status": "hasil sah"},
    {"metrik": "Leaf retention sample-level", "nilai": sample_retention,
     "std": B.retention.std(), "status": "proxy nested class-fold"},
    {"metrik": "Leaf Retention Rate (kelas, >=0.90)", "nilai": LRR, "std": np.nan,
     "status": "proxy nested class-fold"},
])
table_A.to_csv(Path(CFG["TABLE_DIR"]) / "table_A_closed_set.csv", index=False)
display(table_A.round(4))

# %%
# ---------- Tabel B: anti-mislabeling (proxy) ----------
B_METRICS = ["retention", "mislabeling", "HA", "AUROC", "FPR95", "ood_known", "ood_unknown"]
table_B = pd.DataFrame([{"metrik": m, "mean": B[m].mean(), "std": B[m].std(),
                         "status": "proxy nested class-fold"} for m in B_METRICS])
table_B.to_csv(Path(CFG["TABLE_DIR"]) / "table_B_anti_mislabeling.csv", index=False)
display(table_B.round(4))

# Seberapa optimistis angka non-nested (pilih & nilai di fold yang sama)?
optimism = pd.DataFrame([
    {"metrik": "retention", "non_nested": float(best.retention), "nested": B.retention.mean()},
    {"metrik": "mislabeling", "non_nested": float(best.mislabel), "nested": B.mislabeling.mean()},
])
optimism["selisih"] = optimism.non_nested - optimism.nested
display(optimism.round(4))

# %%
# ---------- Tabel C: ke mana pseudo-unknown mendarat ----------
OUTCOMES = ["tepat", "salah_cabang", "terlalu_umum", "mislabel", "ood"]
_counts = pu_df.hasil.value_counts()
C = pd.DataFrame([{"hasil": h, "jumlah": int(_counts.get(h, 0)),
                   "proporsi": float(_counts.get(h, 0) / len(pu_df)),
                   "status": "proxy nested class-fold"}
                  for h in OUTCOMES])
C.to_csv(Path(CFG["TABLE_DIR"]) / "table_C_scope_widening.csv", index=False)
display(C.round(4))

# C3: label yang tepat itu setingkat apa? (makin spesifik makin informatif)
_tepat = pu_df[pu_df.hasil == "tepat"]
C3 = pd.DataFrame([{"tingkat": t, "proporsi_dari_semua_unknown":
                    float((_tepat.tingkat == t).sum() / len(pu_df)),
                    "status": "proxy nested class-fold"}
                   for t in ["subgroup", "coarse_group", "vertebrate_status"]])
C3.to_csv(Path(CFG["TABLE_DIR"]) / "table_C3_specificity.csv", index=False)
display(C3.round(4))

# C2: untuk tiap kelas yang ditahan, hasil & label yang paling sering
_c2 = []
for c, sub in pu_df.groupby("true_class"):
    modal = sub.groupby(["hasil", "prediction"]).size().sort_values(ascending=False)
    (hasil, pred), n = modal.index[0], int(modal.iloc[0])
    _c2.append({"held_out_class": c, "coarse_group": COARSE[c], "n": len(sub),
                "pct_tepat": float((sub.hasil == "tepat").mean()),
                "modal_hasil": hasil, "modal_prediction": pred, "modal_proporsi": n / len(sub)})
C2 = pd.DataFrame(_c2).sort_values("pct_tepat")
C2.to_csv(Path(CFG["TABLE_DIR"]) / "table_C2_per_class_landing.csv", index=False)
display(C2.head(12).round(3))

# %%
# ---------- Tabel D: probe out-of-domain (non-hewan) ----------
# 1) Foto non-hewan NYATA: 100 gambar per kelas CIFAR-10 airplane, automobile,
#    ship, truck (32x32, diperbesar oleh transform model seperti gambar lain).
# 2) Probe sintetis: noise Gaussian, gradien/tekstur, blok warna (100 masing-masing).
# Penolakan yang diharapkan: tinggi untuk keduanya. Bandingkan dengan hewan asli
# yang ikut tertolak (ood_known/ood_unknown di Tabel B, dan GT di Seksi 15).
from PIL import Image
from extract_features import encode_paths, load_model
from hosr.data import load_cifar10_images

_ood_dir = Path(CFG["CACHE_DIR"]) / "ood_probe"
_ood_dir.mkdir(parents=True, exist_ok=True)
_rng = np.random.default_rng(SEED)


def _synthetic(kind):
    if kind == "noise":
        return np.clip(_rng.normal(127, 60, (224, 224, 3)), 0, 255)
    if kind == "texture":
        gy, gx = np.mgrid[0:224, 0:224].astype(np.float32)
        ang = _rng.uniform(0, 2 * np.pi)
        base = 127 + 80 * np.sin(0.03 * gx * np.cos(ang) + 0.03 * gy * np.sin(ang)
                                 + _rng.uniform(0, 10))
        return np.clip(base[..., None] * _rng.uniform(0.5, 1.2, 3), 0, 255)
    arr = np.zeros((224, 224, 3))
    for _ in range(int(_rng.integers(3, 9))):
        y0, x0 = int(_rng.integers(0, 180)), int(_rng.integers(0, 180))
        h, w = int(_rng.integers(20, 100)), int(_rng.integers(20, 100))
        arr[y0:y0 + h, x0:x0 + w] = _rng.integers(0, 256, 3)
    return arr


_probe_imgs, _probe_kind, _probe_src = [], [], []
CIFAR_NONANIMAL = ["airplane", "automobile", "ship", "truck"]
_cifar, _cifar_names = load_cifar10_images(
    Path(CFG["CACHE_DIR"]) / "cifar" / "cifar-10-python.tar.gz", CIFAR_NONANIMAL,
    per_class=100, seed=SEED)
if _cifar is None:
    print(f"CIFAR-10 dilewati: {_cifar_names}")
else:
    _probe_imgs += list(_cifar); _probe_kind += _cifar_names
    _probe_src += ["CIFAR-10 (nyata)"] * len(_cifar)
for kind in ["noise", "texture", "blocks"]:
    for _ in range(100):
        _probe_imgs.append(_synthetic(kind).astype(np.uint8))
        _probe_kind.append(kind); _probe_src.append("sintetis")

_paths = []
for i, img in enumerate(_probe_imgs):
    _paths.append(_ood_dir / f"{_probe_kind[i]}_{i:04d}.png")
    Image.fromarray(img).save(_paths[-1])


def _encode(backbone):
    model, tf, device, _ = load_model(backbone)
    return encode_paths(model, tf, device, [str(p) for p in _paths], batch_size=32)


Z_ood = l2norm(_encode(BACKBONE_FINAL))
if RUNTIME["space"]["pca"]:
    Z_ood = l2norm(RUNTIME["space"]["pca_obj"].transform(Z_ood))
ood_pred = predict_batch(Z_ood, l2norm(_encode(ROUTE_BACKBONE)), RUNTIME)
_d = pd.DataFrame({"sumber": _probe_src, "jenis": _probe_kind,
                   "level": [o["level"] for o in ood_pred]})
table_D = (_d.groupby(["sumber", "jenis", "level"]).size().unstack(fill_value=0)
           .reset_index())
table_D["n"] = table_D[[c for c in table_D.columns if c not in ("sumber", "jenis")]].sum(axis=1)
table_D["ood_rejection_rate"] = (table_D.get("out_of_domain", 0) / table_D["n"]).round(4)
table_D.to_csv(Path(CFG["TABLE_DIR"]) / "table_D_ood_sanity.csv", index=False)
display(table_D)
ood_rejection = float((_d[_d.sumber == "sintetis"].level == "out_of_domain").mean())
ood_rejection_real = (float((_d[_d.sumber != "sintetis"].level == "out_of_domain").mean())
                      if (_d.sumber != "sintetis").any() else np.nan)
print(f"Ditolak sebagai Non-Hewan: foto non-hewan nyata {ood_rejection_real:.1%}, "
      f"sintetis {ood_rejection:.1%}; hewan asli ikut tertolak (proxy): known "
      f"{B.ood_known.mean():.1%}, pseudo-unknown {B.ood_unknown.mean():.1%}.")

# Sensitivitas kuantil root (analisis saja, TIDAK dipakai memilih): makin tinggi
# kuantil, makin sedikit hewan train yang tertolak tetapi makin sedikit pula
# non-hewan yang tertolak. Hanya memakai train (OOF) + probe non-hewan.
_d_root_probe = 1.0 - Z_ood @ RUNTIME["root_centroid"]
_is_real = np.array(_probe_src) != "sintetis"
root_sens = pd.DataFrame([{
    "kuantil_root": q, "tau_root": float(np.quantile(d_root_oof, q)),
    "hewan_train_ditolak": float(np.mean(d_root_oof > np.quantile(d_root_oof, q))),
    "nonhewan_nyata_ditolak": float(np.mean(_d_root_probe[_is_real] > np.quantile(d_root_oof, q)))
    if _is_real.any() else np.nan,
    "sintetis_ditolak": float(np.mean(_d_root_probe[~_is_real] > np.quantile(d_root_oof, q))),
} for q in [0.95, 0.975, 0.99, 0.995, 0.999]])
root_sens.to_csv(Path(CFG["TABLE_DIR"]) / "table_D_root_quantile_sensitivity.csv", index=False)
display(root_sens.round(4))
# Catatan: sensitivitas di atas memakai jarak ke root saja; gambar yang lolos
# leaf tidak pernah diuji root, sehingga angkanya bisa sedikit berbeda dari Tabel D.

# %%
# ---------- Tabel E: observasi test tanpa label ----------
test_lv = test_pred_df.level.value_counts()
E_rows = [{"aspek": f"level_{k}", "nilai": int(test_lv.get(k, 0)),
           "proporsi": float(test_lv.get(k, 0) / len(test_pred_df))}
          for k in ["leaf", "sub_cluster", "root", "out_of_domain"]]

# Sanity probe: test near-duplicate dengan train seharusnya mendarat di leaf.
cross_idx = load_json(Path(CFG["CACHE_DIR"]) / "dup_info.json")["cross_dup_test_idx"]
sanity = float(np.mean(test_pred_df.iloc[cross_idx].level == "leaf")) if cross_idx else np.nan
E_rows.append({"aspek": "sanity_probe_leaf_fraction", "nilai": sanity, "proporsi": np.nan})

# Sensitivitas: skala threshold leaf (+/- 20%) x alpha rute.
sens_rows = []
for s_leaf in [0.8, 0.9, 1.0, 1.1, 1.2]:
    for alpha in [0.5, 0.6, 0.7, 0.8, 0.9]:
        _vc = pd.Series([o["level"] for o in predict_batch(Z_test, R_test, RUNTIME,
                                                           s_leaf=s_leaf, alpha=alpha)])
        _vc = _vc.value_counts(normalize=True)
        sens_rows.append({"s_leaf_factor": s_leaf, "alpha": alpha,
                          **{k: float(_vc.get(k, 0)) for k in
                             ["leaf", "sub_cluster", "root", "out_of_domain"]}})
E_sens = pd.DataFrame(sens_rows)
E_sens.to_csv(Path(CFG["TABLE_DIR"]) / "table_E_sensitivity.csv", index=False)
E_rows += [{"aspek": "sensitivitas_leaf_min", "nilai": float(E_sens.leaf.min()), "proporsi": np.nan},
           {"aspek": "sensitivitas_leaf_max", "nilai": float(E_sens.leaf.max()), "proporsi": np.nan}]
table_E = pd.DataFrame(E_rows)
table_E.to_csv(Path(CFG["TABLE_DIR"]) / "table_E_test_observation.csv", index=False)
display(table_E)
display(E_sens.iloc[::3].round(3))
print("10 label kelompok penerima gambar test terbanyak:")
display(test_pred_df[test_pred_df.level == "sub_cluster"].prediction.value_counts().head(10))

# %% [markdown]
# ### Temuan Seksi 9

# %%
display(Markdown(
    f"**Temuan.** Closed-set accuracy **{np.mean(accs):.3f}** / macro-F1 **{np.mean(f1s):.3f}**. "
    f"Pseudo-unknown (proxy nested): retention known **{B.retention.mean():.3f}**, mislabeling "
    f"**{B.mislabeling.mean():.3f}**, AUROC **{B.AUROC.mean():.3f}**, HA taksonomi "
    f"**{B.HA.mean():.3f}**. Mendarat: "
    + ", ".join(f"{h.replace('_', ' ')} {_counts.get(h, 0) / len(pu_df):.1%}" for h in OUTCOMES)
    + f"; tepat sampai sub-kelompok {C3.iloc[0].proporsi_dari_semua_unknown:.1%}. "
    f"Non-Hewan ditolak: foto nyata (CIFAR) {ood_rejection_real:.1%}, sintetis "
    f"{ood_rejection:.1%}; hewan asli ikut tertolak {B.ood_unknown.mean():.1%}. Test: "
    + ", ".join(f"{k} {test_lv.get(k, 0)}" for k in ["leaf", "sub_cluster", "root", "out_of_domain"])
    + f"; sanity probe leaf {sanity:.1%}."
))
