# %% [markdown]
# ## Seksi 13 - Studi Ablasi (A1-A5)
#
# Ringkasan ablasi:
# - **A1** backbone (M1-M5, skor komposit)
# - **A2** dimensi PCA + whitening
# - **A3** metode linkage pohon clustering
# - **A4** formula adaptive threshold
# - **A5** aturan margin leaf (top1-top2)
# - **A6** centering fitur
# - **A7** penentu kelompok: pohon clustering lama vs rute taksonomi
# - **A8** backbone rute taksonomi (M6)
#
# A5 dijalankan di sini dengan protokol pseudo-unknown yang sama. Aturan margin
# hanya dipakai bila menurunkan mislabeling **tanpa** menurunkan retention lebih
# dari 1 poin.

# %%
def _margin_metrics(m):
    """Retention known & mislabeling pseudo-unknown dengan aturan margin m."""
    rs, ms = [], []
    for fe in fold_eval:
        pk = _pred_margin(fe["pack_k"], fe["tau"], fe["ood_idx"], m)
        pu = _pred_margin(fe["pack_u"], fe["tau"], fe["ood_idx"], m)
        rs.append(float(np.mean(pk == fe["pack_k"]["true_leaf"])))
        ms.append(float(np.mean(pu < fe["n_leaf"])))
    return float(np.mean(rs)), float(np.mean(ms))


base_ret, base_mis = _margin_metrics(None)
margin_rows = [{"margin": 0.0, "retention": base_ret, "mislabeling": base_mis}]
for m in [0.05, 0.10, 0.20]:
    r, mi = _margin_metrics(m)
    margin_rows.append({"margin": m, "retention": r, "mislabeling": mi})
margin_df = pd.DataFrame(margin_rows)
display(margin_df.round(4))

# Pilih margin yang memenuhi syarat.
_qual = margin_df[(margin_df.margin > 0)
                  & (margin_df.mislabeling < base_mis - 1e-4)
                  & ((base_ret - margin_df.retention) <= 0.01)]
if len(_qual):
    MARGIN_FINAL = float(_qual.sort_values("mislabeling").iloc[0]["margin"])
else:
    MARGIN_FINAL = None
print(f"MARGIN_FINAL = {MARGIN_FINAL}")
CFG["MARGIN_FINAL"] = MARGIN_FINAL
# Simpan ke artefak agar predict_image memakai aturan yang sama.
node_thresholds["margin"] = MARGIN_FINAL
save_json(node_thresholds, Path(CFG["ARTIFACT_DIR"]) / "node_thresholds.json")
RUNTIME["margin"] = MARGIN_FINAL

# %%
# Jika margin dipakai, perbarui results_test.csv & summary agar konsisten.
if MARGIN_FINAL is not None:
    _test_results = predict_batch(Z_test, R_test, RUNTIME)
    export_results(_test_results, test_df, tag="margin diterapkan")
    test_pred_df = pd.DataFrame(_test_results)
    test_pred_df.insert(0, "image_id", test_df.image_id.values)
    test_pred_df.to_pickle(Path(CFG["CACHE_DIR"]) / "test_predictions.pkl")
    print("results_test.csv diperbarui dengan aturan margin.")
else:
    print("Aturan margin tidak dipakai (tidak menurunkan mislabel tanpa biaya retention).")

# %%
# ---- A6: ablasi centering. Prototipe dari fitur dikurangi rata-rata
# class-balanced TRAIN (tiap kelas berbobot sama) vs tanpa centering.
_class_means = np.stack([Z_train[labels == c].mean(axis=0) for c in CLASSES])
_mu_bal = _class_means.mean(axis=0)


def _closed_acc(center):
    accs = []
    for s in grouped_splits:
        Ztr, Zva = Z_train[s["train_idx"]], Z_train[s["val_idx"]]
        if center:
            Ztr = Ztr - _mu_bal
            Zva = Zva - _mu_bal
        Pc, cl = prototypes(l2norm(Ztr), labels[s["train_idx"]])
        pred = np.array(cl)[np.argmin(
            cosine_distance_matrix(l2norm(Zva), Pc), axis=1)]
        accs.append(accuracy_score(labels[s["val_idx"]], pred))
    return float(np.mean(accs))


_center_df = pd.DataFrame([
    {"ablation": "A6_centering", "setting": "tanpa centering",
     "metric": "closed_set_accuracy", "value": _closed_acc(False)},
    {"ablation": "A6_centering", "setting": "class-balanced train centering",
     "metric": "closed_set_accuracy", "value": _closed_acc(True)},
])
print("Ablasi centering (closed-set accuracy 5-fold):")
display(_center_df.round(4))

# %%
# ---- Ringkasan seluruh ablasi (format panjang) ----
abl = []
for _, r in bb_df.iterrows():
    abl.append({"ablation": "A1_backbone", "setting": r["backbone"],
                "metric": "skor_komposit", "value": float(r["skor_komposit"])})
    abl.append({"ablation": "A1_backbone", "setting": r["backbone"],
                "metric": "M5_HA", "value": float(r["M5_HA"])})
for _, r in pca_df.iterrows():
    sett = f"dim={r['dim']},whiten={r['whiten']}"
    abl.append({"ablation": "A2_PCA", "setting": sett,
                "metric": "skor_ablation", "value": float(r["skor_ablation"])})
for _, r in lin_df.iterrows():
    abl.append({"ablation": "A3_linkage", "setting": r["linkage"],
                "metric": "skor_linkage", "value": float(r["skor_linkage"])})
for _, r in best_per_formula.iterrows():
    abl.append({"ablation": "A4_threshold", "setting": f"formula {r['formula']}",
                "metric": "retention", "value": float(r["retention"])})
    abl.append({"ablation": "A4_threshold", "setting": f"formula {r['formula']}",
                "metric": "mislabeling", "value": float(r["mislabel"])})
    abl.append({"ablation": "A4_threshold", "setting": f"formula {r['formula']}",
                "metric": "HA", "value": float(r["HA"])})
for _, r in margin_df.iterrows():
    sett = "tanpa margin" if r["margin"] == 0 else f"margin={r['margin']}"
    for met in ["retention", "mislabeling"]:
        abl.append({"ablation": "A5_margin", "setting": sett,
                    "metric": met, "value": float(r[met])})
abl.extend(_center_df.to_dict("records"))
for _, r in C.iterrows():
    abl.append({"ablation": "A7_penentu_kelompok", "setting": "rute taksonomi",
                "metric": r["hasil"], "value": float(r["proporsi"])})
    abl.append({"ablation": "A7_penentu_kelompok", "setting": "pohon clustering lama",
                "metric": r["hasil"], "value": float(r["proporsi_pohon_lama"])})
for _, r in route_bb_df.iterrows():
    for met in ["M6_rute_tepat", "M6_rute_salah", "M6_rute_root"]:
        abl.append({"ablation": "A8_backbone_rute", "setting": r["backbone"],
                    "metric": met, "value": float(r[met])})
abl_df = pd.DataFrame(abl)
abl_df.to_csv(Path(CFG["TABLE_DIR"]) / "ablation_summary.csv", index=False)

# Tampilan ringkas pemenang tiap ablasi.
display(pd.DataFrame([
    {"ablasi": "A1 backbone", "pemenang": BACKBONE_FINAL,
     "alasan": f"skor komposit {bb_df.iloc[0]['skor_komposit']:.3f}"},
    {"ablasi": "A2 PCA", "pemenang": ("tanpa PCA" if PCA_DIM is None else f"PCA {PCA_DIM}") +
     (" + whiten" if PCA_WHITEN else ""),
     "alasan": f"skor ablation {pca_df.iloc[0]['skor_ablation']:.3f}"},
    {"ablasi": "A3 linkage", "pemenang": LINKAGE_FINAL,
     "alasan": f"cophenetic {lin_df.iloc[0]['cophenetic']:.3f}, ARI {lin_df.iloc[0]['taxonomic_ARI']:.3f}"},
    {"ablasi": "A4 threshold", "pemenang": FORMULA_FINAL,
     "alasan": f"retention {best.retention:.3f}, mislabel {best.mislabel:.3f}, HA {best.HA:.3f}"},
    {"ablasi": "A5 margin", "pemenang": ("tanpa margin" if MARGIN_FINAL is None else f"margin {MARGIN_FINAL}"),
     "alasan": f"retention {base_ret:.3f}, mislabel {base_mis:.3f}"},
    {"ablasi": "A7 penentu kelompok", "pemenang": "rute taksonomi",
     "alasan": (f"tepat {C.set_index('hasil').loc['tepat', 'proporsi']:.3f} vs "
                f"{C.set_index('hasil').loc['tepat', 'proporsi_pohon_lama']:.3f} (pohon lama)")},
    {"ablasi": "A8 backbone rute", "pemenang": ROUTE_BACKBONE,
     "alasan": f"M6 tepat {route_bb_df.iloc[0]['M6_rute_tepat']:.3f}"},
]))

# %% [markdown]
# ### Temuan Seksi 13
#
# Setiap pilihan metode punya dukungan metrik, bukan sekadar asumsi. Backbone
# terbaik unggul pada HA/ARI; tanpa PCA memberi trade-off terbaik antara M2,
# ARI, dan M5; linkage terpilih konsisten dengan struktur taksonomi; formula
# threshold terpilih memenuhi kendala retention; aturan margin hanya
# diterapkan bila benar-benar menurunkan mislabeling tanpa merusak retention;
# dan rute taksonomi mengalahkan pohon clustering dalam menempatkan unknown.

# %%
display(Markdown(
    f"**Temuan.** Pemenang: backbone **{BACKBONE_FINAL}**, "
    f"**{'tanpa PCA' if PCA_DIM is None else f'PCA {PCA_DIM}'}**"
    f"{' + whitening' if PCA_WHITEN else ''}, linkage **{LINKAGE_FINAL}**, "
    f"threshold **formula {FORMULA_FINAL}**, rute **{ROUTE_BACKBONE}** "
    f"(k={ROUTE_K}, alpha={ROUTE_ALPHA:g}). Aturan margin: "
    f"**{'dipakai margin '+format(MARGIN_FINAL,'g') if MARGIN_FINAL is not None else 'tidak dipakai'}** "
    f"(baseline retention {base_ret:.3f}, mislabel {base_mis:.3f}). "
    f"Tabel lengkap: `outputs/tables/ablation_summary.csv`."
))
