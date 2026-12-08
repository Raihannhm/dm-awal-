# %% [markdown]
# ## Seksi 12 - Studi Ablasi
#
# Setiap pilihan metode dibandingkan dengan alternatifnya. Kecuali A5, semua
# angka diambil dari eksperimen yang sudah dijalankan di Seksi 5 dan 7:
#
# - **A1** backbone ruang leaf (skor komposit M1-M3)
# - **A2** PCA + whitening (fit di dalam fold)
# - **A3** formula threshold leaf (A kuantil / B MAD / C std)
# - **A4** aturan margin leaf (`d2 - d1 >= margin`)
# - **A5** centering fitur sebelum prototipe
# - **A6** backbone ruang rute (M6)
# - **A7** target retention: apa yang terjadi bila targetnya 0.80 / 0.85 / 0.90

# %%
# A5: centering = kurangi rata-rata class-balanced dari bagian TRAIN tiap fold.
def closed_set_accuracy(center):
    accs = []
    for s in grouped_splits:
        tr, va = np.array(s["train_idx"]), np.array(s["val_idx"])
        Ztr, Zva = Z_train[tr], Z_train[va]
        if center:
            mu = np.stack([Ztr[labels[tr] == c].mean(axis=0) for c in CLASSES]).mean(axis=0)
            Ztr, Zva = Ztr - mu, Zva - mu
        P, cls = prototypes(l2norm(Ztr), labels[tr])
        pred = np.array(cls)[np.argmin(cosine_distance_matrix(l2norm(Zva), P), axis=1)]
        accs.append(accuracy_score(labels[va], pred))
    return float(np.mean(accs))


centering_df = pd.DataFrame([
    {"setting": "tanpa centering", "closed_set_accuracy": closed_set_accuracy(False)},
    {"setting": "centering class-balanced", "closed_set_accuracy": closed_set_accuracy(True)},
])
display(centering_df.round(4))

# %%
# A7: konfigurasi terbaik untuk beberapa target retention (aturan Seksi 7).
target_rows = []
for target in [0.80, 0.85, 0.90]:
    feas = cal_grid[cal_grid.retention >= target]
    if len(feas):
        r = feas.sort_values(["mislabel", "retention"], ascending=[True, False]).iloc[0]
        target_rows.append({"target_retention": target, "retention": r.retention,
                            "mislabel": r.mislabel,
                            "konfigurasi": f"k={int(r.k)} {r.formula}({r.param:g}) "
                                           f"s={r.s_leaf:g} m={r.margin:g}"})
target_df = pd.DataFrame(target_rows)
display(target_df.round(4))

# %%
# Ringkasan seluruh ablasi (format panjang) + pemenang tiap ablasi.
def _long(name, df, setting, metrics):
    return [{"ablation": name, "setting": setting(r), "metric": m, "value": float(r[m])}
            for _, r in df.iterrows() for m in metrics]


abl_df = pd.DataFrame(
    _long("A1_backbone", bb_df, lambda r: r.backbone,
          ["M1_macroF1", "M2_auroc", "M3_separation", "skor_komposit"])
    + _long("A2_PCA", pca_df, lambda r: f"dim={r.dim},whiten={r.whiten}",
            ["M1_macroF1", "M2_auroc"])
    + _long("A3_formula", best_per_formula, lambda r: f"formula {r.formula}",
            ["retention", "mislabel"])
    + _long("A4_margin", best_per_margin, lambda r: f"margin={r.margin:g}",
            ["retention", "mislabel"])
    + _long("A5_centering", centering_df, lambda r: r.setting, ["closed_set_accuracy"])
    + _long("A6_backbone_rute", route_bb_df, lambda r: r.backbone,
            ["M6_rute_tepat", "M6_rute_salah", "M6_rute_root"])
    + _long("A7_target_retention", target_df, lambda r: f"target {r.target_retention:g}",
            ["retention", "mislabel"]))
abl_df.to_csv(Path(CFG["TABLE_DIR"]) / "ablation_summary.csv", index=False)

display(pd.DataFrame([
    {"ablasi": "A1 backbone leaf", "pilihan": BACKBONE_FINAL,
     "alasan": f"skor komposit {bb_df.iloc[0].skor_komposit:.3f}"},
    {"ablasi": "A2 PCA", "pilihan": ("tanpa PCA" if PCA_DIM is None else f"PCA {PCA_DIM}")
     + (" + whiten" if PCA_WHITEN else ""),
     "alasan": f"AUROC {pca_df.M2_auroc.min():.3f}-{pca_df.M2_auroc.max():.3f} (setara)"},
    {"ablasi": "A3 formula", "pilihan": FORMULA_FINAL,
     "alasan": f"retention {best.retention:.3f}, mislabel {best.mislabel:.3f}"},
    {"ablasi": "A4 margin", "pilihan": f"{MARGIN_FINAL:g}",
     "alasan": "bagian dari grid Seksi 7"},
    {"ablasi": "A5 centering", "pilihan": "tanpa centering",
     "alasan": f"akurasi {centering_df.closed_set_accuracy[0]:.3f} vs "
               f"{centering_df.closed_set_accuracy[1]:.3f}"},
    {"ablasi": "A6 backbone rute", "pilihan": ROUTE_BACKBONE,
     "alasan": f"M6 tepat {route_bb_df.iloc[0].M6_rute_tepat:.3f}"},
    {"ablasi": "A7 target retention", "pilihan": f">= {RETENTION_MIN}",
     "alasan": "keputusan pengguna: seimbang antara known dan anti-mislabel"},
]))

# %% [markdown]
# ### Temuan Seksi 12

# %%
_t = target_df.set_index("target_retention")
_gain = centering_df.closed_set_accuracy[1] - centering_df.closed_set_accuracy[0]
display(Markdown(
    f"**Temuan.** Backbone leaf **{BACKBONE_FINAL}**, "
    f"**{'tanpa PCA' if PCA_DIM is None else f'PCA {PCA_DIM}'}**, formula threshold "
    f"**{FORMULA_FINAL}**, margin **{MARGIN_FINAL:g}**, rute **{ROUTE_BACKBONE}** "
    f"(k={ROUTE_K}, alpha={ROUTE_ALPHA:g}). Target retention menggeser trade-off: "
    + "; ".join(f"target {t:g} → mislabel {r.mislabel:.3f}" for t, r in _t.iterrows())
    + f". Centering {'tidak ' if _gain <= 0.005 else ''}memberi kenaikan berarti "
    f"(akurasi {centering_df.closed_set_accuracy[1]:.3f} vs "
    f"{centering_df.closed_set_accuracy[0]:.3f}), sehingga tidak dipakai. Tabel lengkap: "
    f"`outputs/tables/ablation_summary.csv`."
))
