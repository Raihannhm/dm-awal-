# %% [markdown]
# ## Seksi 12 - Studi Ablasi
#
# Setiap pilihan metode dibandingkan dengan alternatifnya. Semua angka diambil
# dari eksperimen yang sudah dijalankan di Seksi 5-7 (tanpa data baru):
#
# - **A1** backbone ruang leaf (skor komposit M1-M3, Seksi 5)
# - **A2** jumlah prototipe KMeans per kelas `k` (konfigurasi terbaik per `k`, Seksi 7)
# - **A3** backbone ruang rute (M6, Seksi 6)
# - **A4** target retention: konfigurasi yang terpilih bila targetnya 0.80 / 0.85 / 0.90

# %%
def ablation_rows(name, df, setting, metric_a, metric_b, chosen):
    """Baris ringkas satu ablasi: dua metrik utama + penanda pilihan final."""
    return [{"ablasi": name, "setting": setting(r), "metrik_1": metric_a, "nilai_1": r[metric_a],
             "metrik_2": metric_b, "nilai_2": r[metric_b], "terpilih": chosen(r)}
            for _, r in df.iterrows()]


best_per_k = (cal_grid[cal_grid.retention >= RETENTION_MIN]
              .sort_values(["mislabel", "retention"], ascending=[True, False])
              .groupby("k", as_index=False).first())
target_df = pd.DataFrame([{"target": t, **select_leaf_config(leaf_rows, t)}
                          for t in [0.80, 0.85, 0.90]])

ablation_df = pd.DataFrame(
    ablation_rows("A1 backbone leaf", bb_df, lambda r: r.backbone, "skor_komposit", "M2_auroc",
                  lambda r: r.backbone == BACKBONE_FINAL)
    + ablation_rows("A2 prototipe per kelas", best_per_k,
                    lambda r: f"k={int(r.k)} (gamma {r.gamma:g})", "retention", "mislabel",
                    lambda r: r.k == K_FINAL)
    + ablation_rows("A3 backbone rute", route_bb_df, lambda r: r.backbone, "M6_rute_tepat",
                    "M6_rute_salah", lambda r: r.backbone == ROUTE_BACKBONE)
    + ablation_rows("A4 target retention", target_df,
                    lambda r: f">= {r.target:g} (k={int(r.k)}, gamma {r.gamma:g})",
                    "retention", "mislabel", lambda r: r.target == RETENTION_MIN))
ablation_df.to_csv(TAB / "ablation_summary.csv", index=False)
display(ablation_df.round(4))

# %% [markdown]
# ### Temuan Seksi 12
#
# A1: **dinov2_vits14** unggul untuk leaf (skor komposit 0,961). A2: makin
# banyak prototipe makin baik; k = 3 memberi mislabel terendah pada retention
# >= 0,85 (0,074 vs 0,109-0,113). A3: **clip_vitb16** paling tepat merute
# (87,8%). A4: target 0,80 dan 0,85 memilih konfigurasi yang sama (gamma
# terkecil 1,0 sudah memberi retention 0,853); target 0,90 memaksa gamma 2,0
# dan mislabel naik dua kali lipat (0,150). Target 0,85 dipilih sebagai titik
# seimbang antara mengenali known dan tidak salah melabeli unknown.
