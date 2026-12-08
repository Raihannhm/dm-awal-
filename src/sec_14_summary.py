# %% [markdown]
# ## Seksi 14 - Ringkasan: Gambar Tak Dikenal Masuk ke Mana dan Berlabel Apa?
#
# Jawaban langsung atas pertanyaan inti proyek, berdasarkan pseudo-unknown
# (proxy) dan observasi test. Evaluasi dengan ground truth ada di Seksi 15.

# %%
DESKRIPSI = {
    "tepat": "diberi label kelompok taksonomi yang memang nenek moyangnya",
    "salah_cabang": "diberi label kelompok taksonomi yang keliru",
    "terlalu_umum": "naik sampai root (Hewan)",
    "mislabel": "dicap sebagai spesies known yang salah",
    "ood": "ditolak sebagai Non-Hewan",
}
summary_df = C[["hasil", "jumlah", "proporsi"]].assign(makna=C.hasil.map(DESKRIPSI))
display(summary_df.round(4))

# Cross-tab kelompok asli vs hasil.
display(pd.crosstab(pu_df.coarse_group, pu_df.hasil, margins=True, margins_name="total"))

# Satu contoh gambar per hasil.
_examples = [pu_df[pu_df.hasil == h].sample(1, random_state=SEED).iloc[0]
             for h in OUTCOMES if (pu_df.hasil == h).any()]
fig, axes = plt.subplots(1, len(_examples), figsize=(4.2 * len(_examples), 4))
for ax, r in zip(np.atleast_1d(axes), _examples):
    ax.imshow(_img(train_df.path[train_df.image_id == r.image_id].iloc[0])); ax.axis("off")
    ax.set_title(f"Asli: {r.true_class}\nMendarat: {r.prediction}\n[{r.hasil}]", fontsize=9)
fig.suptitle("Contoh Nyata: Unknown Masuk ke Mana (pseudo-unknown)", fontsize=13)
fig.tight_layout()
fig.savefig(Path(CFG["FIG_DIR"]) / "unknown_landing_examples.png", bbox_inches="tight")
plt.show()

# %%
# Tabel metrik utama.
_p = C.set_index("hasil").proporsi
main_metrics = pd.DataFrame([
    {"kelompok": "A closed-set", "metrik": "Accuracy (5-fold)", "nilai": np.mean(accs)},
    {"kelompok": "A closed-set", "metrik": "Macro-F1 (5-fold)", "nilai": np.mean(f1s)},
    {"kelompok": "A proxy", "metrik": "Leaf retention (probe)", "nilai": sample_retention},
    {"kelompok": "A proxy", "metrik": "LRR kelas (>=0.90)", "nilai": LRR},
    {"kelompok": "B proxy", "metrik": "Mislabeling", "nilai": B.mislabeling.mean()},
    {"kelompok": "B proxy", "metrik": "AUROC", "nilai": B.AUROC.mean()},
    {"kelompok": "B proxy", "metrik": "FPR95", "nilai": B.FPR95.mean()},
    {"kelompok": "C proxy", "metrik": "Hierarchical Appropriateness", "nilai": B.HA.mean()},
    {"kelompok": "C proxy", "metrik": "Unknown tepat", "nilai": _p.get("tepat", 0)},
    {"kelompok": "D non-hewan", "metrik": "Foto non-hewan nyata (CIFAR) ditolak",
     "nilai": ood_rejection_real},
    {"kelompok": "D non-hewan", "metrik": "Non-hewan sintetis ditolak", "nilai": ood_rejection},
    {"kelompok": "D non-hewan", "metrik": "Hewan pseudo-unknown ikut ditolak",
     "nilai": B.ood_unknown.mean()},
    {"kelompok": "E observasi", "metrik": "Test di leaf",
     "nilai": test_lv.get("leaf", 0) / len(test_pred_df)},
    {"kelompok": "E observasi", "metrik": "Sanity probe leaf", "nilai": sanity},
])
main_metrics.to_csv(Path(CFG["TABLE_DIR"]) / "table_main_metrics.csv", index=False)
display(main_metrics.round(4))

# %%
# FINAL_REPORT.md dari angka yang benar-benar dihitung (Seksi 15 menambahkan GT).
_top_sub = test_pred_df[test_pred_df.level == "sub_cluster"].prediction.value_counts().head(5)
_metric_rows = "".join(f"| {r.kelompok} | {r.metrik} | {r.nilai:.4f} |\n"
                       for r in main_metrics.itertuples())
_land_rows = "".join(f"- **{r.hasil}**: {r.jumlah} ({r.proporsi:.1%}) - {r.makna}\n"
                     for r in summary_df.itertuples())
_report = f"""# FINAL REPORT - Hierarchical Open-Set Recognition (60 hewan)

## Metode
1. **Leaf**: `{BACKBONE_FINAL}` ({'tanpa PCA' if PCA_DIM is None else f'PCA {PCA_DIM}'}), bank
   {K_FINAL} prototipe per kelas, threshold per kelas formula {FORMULA_FINAL}({PARAM_FINAL:g})
   x {S_LEAF_FINAL:g} dan margin {MARGIN_FINAL:g}. Dipilih: {leaf_objective}.
2. **Non-Hewan**: jarak ke centroid semua kelas > kuantil {ROOT_QUANTILE} jarak train.
3. **Rute taksonomi**: {ROUTE_K} prototipe terdekat di ruang `{ROUTE_BACKBONE}` voting pada
   pohon `configs/taxonomy.json`; tingkat paling spesifik dengan porsi suara >= {ROUTE_ALPHA:g}
   menjadi label, selain itu "Hewan".

Semua backbone beku. Threshold dan parameter rute dikalibrasi pada 12 class-fold; gambar
`probe` yang dipakai mengukur retention tidak ikut membangun prototipe.

## Metrik utama
| Kelompok | Metrik | Nilai |
|---|---|---|
{_metric_rows}
## Unknown masuk ke mana (pseudo-unknown, proxy)
{_land_rows}
Tingkat label yang tepat: {', '.join(f'{r.tingkat} {r.proporsi_dari_semua_unknown:.1%}' for r in C3.itertuples())}.

## Observasi data test
{''.join(f'- {k}: {v} gambar' + chr(10) for k, v in test_pred_df.level.value_counts().items())}
Label kelompok penerima test terbanyak: {', '.join(f'{k} ({v})' for k, v in _top_sub.items())}.

## Batasan
- Angka B/C adalah **proxy** dari train, dinilai nested (konfigurasi tiap fold dipilih dari 11 fold lain); pemilihan backbone masih memakai fold yang sama.
- Penolakan Non-Hewan: foto kendaraan CIFAR-10 ditolak {ood_rejection_real:.1%}, sintetis {ood_rejection:.1%}; tetapi {B.ood_unknown.mean():.1%} hewan pseudo-unknown ikut ditolak.
- Taksonomi ditulis manual; backbone tidak di-fine-tune; `dinov2_vitb14` tidak diekstrak (CPU).
"""
(Path(CFG["OUT_DIR"]) / "FINAL_REPORT.md").write_text(_report, encoding="utf-8")
print("outputs/FINAL_REPORT.md ditulis.")

# %% [markdown]
# ### Jawaban inti
#
# Gambar yang tidak dikenal **tidak dipaksa menjadi spesies**. Bila tetangga
# terdekatnya sepakat pada sebuah kelompok, ia dilabeli nama kelompok itu
# (mis. Karnivora, Burung, Serangga); bila tidak ada kesepakatan ia menjadi
# **Hewan**; bila tidak mirip hewan sama sekali ia menjadi **Non-Hewan**.
# Sebagian kecil tetap salah dicap spesies (mislabel); besarnya ditentukan
# target retention di Seksi 7.

# %%
display(Markdown(
    "**Temuan.** Untuk pseudo-unknown: "
    + ", ".join(f"**{_p.get(h, 0):.1%}** {h.replace('_', ' ')}" for h in OUTCOMES)
    + f". Label kelompok test terbanyak: {', '.join(f'{k} ({v})' for k, v in _top_sub.items())}. "
    f"Laporan lengkap: `outputs/FINAL_REPORT.md`."
))
