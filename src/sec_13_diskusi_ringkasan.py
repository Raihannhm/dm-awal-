# %% [markdown]
# ## Seksi 13 - Diskusi & Ringkasan: Gambar Tak Dikenal Masuk ke Mana?
#
# ### Apa yang berhasil
# Sistem menerapkan *graceful abstraction*: gambar yang tidak dikenali tidak
# dipaksa menjadi spesies yang salah, tetapi diberi label kelompok dari **pohon
# taksonomi asli** (`configs/taxonomy.json`) lewat voting tetangga terdekat di
# ruang rute. Threshold leaf (z-score jarak ke bank prototipe KMeans),
# threshold root, dan parameter rute dikalibrasi dari train (out-of-fold),
# bukan di-hardcode.
#
# ### Batasan
# 1. **Proxy memakai class-fold dari train.** Tabel B/C dinilai nested, tetapi
#    pemilihan backbone (Seksi 5-6) masih memakai fold yang sama. Pseudo-unknown
#    juga berasal dari train sehingga distribusinya bisa berbeda dari unknown
#    nyata. Angka sebenarnya ada di Seksi 14.
# 2. **Penolakan Non-Hewan berbasis jarak ke centroid.** Kuantil 0.99 jarak
#    train juga menolak sebagian hewan asli yang jauh dari 60 kelas known; foto
#    non-hewan yang diuji hanya 4 kelas kendaraan CIFAR-10 32x32 (Tabel D).
# 3. **Taksonomi ditulis manual.** Beberapa sub-kelompok pragmatis (Ungulata,
#    Rodentia_Insektivora, Burung_Lain); unknown dari ordo tanpa wakil known
#    (kelelawar, gajah, kelinci) paling jauh dilabeli "Mamalia".
# 4. **Backbone beku, CPU.** Tidak ada fine-tuning; `dinov2_vitb14` tidak
#    diekstrak karena terlalu lambat.
# 5. **Trade-off known vs mislabel.** Target retention 0.85 adalah pilihan;
#    Seksi 12 (A4) menunjukkan konsekuensi target lain.
#
# Reproducibility: seed 42, fitur di-cache dengan `order_hash`, dan split,
# taksonomi, threshold, serta parameter rute tersimpan sebagai berkas eksplisit.

# %%
# Ringkasan: ke mana pseudo-unknown mendarat, per kelompok asli.
MEANING = {
    "tepat": "diberi label kelompok taksonomi yang memang nenek moyangnya",
    "salah_cabang": "diberi label kelompok taksonomi yang keliru",
    "terlalu_umum": "naik sampai root (Hewan)",
    "mislabel": "dicap sebagai spesies known yang salah",
    "ood": "ditolak sebagai Non-Hewan",
}
landing_df = C[["hasil", "jumlah", "proporsi"]].assign(makna=C.hasil.map(MEANING))
display(landing_df.round(4))
display(pd.crosstab(pu_df.coarse_group, pu_df.hasil, margins=True, margins_name="total"))

# %%
# Satu contoh nyata per hasil.
examples = [pu_df[pu_df.hasil == h].sample(1, random_state=SEED).iloc[0]
            for h in OUTCOMES if (pu_df.hasil == h).any()]
fig, axes = plt.subplots(1, len(examples), figsize=(4.2 * len(examples), 4))
for ax, r in zip(axes, examples):
    ax.imshow(Image.open(train_df.path[train_df.image_id == r.image_id].iloc[0]).convert("RGB"))
    ax.axis("off")
    ax.set_title(f"Asli: {r.true_class}\nMendarat: {r.prediction}\n[{r.hasil}]", fontsize=9)
fig.suptitle("Contoh Nyata: Unknown Masuk ke Mana (pseudo-unknown)", fontsize=13)
fig.tight_layout(); fig.savefig(FIG / "unknown_landing_examples.png", bbox_inches="tight")
plt.show()

# %%
# Tabel metrik utama.
landing = C.set_index("hasil").proporsi
main_metrics = pd.DataFrame([
    ("A closed-set", "Accuracy (5-fold)", closed_set.accuracy.mean()),
    ("A closed-set", "Macro-F1 (5-fold)", closed_set.macro_f1.mean()),
    ("A proxy", "Leaf retention (probe)", sample_retention),
    ("A proxy", "LRR kelas (>=0.90)", LRR),
    ("B proxy", "Mislabeling", B.mislabeling.mean()),
    ("B proxy", "AUROC", B.AUROC.mean()),
    ("B proxy", "FPR95", B.FPR95.mean()),
    ("C proxy", "Hierarchical Appropriateness", B.HA.mean()),
    ("C proxy", "Unknown tepat", landing.get("tepat", 0)),
    ("D non-hewan", "Foto non-hewan nyata (CIFAR) ditolak", ood_rejection_real),
    ("D non-hewan", "Hewan pseudo-unknown ikut ditolak", B.ood_unknown.mean()),
    ("E observasi", "Test di leaf", test_level_counts.get("leaf", 0) / len(test_pred_df)),
    ("E observasi", "Sanity probe leaf", sanity),
], columns=["kelompok", "metrik", "nilai"])
main_metrics.to_csv(TAB / "table_main_metrics.csv", index=False)
display(main_metrics.round(4))

# %%
# FINAL_REPORT.md dari angka yang benar-benar dihitung (Seksi 14 menambahkan GT).
top_sub_labels = test_pred_df[test_pred_df.level == "sub_cluster"].prediction.value_counts().head(5)
report = f"""# FINAL REPORT - Hierarchical Open-Set Recognition (60 hewan)

## Metode
1. **Leaf**: `{BACKBONE_FINAL}` (tanpa PCA), bank {K_FINAL} prototipe KMeans per kelas,
   threshold per kelas = mean + {GAMMA_FINAL:g} x std jarak out-of-fold (z-score).
   Dipilih: {leaf_objective}.
2. **Non-Hewan**: jarak ke centroid semua kelas > kuantil {ROOT_QUANTILE} jarak train.
3. **Rute taksonomi**: {ROUTE_K} prototipe terdekat di ruang `{ROUTE_BACKBONE}` voting pada
   pohon `configs/taxonomy.json`; tingkat paling spesifik dengan porsi suara >= {ROUTE_ALPHA:g}
   menjadi label, selain itu "Hewan".

Semua backbone beku. Threshold dan parameter rute dikalibrasi pada 12 class-fold; gambar
`probe` yang dipakai mengukur retention tidak ikut membangun prototipe.

## Metrik utama
| Kelompok | Metrik | Nilai |
|---|---|---|
{''.join(f'| {r.kelompok} | {r.metrik} | {r.nilai:.4f} |' + chr(10) for r in main_metrics.itertuples())}
## Unknown masuk ke mana (pseudo-unknown, proxy nested)
{''.join(f'- **{r.hasil}**: {r.jumlah} ({r.proporsi:.1%}) - {r.makna}' + chr(10) for r in landing_df.itertuples())}
Tingkat label yang tepat: {', '.join(f'{r.tingkat} {r.proporsi_dari_semua_unknown:.1%}' for r in C3.itertuples())}.

## Observasi data test
{''.join(f'- {k}: {v} gambar' + chr(10) for k, v in test_level_counts.items())}
Label kelompok penerima test terbanyak: {', '.join(f'{k} ({v})' for k, v in top_sub_labels.items())}.

## Batasan
- Angka B/C adalah **proxy** dari train, dinilai nested (konfigurasi tiap fold dipilih dari 11 fold lain); pemilihan backbone masih memakai fold yang sama.
- Penolakan Non-Hewan: foto kendaraan CIFAR-10 ditolak {ood_rejection_real:.1%}; tetapi {B.ood_unknown.mean():.1%} hewan pseudo-unknown ikut ditolak.
- Taksonomi ditulis manual; backbone tidak di-fine-tune; `dinov2_vitb14` tidak diekstrak (CPU).
"""
(OUT_DIR / "FINAL_REPORT.md").write_text(report, encoding="utf-8")
print("outputs/FINAL_REPORT.md ditulis.")

# %%
# Audit berkas yang dibutuhkan untuk menjalankan ulang & inferensi.
required_files = (["configs/taxonomy.json", "configs/gt_unknown_taxonomy.json",
                   "outputs/cache/meta.pkl", "outputs/cache/splits.json",
                   "outputs/cache/dup_info.json", "outputs/results_test.csv",
                   "outputs/summary_by_level.csv", "outputs/config.json"]
                  + [f"outputs/artifacts/{a}" for a in ARTIFACTS])
audit_df = pd.DataFrame([{"berkas": f, "ada": (ROOT / f).exists()} for f in required_files])
display(audit_df)
assert audit_df.ada.all(), "ada berkas wajib yang hilang"

# %% [markdown]
# ### Temuan Seksi 13
#
# Gambar yang tidak dikenal **tidak dipaksa menjadi spesies**: pada
# pseudo-unknown 63,0% diberi label kelompok yang tepat, 18,4% naik ke
# "Hewan", 6,5% ditolak sebagai Non-Hewan, 4,8% salah cabang, dan hanya 7,4%
# tetap salah dicap spesies (besarnya ditentukan target retention). Pada test,
# label kelompok terbanyak adalah Mamalia (480), Burung (220), dan Serangga
# (130). Semua berkas wajib tersedia; laporan lengkap di
# `outputs/FINAL_REPORT.md`.
