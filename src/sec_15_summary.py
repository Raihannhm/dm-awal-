# %% [markdown]
# ## Seksi 15 - Ringkasan: Gambar Tak Dikenal Masuk ke Mana dan Berlabel Apa?
#
# Ini jawaban langsung atas pertanyaan inti proyek. Untuk setiap kemungkinan
# keluaran, kita tampilkan berapa banyak gambar pseudo-unknown yang mendarat di
# sana, label apa yang diberikan, dan contohnya. Data test hanya dilaporkan
# sebagai **observasi** karena tidak memiliki ground truth.

# %%
from IPython.display import Markdown, display

# jumlah (bukan proporsi) level prediksi test untuk pelaporan
test_lv = test_pred_df.level.value_counts()

# 1) Tabel "unknown masuk ke mana" berbasis pseudo-unknown (proxy).
_pu = pd.DataFrame(pu_records)
_land = (_pu.groupby(["level", "prediction"]).size()
         .reset_index(name="jumlah").sort_values("jumlah", ascending=False))
_land["proporsi"] = _land.jumlah / _land.jumlah.sum()
_land_disp = _land.head(15).copy()

_deskripsi = {
    "tepat": "diberi label kelompok taksonomi yang memang nenek moyangnya",
    "terlalu_umum": "naik sampai root (Hewan)",
    "salah_cabang": "diberi label kelompok taksonomi yang keliru",
    "mislabel": "dipaksa masuk leaf spesies (kasus terburuk)",
    "ood": "ditolak sebagai Non-Hewan (out-of-domain)",
}
_level_sum = (_pu.groupby("level").size().reset_index(name="jumlah"))
_level_sum["proporsi"] = _level_sum.jumlah / _level_sum.jumlah.sum()
_level_sum["makna"] = _level_sum.level.map(_deskripsi)
display(_level_sum.round(4))

# 2) Cross-tab coarse_group asli vs tempat mendarat.
_cross = pd.crosstab(_pu.coarse_group, _pu.level, margins=True, margins_name="total")
display(_cross)

# 3) Contoh satu gambar per level.
_examples = []
for lv in ["tepat", "terlalu_umum", "salah_cabang", "mislabel", "ood"]:
    sub = _pu[_pu.level == lv]
    if len(sub):
        _examples.append(sub.sample(1, random_state=SEED).iloc[0])
fig, axes = plt.subplots(1, max(1, len(_examples)), figsize=(4.2 * max(1, len(_examples)), 4))
axes = np.atleast_1d(axes)
for ax, r in zip(axes, _examples):
    path = train_df[train_df.image_id == r["image_id"]].path.iloc[0]
    ax.imshow(_img(path)); ax.axis("off")
    ax.set_title(f"Asli: {r['true_class']}\nMendarat: {r['prediction']}\n[{r['level']}]", fontsize=9)
fig.suptitle("Contoh Nyata: Unknown Masuk ke Mana (Pseudo-Unknown Validation)", fontsize=13)
fig.tight_layout(); fig.savefig(Path(CFG["FIG_DIR"]) / "unknown_landing_examples.png",
                                bbox_inches="tight")
plt.show()

# %%
# 4) Tabel metrik utama (ringkas).
_main = pd.DataFrame([
    {"kelompok": "A closed-set", "metrik": "Accuracy (5-fold)", "nilai": float(np.mean(accs))},
    {"kelompok": "A closed-set", "metrik": "Macro-F1 (5-fold)", "nilai": float(np.mean(f1s))},
    {"kelompok": "A closed-set", "metrik": "Leaf retention (sample)", "nilai": sample_retention},
    {"kelompok": "A closed-set", "metrik": "LRR kelas (>=0.90)", "nilai": LRR},
    {"kelompok": "B proxy", "metrik": "Known leaf retention", "nilai": B.retention.mean()},
    {"kelompok": "B proxy", "metrik": "Mislabeling rate", "nilai": B.mislabeling.mean()},
    {"kelompok": "B proxy", "metrik": "AUROC", "nilai": B.AUROC.mean()},
    {"kelompok": "B proxy", "metrik": "FPR95", "nilai": B.FPR95.mean()},
    {"kelompok": "C proxy", "metrik": "Hierarchical Appropriateness (taksonomi)", "nilai": B.HA.mean()},
    {"kelompok": "C proxy", "metrik": "Unknown tepat (rute taksonomi)",
     "nilai": float(C.set_index("hasil").proporsi.get("tepat", 0))},
    {"kelompok": "C proxy", "metrik": "Unknown tepat (pohon clustering lama)",
     "nilai": float(C.set_index("hasil").proporsi_pohon_lama.get("tepat", 0))},
    {"kelompok": "E observasi", "metrik": "Proporsi test di leaf", "nilai": float(test_lv.get("leaf", 0) / len(test_pred_df))},
    {"kelompok": "E observasi", "metrik": "Sanity probe leaf", "nilai": sanity},
])
_main.to_csv(Path(CFG["TABLE_DIR"]) / "table_main_metrics.csv", index=False)
display(_main.round(4))

# 4b) Sanity OOD sintetis (Tabel D) - probe pengganti, bukan unknown nyata.
_d_ood = pd.read_csv(Path(CFG["TABLE_DIR"]) / "table_D_ood_sanity.csv")
display(_d_ood.round(4))

# %%
# 5) Tulis FINAL_REPORT.md dari angka yang benar-benar dihitung.
_top_sub = test_pred_df[test_pred_df.level == "sub_cluster"].prediction.value_counts().head(5)
_report = f"""# FINAL REPORT - Hierarchical Open-Set Recognition

## Ringkasan keputusan
- **Backbone final**: `{RUNTIME['space']['backbone']}` (frozen, fitur L2).
- **Ruang fitur**: {'tanpa PCA' if RUNTIME['space']['dim'] is None else f"PCA {RUNTIME['space']['dim']} dim"}{' + whitening' if RUNTIME['space']['whiten'] else ''}, dimensi {Z_train.shape[1]}.
- **Pohon untuk label kelompok**: taksonomi asli `configs/taxonomy.json` (Hewan → Vertebrata/Invertebrata → kelompok → sub-kelompok → spesies).
- **Rute taksonomi**: voting {RUNTIME['route_k']} prototipe terdekat di ruang `{RUNTIME['route_space']['backbone']}`, alpha={RUNTIME['route_alpha']:g} (dikalibrasi lewat class-fold; GT tidak dipakai).
- **Pohon clustering** (`{LINKAGE_FINAL}`, cophenetic {lin_df.iloc[0]['cophenetic']:.3f}) hanya dipakai untuk kalibrasi threshold leaf/root dan sebagai baseline.
- **Threshold**: formula {RUNTIME['threshold_meta']['formula']} {RUNTIME['threshold_meta']['params']} (batas atas q0.99 jarak negatif OOF + penjaga monotonisitas).
- **Multi-prototipe**: k={RUNTIME['threshold_meta']['params'].get('k', 1)} prototipe per kelas, jarak leaf = minimum ke bank.
- **Class-fold**: 12 fold berulang (bukan 6), bobot unknown lebih merata.
- **Aturan margin**: {'margin '+format(MARGIN_FINAL,'g') if MARGIN_FINAL is not None else 'tidak dipakai'}.
- **Label root** = Hewan, **OOD** = Non-Hewan (jarak ke centroid root > tau_root).

## Metrik utama
| Kelompok | Metrik | Nilai |
|---|---|---|
| A | Accuracy 5-fold | {np.mean(accs):.4f} |
| A | Macro-F1 5-fold | {np.mean(f1s):.4f} |
| A | Leaf retention (sample) | {sample_retention:.4f} |
| A | LRR kelas (>=0.90) | {LRR:.4f} |
| B | Known leaf retention | {B.retention.mean():.4f} |
| B | Mislabeling rate | {B.mislabeling.mean():.4f} |
| B | AUROC | {B.AUROC.mean():.4f} |
| B | FPR95 | {B.FPR95.mean():.4f} |
| C | Hierarchical Appropriateness (taksonomi) | {B.HA.mean():.4f} |
| C | Unknown tepat: rute taksonomi vs pohon lama | {C.set_index('hasil').proporsi.get('tepat', 0):.4f} vs {C.set_index('hasil').proporsi_pohon_lama.get('tepat', 0):.4f} |
| E | Test di leaf (observasi) | {test_lv.get('leaf',0)/len(test_pred_df):.4f} |
| E | Sanity probe leaf | {sanity:.4f} |
| D | OOD sintetis ditolak | {_d_ood['ood_rejection_rate'].mean():.4f} |

## Unknown masuk ke mana (pseudo-unknown, proxy)
{''.join(f'- **{r.level}**: {r.jumlah} ({r.proporsi:.1%}) - {_deskripsi[r.level]}' + chr(10) for r in _level_sum.itertuples())}
Tingkat label yang tepat: {', '.join(f'{r.tingkat} {r.proporsi_dari_semua_unknown:.1%}' for r in C3.itertuples())}.

## Observasi data test
{''.join(f'- {k}: {v} gambar' + chr(10) for k, v in test_pred_df.level.value_counts().items())}
Sub-cluster penerima test terbanyak: {', '.join(f'{k} ({v})' for k, v in _top_sub.items())}.

## Temuan
1. Sistem menghindari mislabeling: hanya {_level_sum.set_index('level').proporsi.get('mislabel', 0):.1%} pseudo-unknown yang masuk leaf spesies.
2. Sebagian besar unknown mendapat label kelompok taksonomi yang benar; rute taksonomi lebih sering tepat daripada pohon clustering lama.
3. Closed-set tetap kuat (accuracy {np.mean(accs):.3f}), menunjukkan abstraksi tidak merusak pengenalan known.

## Batasan
- Metrik B/C adalah **proxy** (pseudo-unknown dari train), bukan akurasi unknown nyata.
- Metrik test adalah **observasi** karena test tanpa label (kecuali Seksi 16 yang memakai GT lewat MD5, dijalankan terpisah).
- Tabel D memakai **probe OOD sintetis** (noise/texture/blocks), bukan OOD nyata; hasilnya bukan akurasi unknown.
- Prototipe multi-modal (k=1..3) per kelas; backbone beku (tanpa fine-tuning); taksonomi ditulis manual.
- Lingkungan CPU: `dinov2_vitb14` dilewati (lihat ISSUES.md); backbone final `{RUNTIME['space']['backbone']}`.

## Penyimpangan dari plan
- `dinov2_vitb14` tidak diekstrak karena terlalu lambat di CPU.
- Pohon clustering tidak lagi dipakai untuk menamai kelompok (nama otomatis tidak konsisten dengan taksonomi, lihat `clustering_label_consistency.csv`).
- UMAP tidak terpasang; visualisasi memakai t-SNE (fallback resmi).

## Lima hal yang perlu diperiksa pengguna
1. Periksa `configs/taxonomy.json` bila ada kelompok/sub-kelompok yang kurang tepat, lalu jalankan ulang notebook.
2. Periksa `outputs/figures/gallery_levels.png` dan `route_calibration_grid.csv` untuk menilai kewajaran label kelompok.
3. Tinjau `table_C2_per_class_landing.csv` untuk kelas yang sering mendarat di kelompok kurang sesuai.
4. Cek `table_E_sensitivity.csv` untuk memahami sensitivitas skala threshold.
5. Baca `outputs/ISSUES.md` dan `outputs/DECISIONS.md` untuk jejak keputusan.
"""
(Path(CFG["OUT_DIR"]) / "FINAL_REPORT.md").write_text(_report, encoding="utf-8")
print("outputs/FINAL_REPORT.md ditulis.")

# %% [markdown]
# ### Jawaban inti
#
# **Gambar yang tidak dikenal tidak dipaksa menjadi spesies salah.** Ia naik
# mengikuti pohon taksonomi: bila tetangga terdekatnya cukup sepakat pada
# sebuah kelompok ia dilabeli nama kelompok itu (mis. Karnivora, Burung,
# Serangga, Invertebrata Laut), bila tidak ada kesepakatan ia menjadi
# **Hewan**, dan bila tidak cocok sama sekali ia menjadi **Non-Hewan**. Hanya
# sebagian kecil yang tetap jatuh ke leaf (mislabeling).
# Angka lengkap ada di tabel di atas dan di `outputs/FINAL_REPORT.md`.

# %%
display(Markdown(
    f"**Temuan.** Untuk pseudo-unknown, **{_level_sum.set_index('level').proporsi.get('tepat',0):.1%}** mendarat tepat di kelompok taksonomi yang sama, "
    f"**{_level_sum.set_index('level').proporsi.get('terlalu_umum',0):.1%}** naik ke root (Hewan), "
    f"**{_level_sum.set_index('level').proporsi.get('salah_cabang',0):.1%}** salah cabang, "
    f"**{_level_sum.set_index('level').proporsi.get('mislabel',0):.1%}** mislabel, dan "
    f"**{_level_sum.set_index('level').proporsi.get('ood',0):.1%}** out-of-domain. "
    f"Pada test, sub-cluster yang paling sering menerima gambar adalah "
    f"{', '.join(f'{k} ({v})' for k, v in _top_sub.items())}. "
    f"Laporan lengkap: `outputs/FINAL_REPORT.md`."
))
