# FINAL REPORT - Hierarchical Open-Set Recognition

## Ringkasan keputusan
- **Backbone final**: `dinov2_vits14` (frozen, fitur L2).
- **Ruang fitur**: tanpa PCA, dimensi 384.
- **Pohon untuk label kelompok**: taksonomi asli `configs/taxonomy.json` (Hewan → Vertebrata/Invertebrata → kelompok → sub-kelompok → spesies).
- **Rute taksonomi**: voting 3 prototipe terdekat di ruang `clip_vitb16`, alpha=0.7 (dikalibrasi lewat class-fold; GT tidak dipakai).
- **Pohon clustering** (`average`, cophenetic 0.786) hanya dipakai untuk kalibrasi threshold leaf/root dan sebagai baseline.
- **Threshold**: formula B {'q': None, 'beta': 1.0, 'gamma': None, 'k': 3, 's_leaf': 1.0, 's_int': 1.15, 'objective': 'HA maksimum dengan retention >= 0.90'} (batas atas q0.99 jarak negatif OOF + penjaga monotonisitas).
- **Multi-prototipe**: k=3 prototipe per kelas, jarak leaf = minimum ke bank.
- **Class-fold**: 12 fold berulang (bukan 6), bobot unknown lebih merata.
- **Aturan margin**: margin 0.05.
- **Label root** = Hewan, **OOD** = Non-Hewan (jarak ke centroid root > tau_root).

## Metrik utama
| Kelompok | Metrik | Nilai |
|---|---|---|
| A | Accuracy 5-fold | 0.9627 |
| A | Macro-F1 5-fold | 0.9620 |
| A | Leaf retention (sample) | 0.9081 |
| A | LRR kelas (>=0.90) | 0.7000 |
| B | Known leaf retention | 0.9079 |
| B | Mislabeling rate | 0.0553 |
| B | AUROC | 0.9750 |
| B | FPR95 | 0.1465 |
| C | Hierarchical Appropriateness (taksonomi) | 0.8521 |
| C | Unknown tepat: rute taksonomi vs pohon lama | 0.6771 vs 0.2758 |
| E | Test di leaf (observasi) | 0.3771 |
| E | Sanity probe leaf | 0.9500 |
| D | OOD sintetis ditolak | 0.0000 |

## Unknown masuk ke mana (pseudo-unknown, proxy)
- **mislabel**: 528 (5.5%) - dipaksa masuk leaf spesies (kasus terburuk)
- **ood**: 190 (2.0%) - ditolak sebagai Non-Hewan (out-of-domain)
- **salah_cabang**: 462 (4.8%) - diberi label kelompok taksonomi yang keliru
- **tepat**: 6485 (67.7%) - diberi label kelompok taksonomi yang memang nenek moyangnya
- **terlalu_umum**: 1913 (20.0%) - naik sampai root (Hewan)

Tingkat label yang tepat: subgroup 11.3%, coarse_group 43.3%, vertebrate_status 13.1%.

## Observasi data test
- sub_cluster: 1314 gambar
- leaf: 876 gambar
- root: 133 gambar

Sub-cluster penerima test terbanyak: Mamalia (484), Burung (170), Serangga (169), Ungulata (146), Vertebrata (80).

## Temuan
1. Sistem menghindari mislabeling: hanya 5.5% pseudo-unknown yang masuk leaf spesies.
2. Sebagian besar unknown mendapat label kelompok taksonomi yang benar; rute taksonomi lebih sering tepat daripada pohon clustering lama.
3. Closed-set tetap kuat (accuracy 0.963), menunjukkan abstraksi tidak merusak pengenalan known.

## Batasan
- Metrik B/C adalah **proxy** (pseudo-unknown dari train), bukan akurasi unknown nyata.
- Metrik test adalah **observasi** karena test tanpa label (kecuali Seksi 16 yang memakai GT lewat MD5, dijalankan terpisah).
- Tabel D memakai **probe OOD sintetis** (noise/texture/blocks), bukan OOD nyata; hasilnya bukan akurasi unknown.
- Prototipe multi-modal (k=1..3) per kelas; backbone beku (tanpa fine-tuning); taksonomi ditulis manual.
- Lingkungan CPU: `dinov2_vitb14` dilewati (lihat ISSUES.md); backbone final `dinov2_vits14`.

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


## Evaluasi Ground Truth (Seksi 16)

- Gambar test terpetakan via MD5: 2323/2323.
- Known leaf accuracy: 0.8054; leaf retention: 0.8094; akurasi kondisional di leaf: 0.9951.
  Selisih dengan closed-set (0.9627) berasal dari ~19.1% known yang sengaja dinaikkan ke kelompok taksonomi (scope widening), bukan salah klasifikasi.
- Unknown, pohon clustering (lama): tepat 0.7388, salah cabang 0.0886, root 0.1234, mislabel 0.0492, OOD 0.0000.
- Unknown, rute taksonomi (baru): tepat 0.8335, salah cabang 0.0356, root 0.0818, mislabel 0.0492, OOD 0.0000.
- Unknown: mislabel (leaf) 0.0492, root 0.0818, OOD 0.0000.
- HA sebenarnya 0.8939 vs proxy 0.8521 (selisih +0.0419).
- Apa yang gagal: Penolakan OOD pada unknown nyata sangat rendah (0.0%); hampir semua unknown dipetakan ke node hewan; Akurasi leaf known 80.5% (<90%).
