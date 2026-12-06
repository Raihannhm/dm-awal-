# FINAL REPORT - Hierarchical Open-Set Recognition

## Ringkasan keputusan
- **Backbone final**: `dinov2_vits14` (frozen, fitur L2).
- **Ruang fitur**: tanpa PCA, dimensi 384.
- **Linkage hierarki**: `average` (cophenetic 0.786, ARI taksonomi 0.732).
- **Threshold**: formula C {'q': None, 'beta': None, 'gamma': 1.0, 's_leaf': 1.15, 's_int': 1.05, 'objective': 'HA maksimum dengan retention >= 0.90'}.
- **Aturan margin**: tidak dipakai.
- **Node aktif**: 8 dari 119 node; label root = Hewan, OOD = Non-Hewan.

## Metrik utama
| Kelompok | Metrik | Nilai |
|---|---|---|
| A | Accuracy 5-fold | 0.9627 |
| A | Macro-F1 5-fold | 0.9620 |
| A | Leaf retention (sample) | 0.9308 |
| A | LRR kelas (>=0.90) | 0.7667 |
| B | Known leaf retention | 0.9306 |
| B | Mislabeling rate | 0.1174 |
| B | AUROC | 0.9502 |
| B | FPR95 | 0.2602 |
| C | Hierarchical Appropriateness | 0.8490 |
| E | Test di leaf (observasi) | 0.5050 |
| E | Sanity probe leaf | 0.9800 |

## Unknown masuk ke mana (pseudo-unknown, proxy)
- **mislabel**: 310 (11.9%) - dipaksa masuk leaf spesies (kasus terburuk)
- **ood**: 84 (3.2%) - ditolak sebagai Non-Hewan (out-of-domain)
- **salah_cabang**: 168 (6.5%) - naik ke node non-leaf tanpa kerabat
- **tepat**: 1874 (72.1%) - naik ke node non-root yang memuat kerabat coarse_group yang sama
- **terlalu_umum**: 162 (6.2%) - naik sampai root (Hewan)


## Observasi data test
- leaf: 1173 gambar
- sub_cluster: 1095 gambar
- out_of_domain: 38 gambar
- root: 17 gambar

Sub-cluster penerima test terbanyak: Mamalia (720), Vertebrata (314), Burung (29), Serangga (18), Invertebrata (10).

## Temuan
1. Sistem menghindari mislabeling: hanya 11.9% pseudo-unknown yang masuk leaf spesies.
2. Sebagian besar unknown naik ke sub-cluster/root yang bermakna sesuai taksonomi.
3. Closed-set tetap kuat (accuracy 0.963), menunjukkan abstraksi tidak merusak pengenalan known.

## Batasan
- Metrik B/C adalah **proxy** (pseudo-unknown dari train), bukan akurasi unknown nyata.
- Metrik test adalah **observasi** karena test tanpa label.
- Prototipe unimodal per kelas; backbone beku; penamaan sub-cluster draft otomatis.
- Lingkungan CPU: `dinov2_vitb14` dilewati (lihat ISSUES.md).

## Penyimpangan dari plan
- `dinov2_vitb14` tidak diekstrak karena terlalu lambat di CPU.
- Menggunakan Python sistem (bukan `.venv` baru).
- UMAP tidak terpasang; visualisasi memakai t-SNE (fallback resmi).

## Lima hal yang perlu diperiksa pengguna
1. Edit `configs/hierarchy_labels.json` bila ada nama sub-cluster yang kurang tepat, lalu jalankan ulang dari Seksi 7.
2. Periksa `outputs/figures/dendrogram_labeled.png` dan `gallery_levels.png` untuk menilai kewajaran kelompok.
3. Tinjau `table_C2_per_class_landing.csv` untuk kelas yang sering mendarat di kelompok kurang sesuai.
4. Cek `table_E_sensitivity.csv` untuk memahami sensitivitas skala threshold.
5. Baca `outputs/ISSUES.md` dan `outputs/DECISIONS.md` untuk jejak keputusan.
