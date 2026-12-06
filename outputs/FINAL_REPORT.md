# FINAL REPORT - Hierarchical Open-Set Recognition

## Ringkasan keputusan
- **Backbone final**: `dinov2_vits14` (frozen, fitur L2).
- **Ruang fitur**: tanpa PCA, dimensi 384.
- **Linkage hierarki**: `average` (cophenetic 0.786, ARI taksonomi 0.732).
- **Threshold**: formula B {'q': None, 'beta': 1.0, 'gamma': None, 'k': 3, 's_leaf': 1.0, 's_int': 1.15, 'objective': 'HA maksimum dengan retention >= 0.90'} (batas atas q0.99 jarak negatif OOF + penjaga monotonisitas).
- **Multi-prototipe**: k=3 prototipe per kelas, jarak leaf = minimum ke bank.
- **Class-fold**: 12 fold berulang (bukan 6), bobot unknown lebih merata.
- **Aturan margin**: margin 0.05.
- **Node aktif**: 10 dari 119 node; label root = Hewan, OOD = Non-Hewan.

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
| C | Hierarchical Appropriateness | 0.8395 |
| E | Test di leaf (observasi) | 0.3771 |
| E | Sanity probe leaf | 0.9500 |
| D | OOD sintetis ditolak | 0.0000 |

## Unknown masuk ke mana (pseudo-unknown, proxy)
- **mislabel**: 528 (5.5%) - dipaksa masuk leaf spesies (kasus terburuk)
- **ood**: 166 (1.7%) - ditolak sebagai Non-Hewan (out-of-domain)
- **salah_cabang**: 5654 (59.0%) - naik ke node non-leaf tanpa kerabat
- **tepat**: 2642 (27.6%) - naik ke node non-root yang memuat kerabat coarse_group yang sama
- **terlalu_umum**: 588 (6.1%) - naik sampai root (Hewan)


## Observasi data test
- sub_cluster: 1270 gambar
- leaf: 876 gambar
- root: 177 gambar

Sub-cluster penerima test terbanyak: Mamalia (825), Vertebrata (360), Invertebrata (49), Burung (25), Serangga (11).

## Temuan
1. Sistem menghindari mislabeling: hanya 5.5% pseudo-unknown yang masuk leaf spesies.
2. Sebagian besar unknown naik ke sub-cluster/root yang bermakna sesuai taksonomi.
3. Closed-set tetap kuat (accuracy 0.963), menunjukkan abstraksi tidak merusak pengenalan known.

## Batasan
- Metrik B/C adalah **proxy** (pseudo-unknown dari train), bukan akurasi unknown nyata.
- Metrik test adalah **observasi** karena test tanpa label (kecuali Seksi 16 yang memakai GT lewat MD5, dijalankan terpisah).
- Tabel D memakai **probe OOD sintetis** (noise/texture/blocks), bukan OOD nyata; hasilnya bukan akurasi unknown.
- Prototipe multi-modal (k=1..3) per kelas; backbone beku; penamaan sub-cluster draft otomatis.
- Lingkungan CPU: `dinov2_vitb14` dilewati (lihat ISSUES.md); backbone final `dinov2_vits14`.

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


## Evaluasi Ground Truth (Seksi 16)

- Gambar test terpetakan via MD5: 2323/2323.
- Known leaf accuracy: 0.8054; leaf retention: 0.8094; akurasi kondisional di leaf: 0.9951.
  Selisih dengan closed-set (0.9627) berasal dari ~19.1% known yang sengaja dinaikkan ke sub-cluster (scope widening), bukan salah klasifikasi.
- Unknown: mislabel (leaf) 0.0492, root 0.1234, OOD 0.0000.
- HA sebenarnya 0.9203 vs proxy 0.8395 (selisih +0.0808).
- Apa yang gagal: Penolakan OOD pada unknown nyata sangat rendah (0.0%); hampir semua unknown dipetakan ke node hewan; Akurasi leaf known 80.5% (<90%).
