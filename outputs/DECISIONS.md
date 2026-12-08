# DECISIONS

Keputusan metode yang berlaku sekarang. Angka dari eksekusi notebook terakhir.

## Data & validasi
- 60 kelas known (2.598 gambar train), test 2.323 gambar tanpa label. Taksonomi 60 kelas ada di `configs/taxonomy.json` (satu-satunya sumber).
- Duplikat: MD5 identik atau pHash Hamming <= 6 (union-find) → `dup_group`, dipakai agar gambar kembar tidak terpecah antar train/validasi.
- Validasi: 5-fold grouped (closed-set) dan 12 class-fold berulang (18 kelas ditahan per fold, stratifikasi subgroup). Di tiap class-fold, gambar known dibagi `fit` (membangun prototipe/threshold) dan `probe` (mengukur retention).

## Ruang fitur
- **Leaf: `dinov2_vits14`, tanpa PCA** (384 dim). Skor komposit M1 macro-F1 / M2 AUROC / M3 keterpisahan tertinggi (0.961). PCA tidak memberi AUROC lebih baik, jadi tidak dipakai (analisis PCA dihapus dari notebook).
- **Rute: `clip_vitb16`**. M6 leave-one-class-out: tepat 0.878 vs dinov2 0.833 vs bioclip2 0.799.
- Semua backbone beku; tidak ada fine-tuning. `dinov2_vitb14` tidak diekstrak (terlalu lambat di CPU).

## Keputusan leaf / Non-Hewan / kelompok
- **Leaf**: bank k=3 prototipe per kelas (KMeans, modul clustering). Threshold per kelas `tau = mean + gamma x std` jarak out-of-fold sampel kelas itu ke bank-nya (deteksi anomali z-score), gamma = 1.0. Grid kalibrasi hanya k ∈ {1,2,3} x gamma ∈ {1.0, 1.5, 2.0, 2.5, 3.0}.
- **Aturan pilih threshold leaf: retention probe >= 0.85, lalu mislabel minimum** (keputusan kelompok: seimbang antara mengenali known dan tidak salah melabeli unknown). Target lain: lihat Seksi 12 (A4).
- **Non-Hewan**: jarak ke centroid semua kelas > kuantil 0.99 jarak out-of-fold train.
- **Kelompok**: 5 prototipe terdekat di ruang CLIP voting pada pohon taksonomi (sub-kelompok → kelompok → vertebrata/invertebrata); tingkat pertama dengan porsi suara >= 0.8 menjadi label, selain itu "Hewan". k dan alpha dipilih lewat class-fold: salah cabang <= 5%, lalu tepat maksimum.

## Hasil
| | Proxy nested (12 class-fold) | GT (Seksi 14) |
|---|---|---|
| Known disebut spesies yang benar | 0.853 | 0.865 |
| Unknown dicap spesies (mislabel) | 0.074 | 0.081 |
| Unknown diberi kelompok yang benar | 0.630 | 0.786 |
| Unknown salah cabang | 0.048 | 0.029 |
| Unknown ditolak Non-Hewan | 0.065 | 0.021 |

Proxy dinilai **nested**: untuk tiap class-fold, konfigurasi leaf (k, gamma) dan (k, alpha) rute dipilih dari 11 fold lain dengan aturan yang sama, lalu dinilai pada fold itu. Artefak final tetap memakai 12 fold. Dengan grid k x gamma, ke-12 fold memilih konfigurasi leaf yang sama (k=3, gamma 1.0), sehingga angka nested = non-nested (retention 0.853, mislabel 0.074). Dengan grid lama (1.008 kombinasi) satu fold memilih konfigurasi lain dan nested memberi 0.854 / 0.076.

**Non-Hewan (Tabel D).** Foto kendaraan CIFAR-10 nyata (100/kelas, seed tetap, batch dicek MD5): airplane 0.80, automobile 0.86, ship 0.79, truck 0.93 ditolak (rata-rata 0.845). Hewan ikut ditolak: known probe 0.002, pseudo-unknown 0.065, unknown GT 0.021. Kuantil root **tetap 0.99** (tidak disetel ke GT maupun CIFAR).

**Taksonomi unknown GT** dicek ke GBIF Backbone Taxonomy (`scripts/check_gt_taxonomy_gbif.py` → `outputs/tables/gt_taxonomy_gbif_check.csv`): 30/30 sesuai, tidak ada perubahan config.

Pipeline lama pada GT: known 0.805, mislabel 0.049, tepat 0.739, salah cabang 0.089 (`outputs/baseline/`).

## Riwayat
- **Pohon clustering dibuang.** Versi awal memakai pohon agglomerative dari prototipe DINOv2 dan memberi nama node dengan aturan mayoritas. Namanya tidak sesuai biologi (mis. node berisi ubur-ubur/gurita/cumi dilabeli "Vertebrata", lizard bergabung dengan burung) dan tingkat sub-kelompok tidak pernah dipakai. Diganti pohon taksonomi asli + rute voting. Bukti lama: `outputs/baseline/dendrogram_labeled.png`, `clustering_label_consistency.csv`, `results_test_clustering_tree.csv`.
- **Kebocoran kalibrasi threshold diperbaiki.** Kalibrasi lama mengukur retention pada gambar yang ikut membangun prototipe, sehingga melaporkan retention 0.90 padahal di GT hanya 0.81. Sekarang retention diukur pada `probe` (proxy 0.853 vs GT 0.865).
- **Kebocoran ablation PCA diperbaiki.** PCA dulu di-fit pada seluruh train termasuk kelas pseudo-unknown, sehingga PCA+whitening tampak jauh lebih baik (AUROC 0.985). Setelah di-fit di dalam fold, semua konfigurasi setara (~0.946).
- **Kebocoran ablation centering diperbaiki** (rata-rata dihitung dari bagian train tiap fold).
- Pemilihan backbone tidak lagi memakai metrik berbasis pohon clustering (cophenetic, ARI, HA pohon).
- **Penyederhanaan metode & kode.** Threshold leaf dulu dipilih dari grid 1.008 kombinasi (k x formula A kuantil / B median+MAD / C mean+std x parameter x skala `s_leaf` x `margin`); yang terpilih k=3, formula C, gamma 1.0, s_leaf 1.0, margin 0. Sekarang hanya formula C (z-score) dengan grid k x gamma (15 kombinasi); `s_leaf` dan `margin` dibuang. Konfigurasi terpilih, artefak, `results_test.csv`, dan semua angka GT/CIFAR identik; hanya proxy nested bergeser sedikit (lihat Hasil). Paket `hosr/` dihapus: semua fungsi ada di notebook. Analisis opsional dihapus: tabel versi library, ablation PCA, probe OOD sintetis, sensitivitas kuantil root, perbandingan nested vs non-nested, grid sensitivitas Tabel E, t-SNE, galeri pseudo-unknown, ablation centering, dan daftar otomatis "apa yang gagal". Seksi diskusi dan ringkasan digabung (Seksi 13); evaluasi GT kini Seksi 14.
