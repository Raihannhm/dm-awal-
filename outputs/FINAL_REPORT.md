# FINAL REPORT - Hierarchical Open-Set Recognition (60 hewan)

## Metode
1. **Leaf**: `dinov2_vits14` (tanpa PCA), bank
   3 prototipe per kelas, threshold per kelas formula C(1)
   x 1 dan margin 0. Dipilih: mislabel minimum dengan retention >= 0.85.
2. **Non-Hewan**: jarak ke centroid semua kelas > kuantil 0.99 jarak train.
3. **Rute taksonomi**: 5 prototipe terdekat di ruang `clip_vitb16` voting pada
   pohon `configs/taxonomy.json`; tingkat paling spesifik dengan porsi suara >= 0.8
   menjadi label, selain itu "Hewan".

Semua backbone beku. Threshold dan parameter rute dikalibrasi pada 12 class-fold; gambar
`probe` yang dipakai mengukur retention tidak ikut membangun prototipe.

## Metrik utama
| Kelompok | Metrik | Nilai |
|---|---|---|
| A closed-set | Accuracy (5-fold) | 0.9627 |
| A closed-set | Macro-F1 (5-fold) | 0.9620 |
| A proxy | Leaf retention (probe) | 0.8542 |
| A proxy | LRR kelas (>=0.90) | 0.2667 |
| B proxy | Mislabeling | 0.0759 |
| B proxy | AUROC | 0.9512 |
| B proxy | FPR95 | 0.2728 |
| C proxy | Hierarchical Appropriateness | 0.8345 |
| C proxy | Unknown tepat | 0.6288 |
| D non-hewan | Foto non-hewan nyata (CIFAR) ditolak | 0.8450 |
| D non-hewan | Non-hewan sintetis ditolak | 0.9700 |
| D non-hewan | Hewan pseudo-unknown ikut ditolak | 0.0646 |
| E observasi | Test di leaf | 0.0002 |
| E observasi | Sanity probe leaf | 0.9800 |

## Unknown masuk ke mana (pseudo-unknown, proxy)
- **tepat**: 6023 (62.9%) - diberi label kelompok taksonomi yang memang nenek moyangnya
- **salah_cabang**: 457 (4.8%) - diberi label kelompok taksonomi yang keliru
- **terlalu_umum**: 1756 (18.3%) - naik sampai root (Hewan)
- **mislabel**: 723 (7.5%) - dicap sebagai spesies known yang salah
- **ood**: 619 (6.5%) - ditolak sebagai Non-Hewan

Tingkat label yang tepat: subgroup 8.6%, coarse_group 42.2%, vertebrate_status 12.1%.

## Observasi data test
- sub_cluster: 1173 gambar
- leaf: 987 gambar
- root: 133 gambar
- out_of_domain: 30 gambar

Label kelompok penerima test terbanyak: Mamalia (480), Burung (220), Serangga (130), Ungulata (124), Vertebrata (79).

## Batasan
- Angka B/C adalah **proxy** dari train, dinilai nested (konfigurasi tiap fold dipilih dari 11 fold lain); pemilihan backbone masih memakai fold yang sama.
- Penolakan Non-Hewan: foto kendaraan CIFAR-10 ditolak 84.5%, sintetis 97.0%; tetapi 6.5% hewan pseudo-unknown ikut ditolak.
- Taksonomi ditulis manual; backbone tidak di-fine-tune; `dinov2_vitb14` tidak diekstrak (CPU).


## Evaluasi Ground Truth (Seksi 15)

- Gambar test terpetakan via MD5: 2323/2323.
- Known leaf accuracy: 0.8653; leaf retention: 0.8782; akurasi kondisional di leaf: 0.9852; tanpa near-duplicate train: 0.8392.
  Selisih dengan closed-set (0.9627) terutama berasal dari ~12.2% known yang tidak lolos threshold dan dinaikkan ke kelompok taksonomi: biaya yang dibayar untuk menekan mislabel unknown.
- Proxy vs GT: retention known proxy 0.8542 vs GT 0.8653; mislabel proxy 0.0759 vs GT 0.0810.
- Unknown, pohon clustering (lama): tepat 0.7388, salah cabang 0.0886, root 0.1234, mislabel 0.0492, OOD 0.0000.
- Unknown, rute taksonomi (baru): tepat 0.7858, salah cabang 0.0288, root 0.0833, mislabel 0.0810, OOD 0.0212.
- Unknown: mislabel (leaf) 0.0810, root 0.0833, OOD 0.0212.
- Aturan Non-Hewan: hewan unknown nyata salah ditolak 0.0212; foto kendaraan CIFAR-10 ditolak 0.8450 (Tabel D).
- HA sebenarnya 0.8791 vs proxy 0.8345 (selisih +0.0446).
- Apa yang gagal: 2.1% unknown (semuanya hewan) salah ditolak sebagai Non-Hewan: threshold root terlalu ketat untuk hewan yang jauh dari 60 kelas known; Akurasi leaf known 86.5% (<90%).
