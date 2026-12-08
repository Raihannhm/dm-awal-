# HOSR — Hierarchical Open-Set Recognition (60 hewan)

Klasifikasi 60 spesies hewan known yang **tidak memaksa** gambar asing menjadi
spesies yang salah. Setiap gambar mendapat salah satu dari empat keluaran:

| Keluaran | Arti |
|---|---|
| `leaf` | nama spesies (lolos threshold leaf) |
| `sub_cluster` | nama kelompok taksonomi, mis. *Karnivora*, *Burung*, *Invertebrata* |
| `root` | `Hewan` (hewan, tetapi kelompoknya tidak bisa ditentukan) |
| `out_of_domain` | `Non-Hewan` (terlalu jauh dari semua data latih) |

## Alur
```
foto ─► fitur DINOv2 ViT-S/14 (beku) ─► dekat salah satu dari 60 spesies?  ── ya ─► "singa"
                                         │ tidak
                                         ▼
                                       masih mirip hewan? ── tidak ─► "Non-Hewan"
                                         │ ya
                                         ▼
     fitur CLIP ViT-B/16 (beku) ─► k prototipe spesies terdekat voting di pohon taksonomi
                                    (sub-kelompok → kelompok → vertebrata/invertebrata)
                                    tingkat pertama dengan suara ≥ alpha ─► "Karnivora"
                                    tidak ada yang sepakat ─► "Hewan"
```
Threshold leaf/root dan parameter rute (`k`, `alpha`) dikalibrasi dari train
lewat 12 class-fold *pseudo-unknown*; gambar yang dipakai mengukur retention
tidak ikut membangun prototipe. Data GT hanya dipakai di Seksi 15 untuk evaluasi.

## Seksi notebook (`src/sec_*.py`)
| No | Isi |
|---|---|
| 0 | setup, seed, konfigurasi |
| 1 | scan dataset + metadata, muat taksonomi |
| 2 | EDA & deteksi duplikat (MD5 + pHash) |
| 3 | desain validasi: 5-fold grouped, 12 class-fold (fit/probe/unknown) |
| 4 | validasi cache fitur multi-backbone |
| 5 | pilih backbone leaf (M1-M3), ablation PCA, pilih backbone rute (M6) |
| 6 | pohon taksonomi + gambar |
| 7 | kalibrasi threshold leaf/root + rute taksonomi |
| 8 | prediksi & `predict_image` |
| 9 | evaluasi Tabel A-E (proxy) |
| 10 | visualisasi |
| 11 | export `results_test.csv`, `config.json` |
| 12 | ablasi A1-A7 |
| 13 | diskusi, batasan, audit artefak |
| 14 | ringkasan + `FINAL_REPORT.md` |
| 15 | evaluasi ground truth (30 unknown nyata) |

## Struktur folder
```
src/                  seksi notebook (format percent)
build_notebook.py     rakit src/ -> notebook_hosr.ipynb (+ --execute)
hosr/                 helper: data, splits, features, openset, taxonomy, io
extract_features.py   ekstraksi fitur per backbone -> outputs/cache/features/
configs/taxonomy.json            taksonomi 60 kelas known (dipakai inferensi)
configs/gt_unknown_taxonomy.json taksonomi 30 kelas unknown (hanya Seksi 15)
scripts/check_gt_taxonomy_gbif.py cek taksonomi unknown ke GBIF -> outputs/tables/gt_taxonomy_gbif_check.csv
outputs/artifacts/    semua yang dibutuhkan predict_image
outputs/tables, figures/  hasil tiap seksi
outputs/baseline/     hasil metode lama (pohon clustering) sebagai pembanding
tests/                pytest
```

## Menjalankan
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# data: data/train/<kelas>/*.jpg dan data/test/*.jpg (dataset Kaggle)
# GT (khusus Seksi 15): animals/<kelas>/*.jpg dari "Animal Image Dataset 90 different animals"
# OOD nyata (Tabel D): outputs/cache/cifar/cifar-10-python.tar.gz (CIFAR-10 versi python;
#   batch dicek MD5 resmi; bila tidak ada, Tabel D hanya memakai probe sintetis)
python extract_features.py            # hanya bila cache fitur belum ada
MPLBACKEND=Agg python build_notebook.py --execute   # -> notebook_hosr_executed.ipynb
python -m pytest -q tests
```
`data/` dan `animals/` tidak di-commit. Path gambar disusun ulang dari
`image_id`, jadi cache di `outputs/cache/` valid di mesin mana pun.
Keputusan desain & riwayatnya: `outputs/DECISIONS.md`; masalah terbuka:
`outputs/ISSUES.md`.
