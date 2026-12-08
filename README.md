# HOSR — Hierarchical Open-Set Recognition (60 hewan)

Klasifikasi 60 spesies hewan known yang **tidak memaksa** gambar asing menjadi
spesies yang salah. Setiap gambar mendapat salah satu dari empat keluaran:

| Keluaran | Arti |
|---|---|
| `leaf` | nama spesies (kelas known, lolos threshold leaf) |
| `sub_cluster` | nama kelompok taksonomi, mis. *Karnivora*, *Burung*, *Invertebrata* |
| `root` | `Hewan` (hewan, tetapi kelompoknya tidak bisa ditentukan) |
| `out_of_domain` | `Non-Hewan` (terlalu jauh dari semua data latih) |

## Cara kerja singkat
1. **Leaf**: fitur DINOv2 ViT-S/14 (beku), bank 3 prototipe per kelas, dan threshold per kelas yang dikalibrasi out-of-fold (Seksi 8).
2. **OOD**: jarak ke centroid root > `tau_root`.
3. **Rute taksonomi**: fitur CLIP ViT-B/16 (beku). Lima prototipe kelas terdekat memberi suara berbobot kemiripan pada pohon di `configs/taxonomy.json` (Hewan → Vertebrata/Invertebrata → kelompok → sub-kelompok → spesies). Tingkat diperiksa dari yang paling spesifik; tingkat pertama dengan porsi suara ≥ α menjadi keluaran. `k` dan `α` dikalibrasi lewat 12 class-fold (Seksi 8); GT tidak pernah dipakai untuk tuning.

Tidak ada backbone yang di-fine-tune. Pohon clustering lama (agglomerative, Seksi 6–7) tetap dibangun: dipakai untuk kalibrasi threshold leaf/root dan sebagai baseline pembanding.

## Struktur folder
```
src/sec_00..16_*.py   seksi notebook (format percent)
build_notebook.py     rakit src/ -> notebook_hosr.ipynb (+ --execute)
hosr/                 paket helper: data, splits, features, tree, taxonomy, io
hosr_utils.py         re-export hosr/ (untuk import lama)
extract_features.py   ekstraksi fitur per backbone -> outputs/cache/features/
configs/taxonomy.json            taksonomi 60 kelas known (dipakai inferensi)
configs/gt_unknown_taxonomy.json taksonomi 30 kelas unknown (hanya Seksi 16)
outputs/              artefak, tabel, figur, laporan (FINAL_REPORT.md, DECISIONS.md)
outputs/baseline/     prediksi pipeline lama (pohon clustering), dibekukan
tests/                pytest
```

## Menjalankan
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# data: data/train/<kelas>/*.jpg dan data/test/*.jpg (dataset Kaggle)
# GT (khusus Seksi 16): animals/<kelas>/*.jpg dari "Animal Image Dataset 90 different animals"
python extract_features.py            # hanya bila cache fitur belum ada
MPLBACKEND=Agg python build_notebook.py --execute   # -> notebook_hosr_executed.ipynb
python -m pytest -q tests
```
`data/` dan `animals/` tidak di-commit (lihat `.gitignore`). Path gambar
disusun ulang dari `image_id`, jadi cache di `outputs/cache/` tetap valid di
mesin mana pun.

## Berkas keluaran utama
- `outputs/results_test.csv`: prediksi test (prediction, level, path taksonomi, route_share)
- `outputs/FINAL_REPORT.md`: ringkasan metrik + evaluasi GT
- `outputs/tables/table_GT_old_vs_new.csv`: pipeline lama vs baru pada unknown GT
- `outputs/artifacts/`: semua yang dibutuhkan `predict_image` (threshold, bank prototipe, taxonomy_tree.json, route_prototypes.npy)
