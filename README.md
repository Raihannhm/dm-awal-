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
Leaf: tiap kelas diwakili `k` prototipe KMeans (modul clustering); threshold
per kelas = `mean + gamma x std` jarak out-of-fold sampel kelas itu ke
prototipenya (deteksi anomali z-score). `k` dan `gamma` dipilih lewat 12
class-fold *pseudo-unknown* (retention >= 0.85, lalu mislabel minimum);
threshold root dan parameter rute (`k`, `alpha`) juga dikalibrasi dari train.
Gambar yang dipakai mengukur retention tidak ikut membangun prototipe. Data GT
hanya dipakai di Seksi 14 untuk evaluasi.

## Seksi notebook (`src/sec_*.py`)
Semua kode ada di notebook: fungsi bantu ditulis di seksi tempat fungsi itu
pertama kali dipakai (sel "Fungsi bantu").

| No | Isi |
|---|---|
| 0 | setup, seed, konfigurasi |
| 1 | scan dataset + metadata, muat taksonomi |
| 2 | EDA & deteksi duplikat (MD5 + pHash) |
| 3 | desain validasi: 5-fold grouped, 12 class-fold (fit/probe/unknown) |
| 4 | validasi cache fitur multi-backbone |
| 5 | pilih backbone leaf (M1-M3), tanpa PCA |
| 6 | pohon taksonomi + gambar, pilih backbone rute (M6) |
| 7 | kalibrasi threshold leaf (k x gamma), root, dan rute taksonomi |
| 8 | prediksi & `predict_image` |
| 9 | evaluasi Tabel A-E (proxy nested, CIFAR-10 non-hewan) |
| 10 | visualisasi |
| 11 | export `results_test.csv`, `config.json` |
| 12 | ablasi A1-A4 (satu tabel) |
| 13 | diskusi, batasan, ringkasan + `FINAL_REPORT.md` |
| 14 | evaluasi ground truth (30 unknown nyata) |

## Skenario Uji Coba

Skenario uji coba dan evaluasi untuk memvalidasi metode. Status di bawah hanya
disebut "sudah dijalankan" bila datanya tersedia; data yang tidak ada dilewati
dengan alasan jelas.

1. **Closed-Set 5-Fold Grouped CV (Tabel A)** — menguji akurasi dan macro-F1 pada 60 spesies *known* menggunakan `StratifiedGroupKFold` (`dup_group` MD5 + pHash agar gambar kembar tidak bocor antar fold).
2. **Open-Set *Pseudo-Unknown* 12 Class-Fold *Nested CV* (Tabel B, C, C2, C3)** — menyembunyikan ±18 dari 60 kelas sebagai *pseudo-unknown* (mencakup skenario ada kerabat dan tanpa kerabat), sedangkan sisa kelas dibagi menjadi `fit` dan `probe`. Di dalam protokol ini diukur *leaf retention* pada split `probe`, *mislabeling*, AUROC, skor *Hierarchical Appropriateness* (HA), sebaran hasil (`tepat`, `salah_cabang`, `terlalu_umum`, `mislabel`, `ood`), dan spesifisitas tingkat label.
3. **Out-of-Domain Nyata — CIFAR-10 Kendaraan (Tabel D)** — menguji tahap penolakan `Non-Hewan` pada 400 gambar non-hewan nyata (pesawat, mobil, kapal, truk) yang batch arsipnya diverifikasi MD5 resmi. Status: sudah dijalankan bila arsip CIFAR tersedia; dilewati bila tidak.
4. **Observasi Test Tanpa Label & *Sanity Probe* Duplikat (Tabel E)** — memantau distribusi level prediksi pada data test serta memverifikasi 200 gambar test *near-duplicate* train tetap mendarat di `leaf`.
5. **Tes Prediksi (`tests/test_predict.py`)** — menguji batas threshold inklusif (jarak tepat di threshold = `leaf`, sedikit di atasnya = bukan `leaf`), satu kasus sintetis untuk tiap level (`leaf`, `sub_cluster`, `root`, `out_of_domain`) termasuk `prediction`, `level`, `node_id`, dan `path`, serta `predict_image` == `predict_batch` pada gambar yang sama. Status: sudah dijalankan; tes gambar asli ditandai `slow` dan dilewati bila data/bobot tidak tersedia.
6. **Studi Ablasi A1–A4 (Seksi 12)** — membandingkan alternatif backbone *leaf* (A1), jumlah prototipe KMeans `k` (A2), backbone *rute* (A3), dan target *retention* 0,80 / 0,85 / 0,90 (A4).
7. **Evaluasi Ground Truth 90 Kelas (Seksi 14)** — pengujian akhir tanpa mengubah parameter pada data test berlabel asli (`animals/`, dipetakan via MD5 setelah membuang duplikat train): 60 kelas *known* dan 30 kelas *unknown* nyata (dibandingkan dengan baseline pohon clustering).
8. **Tes Unit (`tests/`)** — `pytest` memverifikasi MD5/pHash & loader CIFAR-10 (`test_data.py`), jarak bank/z-score & pembagian fold (`test_openset.py`), struktur pohon/routing/konsistensi JSON (`test_taxonomy.py`), prediksi & batas threshold (`test_predict.py`), input aneh/rusak (`test_input_robustness.py`), serta perakitan notebook (`test_build_notebook.py`). Status: sudah dijalankan.
9. **Non-Hewan Beragam per Kategori** — `scripts/eval_ood_categories.py` membaca `data/ood/<kategori>/*.jpg` untuk **Food, Human, Plant, Room And Street, Vehicle** (nama folder asli diikuti persis), lalu menulis tingkat penolakan per kategori ke `outputs/tables/table_ood_categories.csv` dan grafik `outputs/figures/ood_rejection_by_category.png`. Status: sudah dijalankan. Boneka/kartun **tidak dites** karena foldernya tidak ada; skrip melewati folder yang tidak ada. Tidak ada tuning berdasarkan hasil OOD ini.
10. **Ketahanan Prediksi** — `scripts/eval_robustness.py` menerapkan blur, gelap, crop, dan rotasi pada sampel `data/test` dengan seed tetap, lalu melaporkan persentase prediksi yang berubah ke `outputs/tables/robustness_report.csv`. Ini laporan, bukan pass/fail. Status: sudah dijalankan dengan sampel kecil (5 gambar).
11. **Input Aneh** — `tests/test_input_robustness.py` memverifikasi grayscale, PNG transparan (RGBA), gambar sangat kecil, dan file rusak (harus diproses atau memberi error yang jelas). Status: sudah dijalankan bersama `pytest`.
12. **Visualisasi UMAP & PCA** — `scripts/plot_umap.py` memproyeksikan cache fitur train DINOv2 (ruang leaf) dan CLIP (ruang rute) ke 2D dengan metric cosine dan seed tetap, diwarnai per kelompok taksonomi. Satu plot tambahan membandingkan known train dengan `data/ood` per kategori di ruang DINOv2. PCA 2D dibuat dari data yang sama sebagai pembanding. **UMAP dan PCA hanya visualisasi; keduanya tidak dipakai untuk prediksi, threshold, atau artefak.** Status: sudah dijalankan; figur di `outputs/figures/`.
13. **Penjelasan SHAP** — `app/explain.py` memakai partition explainer dengan image masker blur. Yang dijelaskan: skor kedekatan leaf (negatif jarak cosine ke prototipe terdekat kelas teratas), kemiripan cosine CLIP ke prototipe rute di kelompok hasil `sub_cluster`, dan jarak cosine ke centroid root untuk `root`/Non-Hewan. Di app tombol **Jelaskan** terpisah dengan `max_evals` yang bisa diatur (default 50); prediksi biasa tidak menghitung SHAP. Contoh per level dan waktu per gambar ditulis oleh `scripts/explain_shap.py` ke `outputs/figures/shap_*.png` dan `outputs/tables/shap_timing.csv`. Status: sudah dijalankan; SHAP **tidak** masuk jalur prediksi.
14. **Gerbang Hewan Zero-Shot** — `scripts/eval_clip_animal_gate.py` menguji CLIP ViT-B/16 (`openai`) sebagai gerbang hewan vs non-hewan pada split 50/50 `data/ood` dengan duplikat dikelompokkan. Ambang margin dipilih dari train animals (minimal 99% lolos). Hasil uji: penolakan Non-Hewan naik dari 19,5/9,1/14,0/39,9/36,1% menjadi 99,5/60,8/96,1/97,9/68,2% untuk Food/Human/Plant/Room And Street/Vehicle. Konfigurasi produksi ada di `configs/animal_gate.json`; app memakai gerbang ini **OR** pipeline tanpa mengubah artefak atau `results_test.csv`. Status: sudah dijalankan; titik lemah Human dan Vehicle.

## Struktur folder
```
src/                  seksi notebook (format percent)
build_notebook.py     rakit src/ -> notebook_hosr.ipynb (+ --execute)
extract_features.py   ekstraksi fitur per backbone -> outputs/cache/features/ (mandiri)
configs/taxonomy.json            taksonomi 60 kelas known (dipakai inferensi)
configs/animal_gate.json         gerbang hewan zero-shot (dipakai app)
configs/gt_unknown_taxonomy.json taksonomi 30 kelas unknown (hanya Seksi 14)
scripts/check_gt_taxonomy_gbif.py cek taksonomi unknown ke GBIF -> outputs/tables/gt_taxonomy_gbif_check.csv
scripts/eval_ood_categories.py     tingkat penolakan per kategori data/ood/
scripts/eval_clip_animal_gate.py   eksperimen gerbang hewan zero-shot
scripts/plot_umap.py               UMAP & PCA 2D (visualisasi saja, bukan prediksi)
scripts/explain_shap.py            contoh heatmap SHAP + waktu per gambar
app/                  web app Gradio (prediksi + gerbang + tombol Jelaskan terpisah)
app/animal_gate.py    skor CLIP zero-shot dan penerapan gerbang
outputs/artifacts/    semua yang dibutuhkan predict_image
outputs/tables, figures/  hasil tiap seksi
outputs/baseline/     hasil metode lama (pohon clustering) sebagai pembanding
tests/                pytest (memuat fungsi bantu langsung dari src/ lewat ast)
```

## Menjalankan
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# data: data/train/<kelas>/*.jpg dan data/test/*.jpg (dataset Kaggle)
# GT (khusus Seksi 14): animals/<kelas>/*.jpg dari "Animal Image Dataset 90 different animals"
# OOD nyata (Tabel D): outputs/cache/cifar/cifar-10-python.tar.gz (CIFAR-10 versi python;
#   batch dicek MD5 resmi; bila tidak ada, Tabel D dilewati)
python extract_features.py            # hanya bila cache fitur belum ada
MPLBACKEND=Agg python build_notebook.py --execute   # -> notebook_hosr_executed.ipynb
python scripts/eval_ood_categories.py # -> tabel + bar chart OOD per kategori
python scripts/eval_clip_animal_gate.py # -> evaluasi gerbang hewan zero-shot
python scripts/plot_umap.py           # -> UMAP/PCA (visualisasi, bukan prediksi)
python scripts/explain_shap.py        # -> contoh SHAP + outputs/tables/shap_timing.csv
python -m pytest -q tests
```

App (opsional): `pip install -r app/requirements.txt` lalu `python app/main.py`.
Tombol **Klasifikasi** tetap cepat; tombol **Jelaskan** menghitung SHAP hanya
saat diklik. Pada mesin ini, `max_evals=100` memakan rata-rata 54,8 detik per
gambar (leaf 64,1 s; sub_cluster 22,8 s; root 66,3 s; Non-Hewan 65,9 s), jadi
default app dibuat lebih kecil.
`data/` dan `animals/` tidak di-commit. Path gambar disusun ulang dari
`image_id`, jadi cache di `outputs/cache/` valid di mesin mana pun.
Keputusan desain & riwayatnya: `outputs/DECISIONS.md`; masalah terbuka:
`outputs/ISSUES.md`; penjelasan kode per seksi: `PENJELASAN_KODE.md`.
