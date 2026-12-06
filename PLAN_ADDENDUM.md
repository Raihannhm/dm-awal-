# PLAN_ADDENDUM - Penegasan, Perbaikan, dan Perintah Kerja per Fase

> Dokumen ini **melengkapi dan mengoreksi** `revisi.md`. Jika bertentangan, **addendum ini menang**.
> Tujuan: notebook final yang jelas, bagus dibaca, dan selesai dieksekusi.

---

## A. Konteks & Keluaran Inti (dari proposal proyek)

- Judul: *Hierarchical Open-Set Recognition pada Dataset Gambar Hewan Menggunakan Agglomerative Clustering dan Adaptive Scope Widening*.
- Data: train 2.598 gambar berlabel (60 kelas known); test 2.323 gambar **tanpa label**, berisi campuran kelas known dan kelas unknown (perkiraan +-30 kelas, **tidak ada ground truth**).
- Prinsip: *graceful abstraction*. Gambar dari kelas tak dikenal **tidak dipaksa** menjadi spesies salah dan **tidak sekadar ditolak sebagai "Unknown"**, tetapi dinaikkan ke kategori induk yang bermakna.
- Empat kemungkinan keluaran per gambar (kolom `level`):
  1. `leaf`: nama kelas spesifik (mis. `pigeon`)
  2. `sub_cluster`: nama kelompok bermakna (mis. `Burung`)
  3. `root`: kategori paling umum (mis. `Hewan`)
  4. `out_of_domain`: di luar domain (mis. `Non-Hewan`)
- Metrik yang dijanjikan di proposal: Accuracy, F1, **FPR95, AUROC, Mislabeling Rate, Hierarchical Appropriateness (HA), Leaf Retention Rate (LRR)**. Semuanya wajib muncul (definisi di bagian H).

## B. Pemetaan Penomoran, Berkas, dan Fase

Penomoran notebook = nomor berkas `src/sec_XX_*.py` (**berbeda** dari nomor Seksi di `revisi.md`; kolom kanan = rujukan di revisi).

| Berkas | Isi | Seksi di revisi.md | Fase |
|---|---|---|---|
| `sec_00_setup.py` | Setup, CFG, seed, cek paket | 0 | 1 |
| `sec_01_discovery.py` | Scan dataset, metadata, taksonomi | 1 | 1 |
| `sec_02_eda_duplikat.py` | EDA, duplikat, `dup_group`, sanity probe | 2 | 1 |
| `sec_03_validasi.py` | 5-fold grouped + 6 class-fold disjoint | 4 | 1 |
| `sec_04_preprocessing_extraction.py` | Preprocessing, muat/validasi cache fitur | 3 | 2 |
| `sec_05_backbone_selection.py` | Perbandingan backbone, ablation PCA, ruang final | 5 | 2 |
| `sec_06_hierarchy.py` | Prototipe kelas, linkage, `tree.json` | 6 | 3 |
| `sec_07_naming.py` | Draft nama sub-cluster otomatis, `hierarchy_labels.json` | 7 | 3 |
| `sec_08_thresholds.py` | Adaptive threshold otomatis + kalibrasi | 8 | 4 |
| `sec_09_predict.py` | `predict_hierarchical`, `predict_image` | 9 | 4 |
| `sec_10_eval.py` | Tabel A-E | 10 | 5 |
| `sec_11_viz.py` | Visualisasi lengkap | 11 | 5 |
| `sec_12_export.py` | `results_test.csv`, `config.json`, artefak | 12 | 5 |
| `sec_13_ablation.py` | Ringkasan ablasi A1-A5 | 13 | 5 |
| `sec_14_discussion.py` | Diskusi, batasan, reproducibility | 14 | 5 |
| `sec_15_summary.py` | **Ringkasan: gambar unknown masuk ke mana & berlabel apa** | (baru) | 5 |

Fase 1 = sec_00-03, Fase 2 = sec_04-05, Fase 3 = sec_06-07, Fase 4 = sec_08-09, Fase 5 = sec_10-15 + verifikasi akhir.

## C. Backbone (koreksi dari revisi.md: gunakan model pretrained yang kuat, termasuk BioCLIP)

**Kandidat (7):**

| Nama cache | Model | Catatan |
|---|---|---|
| `resnet50`, `efficientnet_b0`, `clip_vitb16`, `dinov2_vits14`, `dinov2_vitb14` | sudah diekstrak di v2 | **pakai ulang** setelah validasi hash/urutan; jika cache tidak ada atau hash beda, ekstrak ulang |
| `bioclip` | `open_clip` `hf-hub:imageomics/bioclip` (ViT-B/16, dilatih dengan taksonomi biologis) | **kandidat utama** |
| `bioclip2` | `open_clip` `hf-hub:imageomics/bioclip-2` (ViT-L/14) | kandidat utama; jika unduhan/inferensi gagal atau terlalu lambat, lewati dan catat di ISSUES.md |

- Semua backbone **beku** (tanpa fine-tuning). Fitur = `encode_image` (CLIP-family) atau CLS/pooled (lainnya), lalu L2-normalisasi.
- Preprocessing identik untuk semua backbone: `AspectResizePad` yang sama dengan v2 (cek `utils.py` agar fitur baru sebanding dengan cache lama), lalu normalisasi mean/std **milik masing-masing model** (untuk model open_clip ambil dari `Normalize` pada transform bawaannya).
- Ekstraksi lewat `extract_features.py --backbone <nama>` (resumable, menulis `outputs/cache/features/<nama>/F_train.npy`, `F_test.npy`, `order_hash.txt`, log ke `outputs/logs/`). Ukur waktu pada 100 gambar dulu dan catat.

**Metrik pemilihan (semua dihitung pada 6 class-fold / 5-fold grouped):**

| Kode | Metrik | Bobot |
|---|---|---|
| M1 | Closed-set: accuracy & macro-F1 (nearest prototype cosine) | 0.15 |
| M2 | AUROC (dan FPR95) pemisahan known vs pseudo-unknown memakai jarak ke prototipe terdekat | 0.20 |
| M3 | Kualitas hierarki 60 kelas: cophenetic correlation (0.10) + **taxonomic ARI** (0.15) (ARI antara potongan pohon di k = jumlah `coarse_group` dan label `coarse_group`) | 0.25 |
| M4 | Keterpisahan: rasio within vs between class (cosine) | 0.10 |
| M5 | **HA rata-rata scope widening** dengan parameter default (kuantil 0.95, skala 1.0) pada 6 class-fold. Ini metrik yang paling dekat dengan tujuan akhir | 0.30 |

Normalisasi min-max antar kandidat; skor komposit = jumlah berbobot. Jika selisih skor puncak < 1 std antar fold, pilih model yang lebih ringan. **Laporkan tabel lengkap dan peringkat per metrik**, bukan hanya pemenang. Ablation PCA `{tanpa, 64, 128, 256} x whiten {ya, tidak}` pada backbone terpilih, pilih dengan rata-rata (M2, taxonomic ARI, M5). Simpan `outputs/artifacts/space_final.joblib` berisi `{backbone, pca, dim, whiten}` dan `Z_train.npy`/`Z_test.npy` (L2 -> PCA -> L2).

## D. Hierarki Kelas (Seksi 6)

- Prototipe kelas = rata-rata fitur sampel train kelas itu, lalu L2-normalisasi (di ruang final).
- Linkage dibandingkan: `average` (cosine), `complete` (cosine), `ward` (Euclidean pada vektor L2). Pilih dengan: cophenetic correlation + taxonomic ARI (gabungan rata-rata), simpan `outputs/tables/linkage_comparison.csv`.
- Centroid node internal $\mu_v$ = L2-normalisasi dari **rata-rata prototipe kelas anggota** (bobot sama per kelas, tidak terpengaruh imbalance).
- Format `outputs/artifacts/tree.json` (**wajib persis**, dipakai `check_phase.py`):

```json
{"root_id": 118,
 "linkage": "average",
 "nodes": [
   {"node_id": 0, "parent_id": 65, "children_ids": [], "is_leaf": true,
    "class_name": "antelope", "depth": 7, "merge_distance": 0.0,
    "member_classes": ["antelope"]},
   {"node_id": 60, "parent_id": 118, "children_ids": [3, 41], "is_leaf": false,
    "class_name": null, "depth": 5, "merge_distance": 0.31,
    "member_classes": ["cat", "tiger"]}
 ]}
```
Pohon biner penuh (60 leaf + 59 internal = 119 node). `node_id` 0..59 = leaf (urutan kelas alfabetis), 60.. = internal sesuai urutan merge scipy. `parent_id` root = `null`.

## E. Penamaan Sub-Cluster: Draft Otomatis, Bisa Ditimpa Manual

Karena pengerjaan otonom, nama **diisi otomatis sebagai draft** dari taksonomi (`outputs/tables/taxonomy.csv`: kolom `coarse_group`, `class`, `vertebrate_status`), lalu pengguna bisa mengedit manual dan menjalankan ulang dari `sec_07`. Penamaan **tidak** memengaruhi threshold dan tidak memakai label test.

Algoritma `auto_label_nodes(tree, taxonomy)`:
1. Untuk tiap node internal, hitung mayoritas taksonomi dengan urutan **paling spesifik dulu**: `coarse_group` -> `class` -> `vertebrate_status`. Ambil level pertama yang purity-nya (>= 0.75 anggota satu nilai) terpenuhi; label = nama Indonesia dari nilai itu (agen membuat kamus nama Indonesia dari nilai yang benar-benar ada di `taxonomy.csv`, mis. Aves -> `Burung`, Insecta -> `Serangga`, Fish -> `Ikan`).
2. Node **aktif** jika: `n_anggota >= 3` dan punya label, dan label berbeda dari label parent-nya (rantai node dengan label sama: hanya yang paling atas aktif), atau node adalah root.
3. Root selalu aktif, label `Hewan`. `out_of_domain_label` = `Non-Hewan`.
4. Node tanpa label (purity rendah) -> `active: false` (scope widening melompati node itu).
5. Aturan yang sama dipakai otomatis pada pohon di tiap class-fold (hanya penentuan `active`; evaluasi hierarki memakai `member_classes` + taksonomi, **bukan string label**, sehingga tidak sirkular).

Format `configs/hierarchy_labels.json`:

```json
{"root_id": 118, "out_of_domain_label": "Non-Hewan", "reviewed": false,
 "nodes": [{"node_id": 118, "member_classes": ["..."], "label": "Hewan",
            "active": true, "label_source": "auto_draft_taxonomy", "purity": 0.55}]}
```
Jika berkas sudah ada dengan `"reviewed": true`, **jangan ditimpa** (itu hasil edit manual pengguna). Tulis juga `outputs/tables/hierarchy_labels_preview.csv` (node, anggota, label, aktif, purity) untuk memudahkan review.

## F. Adaptive Threshold Otomatis (koreksi penting: gunakan jarak out-of-fold)

Jarak sampel train ke prototipenya sendiri **terlalu optimis** (sampel ikut membentuk prototipe), sehingga threshold terlalu ketat dan banyak known salah naik scope. Karena itu:

1. **Distribusi jarak per node $D_v$ dihitung out-of-fold:** untuk tiap fold dari 5-fold grouped, bangun prototipe/centroid dari bagian train fold, hitung $d_v(x)=1-\cos(x,\mu_v)$ untuk sampel **validasi** yang kelasnya anggota node $v$; gabungkan seluruh fold. Berlaku untuk leaf maupun node internal.
2. Tiga formula (revisi.md Seksi 8) dengan satu parameter dasar masing-masing: A kuantil `q` in {0.90, 0.925, 0.95, 0.975, 0.99}; B `median + beta*1.4826*MAD`, beta in {1, 1.5, 2, 2.5, 3, 4}; C `mean + gamma*std`, gamma in {1, 1.5, 2, 2.5, 3}.
3. Dua **skala global** tambahan: `s_leaf` dan `s_int` in {0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15} (dikalikan ke threshold leaf dan node internal). Alasan: unknown harus gagal di leaf tetapi lolos di induknya, jadi leaf dan internal wajar punya kekencangan berbeda.
4. **Monotonisitas** (bottom-up): `tau_parent = max(tau_parent, max(tau_children))`. Berlaku pada semua node (aktif maupun tidak).
5. **Kalibrasi pada 6 class-fold:** pada tiap fold, pohon + centroid dibangun hanya dari kelas `K_f` (data train partisi dev); $D_v$ diturunkan dengan inner grouped 3-fold OOF pada data itu; probe known = val dari `K_f`, probe pseudo-unknown = semua gambar kelas `U_f`. Hitung jarak/leaf-terdekat sekali per fold lalu evaluasi seluruh grid secara **vektor** (numpy), jangan loop per gambar per konfigurasi.
6. **Objektif:** maksimalkan HA rata-rata pseudo-unknown **dengan kendala** sample-level known leaf retention >= 0.90. Jika tidak ada konfigurasi memenuhi, pilih retention tertinggi. Seri -> mislabeling rate lebih rendah. Pilih memakai rata-rata 6 fold dan laporkan std.
7. Simpan `outputs/tables/threshold_calibration_grid.csv` (semua konfigurasi), `threshold_formula_comparison.csv` (terbaik per formula: retention, mislabel, HA), `outputs/artifacts/node_thresholds.json`:

```json
{"formula": "A", "params": {"q": 0.95, "s_leaf": 1.0, "s_int": 1.05},
 "thresholds": {"0": 0.21, "60": 0.34, "118": 0.52}}
```
Threshold final di node memakai $D_v$ OOF dari **seluruh train** (pohon penuh 60 kelas) dengan parameter terbaik hasil kalibrasi.

## G. Prediksi & Skema Keluaran

- Algoritma `predict_hierarchical` = pseudocode revisi.md Seksi 9 (leaf terdekat -> naik ke ancestor **aktif** pertama yang lolos threshold -> root lolos -> sisanya `out_of_domain`).
- Aturan **margin** (ablasi A5): leaf hanya diterima jika `d_leaf <= tau_leaf` **dan** (`d_2 - d_1 >= m`), dengan `m` dari kuantil kecil distribusi margin known OOF (kandidat 0.05, 0.10, 0.20). Dipakai hanya jika menurunkan mislabeling rate tanpa menurunkan retention > 1 poin.
- Keluaran per gambar: `{prediction, level, node_id, distance, threshold, nearest_leaf, nearest_leaf_distance, path}`.
- `outputs/results_test.csv` kolom wajib: `image_id, prediction, level, node_id, distance, threshold, nearest_leaf, nearest_leaf_distance, path` (`level` in `leaf|sub_cluster|root|out_of_domain`).
- `outputs/summary_by_level.csv`: jumlah gambar per (level, prediction).
- `predict_image(path)` memuat artefak dari disk (space_final, tree, thresholds, labels) dan harus berjalan tanpa variabel notebook.
- Uji asap `outputs/tables/predict_smoke_test.json`: >= 6 gambar (2 train, 2 val/pseudo-unknown, 2 test) beserta keluarannya.

## H. Definisi Metrik (tegas)

- **Jarak pohon** `d(a,b)` = jumlah sisi pada jalur antara node a dan b di pohon fold itu; node virtual `OOD` terhubung ke root dengan satu sisi tambahan. `d_max` = `2*tinggi_pohon + 1`.
- **Node ideal** sampel: known -> leaf kelasnya. Pseudo-unknown kelas `u` -> LCA semua kelas known di fold yang sama `coarse_group` dengan `u`; jika hanya satu kelas sepadan -> parent leaf itu; jika tidak ada -> root.
- **HA** = rata-rata `1 - d(ideal, pred)/d_max` (known dan pseudo-unknown dilaporkan terpisah).
- **Mislabeling Rate** = % pseudo-unknown yang diprediksi di `leaf` mana pun (kelas unknown pasti bukan leaf). Dilaporkan juga `known wrong-leaf rate`.
- **Empat hasil pseudo-unknown** (Tabel C, jumlahnya 100%): (1) `tepat`: naik ke node non-root yang anggotanya memuat kerabat `coarse_group` yang sama; (2) `terlalu_umum`: root; (3) `salah_cabang`: node non-leaf tanpa kerabat; (4) `mislabel`: leaf. Plus `ood` bila lolos root.
- **Leaf Retention (sample)** = % known val yang diprediksi di leaf kelas benarnya. **LRR (class-level, sesuai proposal)** = % kelas dengan retention >= 0.90.
- **AUROC/FPR95**: skor unknown = jarak ke leaf terdekat; positif = pseudo-unknown.
- **Closed-set accuracy/F1**: nearest prototype tanpa threshold, 5-fold grouped.
- Tambahan **Tabel C2 `table_C2_per_class_landing.csv`**: untuk tiap kelas yang ditahan, hasil modal (level, label node) dan proporsinya. Ini menjawab kasus seperti "merpati naik ke Burung".

## I. Visualisasi Wajib (nama berkas dipakai `check_phase.py`; tiap figur juga ditampilkan inline)

| Berkas di `outputs/figures/` | Isi |
|---|---|
| `backbone_comparison.png` | Heatmap/bar M1-M5 + skor komposit tiap backbone |
| `dendrogram_labeled.png` | Dendrogram **horizontal** besar (tinggi >= 16 inci): nama leaf berwarna per `coarse_group`, `node_id` di tiap percabangan, nama sub-cluster aktif dalam kotak tebal, dan $\tau$ pada node aktif (versi akhir setelah Fase 4; Fase 3 tanpa $\tau$) |
| `tradeoff_curve.png` | Known leaf retention vs mislabeling rate untuk 3 formula, titik terpilih ditandai |
| `distance_distributions.png` | Histogram jarak known vs pseudo-unknown di level leaf, sub-cluster, root dengan garis $\tau$ |
| `scope_widening_examples.png` | Grid >= 12 gambar test: gambar, nama, level, $d/\tau$, **jalur pohon** (leaf -> parent -> ...); tampilkan contoh dari tiap level |
| `pseudo_unknown_examples.png` | Contoh pseudo-unknown validasi dengan kelas aslinya dan tempat mendaratnya |
| `level_distribution.png` | Batang bertumpuk distribusi level: known val, pseudo-unknown (per fold), test |
| `umap_levels.png` | UMAP 2D (train abu-abu, test berwarna menurut level) + panel kedua menurut nama sub-cluster, legenda terbaca. Fallback t-SNE |
| `gallery_levels.png` | Galeri per sub-cluster aktif (>= 8 gambar test per label bila ada) |

Tambahan: heatmap kelas-yang-ditahan x hasil (dari C2) bila sempat.

## J. Out-of-Domain (Tabel D, diagnostik)

Probe OOD = 200 gambar **non-hewan** dari CIFAR-10 (airplane, automobile, ship, truck; 50 per kelas, via `torchvision.datasets.CIFAR10`, di-upsample dengan `AspectResizePad` yang sama). Catat bahwa resolusi rendah membuatnya lebih mudah/aneh daripada foto nyata. Laporkan OOD rejection rate (% jatuh ke `out_of_domain`) dan distribusi level. Jika unduhan gagal: lewati Tabel D, catat di ISSUES.md.

## K. Observasi Test (Tabel E)

- Distribusi level dan label (`summary_by_level.csv`).
- **Sanity probe:** % `cross_dup_test_idx` (+-201) yang jatuh di `leaf` (diharapkan mendekati 100%).
- Kewajaran: proporsi test yang tidak berakhir di leaf dibandingkan perkiraan kasar prior ~1/3 (30 dari 90 kelas, **asumsi** ukuran kelas mirip). Sebutkan sebagai pengecekan, bukan target tuning.
- Kurva sensitivitas: proporsi per level saat `s_leaf` dan `s_int` digeser +-10-20%.
- Daftar 10 label sub-cluster paling banyak menerima gambar test beserta contoh gambarnya.

## L. Fallback Standar (tanpa bertanya)

| Masalah | Tindakan |
|---|---|
| `bioclip2` gagal diunduh/terlalu lambat (> 2 jam) | lewati, catat di ISSUES.md |
| `bioclip` gagal | lanjut tanpa BioCLIP, catat; gunakan CLIP/DINOv2 |
| `open_clip` gagal terpasang | `pip install open_clip_torch` di `.venv`; bila tetap gagal, catat dan lewati kandidat CLIP-family baru |
| UMAP tidak bisa dipasang | t-SNE dari scikit-learn pada PCA 50D |
| CIFAR-10 gagal | lewati Tabel D |
| Eksekusi notebook penuh > 60 menit | perkecil grid kalibrasi atau gunakan subset dengan seed tetap, catat di ISSUES.md |
| GPU OOM | kecilkan batch; fallback CPU |
| Cache fitur v2 tidak cocok (hash/urutan) | ekstrak ulang backbone itu saja |

## M. Perintah Kerja per Fase

Tiap fase dimulai dengan membaca `outputs/PROGRESS.md`, `DECISIONS.md`, `ISSUES.md` (jika ada). Sebelum mengakhiri sesi: pastikan `python build_notebook.py --upto N` berhasil membangun notebook dan semua `src` valid, perbarui PROGRESS.md dan DECISIONS.md. Eksekusi penuh + `python check_phase.py <fase>` dijalankan `run_all.ps1` setelah sesi; jika gagal kamu akan diberi file berisi error untuk diperbaiki (sampai 3 kali).

**Fase 1 (sec_00-03; `--upto 3`)**
- Deteksi path dataset; cek `utils.py` (hanya daftar fungsi). Pakai ulang `outputs/cache/meta.pkl` bila valid, jika tidak scan ulang.
- EDA ringkas (distribusi kelas, resolusi/aspect, brightness, train vs test), duplikat MD5+pHash, `dup_group`, `cross_dup_test_idx`.
- Taksonomi: pakai ulang `outputs/tables/taxonomy.csv` (harus punya `coarse_group`; jika tidak ada, buat dengan pengetahuanmu dan tandai `uncertain` untuk yang ragu).
- Split: 5-fold StratifiedGroupKFold (groups=`dup_group`) dan 6 class-fold disjoint (10 kelas per fold, campuran `coarse_group` seimbang). Simpan `outputs/cache/splits.json`.
- Notebook berisi visual EDA yang jelas dan ringkasan temuan.

**Fase 2 (sec_04-05; `--upto 5`) - dijalankan dalam dua sesi: 2A lalu 2B**
- **2A (sesi pertama):** tulis `extract_features.py` dengan kontrak CLI `python extract_features.py --backbone NAME [--limit N] [--batch-size B]` (NAME in `bioclip`, `bioclip2`, dan nama kandidat lain; **lewati jika cache lengkap dan hash cocok**; `--limit N` hanya untuk uji dan **tidak** menulis cache final). Uji dengan `--limit 100` untuk `bioclip` dan `bioclip2` dan catat detik/gambar di DECISIONS.md. **JANGAN menjalankan ekstraksi penuh**: `run_all.ps1` menjalankannya di luar sesi. Hentikan sesi setelah pengujian lolos.
- **2B (sesi kedua, setelah cache ada):** validasi cache semua kandidat. Jika cache `bioclip`/`bioclip2` tidak ada (ekstraksi gagal), catat di ISSUES.md dan lanjutkan dengan kandidat yang ada.
- Hitung M1-M5, ablation PCA, pilih `BACKBONE_FINAL` dan konfigurasi PCA; simpan `Z_train`, `Z_test`, `space_final.joblib`, `backbone_comparison.csv`, `pca_ablation.csv`, figur.
- M5 membutuhkan fungsi tree/predict sederhana; tulis versi ringkas di `hosr_utils.py` (nanti dipakai ulang Fase 3-4, jangan duplikasi).

**Fase 3 (sec_06-07; `--upto 7`)**
- Prototipe, 3 linkage, `linkage_comparison.csv`, `tree.json`, `linkage_matrix.npy`.
- Draft nama otomatis (bagian E), `hierarchy_labels.json`, preview CSV, `dendrogram_labeled.png` (tanpa $\tau$).
- Di notebook tampilkan tabel: node aktif, label, anggota, purity; dan Temuan: kelompok mana yang rapi dan mana yang campur (mis. kelas yang bergabung karena latar).

**Fase 4 (sec_08-09; `--upto 9`)**
- Jarak OOF per node, 3 formula, kalibrasi pada 6 class-fold (bagian F), threshold monoton, tulis artefak dan `tradeoff_curve.png`.
- Fungsi `predict_hierarchical`/`predict_image`, uji asap, regenerasi `dendrogram_labeled.png` dengan $\tau$.

**Fase 5 (sec_10-15; penuh)**
- Tabel A-E + C2, ablasi A1-A5 (A1-A3 diambil dari tabel Fase 2-3, A4 dari Fase 4, A5 aturan margin dijalankan di sini), semua figur bagian I, export, diskusi, `sec_15_summary` (tabel "unknown masuk ke mana", 3-4 contoh gambar per level, tabel metrik utama, batasan).
- Pastikan `python build_notebook.py` (penuh, tanpa --execute) berhasil; eksekusi penuh -> `notebook_hosr_executed.ipynb` dijalankan `run_all.ps1` dan bila gagal kamu diminta memperbaiki. Tulis `outputs/FINAL_REPORT.md` (isi angka dari file tabel yang sudah ada; bila belum ada, buat sel notebook yang menulis FINAL_REPORT.md dari variabel hasil saat dieksekusi) (ringkasan keputusan, tabel utama, temuan, batasan, penyimpangan, 5 hal yang perlu diperiksa pengguna).

## N. Definisi Selesai (Definition of Done)

1. `python check_phase.py 5` -> **LULUS**.
2. `notebook_hosr_executed.ipynb`: semua sel kode terisi `execution_count`, tidak ada output error.
3. Semua tabel A-E (+C2) dan semua figur bagian I ada dan terlihat di notebook.
4. `sec_15_summary` menjawab jelas: gambar unknown masuk ke level apa dan berlabel apa, dengan contoh gambar dan jalur pohonnya.
5. `outputs/FINAL_REPORT.md`, `DECISIONS.md`, `ISSUES.md` terisi; semua fallback tercatat.
6. `configs/hierarchy_labels.json` berstatus `reviewed: false` dengan draft yang masuk akal; pengguna bisa mengeditnya lalu menjalankan ulang dari `sec_07`.
