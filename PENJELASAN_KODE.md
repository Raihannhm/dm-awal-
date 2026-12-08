# Penjelasan Kode & Alasan di Baliknya

Dokumen ini menjelaskan isi notebook `notebook_hosr.ipynb` (yang dirakit dari
berkas `src/sec_*.py`) seksi demi seksi: **apa yang dikerjakan kodenya**,
**bagaimana caranya**, dan **kenapa dipilih cara itu**. Istilah teknis tetap
dipakai, tapi selalu diberi penjelasan singkat. Angka yang dikutip diambil dari
`outputs/tables/` hasil eksekusi terakhir.

---

## Daftar Isi

1. [Gambaran besar](#1-gambaran-besar)
2. [Struktur repo & cara menjalankan](#2-struktur-repo--cara-menjalankan)
3. [Seksi 0 – Setup](#seksi-0--setup--konfigurasi)
4. [Seksi 1 – Discovery dataset & taksonomi](#seksi-1--discovery-dataset--metadata)
5. [Seksi 2 – EDA & deteksi duplikat](#seksi-2--eda--deteksi-duplikat)
6. [Seksi 3 – Desain validasi tanpa label test](#seksi-3--desain-validasi-tanpa-label-test)
7. [Seksi 4 – Preprocessing & ekstraksi fitur](#seksi-4--preprocessing--ekstraksi-fitur)
8. [Seksi 5 – Pemilihan backbone leaf](#seksi-5--pemilihan-backbone-ruang-leaf)
9. [Seksi 6 – Pohon taksonomi & ruang rute](#seksi-6--pohon-taksonomi--ruang-rute)
10. [Seksi 7 – Kalibrasi threshold & rute](#seksi-7--kalibrasi-threshold--rute)
11. [Seksi 8 – Prediksi hierarkis](#seksi-8--prediksi-hierarkis--inferensi)
12. [Seksi 9 – Evaluasi (Tabel A–E)](#seksi-9--evaluasi-tabel-ae)
13. [Seksi 10–13 – Visualisasi, export, ablasi, ringkasan](#seksi-1013--visualisasi-export-ablasi-ringkasan)
14. [Seksi 14 – Evaluasi ground truth](#seksi-14--evaluasi-ground-truth)
15. [Kenapa metode lama (pohon clustering) diganti](#kenapa-metode-lama-pohon-clustering-diganti)
16. [Kode yang ditulis sendiri padahal ada library-nya](#kode-yang-ditulis-sendiri-padahal-ada-library-nya)
17. [Batasan yang perlu diakui](#batasan-yang-perlu-diakui)
18. [Glosarium](#glosarium)

---

## 1. Gambaran besar

### Masalahnya

Kita punya **60 spesies hewan yang dikenal (known)** di data train. Di data
test ada gambar dari 60 spesies itu **dan** dari 30 spesies lain yang tidak
pernah dilihat model (**unknown**). Data test juga **tidak berlabel**.

Model klasifikasi biasa selalu menjawab salah satu dari 60 spesies. Kalau ia
melihat kelelawar (unknown), ia akan tetap menjawab, misalnya, "burung hantu".
Ini disebut **mislabeling**, dan itu yang mau kita hindari.

### Idenya: *Hierarchical Open-Set Recognition* (HOSR)

Kalau sistem **yakin**, sebutkan spesiesnya. Kalau **tidak yakin**, jangan
memaksa: naikkan jawabannya ke tingkat yang lebih umum tapi tetap benar.
Ini disebut **scope widening** atau *graceful abstraction*.

| Keluaran (`level`) | Contoh `prediction` | Arti |
|---|---|---|
| `leaf` | `leopard` | Yakin ini spesies known |
| `sub_cluster` | `Karnivora`, `Mamalia`, `Vertebrata` | Bukan spesies known, tapi masih bisa disebut kelompoknya |
| `root` | `Hewan` | Hewan, tapi tetangga terdekatnya tidak sepakat soal kelompok |
| `out_of_domain` | `Non-Hewan` | Terlalu jauh dari semua data hewan (mis. mobil) |

### Alur prediksi (3 tahap)

```
gambar ──► fitur DINOv2 (z, 384-d) dan fitur CLIP (r, 768-d)
            │
TAHAP 1     ├─ jarak z ke bank prototipe tiap spesies → spesies terdekat c, jarak d
            │     d ≤ τ_c ?  ── ya ──► "leopard"                     (leaf)
            │
TAHAP 2     ├─ jarak z ke pusat semua hewan > τ_root ? ── ya ──► "Non-Hewan" (out_of_domain)
            │
TAHAP 3     └─ 5 prototipe spesies terdekat di ruang CLIP memberi suara
                  sub-kelompok ≥ 80%? → "Karnivora"
                  kelompok      ≥ 80%? → "Mamalia"                   (sub_cluster)
                  vert/invert   ≥ 80%? → "Vertebrata"
                  tidak ada            → "Hewan"                     (root)
```

**Prinsip yang dipegang di seluruh kode:**

1. **Tanpa training jaringan saraf.** Backbone dipakai *beku* (tanpa
   fine-tuning). Yang "dipelajari" hanya prototipe, threshold, dan dua
   parameter rute. Alasannya: data hanya ±45 gambar per kelas dan komputasi
   CPU. Fine-tuning dengan data sekecil ini rawan *overfitting* dan justru bisa
   merusak fitur umum yang membuat backbone bagus untuk gambar asing.
2. **Label test tidak pernah dipakai untuk memilih apa pun.** Semua parameter
   dipilih dari train lewat validasi silang. Ground truth test hanya dibaca di
   Seksi 14, paling akhir, sebagai evaluasi.
3. **Setiap angka dihitung, bukan di-hardcode.** Threshold, `k`, `gamma`, dan
   `alpha` keluar dari aturan pilih yang tertulis di kode.

---

## 2. Struktur repo & cara menjalankan

```
src/sec_00 … sec_14_*.py   # sumber notebook, format "# %%" (sel kode) / "# %% [markdown]"
build_notebook.py          # merakit src/ → notebook_hosr.ipynb (opsi --execute)
extract_features.py        # ekstraksi fitur semua backbone (resumable, di-cache)
configs/taxonomy.json      # taksonomi 60 kelas known (SATU-SATUNYA sumber)
configs/gt_unknown_taxonomy.json  # taksonomi 30 kelas unknown, HANYA dibaca Seksi 14
outputs/artifacts/         # semua yang dibutuhkan untuk inferensi
outputs/tables, figures/   # hasil evaluasi
```

Urutan pakai:

```bash
python extract_features.py --backbone dinov2_vits14   # dst. untuk tiap backbone
python extract_features.py --backbone clip_vitb16
python build_notebook.py --execute                    # → notebook_hosr_executed.ipynb
```

**Kenapa kode ditulis di `src/*.py` lalu dirakit jadi notebook?** File `.py`
mudah di-diff dan di-review di git, sedangkan diff `.ipynb` (JSON + output)
hampir tidak terbaca. Notebook tetap jadi produk akhir yang dikumpulkan.

**Kenapa ekstraksi fitur dipisah dari notebook?** Mengekstrak 4.921 gambar ×
6 backbone di CPU makan waktu berjam-jam. Dengan dipisah dan di-cache,
notebook bisa dijalankan ulang dalam hitungan menit, dan ekstraksi yang
terputus bisa dilanjutkan (*resumable*).

---

## Seksi 0 – Setup & Konfigurasi

**Apa:** import library, set seed, siapkan dict `CFG` dan folder keluaran,
serta dua fungsi bantu `save_json` / `load_json`.

```python
SEED = 42
random.seed(SEED); np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
CFG = {"N_SPLITS": 5, "N_CLASS_FOLDS": 12, "BACKBONE_CANDIDATES": [...], ...}
```

**Kenapa:**

- **Seed tetap** supaya KMeans, pembagian fold, dan sampel CIFAR selalu sama.
  Hasil bisa direproduksi teman sekelompok atau dosen.
- **Semua path relatif ke `ROOT`** supaya notebook jalan di laptop siapa pun
  tanpa mengubah path.
- `%matplotlib inline` dipaksa karena di beberapa environment `MPLBACKEND=Agg`
  membuat figur tidak tampil di notebook (hanya tersimpan ke file).

---

## Seksi 1 – Discovery Dataset & Metadata

**Apa:** memindai `data/train/<kelas>/*` dan `data/test/*`, lalu menghitung
metadata **satu kali** per gambar dan menyimpannya ke `outputs/cache/meta.pkl`.

Metadata per gambar (`image_record`):

| Kolom | Cara hitung | Dipakai untuk |
|---|---|---|
| `width`, `height`, `aspect` | ukuran asli | EDA (Seksi 2) |
| `brightness` | rata-rata piksel gambar 64×64 | EDA |
| `sharpness` | variansi Laplacian (ukuran ketajaman tepi) | EDA |
| `md5` | hash isi berkas | duplikat identik & pemetaan GT |
| `phash` | perceptual hash 64-bit | near-duplicate |

**pHash** (`compute_phash`): gambar diubah ke abu-abu 32×32, diambil **DCT**
(transformasi frekuensi seperti di JPEG), lalu 8×8 koefisien frekuensi
rendahnya dibandingkan dengan median. Hasilnya 64 bit. Dua gambar yang mirip
secara visual (di-resize, dikompres ulang, sedikit di-crop) akan punya pHash
yang hampir sama, walaupun MD5-nya beda total.

**Taksonomi** dimuat dari `configs/taxonomy.json`. Tiap kelas punya
`coarse_group` (Mamalia, Burung, Serangga, Ikan, Reptil, Invertebrata Laut),
`subgroup` (Karnivora, Ungulata, Primata, …), dan `vertebrate_status`.

**Kenapa:**

- **Cache metadata**: membaca 4.921 gambar butuh waktu; seksi berikutnya cukup
  membaca satu `pkl`.
- **Gambar rusak dicatat, tidak membuat crash** (`mode = "ERROR"`). Hasilnya:
  0 gambar rusak.
- **Taksonomi di JSON, bukan di kode**: satu sumber kebenaran. Kalau ada
  penempatan yang mau dikoreksi, cukup edit JSON, tidak perlu mencari di kode.
- `assert list(taxonomy_df.class_name) == CLASSES` memastikan tidak ada kelas
  yang lupa diberi taksonomi.

Hasil: **2.598 gambar train / 60 kelas** (24–59 gambar per kelas) dan
**2.323 gambar test tanpa label**.

---

## Seksi 2 – EDA & Deteksi Duplikat

**Apa:**

1. Plot distribusi kelas, resolusi, rasio aspek, dan kecerahan train vs test.
2. Kelompokkan gambar train yang duplikat menjadi `dup_group`.

`build_dup_groups` memperlakukan gambar sebagai **graf**. Dua gambar
dihubungkan bila MD5-nya identik **atau** jarak Hamming pHash-nya ≤ 6 bit (dari
64). Jarak Hamming semua pasangan dihitung sekaligus dengan
`scipy.spatial.distance.pdist`. Grup duplikat adalah **komponen terhubung**
graf itu (`scipy.sparse.csgraph.connected_components`), sehingga A–B dan B–C
otomatis menjadi satu grup A–B–C.

**Kenapa ini penting (kebocoran data):** kalau foto kembar A ada di fold train
dan kembarannya A' ada di fold validasi, model akan "mengenali" A' dengan
mudah karena sebenarnya ia sudah melihatnya. Skor validasi jadi terlalu
optimis. Dengan `dup_group`, gambar kembar selalu masuk ke fold yang sama.

**Kenapa Hamming ≤ 6?** Ambang yang umum dipakai untuk pHash 64-bit: cukup
longgar untuk menangkap re-kompresi/resize, cukup ketat agar dua foto berbeda
dari spesies yang sama tidak ikut digabung.

`cross_duplicates` mencari gambar test yang near-duplicate dengan train
(**200 gambar**). Ini **hanya** dipakai sebagai *sanity probe*: gambar seperti
itu seharusnya mendarat di leaf. Tidak dipakai untuk tuning.

Hasil: imbalance ratio 2,46; **336 grup** berisi lebih dari satu gambar.

---

## Seksi 3 – Desain Validasi Tanpa Label Test

Ini seksi yang paling menentukan "kejujuran" angka. Karena test tidak
berlabel, semua pemilihan parameter harus divalidasi dari train saja.

### Protokol 1 — 5-fold grouped (`StratifiedGroupKFold`)

- *Stratified*: proporsi tiap kelas sama di setiap fold.
- *Group*: satu `dup_group` tidak pernah terbelah.
- Dipakai untuk metrik **closed-set** (seberapa akurat membedakan 60 kelas).

### Protokol 2 — 12 class-fold berulang (pseudo-unknown)

Masalahnya: bagaimana mengukur perilaku terhadap **unknown** kalau semua data
berlabel adalah known? Jawabannya: **pura-pura**. Di tiap fold, 15–20 kelas
(default 18) disembunyikan seluruhnya dan diperlakukan sebagai
**pseudo-unknown**. Sistem dibangun hanya dari sisa ±42 kelas, lalu dilihat
apa yang terjadi pada gambar dari kelas yang disembunyikan.

`make_class_folds` tidak memilih kelas secara acak murni:

- satu **subgroup kecil** (1–3 kelas) disembunyikan **seluruhnya**, sehingga
  ada unknown yang **tidak punya kerabat** di known (seperti kelelawar di test
  nyata);
- sebagian **subgroup besar** (≥4 kelas) disembunyikan **sebagian**, sehingga
  ada unknown yang **masih punya kerabat** (seperti singa yang disembunyikan
  sementara harimau tetap known);
- sisanya acak sampai 18 kelas; terakhir, kelas yang belum pernah disembunyikan
  ditambahkan agar **ke-60 kelas pernah jadi unknown**.

**Kenapa 12 fold berulang, bukan dibagi rata (disjoint)?** Test nyata berisi
30 unknown dari 90 kelas (1/3). Menyembunyikan ±18 dari 60 kelas (±30%) meniru
proporsi itu. Fold disjoint akan memaksa ukuran kecil atau jumlah fold sedikit.

### Pembagian `fit` / `probe` di dalam class-fold (`class_fold_indices`)

Gambar kelas known di tiap class-fold dibagi lagi:

- `fit`: untuk membangun prototipe dan threshold;
- `probe`: ditahan dari `fit`, **hanya** untuk mengukur *retention* (berapa
  persen known tetap dikenali).

**Kenapa perlu `probe`?** Kalau retention diukur pada gambar yang sama dengan
yang membangun prototipe, jaraknya pasti kecil dan retention terlihat bagus
palsu. `probe` meniru gambar known baru di test.

Di akhir seksi ada `assert` yang **memverifikasi** semua sifat ini (cakupan
penuh, 15–20 kelas per fold, ada kerabat dan ada yang tanpa kerabat, kebocoran
`dup_group` = 0).

---

## Seksi 4 – Preprocessing & Ekstraksi Fitur

Ekstraksi sebenarnya ada di `extract_features.py`; seksi notebook hanya
**memuat dan memvalidasi** cache.

### Preprocessing (`AspectResizePad` + normalisasi)

```python
class AspectResizePad:      # sisi terpanjang → size, sisa dipad abu-abu (128)
    ...
transforms.Compose([AspectResizePad(size), ToTensor(), Normalize(mean, std)])
```

| Backbone | Ukuran input | Normalisasi | Dimensi fitur |
|---|---|---|---|
| **DINOv2 ViT-S/14** (leaf) | **518 × 518** | ImageNet | 384 |
| **CLIP ViT-B/16** (rute) | **224 × 224** | CLIP | 768 |
| ResNet-50, EfficientNet-B0, BioCLIP | 224 × 224 | masing-masing | 512–2048 |

Ukuran diambil otomatis dari konfigurasi model `timm`
(`resolve_data_config`), sehingga DINOv2 mendapat 518 sesuai pretraining-nya.

> Catatan: teks markdown di `src/sec_04` masih menulis "224 px untuk semua
> backbone". Itu kurang tepat; yang benar adalah tabel di atas.

**Kenapa resize + pad, bukan resize paksa ke persegi?** Resize paksa membuat
jerapah jadi gemuk dan ular jadi pendek; bentuk tubuh adalah petunjuk penting.
Pad mempertahankan proporsi asli. Warna abu-abu netral (128) dipilih karena
setelah normalisasi nilainya mendekati nol, jadi "mengganggu" paling sedikit.

**Kenapa normalisasi milik masing-masing model?** Setiap backbone dilatih
dengan mean/std tertentu. Memakai mean/std yang berbeda menggeser distribusi
input dan merusak fitur.

### Fitur dan L2-normalisasi

Keluaran yang diambil adalah representasi global (token CLS / pooled), lalu
**L2-normalisasi** (panjang vektor = 1). Setelah itu:

```
jarak cosine(a, b) = 1 − a·b
```

**Kenapa cosine?** Pada fitur jaringan saraf, *arah* vektor membawa makna
semantik, sedangkan panjangnya banyak dipengaruhi hal lain (kontras,
kecerahan). Dengan L2-norm, perkalian titik langsung jadi kemiripan cosine dan
bisa dihitung sebagai satu perkalian matriks yang cepat.

### Validasi cache (`check_feature_cache`)

Diperiksa: `order_hash` (SHA-256 urutan `image_id`, harus sama dengan saat
ekstraksi), bentuk matriks, tidak ada NaN/inf, dan norma = 1.

**Kenapa `order_hash`?** Fitur disimpan sebagai matriks tanpa nama berkas. Kalau
urutan berkas berubah (misalnya ada gambar yang ditambah), baris ke-i tidak lagi
milik gambar ke-i, dan semua hasil jadi salah **tanpa error**. Hash ini
mencegah kesalahan diam-diam semacam itu.

Hasil: 6 dari 7 backbone valid (`dinov2_vitb14` tidak diekstrak, terlalu lambat
di CPU).

---

## Seksi 5 – Pemilihan Backbone Ruang Leaf

**Ruang leaf** = ruang fitur untuk memutuskan "ini spesies known yang mana, dan
apakah cukup dekat?". Enam backbone dibandingkan dengan tiga metrik:

| Metrik | Arti | Cara hitung |
|---|---|---|
| **M1** macro-F1 | Seberapa baik membedakan 60 kelas | nearest-prototype, 5-fold grouped |
| **M2** AUROC & FPR95 | Seberapa terpisah known vs unknown berdasarkan jarak | 12 class-fold, prototipe hanya dari `fit` |
| **M3** separation ratio | Jarak antar-kelas ÷ jarak dalam-kelas | seluruh train |

**Prototipe** (`prototypes`) = rata-rata fitur satu kelas lalu di-L2-norm.
Klasifikasi *nearest-prototype*: pilih kelas yang prototipenya paling dekat.

- **AUROC**: peluang sebuah unknown acak punya jarak lebih besar daripada
  sebuah known acak. 1,0 = terpisah sempurna, 0,5 = tebak koin.
- **FPR95**: kalau threshold dipasang supaya 95% unknown tertolak, berapa
  persen known yang ikut tertolak. Makin kecil makin baik.

**Skor komposit** = rata-rata ketiga metrik setelah min-max normalisasi
(supaya skalanya sebanding).

| backbone | macro-F1 | AUROC | separation | komposit |
|---|---|---|---|---|
| **dinov2_vits14** | 0,962 | **0,945** | **3,28** | **0,961** |
| bioclip2 | **0,971** | 0,929 | 2,65 | 0,718 |
| clip_vitb16 | 0,955 | 0,908 | 2,77 | 0,605 |
| resnet50 | 0,901 | 0,931 | 2,72 | 0,463 |

**Kenapa DINOv2?** DINOv2 dilatih *self-supervised* untuk membedakan detail
visual halus, sehingga sampel satu spesies sangat rapat dan antar-spesies
berjauhan (separation tertinggi). Ini persis yang dibutuhkan threshold jarak.
BioCLIP-2 sedikit lebih baik di closed-set, tapi lebih buruk memisahkan
unknown, padahal itu inti tugas ini.

**Kenapa tanpa PCA?** Sudah dicoba; PCA tidak menaikkan AUROC. Jadi dipilih
yang paling sederhana.

**Anti-kebocoran:** pada M2 prototipe hanya dibangun dari `fit` kelas known.

---

## Seksi 6 – Pohon Taksonomi & Ruang Rute

### Pohon taksonomi (`build_taxonomy`)

Dibangun langsung dari `configs/taxonomy.json`:

```
Hewan
├─ Vertebrata
│  ├─ Mamalia
│  │  ├─ Karnivora ─ cat, leopard, wolf, ...
│  │  ├─ Ungulata  ─ antelope, bison, ...
│  │  └─ ...
│  ├─ Burung ─ Burung_Air, Burung_Pemangsa, ...
│  ├─ Ikan, Reptil
└─ Invertebrata
   ├─ Serangga
   └─ Invertebrata Laut ─ Moluska, Cnidaria, Krustasea
```

Total **81 node**: 1 root, 2 status vertebrata, 6 kelompok, 12 sub-kelompok,
60 spesies (kedalaman 4). Sub-kelompok yang namanya sama dengan kelompoknya
(mis. Serangga) tidak dibuat node ganda. Setiap node menyimpan
`member_classes` (semua spesies di bawahnya), `parent_id`, `depth`.

**Kenapa pohon taksonomi asli, bukan pohon hasil clustering?** Struktur ini
tetap dan tidak bergantung pada fitur, jadi **setiap label yang keluar pasti
benar secara biologis bagi anggotanya**. Pohon clustering bisa menggabungkan
spesies berdasarkan kemiripan visual yang menyesatkan (latar belakang, habitat).
Penjelasan lengkap ada di [bagian ini](#kenapa-metode-lama-pohon-clustering-diganti).

### Rute voting k-tetangga (`route_taxonomy`)

Untuk gambar yang tidak lolos leaf:

```python
top = argsort(-sims)[:, :k]                       # k prototipe spesies paling mirip
weights = max(sim, 0) / sum(...)                  # bobot = kemiripan, dijumlah jadi 1
for level in [subgroup, coarse_group, vert/invert]:   # spesifik → umum
    votes[label_tetangga_di_level_ini] += weight
    if suara_terbanyak >= alpha: return label itu
return "Hewan"
```

Contoh ilustrasi (angka karangan untuk menjelaskan cara kerjanya): sebuah
gambar unknown punya lima tetangga terdekat dengan bobot setelah normalisasi
wolf (0,24), fox (0,22), leopard (0,19), cat (0,18), antelope (0,17).

- Sub-kelompok: Karnivora = 0,83, Ungulata = 0,17 → 0,83 ≥ 0,8 → **"Karnivora"**.
- Kalau antelope diganti seal (Mamalia_Laut) dengan bobot lebih besar dan
  Karnivora cuma 0,7, maka naik ke kelompok: Mamalia = 1,0 → **"Mamalia"**.

**Kenapa voting berbobot, bukan ambil 1 tetangga terdekat?** Satu tetangga
terdekat bisa kebetulan dari cabang lain. Lima tetangga yang **sepakat**
adalah bukti yang lebih kuat. Bobot kemiripan membuat tetangga yang lebih mirip
lebih berpengaruh.

**Kenapa diperiksa dari spesifik ke umum, dengan syarat `alpha`?** Kita ingin
label **sespesifik mungkin tapi tidak salah**. Makin umum tingkatnya, makin
mudah tetangga sepakat (semua mamalia setuju "Mamalia" walaupun berbeda ordo).
`alpha` adalah ukuran "seberapa bulat suara" yang dituntut sebelum berani
menyebut label.

### Ruang rute: kenapa CLIP, bukan DINOv2?

Backbone rute dipilih dengan **M6 leave-one-class-out** (`route_loco_score`):
tiap kelas bergiliran dibuang prototipenya, lalu dihitung berapa persen
gambarnya dirute ke kelompok yang benar.

| backbone | rute tepat | salah cabang |
|---|---|---|
| **clip_vitb16** | **87,8%** | **7,5%** |
| dinov2_vits14 | 83,3% | 11,3% |
| bioclip2 | 79,9% | 13,0% |

**Kenapa dua backbone berbeda untuk dua tugas?** Tugasnya memang berbeda:

- **Leaf** butuh membedakan detail halus (leopard vs cheetah): DINOv2 unggul.
- **Rute** butuh tahu *kategori konsep* (ini sejenis kucing besar, ini
  sejenis burung air). CLIP dilatih dengan pasangan gambar–teks, jadi fiturnya
  lebih tersusun menurut makna/konsep. Itu sebabnya tetangganya lebih sering
  satu kelompok taksonomi.

Prototipe kelas di ruang CLIP disimpan ke `route_prototypes.npy`.

---

## Seksi 7 – Kalibrasi Threshold & Rute

Tiga hal dikalibrasi, semuanya dari train.

### 7.1 Bank prototipe KMeans (`class_prototype_bank`)

Satu kelas diwakili **k pusat KMeans**, bukan satu rata-rata.

```python
bank[i] = KMeans(n_clusters=k).fit(X_kelas_i).cluster_centers_   # (k, 384)
jarak(gambar, kelas) = min jarak cosine ke k pusat itu            # bank_distances
```

**Kenapa?** Satu kelas bisa punya beberapa "wajah": anjing chihuahua vs anjing
herder, burung terbang vs bertengger. Rata-rata tunggal jatuh di tengah dan
jauh dari semuanya. Dengan beberapa pusat, gambar cukup dekat ke **salah satu**
wajah. Hasil ablasi: k = 3 memberi mislabel terendah.

### 7.2 Threshold leaf per kelas (z-score)

```python
tau_c = mean(d_own_c) + gamma × std(d_own_c)
```

`d_own_c` = jarak gambar-gambar kelas c ke bank kelasnya sendiri, dihitung
**out-of-fold** (`oof_own_distances`): bank dibangun **tanpa** gambar itu.

Artinya: sebuah gambar dianggap spesies c kalau jaraknya ke c tidak lebih dari
`gamma` simpangan baku di atas rata-rata jarak normal anggota c. Ini
**deteksi anomali z-score**: `z = (d − mean)/std`, lolos bila `z ≤ gamma`.

**Kenapa per kelas, bukan satu threshold global?** Ada kelas yang rapat
(semua foto flamingo mirip) dan ada yang menyebar (foto serangga sangat
beragam). Threshold global akan terlalu longgar untuk kelas rapat (unknown
lolos) dan terlalu ketat untuk kelas menyebar (known ditolak).

**Kenapa harus out-of-fold?** Jarak gambar ke prototipe yang ia bangun sendiri
selalu kecil. Kalau threshold dihitung dari jarak seperti itu, threshold jadi
terlalu ketat dan gambar known baru di test banyak tertolak.

### 7.3 Memilih `k` dan `gamma`

Grid: `k ∈ {1, 2, 3}` × `gamma ∈ {1,0; 1,5; 2,0; 2,5; 3,0}`, diuji di 12
class-fold:

- **retention** = % gambar `probe` (known) yang lolos leaf **dan** benar
  spesiesnya;
- **mislabel** = % gambar pseudo-unknown yang (salah) lolos leaf.

**Aturan pilih** (`select_leaf_config`): retention ≥ 0,85, lalu mislabel
serendah mungkin.

Terpilih: **k = 3, gamma = 1,0** → retention 0,853, mislabel 0,074.

**Kenapa aturannya begitu?** Ada *trade-off*: gamma besar = threshold longgar =
retention naik **tetapi** mislabel ikut naik. Tidak ada satu titik yang
"benar" secara matematis, jadi kita tetapkan batas bawah retention yang masuk
akal (85%) lalu minimalkan kesalahan yang paling ingin dihindari (mislabel).
Ablasi A4 menunjukkan target 0,90 memaksa gamma 2,0 dan mislabel naik dua kali
lipat (0,150).

### 7.4 Threshold root (Non-Hewan)

```python
centroid_root = L2(rata-rata prototipe 60 kelas)
tau_root      = kuantil 0,99 dari jarak out-of-fold gambar train ke centroid_root
```

Gambar yang lebih jauh dari pusat "semua hewan" daripada 99% gambar train
dianggap **Non-Hewan**.

**Kenapa kuantil 99%?** Kita hanya punya data hewan, tidak ada contoh
non-hewan untuk dilatih. Jadi kita mendefinisikan "normal" dari sebaran hewan
dan menolak yang ekstrem. 99% berarti hanya ±1% hewan train yang akan
tertolak. Hasilnya diuji terpisah dengan foto kendaraan CIFAR-10 (Seksi 9).

### 7.5 Memilih `k` dan `alpha` untuk rute

Grid: `k ∈ {3, 5, 7}` × `alpha ∈ {0,5 … 0,9}`. Untuk tiap class-fold, gambar
pseudo-unknown dirute memakai prototipe **known saja**, lalu dinilai tepat /
salah cabang / root.

**Aturan pilih** (`select_route_config`): salah cabang ≤ 5%, lalu tepat
maksimum.

Terpilih: **k = 5, alpha = 0,8** → tepat 74,2%, salah cabang 2,8%, root 23,0%.

**Kenapa salah cabang dibatasi?** Label "Burung" untuk seekor kelelawar lebih
buruk daripada label "Hewan" yang umum tapi benar. Jadi kesalahan cabang
dijadikan batas keras, baru setelah itu ketepatan dimaksimalkan.

Semua hasil disimpan ke `outputs/artifacts/thresholds.json`.

---

## Seksi 8 – Prediksi Hierarkis & Inferensi

### `build_runtime()`

Memuat **semua** yang dibutuhkan inferensi dari disk (`outputs/artifacts/`):
bank prototipe leaf, `tau` per kelas, centroid root, `tau_root`, pohon
taksonomi, prototipe rute, `k`, `alpha`.

**Kenapa dari disk, bukan variabel notebook?** Supaya `predict_image` bisa
dipakai tanpa menjalankan ulang seluruh notebook, misalnya di aplikasi demo.

### `predict_batch(Z, R, rt)`

Menjalankan alur 3 tahap untuk banyak gambar sekaligus (vektorisasi numpy):

```python
nearest, d1, is_leaf = leaf_decision(bank_distances(Z, leaf_bank), tau_leaf)  # tahap 1
is_ood     = ~is_leaf & (d_root > tau_root)                                    # tahap 2
need_route = ~is_leaf & ~is_ood
route_node[need_route] = route_taxonomy(...)                                   # tahap 3
```

Setiap keluaran menyimpan `distance`, `threshold`, `nearest_leaf`,
`route_share`, dan `path` (jalur di pohon, mis.
`leopard → Karnivora → Mamalia → Vertebrata → Hewan`).

**Kenapa urutannya Leaf → Non-Hewan → Rute?**

1. **Leaf dulu**: kalau sudah cukup dekat ke spesies known, itu jawaban
   terbaik. Tidak perlu mengecek hal lain.
2. **Non-Hewan sebelum rute**: rute *selalu* memberi label hewan (5 tetangga
   pasti spesies hewan). Kalau mobil langsung dirute, ia bisa diberi label
   "Serangga". Jadi yang terlalu jauh dari semua hewan harus disaring dulu.
3. **Rute terakhir**: untuk sisanya, yang berarti hewan tapi bukan spesies
   known.

**Kenapa leaf dan root pakai DINOv2, tapi rute pakai CLIP?** Lihat Seksi 6:
masing-masing dipilih berdasarkan metrik yang relevan dengan tugasnya.

### `predict_image(path)`

Memuat kedua backbone (`load_model`), mengekstrak fitur gambar dengan
preprocessing yang **sama persis** dengan saat ekstraksi cache, lalu memanggil
`predict_batch`. Uji asap membuktikan hasilnya sama dengan prediksi batch untuk
gambar yang sama.

Hasil di test: **987 leaf, 1.173 sub_cluster, 133 root, 30 out_of_domain**.

---

## Seksi 9 – Evaluasi (Tabel A–E)

### Evaluasi *nested* (tanpa mengintip)

Masalah: Seksi 7 memilih parameter dari 12 class-fold. Kalau kita menilai
dengan fold yang sama, angkanya bias optimis (parameternya sudah "dicocokkan"
dengan fold itu).

Solusi: untuk menilai fold `f`, parameter dipilih **hanya dari 11 fold
lainnya** dengan aturan yang sama persis. Ini disebut *nested
cross-validation*. Semua angka Tabel A–C adalah angka nested.

### Cara menilai satu pseudo-unknown (`judge_unknown`)

| Hasil | Kondisi |
|---|---|
| **tepat** | label = salah satu nenek moyang asli (mis. singa → Karnivora/Mamalia/Vertebrata) |
| **salah_cabang** | label kelompok lain (singa → Burung) |
| **terlalu_umum** | naik sampai "Hewan" |
| **mislabel** | dicap sebagai spesies known lain |
| **ood** | ditolak sebagai Non-Hewan |

**HA (Hierarchical Appropriateness)** = `1 − jarak_pohon(prediksi, node ideal)
/ jarak maksimum`. *Node ideal* = node terdalam yang benar **dan** masih punya
anggota known (untuk unknown tanpa kerabat, idealnya memang berhenti di
"Mamalia"). HA memberi nilai parsial: "Mamalia" untuk singa tidak sebagus
"Karnivora", tapi jauh lebih baik daripada "Burung".

### Ringkasan tabel

| Tabel | Isi | Angka utama |
|---|---|---|
| **A** closed-set | akurasi 60 kelas (5-fold) | akurasi 0,963 · macro-F1 0,962 · retention 0,853 |
| **B** anti-mislabeling | per class-fold | mislabel 0,074 · AUROC 0,951 · HA 0,835 |
| **C** mendarat ke mana | pseudo-unknown | tepat 63,0% · salah cabang 4,8% · Hewan 18,4% · mislabel 7,4% · ood 6,5% |
| **C3** spesifisitas | tingkat label yang tepat | sub-kelompok 8,7% · kelompok 42,3% · vert/invert 12,1% |
| **D** foto non-hewan | 400 foto kendaraan CIFAR-10 | 84,5% ditolak sebagai Non-Hewan |
| **E** observasi test | sebaran level | 98% near-duplicate train tetap di leaf |

**Kenapa Tabel D memakai CIFAR-10?** Tidak ada foto non-hewan di dataset. Untuk
menguji tahap Non-Hewan dengan jujur, kita butuh foto non-hewan **nyata**.
Arsip CIFAR-10 resmi diperiksa MD5-nya sebelum di-unpickle (keamanan:
`pickle` bisa menjalankan kode), lalu gambar disimpan ke PNG dan melewati
preprocessing yang sama dengan gambar lain.

**Kenapa ada kolom `status` ("hasil sah", "proxy", "observasi")?** Agar jelas
mana yang merupakan pengukuran sebenarnya dan mana yang perkiraan dari
pseudo-unknown. Test tanpa label tidak boleh dilaporkan sebagai akurasi.

---

## Seksi 10–13 – Visualisasi, Export, Ablasi, Ringkasan

- **Seksi 10 – Visualisasi:** histogram rasio `jarak / tau` (known menumpuk di
  kiri 1, unknown di kanan), sebaran porsi suara rute, galeri contoh per level.
  Tujuannya menjelaskan **kenapa** sebuah gambar berhenti di level tertentu.
- **Seksi 11 – Export:** `results_test.csv` (kolom `image_id, prediction,
  level, node_id, distance, threshold, nearest_leaf, route_share, path`),
  `summary_by_level.csv`, dan `config.json` (semua keputusan + versi library).
  Ada `assert` yang memastikan semua artefak inferensi ada.
- **Seksi 12 – Ablasi:** membandingkan setiap pilihan dengan alternatifnya,
  memakai angka yang sudah dihitung (tanpa eksperimen baru):
  - A1 backbone leaf → DINOv2 menang;
  - A2 jumlah prototipe k → makin banyak makin baik, k = 3;
  - A3 backbone rute → CLIP menang;
  - A4 target retention → 0,85 adalah titik seimbang.
- **Seksi 13 – Diskusi:** ringkasan, batasan, dan `FINAL_REPORT.md` yang
  ditulis dari angka hasil hitung (bukan diketik manual).

**Kenapa ablasi penting?** Untuk membuktikan setiap komponen memang berguna,
bukan sekadar ditambahkan. Kalau k = 1 sama bagusnya dengan k = 3, KMeans tidak
perlu dipakai.

---

## Seksi 14 – Evaluasi Ground Truth

Ini **satu-satunya** seksi yang membaca folder `animals/` (ground truth 90
kelas), dan dijalankan **paling akhir**. Tidak ada parameter yang diubah
berdasarkan hasilnya.

**Pemetaan GT lewat MD5**, bukan nama berkas: nama berkas test bisa diacak,
tapi isi berkasnya identik dengan berkas di `animals/`. Gambar yang MD5-nya
juga ada di train dibuang supaya tidak ada kebocoran.

Hasil (2.323 gambar terpetakan):

**Known (60 kelas)**

- 86,5% disebut spesies yang benar.
- Retention 87,8%.
- Di antara gambar yang tetap di leaf, akurasinya 98,5%.

**Unknown nyata (30 kelas)**

| | tepat | salah cabang | Hewan | mislabel | Non-Hewan |
|---|---|---|---|---|---|
| Pohon clustering (lama) | 73,9% | 8,9% | 12,3% | 4,9% | 0% |
| **Rute taksonomi (final)** | **78,6%** | **2,9%** | 8,3% | 8,1% | 2,1% |

Label tepat per tingkat: sub-kelompok 10,8%, kelompok 61,5%, vert/invert 6,2%.
HA sebenarnya 0,879 vs proxy 0,835. Artinya proxy class-fold justru sedikit
pesimis, jadi protokol validasinya tidak menipu.

---

## Kenapa metode lama (pohon clustering) diganti

**Metode lama:** prototipe 60 kelas di ruang DINOv2 dikelompokkan dengan
*agglomerative clustering* menjadi sebuah pohon (dendrogram). Setiap node
internal diberi **nama otomatis** dengan aturan mayoritas ≥ 90% anggotanya, dan
punya threshold jaraknya sendiri. Gambar unknown "naik" di pohon ini sampai
ada node yang threshold-nya cukup longgar.

**Masalah yang ditemukan:**

1. **Pengelompokan mengikuti tampilan, bukan biologi.** DINOv2 sangat peka pada
   latar belakang dan habitat. Akibatnya kucing, burung hantu, dan tiram bisa
   berada di satu cabang, dan bintang laut masuk ke node berlabel
   "Vertebrata".
2. **Nama node tidak bisa dipercaya.** Aturan mayoritas 90% memberi nama
   "Vertebrata" pada node campuran, dan node yang tidak memenuhi 90% tidak
   bisa diberi nama spesifik. Hasilnya: **0% label tingkat sub-kelompok**.
3. **Banyak salah cabang** (8,9% pada GT): label kelompok yang keluar sering
   salah.
4. **Rumit:** banyak threshold per node yang sulit dikalibrasi dan dijelaskan.

**Metode baru** memisahkan dua pertanyaan:

- *"Spesies known atau bukan?"* → tetap pakai jarak DINOv2 + threshold z-score
  (bagian ini memang sudah bagus).
- *"Kalau bukan, kelompoknya apa?"* → jawab dengan **pohon taksonomi asli**
  + voting tetangga di **ruang CLIP**, yang lebih menangkap konsep.

Hasilnya pada GT: tepat naik 73,9% → 78,6%, salah cabang turun **3×**
(8,9% → 2,9%), dan sekarang ada label sub-kelompok (10,8%). Strukturnya juga
lebih sederhana: hanya 2 threshold (leaf per kelas dan root) plus 2 parameter
rute (`k`, `alpha`).

**Yang dikorbankan:** mislabel naik sedikit (4,9% → 8,1%) dan ada 2,1% hewan
yang salah ditolak sebagai Non-Hewan. Mislabel ditentukan oleh threshold
leaf, yang sekarang dikalibrasi ulang dengan protokol out-of-fold + probe dan
target retention 0,85. Penolakan Non-Hewan muncul karena tahap itu sekarang
aktif sebelum rute.

---

## Kode yang ditulis sendiri padahal ada library-nya

Beberapa fungsi bantu memang menulis ulang hal yang sudah tersedia di library.
Daftarnya beserta penilaian:

### Sudah diganti ke library (hasil dicek identik dengan versi lama)

| Dulu ditulis sendiri | Sekarang memakai | Cara cek |
|---|---|---|
| `l2norm` | `sklearn.preprocessing.normalize` | regresi notebook penuh |
| `cosine_distance_matrix` | `sklearn.metrics.pairwise.cosine_distances` | regresi notebook penuh |
| `minmax` | `sklearn.preprocessing.minmax_scale` | regresi notebook penuh |
| `prototypes` (loop per sampel) | `pandas.groupby(y).mean()` + `normalize` | regresi notebook penuh |
| `build_dup_groups` (union-find + loop Python O(n²)) | `scipy.spatial.distance.pdist(..., "hamming")` + `scipy.sparse.csgraph.connected_components` | `dup_group` identik untuk 2.598 gambar train |
| `cross_duplicates` (loop ganda) | `scipy.spatial.distance.cdist(..., "hamming")` | 200 indeks yang sama |
| `md5_file` (loop baca per blok) | `hashlib.file_digest` | identik pada 300 gambar |
| loop pengepakan bit pHash | `np.packbits` + `int.from_bytes` | identik pada 300 gambar |
| `path_to_root`, `tree_distance` (cari LCA manual) | `networkx` (`shortest_path`, `shortest_path_length`) | tes unit + regresi HA |
| `order_hash` ditulis dua kali | Seksi 4 mengimpor dari `extract_features.py` | sama persis |

### Sengaja tidak diganti, karena hasilnya akan berubah

| Fungsi | Calon pengganti | Hasil pengecekan |
|---|---|---|
| `AspectResizePad` | `PIL.ImageOps.pad` | `ImageOps.pad` menaruh gambar dengan `round()` (pembulatan ke genap), sedangkan kode kita memakai `//`. Sekitar 30% gambar bergeser 1 piksel. Pada 150 gambar test terdampak, **5 prediksi berubah**, dan cache fitur tidak lagi cocok dengan `predict_image`. `ImageOps.contain` juga beda ukuran pada 16 dari 4.921 gambar |
| `compute_phash` | `imagehash.phash` | Median dihitung dari semua koefisien, sedangkan kode kita tanpa baris pertama. Grup duplikat → fold → semua angka bisa bergeser. Library-nya juga belum terpasang |
| FPR95 manual | `sklearn.metrics.roc_curve` | `roc_curve` menginterpolasi titik TPR 95%, berbeda dari definisi kuantil yang dipakai |

### Memang perlu ditulis sendiri

- `load_cifar10_images`. `torchvision.datasets.CIFAR10` memeriksa MD5 **seluruh**
  arsip, jadi gagal pada arsip yang terpotong. Fungsi ini sengaja mengambil
  batch yang masih utuh dan memeriksa MD5 tiap batch sebelum `pickle.loads`.
- `tree_layout` (gambar pohon). networkx tidak punya tata letak hierarki tanpa
  graphviz.
- Fungsi-fungsi inti metode, karena tidak ada di library mana pun:
  `class_prototype_bank` + `bank_distances`, `leaf_thresholds`,
  `oof_own_distances`, `route_taxonomy`, `make_class_folds`,
  `class_fold_indices`, `judge_unknown`, dan `ideal_node`/HA.

---

## Batasan yang perlu diakui

1. **Pseudo-unknown berasal dari train.** Distribusinya bisa berbeda dari
   unknown nyata. Itulah sebabnya Seksi 14 tetap dilaporkan.
2. **Non-Hewan berbasis jarak ke centroid.** Hewan yang tampilannya sangat
   berbeda dari 60 kelas known bisa ikut tertolak (2,1% pada GT). Uji non-hewan
   hanya memakai 4 kelas kendaraan CIFAR-10 beresolusi 32×32.
3. **Taksonomi ditulis manual.** Beberapa sub-kelompok bersifat pragmatis
   (Ungulata, Rodentia_Insektivora). Unknown dari ordo yang tidak punya wakil
   known (kelelawar, gajah, kelinci) paling spesifik hanya bisa dilabeli
   "Mamalia".
4. **Backbone beku dan CPU.** Tidak ada fine-tuning; `dinov2_vitb14` tidak
   dicoba.
5. **Trade-off retention vs mislabel adalah pilihan.** Target 0,85 bukan
   satu-satunya jawaban yang benar (lihat ablasi A4).

---

## Glosarium

| Istilah | Arti singkat |
|---|---|
| **Backbone** | Jaringan saraf pretrained yang mengubah gambar menjadi vektor fitur |
| **Fitur / embedding** | Vektor angka yang mewakili isi gambar |
| **L2-normalisasi** | Membagi vektor dengan panjangnya supaya panjangnya 1 |
| **Jarak cosine** | `1 − kemiripan sudut` dua vektor; 0 = searah, makin besar makin beda |
| **Prototipe** | Vektor perwakilan satu kelas (rata-rata atau pusat KMeans) |
| **Bank prototipe** | Beberapa prototipe (k = 3) untuk satu kelas |
| **Threshold (τ)** | Batas jarak maksimal agar gambar diterima sebagai kelas itu |
| **z-score** | Berapa simpangan baku sebuah nilai di atas rata-rata |
| **Out-of-fold (OOF)** | Nilai yang dihitung dengan model yang tidak melihat sampel itu |
| **Known / unknown** | Spesies yang ada / tidak ada di train |
| **Pseudo-unknown** | Kelas known yang sengaja disembunyikan untuk simulasi unknown |
| **Retention** | % gambar known yang tetap dikenali sebagai spesies yang benar |
| **Mislabeling** | % gambar unknown yang salah dicap sebagai spesies known |
| **Scope widening** | Menaikkan jawaban ke tingkat taksonomi yang lebih umum saat tidak yakin |
| **AUROC** | Peluang unknown acak lebih jauh daripada known acak (1 = sempurna) |
| **FPR95** | % known tertolak saat 95% unknown berhasil ditolak |
| **HA** | Skor kedekatan label prediksi ke label ideal di pohon taksonomi |
| **Nested CV** | Parameter untuk menilai fold f dipilih tanpa melihat fold f |
| **Kebocoran data** | Informasi evaluasi ikut terpakai saat membangun model, sehingga skor terlalu bagus |
| **MD5 / pHash** | Sidik jari berkas (identik persis) / sidik jari visual (mirip) |
