# ISSUES / Penyimpangan

- Tidak ada aset v2 (`utils.py`, cache fitur, `taxonomy.csv`) di folder proyek ini; semua dibangun ulang.
- Menggunakan Python sistem, bukan `.venv` baru (alasan: paket inti sudah tersedia, hemat waktu/disk).
- `torch` hanya versi CPU; ekstraksi fitur backbone akan lebih lambat. Fallback sesuai plan.
- Paket opsional belum ada: `imagehash` (diganti implementasi pHash sendiri), `open_clip` (perlu untuk BioCLIP, akan diinstal saat Fase 2), `umap` (fallback t-SNE).

- Tabel D (CIFAR-10 OOD) dilewati: RuntimeError: dataset CIFAR-10 tidak tersedia lokal; unduhan otomatis dilewati agar eksekusi tidak menggantung

- Tabel D (CIFAR-10 OOD) dilewati: RuntimeError: dataset CIFAR-10 tidak tersedia lokal; unduhan otomatis dilewati agar eksekusi tidak menggantung

- Tabel D (CIFAR-10 OOD) dilewati: RuntimeError: dataset CIFAR-10 tidak tersedia lokal; unduhan otomatis dilewati agar eksekusi tidak menggantung

- Tabel D (CIFAR-10 OOD) dilewati: RuntimeError: dataset CIFAR-10 tidak tersedia lokal; unduhan otomatis dilewati agar eksekusi tidak menggantung
- `dinov2_vitb14` dilewati: ~710 ms/gambar di CPU (proyeksi >1 jam untuk satu backbone). Kandidat lain (6) tersedia.
- Tabel D (CIFAR-10 OOD) dilewati karena dataset tidak tersedia lokal dan unduhan otomatis berpotensi menggantung; dicatat sesuai fallback plan.
- UMAP tidak terpasang; `umap_levels.png` memakai fallback t-SNE pada 50 komponen PCA (resmi sesuai plan).
- Menggunakan Python sistem, bukan `.venv` baru.
- `predict_image` diuji pada satu gambar test di Seksi 14 dan berhasil memuat artefak dari disk.

- Tabel D (CIFAR-10 OOD) dilewati: RuntimeError: dataset CIFAR-10 tidak tersedia lokal; unduhan otomatis dilewati agar eksekusi tidak menggantung
- Figur kini dirender inline di notebook: backend matplotlib diganti dari Agg ke `%matplotlib inline` (fallback Agg untuk eksekusi skrip). Notebook eksekusi memuat 15 output gambar (PNG) dan seluruh tabel utama ditampilkan dengan `display()`.
