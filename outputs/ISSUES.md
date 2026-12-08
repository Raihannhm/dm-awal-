# ISSUES / Penyimpangan

- Tidak ada aset v2 (`utils.py`, cache fitur, `taxonomy.csv`) di folder proyek ini; semua dibangun ulang.
- Menggunakan Python sistem, bukan `.venv` baru (alasan: paket inti sudah tersedia, hemat waktu/disk).
- `torch` hanya versi CPU; ekstraksi fitur backbone lebih lambat. Fallback sesuai plan.
- Paket opsional belum ada: `imagehash` (diganti implementasi pHash sendiri), `umap` (fallback t-SNE). BioCLIP tetap bisa dipakai lewat `open_clip` yang terpasang.
- `dinov2_vitb14` dilewati: ~710 ms/gambar di CPU (proyeksi >1 jam untuk satu backbone). Kandidat lain (6) tersedia.
- UMAP tidak terpasang; `umap_levels.png` memakai fallback t-SNE pada 50 komponen PCA (resmi sesuai plan).
- `predict_image` diuji pada satu gambar test di Seksi 14 dan berhasil memuat artefak dari disk.
- Figur dirender inline di notebook; backend matplotlib Agg untuk eksekusi skrip. Notebook eksekusi memuat output gambar dan tabel utama via `display()`.

## Tabel D (OOD)
- CIFAR-10 tidak tersedia lokal; unduhan otomatis dilewati agar eksekusi tidak menggantung.
- Pengganti: probe OOD **sintetis** (100 noise + 100 gradien/tekstur + 100 blok warna). Ini bukan benchmark OOD nyata, hanya sanity check. Hasil: 0/300 ditolak sebagai out-of-domain (semua jatuh ke root/sub-cluster).

## Threshold & monotonisitas
- Batas atas q0.99 jarak negatif OOF sempat membuat 3 pasangan parent-child tidak monoton: [(109, 101), (113, 111), (116, 115)].
- **Diselesaikan**: `_apply_cap` kini menurunkan tau anak mengikuti batas atas induk (top-down), sehingga batas atas tetap dihormati dan `parent >= child` selalu benar. `check_phase.py 5` LULUS, 0 pelanggaran.
- Node tanpa sampel negatif (root) tidak dikenai batas atas.
- Tabel D memakai probe OOD SINTETIS (100 noise + 100 gradien/tekstur + 100 blok warna) karena CIFAR-10 tidak tersedia; bukan benchmark OOD nyata, hanya sanity check.

## Rute taksonomi
- Unknown dari ordo yang tidak punya wakil known (bat, hare, elephant) paling spesifik hanya bisa dilabeli "Mamalia".
- Penolakan OOD pada unknown nyata tetap 0% karena semua unknown memang hewan. Ini perilaku yang benar untuk dataset ini, tetapi aturan OOD belum diuji dengan OOD nyata (CIFAR tidak tersedia).
- `configs/gt_unknown_taxonomy.json` belum diverifikasi ke basis data taksonomi (mis. GBIF).
