# ISSUES (terbuka)

- **Pemilihan backbone memakai class-fold yang sama dengan evaluasi proxy.** Seksi 5-6 memilih `dinov2_vits14`/`clip_vitb16` dengan metrik di class-fold train; evaluasi nested Seksi 9 hanya menghilangkan optimisme pemilihan threshold dan parameter rute. Dampaknya kecil (hanya 2 pilihan dari 3-4 kandidat), dan GT (Seksi 14) tetap acuan.
- **Threshold root juga menolak hewan asli.** Kuantil 0.99 (tidak disetel ke GT) menolak sebagian unknown GT dan pseudo-unknown sebagai Non-Hewan (angka di Tabel D dan Seksi 14). Foto non-hewan nyata yang diuji hanya 4 kelas kendaraan CIFAR-10 (32x32, diperbesar), bukan benchmark OOD lengkap.
- **Near-duplicate test-train.** Beberapa gambar test mirip (pHash) dengan train; Seksi 14 melaporkan akurasi known dengan dan tanpa gambar tersebut.
- **Sub-kelompok pragmatis.** Ungulata, Rodentia_Insektivora, Mamalia_Laut, Burung_Lain bukan takson resmi.
- **`dinov2_vitb14` tidak dievaluasi** karena ekstraksi CPU terlalu lambat.
