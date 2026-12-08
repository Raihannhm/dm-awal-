# PROGRESS

| Tahap | Status | Catatan |
|---|---|---|
| Data, duplikat, validasi (Seksi 0-3) | selesai | 5-fold grouped + 12 class-fold dengan pembagian fit/probe |
| Fitur multi-backbone (Seksi 4-6) | selesai | leaf dinov2_vits14 (tanpa PCA), rute clip_vitb16 |
| Pohon taksonomi (Seksi 6) | selesai | dari `configs/taxonomy.json`; pohon clustering lama dibuang |
| Kalibrasi (Seksi 7) | selesai | k prototipe KMeans x gamma (mean + gamma x std); target retention 0.85 |
| Prediksi, evaluasi, ablasi, ringkasan (Seksi 8-13) | selesai | proxy nested class-fold; Tabel D dengan CIFAR-10 nyata; notebook tereksekusi tanpa error |
| Evaluasi GT (Seksi 14) | selesai | known 0.865, mislabel 0.081, tepat 0.786 |
| Verifikasi taksonomi GT | selesai | GBIF 30/30 sesuai (`scripts/check_gt_taxonomy_gbif.py`) |
| Penyederhanaan | selesai | paket `hosr/` dihapus (semua kode di notebook), threshold leaf hanya z-score, analisis opsional dibuang |
| Tes | selesai | `python -m pytest -q`: 23 lulus (fungsi dimuat dari `src/` lewat `tests/src_loader.py`) |
