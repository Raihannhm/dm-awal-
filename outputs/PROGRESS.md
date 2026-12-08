# PROGRESS

| Tahap | Status | Catatan |
|---|---|---|
| Data, duplikat, validasi (Seksi 0-3) | selesai | 5-fold grouped + 12 class-fold dengan pembagian fit/probe |
| Fitur multi-backbone (Seksi 4-5) | selesai | leaf dinov2_vits14, rute clip_vitb16; ablation PCA adil |
| Pohon taksonomi (Seksi 6) | selesai | dari `configs/taxonomy.json`; pohon clustering lama dibuang |
| Kalibrasi (Seksi 7) | selesai | kebocoran diperbaiki; target retention 0.85 |
| Prediksi, evaluasi, ablasi (Seksi 8-14) | selesai | proxy nested class-fold; Tabel D dengan CIFAR-10 nyata + sintetis; notebook tereksekusi tanpa error |
| Evaluasi GT (Seksi 15) | selesai | known 0.865, mislabel 0.081, tepat 0.786 |
| Verifikasi taksonomi GT | selesai | GBIF 30/30 sesuai (`scripts/check_gt_taxonomy_gbif.py`) |
| Tes | selesai | `pytest tests/` (taxonomy, openset, data, build_notebook): 18 lulus |
