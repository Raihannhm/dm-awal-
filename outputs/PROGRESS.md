# PROGRESS

Diperbarui: 2026-12-06 (revisi Fase A-D)

| Fase | Seksi | Status | Catatan |
|---|---|---|---|
| 1 | sec_00-03 | selesai | check fase 1 LULUS; class-fold kini 12 fold berulang, cakupan kelas dijamin |
| 2A | extract_features.py | selesai | 6 backbone ter-cache (bench di outputs/logs/extract_bench.jsonl) |
| 2B | sec_04-05 | selesai | check fase 2 LULUS; BACKBONE_FINAL=dinov2_vits14, tanpa PCA |
| 3 | sec_06-07 | selesai | check fase 3 LULUS; linkage average dipertahankan; hybrid tree untuk visual saja; purity 0.90 |
| 4 | sec_08-09 | selesai | check fase 4 LULUS; threshold cap + multi-prototipe k=3 |
| 5 | sec_10-15 | selesai | Tabel C ketat, Tabel D OOD sintetis, 12 fold; notebook dieksekusi tanpa error |
| 6 | sec_16 | selesai | evaluasi GT via MD5 (2323/2323), hanya seksi ini membaca `animals/` |

Hasil: `notebook_hosr.ipynb` + `notebook_hosr_executed.ipynb`, `outputs/FINAL_REPORT.md`.
| 7 | refactor + rute taksonomi | selesai | paket `hosr/`, `build_notebook.py`, config taksonomi, rute CLIP k=3 α=0.7; regresi refactor identik dengan `main`; GT tepat 0.739 → 0.833; 11 tes pytest lulus |
