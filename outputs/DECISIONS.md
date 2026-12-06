# DECISIONS

## Lingkungan
- Python sistem dipakai langsung (bukan `.venv` baru); seluruh paket inti sudah terpasang. Menyimpang dari preferensi AGENTS.md, dicatat di ISSUES.md.
- `torch` CPU (2.13.0+cpu), tanpa CUDA. Ekstraksi fitur memakai CPU.

## Taksonomi
- 60 kelas dipetakan ke 6 `coarse_group`: Mamalia, Burung, Reptil, Ikan, Serangga, Invertebrata Laut.
- Kolom `class` = kelas Linnaean; `class_name` = label spesies.

## Duplikat
- pHash dihitung sendiri (DCT 32x32, 8x8 low-frequency) tanpa imagehash.
- `dup_group` = MD5 identik atau pHash Hamming <= 6 via union-find.

## Backbone & ruang fitur (Fase 2)
- Kandidat yang berhasil diekstrak: efficientnet_b0, resnet50, clip_vitb16, bioclip, dinov2_vits14, bioclip2. `dinov2_vitb14` dilewati karena terlalu lambat di CPU (~710 ms/gambar, >1 jam untuk satu backbone); dicatat di ISSUES.md.
- **BACKBONE_FINAL = dinov2_vits14** (skor komposit 0.958). Unggul pada M5-HA 0.821, ARI taksonomi 0.732, M2-AUROC 0.935, M1-F1 0.962.
- **PCA_FINAL = tanpa PCA** (dimensi 384), whiten tidak dipakai. Ablation memilih tanpa PCA (skor 0.667); PCA whiten menaikkan AUROC tetapi menurunkan ARI dan M5 jauh.
- Ruang fitur final: L2 -> (tanpa PCA) -> L2, tersimpan di `outputs/cache/Z_train.npy` / `Z_test.npy`, `outputs/artifacts/space_final.joblib`.
## Hierarki & threshold (Fase 3-4)
- **LINKAGE_FINAL** dari perbandingan average/complete/ward (lihat `outputs/tables/linkage_comparison.csv`); pohon biner penuh 119 node, 60 leaf.
- Penamaan sub-cluster = draft otomatis taksonomi (coarse_group -> kelas Linnaean -> status vertebrata, purity >= 0.75). Root = Hewan, out-of-domain = Non-Hewan. `reviewed: false`.
- Threshold: formula C (mean + 1.0*std), s_leaf=1.15, s_int=1.05. Retention known 0.931, mislabeling pseudo-unknown 0.117, HA 0.849 pada 6 class-fold. Formula A retention 0.861; B 0.895; C dipilih karena memenuhi kendala >=0.90 dengan HA tertinggi.
- Threshold memakai jarak out-of-fold 5-fold grouped, monoton bottom-up.
## Hasil akhir (Fase 5)
- Notebook penuh dieksekusi tanpa error; `python check_phase.py 5` LULUS.
- Metrik proxy: known leaf retention 0.931, mislabeling pseudo-unknown 0.119, AUROC 0.950, FPR95 0.260, HA 0.849.
- Landing pseudo-unknown: tepat 72.1%, terlalu umum 6.2%, salah cabang 6.5%, mislabel 11.9%, OOD 3.2%.
- Test (observasi): leaf 1173, sub_cluster 1095, root 17, out_of_domain 38 dari 2323; sanity probe near-duplicate -> leaf 98%.
- Aturan margin tidak dipakai: margin 0.05 menurunkan retention ke 0.913 (>1 poin) meski mislabel turun.
