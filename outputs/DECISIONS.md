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

## Revisi Fase A-B (dendrogram, taksonomi, hybrid)
- Dendrogram digambar manual dari `linkage_matrix.npy` dengan `node_id = n_leaf + k`; geometri diverifikasi assert terhadap `tree.json`. Node `#106` memuat cockroach, dragonfly, fly, grasshopper, lobster, mosquito, moth.
- "Tepat" diperketat: purity >= 0.90 **dan** dominant coarse_group == coarse_group unknown. Snapshot lama: `outputs/tables/table_C_OLD.csv`.
- Taksonomi diberi `subgroup` (15 grup) + flag `uncertain` {panda, otter, hedgehog, lobster, pelecaniformes}.
- Skor linkage baru (purity >=0.90 + largest_cluster): average 0.620 > complete 0.524 > hybrid 0.385 > ward 0.216 -> **LINKAGE_FINAL = average** dipertahankan.
- Pohon hybrid tetap dibuat sebagai **visualisasi** (`tree_visual.json`) tetapi tidak menggantikan `tree.json` (average dipakai inferensi).

## Revisi Fase C-D
- Threshold memakai batas atas q0.99 jarak **negatif** OOF per node + penjaga monotonisitas bottom-up. Node tanpa negatif (root) tidak dibatasi. Konflik monotonisitas dicatat di `outputs/ISSUES.md`.
- Multi-prototipe dievaluasi k in {1,2,3}; grid memilih **k=3** bersama formula B, s_leaf=1.0, s_int=1.15. Bank prototipe disimpan di `outputs/artifacts/class_prototype_bank.npy`.
- Protokol class-fold menjadi **12 fold berulang** (18 held/fold, 15-20 dijaga) dengan jaminan setiap kelas pernah menjadi unknown minimal sekali.
- Tabel D memakai 300 gambar **OOD sintetis** (noise/texture/blocks) karena CIFAR tidak tersedia lokal; dicatat sebagai probe sanity, bukan OOD nyata.
- Evaluasi GT (Seksi 16) memetakan test ke `animals/` lewat **MD5 isi berkas**; 2323/2323 test terpetakan, 0 tumpang tindih MD5 dengan train. Tidak ada tuning setelah melihat GT.

## Revisi: rute taksonomi sebagai metode utama (branch `refactor/taxonomy-routing`)
- **Masalah**: nama kelompok dari pohon clustering tidak cocok dengan taksonomi. Contoh: node #116 dilabeli "Vertebrata" (purity 0.94) padahal memuat ubur-ubur/gurita/cumi, sehingga bintang laut ikut berlabel Vertebrata. Hanya 10/119 node yang aktif, dan tingkat sub-kelompok tidak pernah dipakai. Rincian ada di `tables/clustering_label_consistency.csv`.
- **Keputusan**: label kelompok untuk gambar yang tidak lolos leaf kini diambil dari **pohon taksonomi asli** (`configs/taxonomy.json`: Hewan → Vertebrata/Invertebrata → coarse_group → subgroup → spesies) lewat voting k prototipe terdekat. Tingkat diperiksa dari yang paling spesifik, dan tingkat pertama dengan porsi suara ≥ α yang menang.
- **Backbone rute = clip_vitb16.** Di leave-one-class-out (M6, `tables/route_backbone_comparison.csv`), skor tepat CLIP 0.878, dinov2_vits14 0.833, dan bioclip2 0.799. Leaf tetap memakai dinov2_vits14.
- **k=3, α=0.7** dipilih otomatis lewat 12 class-fold (`tables/route_calibration_grid.csv`) dengan aturan: salah cabang ≤ 5%, lalu nilai tepat maksimum. GT tidak dipakai untuk tuning.
- **Aturan OOD**: `d_root > tau_root` (sebelumnya OOD berasal dari jalur pohon clustering). Threshold leaf dan root tetap dikalibrasi lewat pohon clustering di Seksi 8, jadi angka leaf dan mislabel tidak berubah.
- **Tidak ada fine-tuning**; semua backbone tetap beku.
- **Asal taksonomi**: tabel 60 kelas dipindahkan apa adanya dari kode lama ke config. Tingkat atasnya Linnaean, sedangkan sebagian sub-kelompok bersifat pragmatis (Ungulata, Rodentia_Insektivora, Mamalia_Laut, Burung_Lain). Peta 30 kelas unknown (`configs/gt_unknown_taxonomy.json`) disusun dari pengetahuan umum dan belum dicek ke basis data taksonomi. Kelas bat, hare, dan elephant cukup sampai Mamalia, seal boleh Karnivora atau Mamalia_Laut, dan crab masuk Krustasea.
- **Hasil proxy** (pseudo-unknown): tepat 0.677 dibanding 0.276 pada pohon lama, dan salah cabang 0.048 dibanding 0.590. HA pada pohon taksonomi 0.852.
- **Hasil GT** (Seksi 16, unknown nyata): tepat 0.833 dibanding 0.739, salah cabang 0.036 dibanding 0.089, root 0.082 dibanding 0.123, mislabel tetap 0.049. Leaf known 0.805 (tidak berubah).
- Prediksi pipeline lama dibekukan di `outputs/baseline/results_test_clustering_tree.csv` sebagai pembanding.
- Margin 0.05 (Seksi 13) kini disimpan di `node_thresholds.json`, sehingga `predict_image` memakai aturan yang sama dengan `results_test.csv`.
