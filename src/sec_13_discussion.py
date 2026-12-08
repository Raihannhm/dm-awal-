# %% [markdown]
# ## Seksi 13 - Diskusi, Batasan, & Reproducibility
#
# ### Apa yang berhasil
# Sistem menerapkan *graceful abstraction*: gambar yang tidak dikenali tidak
# dipaksa menjadi spesies yang salah, tetapi diberi label kelompok dari **pohon
# taksonomi asli** (`configs/taxonomy.json`) lewat voting tetangga terdekat di
# ruang rute. Threshold leaf/root dan parameter rute dikalibrasi dari train
# (out-of-fold), bukan di-hardcode.
#
# ### Batasan yang dinyatakan terbuka
# 1. **Proxy memakai class-fold dari train.** Tabel B/C (Seksi 9) dinilai
#    secara nested (konfigurasi tiap fold dipilih dari 11 fold lain), tetapi
#    pemilihan backbone (Seksi 5) masih memakai fold yang sama. Angka
#    sebenarnya ada di Seksi 15.
# 2. **Pseudo-unknown berasal dari train.** Distribusinya bisa berbeda dari
#    unknown nyata, karena itu metrik B/C disebut *proxy*.
# 3. **Penolakan Non-Hewan berbasis jarak ke centroid.** Threshold root
#    (kuantil 0.99 jarak train) juga menolak sebagian hewan asli yang jauh dari
#    60 kelas known. Foto non-hewan nyata yang diuji hanya 4 kelas kendaraan
#    CIFAR-10 berukuran 32x32 (Tabel D), bukan benchmark OOD lengkap.
# 4. **Taksonomi ditulis manual.** Beberapa sub-kelompok bersifat pragmatis
#    (Ungulata, Rodentia_Insektivora, Burung_Lain). Unknown dari ordo tanpa
#    wakil known (kelelawar, gajah, kelinci) paling jauh dilabeli "Mamalia".
# 5. **Backbone beku.** Tidak ada fine-tuning; kualitas rute bergantung pada
#    seberapa baik CLIP mengelompokkan hewan sekerabat.
# 6. **Trade-off known vs mislabel.** Target retention 0.85 adalah pilihan;
#    Seksi 12 (A7) menunjukkan konsekuensi target lain.
# 7. **Lingkungan CPU.** `dinov2_vitb14` tidak diekstrak karena terlalu lambat.
#
# ### Reproducibility
# Seed tetap 42; fitur mahal di-cache (`outputs/cache/features/`) dan urutannya
# divalidasi dengan `order_hash`; split, taksonomi, threshold, dan parameter rute
# tersimpan sebagai berkas eksplisit.

# %%
import platform

print(f"Python {platform.python_version()} | numpy {np.__version__} | "
      f"pandas {pd.__version__} | sklearn {sklearn.__version__} | torch {torch.__version__}")
print(f"Ruang leaf : {RUNTIME['space']['backbone']} "
      f"({'tanpa PCA' if not RUNTIME['space']['pca'] else 'PCA ' + str(RUNTIME['space']['dim'])})")
print(f"Leaf       : k={K_FINAL}, formula {FORMULA_FINAL}({PARAM_FINAL:g}), "
      f"s_leaf={S_LEAF_FINAL:g}, margin={MARGIN_FINAL:g}")
print(f"Root       : kuantil {ROOT_QUANTILE}, tau={RUNTIME['tau_root']:.3f}")
print(f"Rute       : {RUNTIME['route_space']['backbone']} k={RUNTIME['route_k']} "
      f"alpha={RUNTIME['route_alpha']} | {len(RUNTIME['taxonomy'].nodes)} node taksonomi")

# predict_image pada satu gambar test (memuat artefak dari disk sendiri).
_demo = predict_image(test_df.iloc[0].path)
print(f"predict_image -> {_demo['prediction']} ({_demo['level']}), "
      f"d={_demo['distance']:.3f}, tau={_demo['threshold']:.3f}")

# %%
# Audit berkas yang dibutuhkan untuk menjalankan ulang & inferensi.
_required = [
    "configs/taxonomy.json", "configs/gt_unknown_taxonomy.json",
    "outputs/cache/meta.pkl", "outputs/cache/splits.json", "outputs/cache/dup_info.json",
    "outputs/artifacts/space_final.joblib", "outputs/artifacts/class_prototypes.npy",
    "outputs/artifacts/class_prototype_bank.npy", "outputs/artifacts/thresholds.json",
    "outputs/artifacts/taxonomy_tree.json", "outputs/artifacts/route_prototypes.npy",
    "outputs/artifacts/route_space.json",
    "outputs/results_test.csv", "outputs/summary_by_level.csv", "outputs/config.json",
]
_audit = pd.DataFrame([{
    "berkas": r, "ada": (ROOT / r).exists(),
    "ukuran_kb": round((ROOT / r).stat().st_size / 1024, 1) if (ROOT / r).exists() else 0,
} for r in _required])
display(_audit)
assert _audit.ada.all(), "ada berkas wajib yang hilang"

# %% [markdown]
# ### Temuan Seksi 13

# %%
display(Markdown(
    f"**Temuan.** {int(_audit.ada.sum())}/{len(_audit)} berkas wajib tersedia dan "
    f"`predict_image` berjalan dari artefak di disk. Batasan utama: proxy berasal "
    f"dari train, penolakan Non-Hewan hanya diuji pada kendaraan CIFAR-10 "
    f"({ood_rejection_real:.0%} ditolak) dan ikut menolak sebagian hewan asli, serta "
    f"taksonomi ditulis manual (dicek ke GBIF untuk 30 kelas unknown)."
))
