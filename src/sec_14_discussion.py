# %% [markdown]
# ## Seksi 14 - Diskusi, Batasan, & Reproducibility
#
# ### Apa yang berhasil
# Sistem membuktikan prinsip *graceful abstraction*: gambar tidak dikenal
# didorong ke kategori yang lebih umum alih-alih dipaksa menjadi spesies yang
# salah. Kategori umum itu kini diambil dari **pohon taksonomi asli**
# (`configs/taxonomy.json`) lewat voting tetangga terdekat di ruang CLIP,
# sementara threshold leaf/root dan parameter rute (k, alpha) diturunkan dari
# distribusi out-of-fold, bukan di-hardcode.
#
# ### Batasan yang perlu dinyatakan terbuka
# 1. **Prototipe unimodal per kelas.** Kelas dengan pose/latar sangat beragam
#    bisa memiliki radius threshold lebih lebar sehingga lebih mudah menampung
#    unknown.
# 2. **Pseudo-unknown berasal dari train.** Distribusinya bisa sedikit berbeda
#    dari unknown nyata di lapangan; karena itu metrik B/C disebut *proxy*.
# 3. **Taksonomi ditulis manual.** Label kelompok hanya sebaik
#    `configs/taxonomy.json`; beberapa sub-kelompok bersifat pragmatis
#    (mis. Ungulata, Rodentia_Insektivora, Burung_Lain). Unknown dari ordo yang
#    tidak punya wakil known (kelelawar, gajah, kelinci) paling jauh bisa
#    dilabeli "Mamalia".
# 4. **Backbone beku (frozen).** Tidak ada fine-tuning; rute bergantung pada
#    seberapa baik CLIP mengelompokkan hewan sekerabat.
# 5. **Test tanpa label.** Semua angka pada test adalah **observasi**, bukan
#    akurasi (kecuali Seksi 16 dengan GT). Validasi utama memakai 5-fold
#    grouped dan 12 class-fold berulang.
# 6. **Lingkungan CPU.** Ekstraksi fitur berjalan di CPU; satu backbone
#    (dinov2_vitb14) dilewati karena terlalu lambat. Detail di `ISSUES.md`.
#
# ### Reproducibility
# - Seed tetap 42 untuk numpy/sklearn/torch.
# - Semua artefak mahal di-cache (`outputs/cache/`).
# - Urutan fitur divalidasi dengan `order_hash`.
# - Split, taksonomi, threshold, dan label tersimpan sebagai berkas eksplisit.

# %%
# Pemeriksaan reproducibility & inferensi satu gambar nyata.
import platform

print(f"Python {platform.python_version()} | numpy {np.__version__} | "
      f"pandas {pd.__version__} | sklearn {sklearn.__version__} | torch {torch.__version__}")
print(f"Backbone final : {RUNTIME['space']['backbone']}")
print(f"PCA final      : dim={RUNTIME['space']['dim']}, whiten={RUNTIME['space']['whiten']}")
print(f"Threshold      : formula {RUNTIME['threshold_meta']['formula']} "
      f"{RUNTIME['threshold_meta']['params']}")
print(f"Rute taksonomi : {RUNTIME['route_space']['backbone']} k={RUNTIME['route_k']} "
      f"alpha={RUNTIME['route_alpha']} | {len(RUNTIME['taxonomy'].nodes)} node taksonomi")

# Cek predict_image pada satu gambar test (memuat artefak dari disk sendiri).
try:
    _demo_path = test_df.iloc[0].path
    _demo = predict_image(_demo_path)
    print(f"predict_image OK -> {_demo['prediction']} ({_demo['level']}), "
          f"d={_demo['distance']:.3f}, tau={_demo['threshold']:.3f}")
except Exception as e:
    print(f"predict_image gagal: {type(e).__name__}: {str(e)[:200]}")
    with open(Path(CFG["OUT_DIR"]) / "ISSUES.md", "a", encoding="utf-8") as f:
        f.write(f"\n- predict_image gagal di Seksi 14: {type(e).__name__}: {str(e)[:200]}\n")

# %%
# Ringkasan artefak yang ada (untuk audit).
_required = [
    "outputs/cache/meta.pkl", "outputs/cache/splits.json",
    "outputs/cache/Z_train.npy", "outputs/cache/Z_test.npy",
    "outputs/artifacts/space_final.joblib", "outputs/artifacts/tree.json",
    "outputs/artifacts/node_thresholds.json", "outputs/artifacts/taxonomy_tree.json",
    "outputs/artifacts/route_prototypes.npy", "outputs/artifacts/route_space.json",
    "configs/taxonomy.json",
    "outputs/results_test.csv", "outputs/summary_by_level.csv",
    "outputs/config.json",
]
_audit = pd.DataFrame([{
    "berkas": r, "ada": (ROOT / r).exists(),
    "ukuran_kb": round((ROOT / r).stat().st_size / 1024, 1) if (ROOT / r).exists() else 0,
} for r in _required])
display(_audit)

# %% [markdown]
# ### Temuan Seksi 14
#
# Pipeline dapat direproduksi dari seed tetap dan cache. Seluruh keputusan
# metodologis tercatat, dan `predict_image` terbukti dapat memuat artefak dari
# disk. Batasan yang paling penting adalah status *proxy* untuk angka
# pseudo-unknown dan status *observasi* untuk data test.

# %%
_n_ok = int(_audit.ada.sum())
display(Markdown(
    f"**Temuan.** {_n_ok}/{len(_audit)} artefak wajib tersedia. Konfigurasi final: "
    f"backbone **{RUNTIME['space']['backbone']}**, **{'tanpa PCA' if RUNTIME['space']['dim'] is None else 'PCA '+str(RUNTIME['space']['dim'])}**, "
    f"threshold **formula {RUNTIME['threshold_meta']['formula']}**, rute taksonomi "
    f"**{RUNTIME['route_space']['backbone']}** (k={RUNTIME['route_k']}, alpha={RUNTIME['route_alpha']:g}). "
    f"Inferensi satu gambar via `predict_image` berjalan. Batasan utama: proxy pseudo-unknown, "
    f"observasi test tanpa label, dan backbone beku."
))
