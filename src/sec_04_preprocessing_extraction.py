# %% [markdown]
# ## Seksi 4 - Preprocessing & Validasi Cache Fitur Multi-Backbone
#
# Semua backbone memakai preprocessing yang sama: **AspectResizePad** (sisi
# terpanjang diskalakan ke 224 px, lalu dipad menjadi 224x224 agar proporsi
# objek tidak terdistorsi), diikuti normalisasi mean/std milik masing-masing
# model. Fitur diambil dari representasi global (pooled/CLS) lalu
# **L2-normalisasi**.
#
# Ekstraksi dilakukan di proses terpisah lewat `extract_features.py`
# (resumable, hasil di-cache). Seksi ini hanya **memuat dan memvalidasi** cache:
# kecocokan urutan berkas (`order_hash`), bentuk matriks, nilai hingga, dan
# norma L2.

# %%
FEAT_DIR = Path(CFG["CACHE_DIR"]) / "features"


def order_hash(ids):
    """SHA-256 urutan image_id (harus sama dengan saat ekstraksi)."""
    h = hashlib.sha256()
    for x in ids:
        h.update(str(x).encode("utf-8")); h.update(b"\n")
    return h.hexdigest()


def check_feature_cache(feature_dir, expected_hash):
    """Satu baris validasi cache fitur sebuah backbone."""
    F_train = np.load(feature_dir / "F_train.npy", mmap_mode="r")
    F_test = np.load(feature_dir / "F_test.npy", mmap_mode="r")
    hash_file = feature_dir / "order_hash.txt"
    sample = np.asarray(F_train[:200], dtype=np.float32)
    row = {"backbone": feature_dir.name, "dim": int(F_train.shape[1]),
           "order_hash_cocok": hash_file.exists() and hash_file.read_text().strip() == expected_hash,
           "bentuk_cocok": F_train.shape[0] == len(train_df) and F_test.shape[0] == len(test_df),
           "finite": bool(np.isfinite(sample).all()),
           "ternormalisasi_L2": bool(np.allclose(np.linalg.norm(sample, axis=1), 1.0, atol=1e-3))}
    row["valid"] = all(row[k] for k in ["order_hash_cocok", "bentuk_cocok", "finite",
                                        "ternormalisasi_L2"])
    return row


# %%
expected_hash = order_hash(list(train_df.image_id) + list(test_df.image_id))
backbone_cache_df = pd.DataFrame([check_feature_cache(d, expected_hash)
                                  for d in sorted(FEAT_DIR.iterdir())
                                  if (d / "F_train.npy").exists() and (d / "F_test.npy").exists()])
BACKBONES_OK = list(backbone_cache_df.backbone[backbone_cache_df.valid])
BACKBONES_MISSING = [b for b in CFG["BACKBONE_CANDIDATES"] if b not in BACKBONES_OK]
if not BACKBONES_OK:
    raise RuntimeError("Tidak ada cache fitur valid; jalankan extract_features.py lebih dulu.")
display(backbone_cache_df)
print(f"Backbone valid: {BACKBONES_OK}\nTanpa cache valid (dilewati): {BACKBONES_MISSING}")

# %% [markdown]
# ### Temuan Seksi 4
#
# 6 dari 7 backbone punya cache valid (bioclip, bioclip2, clip_vitb16,
# dinov2_vits14, efficientnet_b0, resnet50; dimensi 384-2048). Urutan berkas
# cocok dan vektor sudah L2-normalized, sehingga jarak cosine bisa dihitung
# langsung. `dinov2_vitb14` tidak diekstrak (terlalu lambat di CPU).
