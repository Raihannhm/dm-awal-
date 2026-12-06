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
import hashlib

FEAT_ROOT = Path(CFG["CACHE_DIR"]) / "features"


def _order_hash(ids):
    h = hashlib.sha256()
    for x in ids:
        h.update(str(x).encode("utf-8")); h.update(b"\n")
    return h.hexdigest()


_expected_hash = _order_hash(list(train_df.image_id) + list(test_df.image_id))
cand_dirs = sorted([d for d in FEAT_ROOT.iterdir()
                    if d.is_dir() and (d / "F_train.npy").exists()]) if FEAT_ROOT.exists() else []
rows, BACKBONES_OK = [], []
for d in cand_dirs:
    name = d.name
    Ftr = np.load(d / "F_train.npy", mmap_mode="r")
    Fte = np.load(d / "F_test.npy", mmap_mode="r") if (d / "F_test.npy").exists() else None
    hash_file = d / "order_hash.txt"
    h_ok = hash_file.exists() and hash_file.read_text().strip() == _expected_hash
    shape_ok = Ftr.shape[0] == len(train_df) and Fte is not None and Fte.shape[0] == len(test_df)
    sample = np.asarray(Ftr[:200], dtype=np.float32)
    finite = bool(np.isfinite(sample).all())
    norms = np.linalg.norm(sample, axis=1)
    norm_ok = bool(np.allclose(norms, 1.0, atol=1e-3))
    info = load_json(d / "info.json") if (d / "info.json").exists() else {}
    ok = bool(h_ok and shape_ok and finite and norm_ok)
    if ok:
        BACKBONES_OK.append(name)
    rows.append({
        "backbone": name, "dim": int(Ftr.shape[1]),
        "n_train": int(Ftr.shape[0]), "n_test": int(Fte.shape[0]) if Fte is not None else 0,
        "order_hash_cocok": h_ok, "bentuk_cocok": shape_ok,
        "finite": finite, "ternormalisasi_L2": norm_ok,
        "model": info.get("model", "?"), "valid": ok,
    })

backbone_cache_df = pd.DataFrame(rows).sort_values("backbone").reset_index(drop=True)
CFG["BACKBONES_OK"] = BACKBONES_OK
display(backbone_cache_df)
print(f"Backbone valid: {len(BACKBONES_OK)} -> {BACKBONES_OK}")

# %%
# Backbone yang direncanakan tetapi tidak ada cache valid -> dicatat.
_planned = CFG["BACKBONE_CANDIDATES"]
_missing = [b for b in _planned if b not in BACKBONES_OK]
CFG["BACKBONES_MISSING"] = _missing
if _missing:
    print(f"Backbone tanpa cache valid (dilewati): {_missing}")

# %%
# Pastikan cache lama (bila ada) tidak dipakai dengan urutan berbeda.
if not BACKBONES_OK:
    raise RuntimeError("Tidak ada cache fitur valid; jalankan extract_features.py lebih dulu.")

# %% [markdown]
# ### Temuan Seksi 4
#
# Cache fitur yang lolos validasi dipakai untuk pemilihan backbone. Setiap
# matriks fitur memiliki jumlah baris yang sama dengan metadata, urutan berkas
# cocok, dan vektor sudah L2-normalized, sehingga jarak cosine dapat dihitung
# langsung. Backbone yang gagal/tidak ada dicatat sebagai keterbatasan.

# %%
display(Markdown(
    f"**Temuan.** **{len(BACKBONES_OK)}** dari {len(_planned)} backbone punya cache valid: "
    f"{', '.join(BACKBONES_OK)}. "
    f"Dimensi fitur berkisar {backbone_cache_df[backbone_cache_df.valid].dim.min()}–"
    f"{backbone_cache_df[backbone_cache_df.valid].dim.max()}. "
    f"Validasi urutan (`order_hash`) dan L2-normalisasi lolos untuk semua cache yang dipakai. "
    f"Backbone tidak tersedia: {', '.join(_missing) if _missing else 'tidak ada'}."
))
