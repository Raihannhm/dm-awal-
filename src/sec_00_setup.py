# %% [markdown]
# # Hierarchical Open-Set Recognition pada Gambar Hewan
#
# **Threshold leaf adaptif + rute pohon taksonomi (scope widening)**
#
# Notebook ini dibangun otomatis dari berkas `src/sec_*.py`
# (`python build_notebook.py`). Tujuannya: ketika sebuah gambar tidak dikenali
# sebagai salah satu dari 60 spesies known, sistem tidak memaksakan label
# spesies yang salah, melainkan menaikkannya ke kelompok taksonomi yang benar
# (mis. Karnivora, Burung), ke "Hewan", atau menandainya "Non-Hewan".
#
# | Keluaran | Arti |
# |---|---|
# | `leaf` | nama spesies (lolos threshold leaf) |
# | `sub_cluster` | nama kelompok taksonomi hasil voting tetangga terdekat |
# | `root` | "Hewan" (tetangga terdekat tidak sepakat) |
# | `out_of_domain` | "Non-Hewan" (terlalu jauh dari semua data latih) |
#
# ## Seksi 0 - Setup, Konfigurasi, dan Reproducibility
#
# Seksi ini menyiapkan seluruh konfigurasi (`CFG`), menetapkan seed agar hasil
# dapat direproduksi, dan memeriksa paket yang tersedia. Semua path bersifat
# relatif terhadap akar proyek sehingga notebook tetap bisa dijalankan di mesin
# lain tanpa mengubah kode.

# %%
import importlib
import json
import os
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from hosr.data import (  # noqa: E402
    build_dup_groups, cross_duplicates, find_dataset, scan_images, seed_everything,
)
from hosr.io import ensure_dirs, load_json, save_json  # noqa: E402
from hosr.splits import make_class_folds_repeated, make_grouped_splits  # noqa: E402

SEED = 42
seed_everything(SEED)

CFG = {
    "SEED": SEED,
    "DATA_DIR": None,          # dideteksi otomatis di Seksi 1
    "OUT_DIR": str(ROOT / "outputs"),
    "CACHE_DIR": str(ROOT / "outputs" / "cache"),
    "ARTIFACT_DIR": str(ROOT / "outputs" / "artifacts"),
    "TABLE_DIR": str(ROOT / "outputs" / "tables"),
    "FIG_DIR": str(ROOT / "outputs" / "figures"),
    "CONFIG_DIR": str(ROOT / "configs"),
    "IMG_SIZE": 224,
    "BATCH_SIZE": 32,
    "N_SPLITS": 5,
    "N_CLASS_FOLDS": 12,
    "BACKBONE_CANDIDATES": [
        "resnet50", "efficientnet_b0", "clip_vitb16",
        "dinov2_vits14", "dinov2_vitb14", "bioclip", "bioclip2",
    ],
}

for key in ["CACHE_DIR", "ARTIFACT_DIR", "TABLE_DIR", "FIG_DIR", "CONFIG_DIR"]:
    ensure_dirs(CFG[key])
ensure_dirs(CFG["OUT_DIR"])

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / "cache" / "mpl"))
import matplotlib
# Gunakan backend inline agar figur tampil langsung di notebook (dan tetap
# disimpan ke berkas lewat savefig). Fallback ke Agg bila dijalankan murni
# sebagai skrip tanpa IPython.
try:
    from IPython import get_ipython
    _ip = get_ipython()
except Exception:
    _ip = None
if _ip is not None:
    try:
        _ip.run_line_magic("matplotlib", "inline")
    except Exception:
        matplotlib.use("Agg")
else:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 140,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.autolayout": True,
})

print(f"Python {platform.python_version()} | {platform.system()} {platform.machine()}")
print(f"Akar proyek: {ROOT}")

# %%
# Tabel versi library penting (ringkas, hanya yang dipakai).
_pkgs = ["numpy", "pandas", "scipy", "sklearn", "matplotlib",
         "PIL", "torch", "torchvision", "timm", "nbformat"]
_rows = []
for name in _pkgs:
    try:
        mod = importlib.import_module(name)
        _rows.append({"paket": name, "versi": getattr(mod, "__version__", "?"),
                      "status": "tersedia"})
    except Exception as e:
        _rows.append({"paket": name, "versi": "-", "status": f"TIDAK ADA ({type(e).__name__})"})
_optional = {}
for name in ["imagehash", "open_clip", "timm", "umap"]:
    try:
        mod = importlib.import_module(name)
        _optional[name] = getattr(mod, "__version__", "?")
    except Exception:
        _optional[name] = None

pkg_df = pd.DataFrame(_rows)
display(pkg_df)

# %%
try:
    import torch
    gpu = bool(torch.cuda.is_available())
    dev_name = torch.cuda.get_device_name(0) if gpu else "CPU"
except Exception:
    gpu, dev_name = False, "CPU"
CFG["DEVICE"] = "cuda" if gpu else "cpu"
CFG["TORCH_CUDA"] = gpu
print(f"Perangkat ekstraksi fitur: {CFG['DEVICE'].upper()} ({dev_name})")
print(f"Paket opsional: {_optional}")

# %% [markdown]
# ### Temuan Seksi 0
#
# Seluruh pipeline memakai seed tetap 42, dan GPU terdeteksi otomatis
# (fallback ke CPU). Konfigurasi final ditulis ke `outputs/config.json` di
# Seksi 11.

# %%
from IPython.display import Markdown, display

_torch_dev = "GPU CUDA" if CFG["TORCH_CUDA"] else "CPU"
display(Markdown(
    f"**Temuan.** Setup selesai: Python {platform.python_version()}, "
    f"perangkat ekstraksi **{_torch_dev}**, seed **{SEED}**. "
    f"{len(pkg_df[pkg_df.status=='tersedia'])}/{len(pkg_df)} paket inti tersedia. "
    f"Paket opsional tidak tersedia: "
    f"{', '.join([k for k,v in _optional.items() if v is None]) or 'tidak ada'}."
))
