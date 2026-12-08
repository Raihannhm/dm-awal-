# %% [markdown]
# # Hierarchical Open-Set Recognition pada Gambar Hewan
#
# **Threshold leaf adaptif + rute pohon taksonomi (scope widening)**
#
# Notebook ini dibangun otomatis dari berkas `src/sec_*.py`
# (`python build_notebook.py`). Seluruh kode ada di notebook; fungsi bantu
# ditulis di seksi tempat fungsi itu pertama kali dipakai. Tujuannya: ketika
# sebuah gambar tidak dikenali sebagai salah satu dari 60 spesies known,
# sistem tidak memaksakan label spesies yang salah, melainkan menaikkannya ke
# kelompok taksonomi yang benar (mis. Karnivora, Burung), ke "Hewan", atau
# menandainya "Non-Hewan".
#
# | Keluaran | Arti |
# |---|---|
# | `leaf` | nama spesies (lolos threshold leaf) |
# | `sub_cluster` | nama kelompok taksonomi hasil voting tetangga terdekat |
# | `root` | "Hewan" (tetangga terdekat tidak sepakat) |
# | `out_of_domain` | "Non-Hewan" (terlalu jauh dari semua data latih) |
#
# ## Seksi 0 - Setup & Konfigurasi
#
# Konfigurasi (`CFG`), seed tetap, folder keluaran, dan dua fungsi bantu JSON.
# Semua path relatif terhadap akar proyek.

# %%
import json
import os
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display

warnings.filterwarnings("ignore")
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))   # agar extract_features.py bisa diimpor

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

CFG = {
    "SEED": SEED,
    "OUT_DIR": str(ROOT / "outputs"),
    "CACHE_DIR": str(ROOT / "outputs" / "cache"),
    "ARTIFACT_DIR": str(ROOT / "outputs" / "artifacts"),
    "TABLE_DIR": str(ROOT / "outputs" / "tables"),
    "FIG_DIR": str(ROOT / "outputs" / "figures"),
    "CONFIG_DIR": str(ROOT / "configs"),
    "N_SPLITS": 5,
    "N_CLASS_FOLDS": 12,
    "BACKBONE_CANDIDATES": ["resnet50", "efficientnet_b0", "clip_vitb16",
                            "dinov2_vits14", "dinov2_vitb14", "bioclip", "bioclip2"],
}
for key in ["OUT_DIR", "CACHE_DIR", "ARTIFACT_DIR", "TABLE_DIR", "FIG_DIR"]:
    Path(CFG[key]).mkdir(parents=True, exist_ok=True)
TAB, FIG, ART = Path(CFG["TABLE_DIR"]), Path(CFG["FIG_DIR"]), Path(CFG["ARTIFACT_DIR"])

# %%
# Matplotlib: inline di notebook; figur juga disimpan ke outputs/figures/.
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / "cache" / "mpl"))
import matplotlib.pyplot as plt

try:  # pastikan figur tampil di notebook walau MPLBACKEND=Agg di environment
    get_ipython().run_line_magic("matplotlib", "inline")
except NameError:
    pass

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 140, "font.size": 10,
                     "axes.titlesize": 12, "legend.fontsize": 9})


def save_json(obj, path):
    """Simpan objek ke JSON (UTF-8, rapi)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


print(f"Akar proyek: {ROOT} | seed {SEED}")

# %% [markdown]
# ### Temuan Seksi 0
#
# Seed tetap 42 dan semua folder keluaran siap. Konfigurasi final ditulis ke
# `outputs/config.json` di Seksi 11.
