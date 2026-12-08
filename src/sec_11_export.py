# %% [markdown]
# ## Seksi 11 - Export Hasil & Konfigurasi
#
# Seksi ini menulis keluaran yang dipakai pengguna:
# `results_test.csv` (prediksi per gambar test), `summary_by_level.csv`,
# dan `config.json`. Artefak inferensi sudah ditulis Seksi 5-7 ke
# `outputs/artifacts/`; di sini hanya diperiksa kelengkapannya.

# %%
OUT_DIR = Path(CFG["OUT_DIR"])
RESULT_COLUMNS = ["image_id", "prediction", "level", "node_id", "distance", "threshold",
                  "nearest_leaf", "nearest_leaf_distance", "route_share", "path"]

test_results_df = test_pred_df.assign(path=test_pred_df.path.map(path_text))[RESULT_COLUMNS]
test_results_df.to_csv(OUT_DIR / "results_test.csv", index=False)
summary_by_level = (test_results_df.groupby(["level", "prediction"]).size()
                    .reset_index(name="jumlah")
                    .sort_values(["level", "jumlah"], ascending=[True, False]))
summary_by_level.to_csv(OUT_DIR / "summary_by_level.csv", index=False)
print(f"results_test.csv: {len(test_results_df)} baris")
display(test_results_df.head(5))
display(summary_by_level.head(12))

# %%
# config.json: keputusan final + versi library + daftar artefak inferensi.
import scipy
import sklearn
import torch

ARTIFACTS = ["leaf_space.json", "class_prototypes.npy", "class_prototype_bank.npy",
             "thresholds.json", "taxonomy_tree.json", "route_prototypes.npy", "route_space.json"]
config_out = {
    "project": "Hierarchical Open-Set Recognition (rute taksonomi)",
    "seed": SEED,
    "dataset": {"data_dir": os.path.relpath(DATA_DIR, ROOT), "n_train": int(len(train_df)),
                "n_test": int(len(test_df)), "n_classes": len(CLASSES)},
    "leaf_space": RUNTIME["leaf_space"],
    "route_space": RUNTIME["route_space"],
    "thresholds": {"leaf": {k: v for k, v in thresholds["leaf"].items() if k != "tau"},
                   "root": thresholds["root"], "route": thresholds["route"]},
    "out_of_domain_label": TAXO.out_label,
    "n_taxonomy_nodes": len(TAXO.nodes),
    "libs": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
             "sklearn": sklearn.__version__, "torch": torch.__version__},
    "artifacts": ARTIFACTS,
    "configs": ["configs/taxonomy.json"],
}
save_json(config_out, OUT_DIR / "config.json")
missing_artifacts = [a for a in ARTIFACTS if not (ART / a).exists()]
assert not missing_artifacts, f"artefak inferensi hilang: {missing_artifacts}"
print("config.json tersimpan; semua artefak inferensi ada di outputs/artifacts/.")

# %% [markdown]
# ### Temuan Seksi 11
#
# `results_test.csv` berisi 2.323 gambar test dengan kolom wajib lengkap
# (sub_cluster 1.173, leaf 987, root 133, out_of_domain 30). `config.json`
# mencatat seluruh keputusan (backbone leaf `dinov2_vits14`, rute
# `clip_vitb16` k = 5 alpha = 0,8, threshold leaf mean + 1,0 x std, k = 3),
# dan semua artefak `predict_image` ada di `outputs/artifacts/`.
