# %% [markdown]
# ## Seksi 12 - Export Artefak & Pipeline Inferensi
#
# Seksi ini menulis keluaran yang dipakai pengguna:
# `results_test.csv` (prediksi per gambar test), `summary_by_level.csv`,
# `config.json`, dan salinan artefak ke `outputs/artifacts/`. Format kolom
# mengikuti PLAN_ADDENDUM bagian G sehingga dapat diperiksa otomatis.

# %%
OUT_DIR = Path(CFG["OUT_DIR"])


def export_results(pred_records, df_ref, tag=""):
    """Tulis results_test.csv + summary_by_level.csv dari daftar dict prediksi."""
    out = pd.DataFrame(pred_records)
    out.insert(0, "image_id", df_ref.image_id.values)
    out["path"] = out["path"].apply(lambda p: " -> ".join(map(str, p)))
    cols = ["image_id", "prediction", "level", "node_id", "distance", "threshold",
            "nearest_leaf", "nearest_leaf_distance", "path"]
    out = out[cols]
    out.to_csv(OUT_DIR / "results_test.csv", index=False)
    summ = (out.groupby(["level", "prediction"]).size()
            .reset_index(name="jumlah").sort_values(["level", "jumlah"],
                                                    ascending=[True, False]))
    summ.to_csv(OUT_DIR / "summary_by_level.csv", index=False)
    if tag:
        print(f"[export] {tag}: {len(out)} baris")
    return out


test_results_df = export_results(_test_results, test_df)
print(f"results_test.csv: {len(test_results_df)} baris")
display(test_results_df.head(5))
display(pd.read_csv(OUT_DIR / "summary_by_level.csv").head(12))

# %%
# config.json: konfigurasi + versi library + artefak final.
import sklearn, scipy
config_out = {
    "project": "Hierarchical Open-Set Recognition (scope widening)",
    "seed": SEED,
    "dataset": {"data_dir": CFG["DATA_DIR"], "n_train": int(len(train_df)),
                "n_test": int(len(test_df)), "n_classes": len(CLASSES)},
    "backbone_final": RUNTIME["space"]["backbone"],
    "pca_final": {"dim": RUNTIME["space"]["dim"], "whiten": RUNTIME["space"]["whiten"],
                  "dim_out": int(Z_train.shape[1])},
    "linkage": LINKAGE_FINAL,
    "threshold": RUNTIME["threshold_meta"],
    "out_of_domain_label": RUNTIME["out_label"],
    "n_active_nodes": len(RUNTIME["active_ids"]),
    "libs": {"numpy": np.__version__, "pandas": pd.__version__,
             "scipy": scipy.__version__, "sklearn": sklearn.__version__,
             "torch": getattr(__import__("torch"), "__version__", "?")},
    "artifacts": ["space_final.joblib", "class_prototypes.npy", "tree.json",
                  "node_thresholds.json", "linkage_matrix.npy", "hierarchy_labels.json"],
}
save_json(config_out, OUT_DIR / "config.json")

# Salin artefak penting (termasuk label yang mungkin sudah diedit pengguna).
import shutil
for name in ["space_final.joblib", "class_prototypes.npy", "tree.json",
             "node_thresholds.json", "linkage_matrix.npy"]:
    src = (Path(CFG["ARTIFACT_DIR"]) / name).resolve()
    dst = (OUT_DIR / "artifacts" / name).resolve()
    if src.exists() and src != dst:
        shutil.copy2(src, dst)
_lab_src = (Path(CFG["CONFIG_DIR"]) / "hierarchy_labels.json").resolve()
_lab_dst = (OUT_DIR / "artifacts" / "hierarchy_labels.json").resolve()
if _lab_src.exists() and _lab_src != _lab_dst:
    shutil.copy2(_lab_src, _lab_dst)
print("config.json + salinan artefak tersimpan di outputs/.")

# %% [markdown]
# ### Temuan Seksi 12
#
# Semua keluaran siap pakai: `results_test.csv` dengan kolom wajib lengkap,
# ringkasan per level, dan `config.json` yang mencatat seluruh keputusan
# (backbone, PCA, linkage, threshold, versi library). Artefak inferensi disalin
# ke `outputs/artifacts/` sehingga `predict_image` dapat dipakai ulang.

# %%
display(Markdown(
    f"**Temuan.** `results_test.csv` berisi **{len(test_results_df)}** gambar test dengan "
    f"kolom {', '.join(test_results_df.columns)}. Distribusi level: "
    + ", ".join(f"{k}={v}" for k, v in test_results_df.level.value_counts().items())
    + f". Konfigurasi final (backbone `{config_out['backbone_final']}`, linkage `{LINKAGE_FINAL}`, "
    f"formula threshold `{RUNTIME['threshold_meta']['formula']}`) tersimpan di `outputs/config.json`."
))
