# %% [markdown]
# ## Seksi 11 - Export Hasil & Konfigurasi
#
# Seksi ini menulis keluaran yang dipakai pengguna:
# `results_test.csv` (prediksi per gambar test), `summary_by_level.csv`,
# dan `config.json`. Artefak inferensi sudah ditulis Seksi 5-7 ke
# `outputs/artifacts/`; di sini hanya diperiksa kelengkapannya.

# %%
OUT_DIR = Path(CFG["OUT_DIR"])


def export_results(pred_records, df_ref):
    """Tulis results_test.csv + summary_by_level.csv dari daftar dict prediksi."""
    out = pd.DataFrame(pred_records)
    out.insert(0, "image_id", df_ref.image_id.values)
    _tax = RUNTIME["taxonomy"]
    out["path"] = out["path"].apply(
        lambda p: " -> ".join(_tax.nodes[int(n)].label for n in p) if len(p) else _tax.out_label)
    cols = ["image_id", "prediction", "level", "node_id", "distance", "threshold",
            "nearest_leaf", "nearest_leaf_distance", "route_share", "path"]
    out = out[cols]
    out.to_csv(OUT_DIR / "results_test.csv", index=False)
    summ = (out.groupby(["level", "prediction"]).size()
            .reset_index(name="jumlah").sort_values(["level", "jumlah"],
                                                    ascending=[True, False]))
    summ.to_csv(OUT_DIR / "summary_by_level.csv", index=False)
    return out


test_results_df = export_results(_test_results, test_df)
print(f"results_test.csv: {len(test_results_df)} baris")
display(test_results_df.head(5))
display(pd.read_csv(OUT_DIR / "summary_by_level.csv").head(12))

# %%
# config.json: konfigurasi + versi library + artefak final.
import sklearn, scipy
config_out = {
    "project": "Hierarchical Open-Set Recognition (rute taksonomi)",
    "seed": SEED,
    "dataset": {"data_dir": os.path.relpath(CFG["DATA_DIR"], ROOT), "n_train": int(len(train_df)),
                "n_test": int(len(test_df)), "n_classes": len(CLASSES)},
    "backbone_final": RUNTIME["space"]["backbone"],
    "pca_final": {"dim": RUNTIME["space"]["dim"], "whiten": RUNTIME["space"]["whiten"],
                  "dim_out": int(Z_train.shape[1])},
    "route_backbone": RUNTIME["route_space"]["backbone"],
    "thresholds": {"leaf": {k: v for k, v in RUNTIME["thresholds"]["leaf"].items() if k != "tau"},
                   "root": RUNTIME["thresholds"]["root"],
                   "route": RUNTIME["thresholds"]["route"]},
    "out_of_domain_label": RUNTIME["taxonomy"].out_label,
    "n_taxonomy_nodes": len(RUNTIME["taxonomy"].nodes),
    "libs": {"numpy": np.__version__, "pandas": pd.__version__,
             "scipy": scipy.__version__, "sklearn": sklearn.__version__,
             "torch": getattr(__import__("torch"), "__version__", "?")},
    "artifacts": ["space_final.joblib", "class_prototypes.npy", "class_prototype_bank.npy",
                  "thresholds.json", "taxonomy_tree.json", "route_prototypes.npy",
                  "route_space.json"],
    "configs": ["configs/taxonomy.json"],
}
save_json(config_out, OUT_DIR / "config.json")
_missing_art = [a for a in config_out["artifacts"] if not (OUT_DIR / "artifacts" / a).exists()]
assert not _missing_art, f"artefak inferensi hilang: {_missing_art}"
print("config.json tersimpan; semua artefak inferensi ada di outputs/artifacts/.")

# %% [markdown]
# ### Temuan Seksi 11
#
# Semua keluaran siap pakai: `results_test.csv` dengan kolom wajib lengkap,
# ringkasan per level, dan `config.json` yang mencatat seluruh keputusan
# (backbone leaf, backbone rute, threshold, parameter rute, versi library).
# Artefak inferensi ada di `outputs/artifacts/` sehingga `predict_image` dapat
# dipakai ulang.

# %%
display(Markdown(
    f"**Temuan.** `results_test.csv` berisi **{len(test_results_df)}** gambar test dengan "
    f"kolom {', '.join(test_results_df.columns)}. Distribusi level: "
    + ", ".join(f"{k}={v}" for k, v in test_results_df.level.value_counts().items())
    + f". Konfigurasi final (backbone leaf `{config_out['backbone_final']}`, rute "
    f"`{config_out['route_backbone']}` k={ROUTE_K} alpha={ROUTE_ALPHA:g}, threshold leaf "
    f"formula {FORMULA_FINAL}) tersimpan di `outputs/config.json`."
))
