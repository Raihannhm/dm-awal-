# %% [markdown]
# ## Seksi 14 - Evaluasi Ground Truth (HANYA di sini `animals/` dibaca)
#
# Ini **satu-satunya** seksi yang membaca folder `animals/` yang berisi ground
# truth 90 kelas (60 known + 30 unknown). Pemetaan gambar uji ke kelas GT
# dilakukan lewat **MD5 isi berkas**, bukan nama berkas. Gambar yang MD5-nya
# juga ada di train diabaikan demi anti-kebocoran.
#
# Seksi ini dieksekusi paling akhir dan **tidak dipakai** untuk tuning apa
# pun. Angka di sini adalah evaluasi sebenarnya pada test berlabel GT.

# %%
# Fungsi bantu: label benar (spesifik -> umum) satu kelas unknown dari config GT.
def unknown_true_labels(entry, vs_labels):
    labels_ok = []
    for label in [entry.get("subgroup"), *entry.get("also_correct", []),
                  entry.get("coarse_group"), vs_labels[entry["vertebrate_status"]]]:
        if label and label not in labels_ok:
            labels_ok.append(label)
    return labels_ok


GT_TAX = load_json(Path(CFG["CONFIG_DIR"]) / "gt_unknown_taxonomy.json")["classes"]
GT_UNKNOWN = sorted(GT_TAX)
assert len(GT_UNKNOWN) == 30 and not set(GT_UNKNOWN) & set(CLASSES)
GT_TRUE_LABELS = {c: unknown_true_labels(e, TAX_CFG["label_vertebrate_status"])
                  for c, e in GT_TAX.items()}

# %% [markdown]
# ### 14.1 Pemetaan GT -> test lewat MD5
# Semua kelas di `animals/<kelas>/` di-hash. Setiap gambar test dipetakan ke
# kelas GT bila MD5-nya cocok; yang juga muncul di train dibuang.

# %%
gt_root = ROOT / "animals"
assert gt_root.exists(), "Folder animals/ (ground truth) tidak ditemukan"
class_of_md5 = {}
for class_dir in sorted(d for d in gt_root.iterdir() if d.is_dir()):
    for f in sorted(p for p in class_dir.iterdir() if p.is_file()):
        class_of_md5.setdefault(md5_file(f), class_dir.name)

train_md5 = set(train_df["md5"].astype(str))
test_md5 = test_df.path.map(md5_file)
gt_map = pd.DataFrame({"image_id": test_df.image_id, "true_class": test_md5.map(class_of_md5)})
gt_map = gt_map[~test_md5.isin(train_md5) & gt_map.true_class.notna()]
gt_eval = gt_map.merge(pd.read_csv(OUT_DIR / "results_test.csv")
                       [["image_id", "prediction", "level", "node_id"]], on="image_id")
print(f"Test terpetakan ke GT: {len(gt_eval)} / {len(test_df)}")

# %% [markdown]
# ### 14.2 Known (60 kelas): akurasi leaf, retention per kelas, kelas terburuk

# %%
known_eval = gt_eval[~gt_eval.true_class.isin(GT_UNKNOWN)].copy()
known_eval["leaf_correct"] = (known_eval.level == "leaf") & (known_eval.prediction
                                                              == known_eval.true_class)
known_leaf_acc = float(known_eval.leaf_correct.mean())
known_leaf_ret = float((known_eval.level == "leaf").mean())
known_leaf_cond_acc = float(known_eval.leaf_correct[known_eval.level == "leaf"].mean())
# Gambar test near-duplicate (pHash) dengan train bisa menaikkan akurasi; laporkan tanpa mereka.
near_dup_ids = set(test_df.image_id[cross_dup_idx])
known_leaf_acc_nodup = float(known_eval.leaf_correct[~known_eval.image_id.isin(near_dup_ids)].mean())
table_gt_known = (known_eval.groupby("true_class")
                  .agg(n=("image_id", "size"), leaf_accuracy=("leaf_correct", "mean"),
                       leaf_retention=("level", lambda s: float((s == "leaf").mean())))
                  .reset_index().sort_values("leaf_accuracy"))
table_gt_known.to_csv(TAB / "table_GT_known.csv", index=False)
print(f"Known: n={len(known_eval)}, leaf accuracy={known_leaf_acc:.4f}, "
      f"retention={known_leaf_ret:.4f}, akurasi di leaf={known_leaf_cond_acc:.4f}, "
      f"tanpa near-duplicate={known_leaf_acc_nodup:.4f}")
display(table_gt_known.head(8).round(4))

# %% [markdown]
# ### 14.3 Unknown (30 kelas): mendarat di level mana, dan apakah labelnya benar?
# Taksonomi 30 kelas unknown ada di `configs/gt_unknown_taxonomy.json` (hanya
# dibaca seksi ini). Penilaian memakai aturan yang sama dengan Seksi 9.

# %%
SPECIFICITY_NAME = {"subgroup": "sub-kelompok", "coarse_group": "kelompok",
                    "vertebrate_status": "vertebrata/invertebrata"}
unk_eval = gt_eval[gt_eval.true_class.isin(GT_UNKNOWN)].copy()
unk_eval["hasil"] = [judge_unknown(lv, p, GT_TRUE_LABELS[c]) for lv, p, c in
                     zip(unk_eval.level, unk_eval.prediction, unk_eval.true_class)]
unk_eval["tingkat"] = [SPECIFICITY_NAME[TAXO.nodes[TAXO.node_of_label[p]].level]
                       if h == "tepat" else "-" for h, p in zip(unk_eval.hasil, unk_eval.prediction)]
table_gt_unknown = (unk_eval.level.value_counts().reindex(LEVELS, fill_value=0)
                    .rename_axis("level").reset_index(name="jumlah"))
table_gt_unknown["proporsi"] = table_gt_unknown.jumlah / len(unk_eval)
table_gt_unknown.to_csv(TAB / "table_GT_unknown.csv", index=False)
table_gt_specificity = ((unk_eval[unk_eval.hasil == "tepat"].tingkat.value_counts() / len(unk_eval))
                        .rename_axis("tingkat").reset_index(name="proporsi_dari_semua_unknown"))
table_gt_specificity.to_csv(TAB / "table_GT_specificity.csv", index=False)
display(table_gt_unknown.round(4), table_gt_specificity.round(4))

# %%
table_gt_unknown_per_class = pd.DataFrame([{
    "true_class": c, "n": len(sub), "label_benar": " / ".join(GT_TRUE_LABELS[c]),
    **{f"pct_{h}": float((sub.hasil == h).mean()) for h in OUTCOMES},
    "prediksi_terbanyak": sub.prediction.value_counts().index[0],
} for c, sub in unk_eval.groupby("true_class")]).sort_values("pct_tepat")
table_gt_unknown_per_class.to_csv(TAB / "table_GT_unknown_per_class.csv", index=False)
display(table_gt_unknown_per_class.round(3))

# %% [markdown]
# ### 14.4 Pipeline lama (pohon clustering) vs baru (rute taksonomi) pada GT
# Prediksi pipeline lama dibekukan di
# `outputs/baseline/results_test_clustering_tree.csv`. Keduanya dinilai dengan
# aturan yang sama.

# %%
old_pred = pd.read_csv(ROOT / "outputs" / "baseline" / "results_test_clustering_tree.csv")
old_eval = unk_eval[["image_id", "true_class"]].merge(
    old_pred[["image_id", "prediction", "level"]], on="image_id")
old_eval["hasil"] = [judge_unknown(lv, p, GT_TRUE_LABELS[c]) for lv, p, c in
                     zip(old_eval.level, old_eval.prediction, old_eval.true_class)]
table_gt_old_vs_new = pd.DataFrame([
    {"pipeline": name, **{h: float((df.hasil == h).mean()) for h in OUTCOMES}}
    for name, df in [("pohon clustering (lama)", old_eval), ("rute taksonomi (baru)", unk_eval)]])
table_gt_old_vs_new.to_csv(TAB / "table_GT_old_vs_new.csv", index=False)
display(table_gt_old_vs_new.round(4))

# %% [markdown]
# ### 14.5 HA sebenarnya vs HA proxy class-fold
# Node ideal = node taksonomi terdalam yang benar dan memuat minimal satu kelas
# known. HA = 1 - jarak(pohon taksonomi) / jarak maksimum.

# %%
ideal_of_class = {c: ideal_node(TAXO, GT_TRUE_LABELS[c], CLASSES) for c in GT_UNKNOWN}
unk_eval["HA"] = [1.0 - tree_distance(TAXO, "OOD" if n < 0 else int(n), ideal_of_class[c]) / HA_DMAX
                  for n, c in zip(unk_eval.node_id, unk_eval.true_class)]
ha_actual, ha_proxy = float(unk_eval.HA.mean()), float(B.HA.mean())
table_gt_ha = pd.DataFrame([
    {"sumber": "GT sebenarnya (test berlabel MD5)", "HA": ha_actual},
    {"sumber": "proxy class-fold (pseudo-unknown)", "HA": ha_proxy},
    {"sumber": "selisih (GT - proxy)", "HA": ha_actual - ha_proxy},
])
table_gt_ha.to_csv(TAB / "table_GT_HA.csv", index=False)
display(table_gt_ha.round(4))

# %% [markdown]
# ### 14.6 Heatmap kelas unknown x level

# %%
heat = (unk_eval.groupby(["true_class", "level"]).size().unstack(fill_value=0)
        .reindex(columns=LEVELS, fill_value=0).sort_index())
fig, ax = plt.subplots(figsize=(8, 11))
im = ax.imshow(heat.values, aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(len(LEVELS)), LEVELS, fontsize=10)
ax.set_yticks(range(len(heat.index)), heat.index, fontsize=9)
for i, j in zip(*np.nonzero(heat.values)):
    ax.text(j, i, str(heat.values[i, j]), ha="center", va="center", fontsize=8)
ax.set_title("30 Kelas Unknown: Sebaran Level Pendaratan (GT test)", fontsize=12)
ax.set_xlabel("Level keluaran"); ax.set_ylabel("Kelas unknown (GT)")
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Jumlah gambar")
fig.tight_layout(); fig.savefig(FIG / "gt_level_heatmap.png", bbox_inches="tight")
plt.show()

# %%
# Tambahkan bagian GT ke laporan akhir (tanpa tuning ulang).
unk_rate = unk_eval.hasil.value_counts(normalize=True)
gt_lines = [
    f"- Gambar test terpetakan via MD5: {len(gt_eval)}/{len(test_df)}.",
    f"- Known leaf accuracy: {known_leaf_acc:.4f}; leaf retention: {known_leaf_ret:.4f}; "
    f"akurasi kondisional di leaf: {known_leaf_cond_acc:.4f}; tanpa near-duplicate train: "
    f"{known_leaf_acc_nodup:.4f}.",
    f"- Proxy vs GT: retention known proxy {sample_retention:.4f} vs GT {known_leaf_acc:.4f}; "
    f"mislabel proxy {B.mislabeling.mean():.4f} vs GT {unk_rate.get('mislabel', 0):.4f}.",
    *[f"- Unknown, {r.pipeline}: tepat {r.tepat:.4f}, salah cabang {r.salah_cabang:.4f}, "
      f"root {r.terlalu_umum:.4f}, mislabel {r.mislabel:.4f}, OOD {r.ood:.4f}."
      for r in table_gt_old_vs_new.itertuples()],
    f"- Aturan Non-Hewan: hewan unknown nyata salah ditolak {unk_rate.get('ood', 0):.4f}; "
    f"foto kendaraan CIFAR-10 ditolak {ood_rejection_real:.4f} (Tabel D).",
    f"- HA sebenarnya {ha_actual:.4f} vs proxy {ha_proxy:.4f} (selisih {ha_actual - ha_proxy:+.4f}).",
]
with open(OUT_DIR / "FINAL_REPORT.md", "a", encoding="utf-8") as f:
    f.write("\n\n## Evaluasi Ground Truth (Seksi 14)\n\n" + "\n".join(gt_lines) + "\n")
print("\n".join(gt_lines))

# %% [markdown]
# ### Temuan Seksi 14
#
# Semua 2.323 gambar test terpetakan ke GT via MD5. Known: 86,5% disebut
# spesies yang benar (retention 87,8%, akurasi di antara yang tetap di leaf
# 98,5%). Unknown nyata: 78,6% diberi kelompok yang tepat, 2,9% salah cabang,
# 8,3% naik ke "Hewan", 8,1% salah dicap spesies, dan 2,1% salah ditolak
# sebagai Non-Hewan. Dibanding pohon clustering lama, rute taksonomi menaikkan
# label tepat (0,739 → 0,786) dan memangkas salah cabang (0,089 → 0,029).
# HA sebenarnya 0,879 vs proxy 0,835.
