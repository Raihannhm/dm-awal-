# %% [markdown]
# ## Seksi 15 - Evaluasi Ground Truth (HANYA di sini `animals/` dibaca)
#
# Ini **satu-satunya** seksi yang membaca folder `animals/` yang berisi ground
# truth 90 kelas (60 known + 30 unknown). Pemetaan gambar uji ke kelas GT
# dilakukan lewat **MD5 isi berkas**, bukan nama berkas. Gambar yang MD5-nya
# juga ada di train diabaikan demi anti-kebocoran.
#
# Seksi ini dieksekusi paling akhir dan **tidak boleh** dipakai untuk tuning
# apa pun. Angka di sini adalah evaluasi sebenarnya pada test berlabel GT.

# %%
from collections import Counter

from hosr.data import md5_file
from hosr.taxonomy import OUTCOMES, judge_unknown, specificity, unknown_true_labels

GT_UNKNOWN = [
    "badger", "bat", "bear", "bee", "beetle", "boar", "butterfly", "caterpillar",
    "cow", "crab", "deer", "donkey", "duck", "elephant", "fox", "hare", "horse",
    "hummingbird", "hyena", "ladybugs", "penguin", "possum", "raccoon", "reindeer",
    "seal", "sparrow", "squirrel", "starfish", "swan", "turkey",
]
assert len(GT_UNKNOWN) == 30


# %% [markdown]
# ### 1. Pemetaan GT -> test lewat MD5
# Semua kelas di `animals/<kelas>/` di-hash. Setiap gambar test dipetakan ke
# kelas GT bila MD5-nya cocok; yang juga muncul di train dibuang.

# %%
_gt_root = ROOT / "animals"
assert _gt_root.exists(), "Folder animals/ (ground truth) tidak ditemukan"
_md5_to_class = {}
_gt_counts = Counter()
for _d in sorted(_gt_root.iterdir()):
    if not _d.is_dir():
        continue
    for _p in sorted(_d.iterdir()):
        if _p.is_file():
            _md5_to_class.setdefault(md5_file(_p), _d.name)
            _gt_counts[_d.name] += 1

_train_md5 = set(train_df["md5"].astype(str))
_map_rows = []
for _i, _r in test_df.iterrows():
    _m = md5_file(_r["path"])
    if _m in _train_md5:
        continue                       # anti-kebocoran: abaikan yang ada di train
    _map_rows.append({"image_id": _r["image_id"], "md5": _m,
                      "true_class": _md5_to_class.get(_m)})
gt_map = pd.DataFrame(_map_rows)
_mapped = int(gt_map.true_class.notna().sum())
print(f"Test berhasil dipetakan ke GT: {_mapped} / {len(test_df)}")
print(f"Test tidak terpetakan: {len(test_df) - _mapped}")
gt_map = gt_map.dropna(subset=["true_class"]).reset_index(drop=True)

# Gabungkan prediksi dari results_test.csv.
pred_test = pd.read_csv(Path(CFG["OUT_DIR"]) / "results_test.csv")
gt_eval = gt_map.merge(pred_test[["image_id", "prediction", "level", "node_id",
                                  "distance"]], on="image_id", how="inner")
print(f"Baris evaluasi gabungan: {len(gt_eval)}")
assert len(gt_eval) > 0

# %% [markdown]
# ### 2. Known (60 kelas): akurasi leaf, retention per kelas, kelas terburuk

# %%
known_mask = ~gt_eval.true_class.isin(GT_UNKNOWN)
known_eval = gt_eval[known_mask].copy()
known_eval["leaf_correct"] = ((known_eval.level == "leaf")
                              & (known_eval.prediction == known_eval.true_class))
known_leaf_acc = float(known_eval.leaf_correct.mean())
known_leaf_ret = float((known_eval.level == "leaf").mean())
_known_landed = known_eval[known_eval.level == "leaf"]
known_leaf_cond_acc = float(_known_landed.leaf_correct.mean()) if len(_known_landed) else 0.0
_kk = known_eval.groupby("true_class").agg(
    n=("image_id", "size"),
    leaf_accuracy=("leaf_correct", "mean"),
    leaf_retention=("level", lambda s: float((s == "leaf").mean())),
).reset_index().sort_values("leaf_accuracy")
table_gt_known = _kk
table_gt_known.to_csv(Path(CFG["TABLE_DIR"]) / "table_GT_known.csv", index=False)
print(f"Known: n={len(known_eval)}, leaf accuracy={known_leaf_acc:.4f}, "
      f"leaf retention={known_leaf_ret:.4f}, "
      f"akurasi di antara yang tetap di leaf={known_leaf_cond_acc:.4f}")
# Gambar test yang near-duplicate (pHash) dengan train bisa membuat akurasi
# terlihat lebih tinggi; laporkan juga angka tanpa gambar-gambar itu.
_near_dup_ids = set(test_df.image_id.iloc[load_json(
    Path(CFG["CACHE_DIR"]) / "dup_info.json")["cross_dup_test_idx"]])
_nodup = known_eval[~known_eval.image_id.isin(_near_dup_ids)]
known_leaf_acc_nodup = float(_nodup.leaf_correct.mean())
print(f"Tanpa {len(known_eval) - len(_nodup)} near-duplicate train: "
      f"leaf accuracy={known_leaf_acc_nodup:.4f}")
print("Kelas known terburuk (leaf accuracy):")
display(_kk.head(8).round(4))

# %% [markdown]
# ### 3. Unknown (30 kelas): mendarat di level mana, dan apakah labelnya benar?
# Taksonomi 30 kelas unknown ada di `configs/gt_unknown_taxonomy.json` (hanya
# dibaca seksi ini). Penilaian memakai aturan yang sama dengan Seksi 9:
# `tepat` = label kelompok yang diberikan memang nenek moyang kelas itu.

# %%
GT_TAX = load_json(Path(CFG["CONFIG_DIR"]) / "gt_unknown_taxonomy.json")["classes"]
assert set(GT_TAX) == set(GT_UNKNOWN)
_vs = TAX_CFG["label_vertebrate_status"]
GT_TRUE_LABELS = {c: unknown_true_labels(e, _vs) for c, e in GT_TAX.items()}

unk_eval = gt_eval[gt_eval.true_class.isin(GT_UNKNOWN)].copy()
unk_eval["hasil"] = [judge_unknown(lv, p, GT_TRUE_LABELS[c]) for lv, p, c in
                     zip(unk_eval.level, unk_eval.prediction, unk_eval.true_class)]
unk_eval["tingkat"] = [specificity(TAXO.nodes[TAXO.node_of_label[p]].level)
                       if h == "tepat" else "-"
                       for h, p in zip(unk_eval.hasil, unk_eval.prediction)]

LEV = ["leaf", "sub_cluster", "root", "out_of_domain"]
_unk_lv = unk_eval.level.value_counts()
table_gt_unknown = pd.DataFrame([
    {"level": lv, "jumlah": int(_unk_lv.get(lv, 0)),
     "proporsi": float(_unk_lv.get(lv, 0) / len(unk_eval))} for lv in LEV])
table_gt_unknown.to_csv(Path(CFG["TABLE_DIR"]) / "table_GT_unknown.csv", index=False)
display(table_gt_unknown.round(4))

_spec = (unk_eval[unk_eval.hasil == "tepat"].tingkat.value_counts() / len(unk_eval))
table_gt_specificity = _spec.rename_axis("tingkat").reset_index(name="proporsi_dari_semua_unknown")
table_gt_specificity.to_csv(Path(CFG["TABLE_DIR"]) / "table_GT_specificity.csv", index=False)
display(table_gt_specificity.round(4))

_per = []
for c, sub in unk_eval.groupby("true_class"):
    modal_pred = sub.prediction.value_counts()
    _per.append({
        "true_class": c, "n": len(sub), "label_benar": " / ".join(GT_TRUE_LABELS[c]),
        "pct_tepat": float((sub.hasil == "tepat").mean()),
        "pct_salah_cabang": float((sub.hasil == "salah_cabang").mean()),
        "pct_root": float((sub.hasil == "terlalu_umum").mean()),
        "pct_mislabel": float((sub.hasil == "mislabel").mean()),
        "pct_ood": float((sub.hasil == "ood").mean()),
        "prediksi_terbanyak": modal_pred.index[0],
    })
table_gt_unknown_per_class = pd.DataFrame(_per).sort_values("pct_tepat")
table_gt_unknown_per_class.to_csv(
    Path(CFG["TABLE_DIR"]) / "table_GT_unknown_per_class.csv", index=False)
display(table_gt_unknown_per_class.round(3))

# %% [markdown]
# ### 4. Pipeline lama (pohon clustering) vs baru (rute taksonomi) pada GT
# Prediksi pipeline lama dibekukan di
# `outputs/baseline/results_test_clustering_tree.csv` (hasil `main` sebelum
# rute taksonomi). Keduanya dinilai dengan aturan yang sama.

# %%
_base_path = ROOT / "outputs" / "baseline" / "results_test_clustering_tree.csv"
_rows = [("rute taksonomi (baru)", unk_eval)]
if _base_path.exists():
    _old = pd.read_csv(_base_path)[["image_id", "prediction", "level"]]
    _old_eval = unk_eval[["image_id", "true_class"]].merge(_old, on="image_id")
    _old_eval["hasil"] = [judge_unknown(lv, p, GT_TRUE_LABELS[c]) for lv, p, c in
                          zip(_old_eval.level, _old_eval.prediction, _old_eval.true_class)]
    _rows.insert(0, ("pohon clustering (lama)", _old_eval))
table_gt_old_vs_new = pd.DataFrame([
    {"pipeline": name, **{h: float((df.hasil == h).mean()) for h in OUTCOMES}}
    for name, df in _rows])
table_gt_old_vs_new.to_csv(Path(CFG["TABLE_DIR"]) / "table_GT_old_vs_new.csv", index=False)
display(table_gt_old_vs_new.round(4))

# %% [markdown]
# ### 5. HA sebenarnya vs HA proxy class-fold (pohon taksonomi)
# Node ideal = node taksonomi terdalam yang benar dan memuat minimal satu kelas
# known. HA = 1 - jarak(pohon taksonomi) / jarak maksimum.

# %%
_known_cls = list(TAX_CFG["classes"])
_ideal_nid = {c: TAXO.ideal_node(GT_TRUE_LABELS[c], _known_cls) for c in GT_UNKNOWN}
_pred_node = [("OOD" if int(n) < 0 else int(n)) for n in unk_eval.node_id]
unk_eval["ha"] = [1.0 - TAXO.distance(p, _ideal_nid[c]) / (2 * TAXO.height)
                  for p, c in zip(_pred_node, unk_eval.true_class)]
ha_actual = float(unk_eval.ha.mean())
_proxy = pd.read_csv(Path(CFG["TABLE_DIR"]) / "table_B_anti_mislabeling.csv")
ha_proxy = float(_proxy.loc[_proxy.metrik == "HA", "mean"].iloc[0])
table_gt_ha = pd.DataFrame([
    {"sumber": "GT sebenarnya (test berlabel MD5)", "HA": ha_actual},
    {"sumber": "proxy class-fold (pseudo-unknown)", "HA": ha_proxy},
    {"sumber": "selisih (GT - proxy)", "HA": ha_actual - ha_proxy},
])
table_gt_ha.to_csv(Path(CFG["TABLE_DIR"]) / "table_GT_HA.csv", index=False)
display(table_gt_ha.round(4))

# %% [markdown]
# ### 6. Heatmap kelas unknown x level + contoh tempat mendarat

# %%
_heat = (unk_eval.groupby(["true_class", "level"]).size()
         .unstack(fill_value=0).reindex(columns=LEV, fill_value=0))
_heat = _heat.reindex(sorted(_heat.index))
fig, ax = plt.subplots(figsize=(8, 11))
_im = ax.imshow(_heat.values, aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(len(LEV)))
ax.set_xticklabels(LEV, rotation=0, fontsize=10)
ax.set_yticks(range(len(_heat.index)))
ax.set_yticklabels(_heat.index, fontsize=9)
for _i in range(_heat.shape[0]):
    for _j in range(_heat.shape[1]):
        _v = int(_heat.values[_i, _j])
        if _v:
            ax.text(_j, _i, str(_v), ha="center", va="center", fontsize=8)
ax.set_title("30 Kelas Unknown: Sebaran Level Pendaratan (GT test)", fontsize=12)
ax.set_xlabel("Level keluaran"); ax.set_ylabel("Kelas unknown (GT)")
fig.colorbar(_im, ax=ax, fraction=0.04, pad=0.02, label="Jumlah gambar")
fig.tight_layout()
fig.savefig(Path(CFG["FIG_DIR"]) / "gt_level_heatmap.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 7. Apa yang gagal
# Semua gambar test adalah hewan, jadi setiap penolakan Non-Hewan adalah
# kesalahan. Ambang di bawah adalah patokan diskusi, bukan target tuning.

# %%
_fail = []
_ood_rate = float((unk_eval.level == "out_of_domain").mean())
_mis_rate = float((unk_eval.level == "leaf").mean())
_salah_rate = float((unk_eval.hasil == "salah_cabang").mean())
if _salah_rate > 0.10:
    _fail.append(f"Salah cabang unknown {_salah_rate:.1%} (>10%): label kelompok keliru.")
if _ood_rate > 0.01:
    _fail.append(f"{_ood_rate:.1%} unknown (semuanya hewan) salah ditolak sebagai Non-Hewan: "
                 f"threshold root terlalu ketat untuk hewan yang jauh dari 60 kelas known.")
if _mis_rate > 0.10:
    _fail.append(f"Mislabel unknown {_mis_rate:.1%} (>10%): sebagian unknown "
                 f"dipaksa menjadi spesies known.")
if known_leaf_acc < 0.90:
    _fail.append(f"Akurasi leaf known {known_leaf_acc:.1%} (<90%).")
print("Apa yang gagal dan kenapa:")
for _x in (_fail or ["Tidak ada kegagalan kritis pada ambang yang dipakai."]):
    print(" -", _x)

# %% [markdown]
# ### Temuan Seksi 15
#
# Evaluasi ground truth memakai pemetaan MD5 (bukan nama berkas), sehingga
# bebas dari kebocoran train. Angka known adalah akurasi sebenarnya pada test
# berlabel; angka unknown adalah pendaratan nyata 30 kelas yang tidak dikenal.

# %%
_gt_summary = (
    f"**Temuan GT.** Terpetakan **{_mapped}/{len(test_df)}** gambar test via MD5. "
    f"Known: leaf accuracy **{known_leaf_acc:.1%}**, leaf retention **{known_leaf_ret:.1%}** "
    f"(akurasi kondisional di leaf {known_leaf_cond_acc:.1%}). "
    f"Unknown: tepat **{(unk_eval.hasil=='tepat').mean():.1%}**, salah cabang **{_salah_rate:.1%}**, "
    f"leaf (mislabel) **{_mis_rate:.1%}**, root **{(unk_eval.level=='root').mean():.1%}**, "
    f"out-of-domain **{_ood_rate:.1%}**. HA sebenarnya **{ha_actual:.3f}** vs proxy "
    f"**{ha_proxy:.3f}** (selisih {ha_actual - ha_proxy:+.3f}). "
    f"Rincian: `table_GT_known.csv`, `table_GT_unknown_per_class.csv`, "
    f"`table_GT_old_vs_new.csv`, `table_GT_HA.csv`, `gt_level_heatmap.png`.")
display(Markdown(_gt_summary))

# Tambahkan bagian GT ke laporan akhir (tanpa tuning ulang).
with open(Path(CFG["OUT_DIR"]) / "FINAL_REPORT.md", "a", encoding="utf-8") as _f:
    _f.write("\n\n## Evaluasi Ground Truth (Seksi 15)\n\n")
    _f.write(f"- Gambar test terpetakan via MD5: {_mapped}/{len(test_df)}.\n")
    _f.write(f"- Known leaf accuracy: {known_leaf_acc:.4f}; leaf retention: "
             f"{known_leaf_ret:.4f}; akurasi kondisional di leaf: "
             f"{known_leaf_cond_acc:.4f}; tanpa near-duplicate train: "
             f"{known_leaf_acc_nodup:.4f}.\n")
    _f.write(f"  Selisih dengan closed-set ({np.mean(accs):.4f}) terutama berasal dari "
             f"~{(1 - known_leaf_ret):.1%} known yang tidak lolos threshold dan dinaikkan "
             f"ke kelompok taksonomi: biaya yang dibayar untuk menekan mislabel unknown.\n")
    _f.write(f"- Proxy vs GT: retention known proxy {sample_retention:.4f} vs GT "
             f"{known_leaf_acc:.4f}; mislabel proxy {B.mislabeling.mean():.4f} vs GT "
             f"{_mis_rate:.4f}.\n")
    for _r in table_gt_old_vs_new.itertuples():
        _f.write(f"- Unknown, {_r.pipeline}: tepat {_r.tepat:.4f}, salah cabang "
                 f"{_r.salah_cabang:.4f}, root {_r.terlalu_umum:.4f}, mislabel "
                 f"{_r.mislabel:.4f}, OOD {_r.ood:.4f}.\n")
    _f.write(f"- Unknown: mislabel (leaf) {_mis_rate:.4f}, root "
             f"{(unk_eval.level=='root').mean():.4f}, OOD {_ood_rate:.4f}.\n")
    _f.write(f"- Aturan Non-Hewan: hewan unknown nyata salah ditolak {_ood_rate:.4f}; "
             f"foto kendaraan CIFAR-10 ditolak {ood_rejection_real:.4f} (Tabel D).\n")
    _f.write(f"- HA sebenarnya {ha_actual:.4f} vs proxy {ha_proxy:.4f} "
             f"(selisih {ha_actual - ha_proxy:+.4f}).\n")
    _f.write("- Apa yang gagal: " +
             ("; ".join(x.rstrip(".") for x in _fail) if _fail else "tidak ada") + ".\n")
print("Bagian GT ditambahkan ke FINAL_REPORT.md")
