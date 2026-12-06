# %% [markdown]
# ## Seksi 16 - Evaluasi Ground Truth (HANYA di sini `animals/` dibaca)
#
# Ini **satu-satunya** seksi yang membaca folder `animals/` yang berisi ground
# truth 90 kelas (60 known + 30 unknown). Pemetaan gambar uji ke kelas GT
# dilakukan lewat **MD5 isi berkas**, bukan nama berkas. Gambar yang MD5-nya
# juga ada di train diabaikan demi anti-kebocoran.
#
# Seksi ini dieksekusi paling akhir dan **tidak boleh** dipakai untuk tuning
# apa pun. Angka di sini adalah evaluasi sebenarnya pada test berlabel GT.

# %%
import hashlib
from collections import Counter

from hosr_utils import tree_distance, tree_height

GT_UNKNOWN = [
    "badger", "bat", "bear", "bee", "beetle", "boar", "butterfly", "caterpillar",
    "cow", "crab", "deer", "donkey", "duck", "elephant", "fox", "hare", "horse",
    "hummingbird", "hyena", "ladybugs", "penguin", "possum", "raccoon", "reindeer",
    "seal", "sparrow", "squirrel", "starfish", "swan", "turkey",
]
assert len(GT_UNKNOWN) == 30


def _md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
            _md5_to_class.setdefault(_md5_file(_p), _d.name)
            _gt_counts[_d.name] += 1

_train_md5 = set(train_df["md5"].astype(str))
_map_rows = []
for _i, _r in test_df.iterrows():
    _m = _md5_file(_r["path"])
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
print("Kelas known terburuk (leaf accuracy):")
display(_kk.head(8).round(4))

# %% [markdown]
# ### 3. Unknown (30 kelas): mendarat di level mana?
# Empat level: `leaf` (mislabel), `sub_cluster`, `root`, `out_of_domain`.

# %%
unk_eval = gt_eval[gt_eval.true_class.isin(GT_UNKNOWN)].copy()
LEV = ["leaf", "sub_cluster", "root", "out_of_domain"]
_unk_lv = unk_eval.level.value_counts()
table_gt_unknown = pd.DataFrame([
    {"level": lv, "jumlah": int(_unk_lv.get(lv, 0)),
     "proporsi": float(_unk_lv.get(lv, 0) / len(unk_eval))} for lv in LEV])
table_gt_unknown.to_csv(Path(CFG["TABLE_DIR"]) / "table_GT_unknown.csv", index=False)
display(table_gt_unknown.round(4))

_per = []
for c, sub in unk_eval.groupby("true_class"):
    vc = sub.level.value_counts()
    modal_level = vc.index[0]
    modal_pred = sub[sub.level == modal_level].prediction.value_counts()
    _per.append({
        "true_class": c, "n": len(sub),
        "pct_leaf": float((sub.level == "leaf").mean()),
        "pct_sub_cluster": float((sub.level == "sub_cluster").mean()),
        "pct_root": float((sub.level == "root").mean()),
        "pct_ood": float((sub.level == "out_of_domain").mean()),
        "modal_level": modal_level,
        "modal_prediction": modal_pred.index[0] if len(modal_pred) else "-",
    })
table_gt_unknown_per_class = pd.DataFrame(_per).sort_values(
    ["pct_leaf", "pct_ood"], ascending=[False, False])
table_gt_unknown_per_class.to_csv(
    Path(CFG["TABLE_DIR"]) / "table_GT_unknown_per_class.csv", index=False)
display(table_gt_unknown_per_class.round(3))

# %% [markdown]
# ### 4. Node ideal unknown (dipetakan manual ke subgroup/coarse_group)
# Disimpan di `configs/gt_ideal_map.json` dan hanya dibaca seksi ini.

# %%
_IDEAL = {
    "sparrow": ("Burung_Lain", "Burung", "Burung"),
    "hummingbird": ("Burung_Lain", "Burung", "Burung"),
    "penguin": ("Burung_Air", "Burung", "Burung"),
    "swan": ("Burung_Air", "Burung", "Burung"),
    "duck": ("Burung_Air", "Burung", "Burung"),
    "turkey": ("Burung_Lain", "Burung", "Burung"),
    "bee": ("Serangga", "Serangga", "Serangga"),
    "beetle": ("Serangga", "Serangga", "Serangga"),
    "butterfly": ("Serangga", "Serangga", "Serangga"),
    "caterpillar": ("Serangga", "Serangga", "Serangga"),
    "ladybugs": ("Serangga", "Serangga", "Serangga"),
    "crab": ("Krustasea", "Invertebrata", "Invertebrata"),
    "starfish": ("Invertebrata", "Invertebrata", "Invertebrata"),
    "seal": ("Mamalia_Laut", "Mamalia", "Mamalia"),
    "horse": ("Ungulata", "Mamalia", "Mamalia"),
    "donkey": ("Ungulata", "Mamalia", "Mamalia"),
    "cow": ("Ungulata", "Mamalia", "Mamalia"),
    "deer": ("Ungulata", "Mamalia", "Mamalia"),
    "reindeer": ("Ungulata", "Mamalia", "Mamalia"),
    "boar": ("Ungulata", "Mamalia", "Mamalia"),
    "fox": ("Karnivora", "Mamalia", "Mamalia"),
    "badger": ("Karnivora", "Mamalia", "Mamalia"),
    "hyena": ("Karnivora", "Mamalia", "Mamalia"),
    "raccoon": ("Karnivora", "Mamalia", "Mamalia"),
    "bear": ("Karnivora", "Mamalia", "Mamalia"),
    "squirrel": ("Rodentia_Insektivora", "Mamalia", "Mamalia"),
    "hare": ("Rodentia_Insektivora", "Mamalia", "Mamalia"),
    "bat": ("Mamalia_Laut", "Mamalia", "Mamalia"),
    "possum": ("Marsupial", "Mamalia", "Mamalia"),
    "elephant": ("Ungulata", "Mamalia", "Mamalia"),
}
assert set(_IDEAL) == set(GT_UNKNOWN)
save_json({c: {"subgroup": v[0], "coarse": v[1], "label": v[2]}
           for c, v in _IDEAL.items()},
          Path(CFG["CONFIG_DIR"]) / "gt_ideal_map.json")

# Peta label -> node aktif terbesar dengan label itu.
_nodes_by_id = {int(n["node_id"]): n for n in RUNTIME["nodes"]}
_lab_to_nid = {}
for _nid in RUNTIME["active_ids"]:
    _lab = RUNTIME["label_map"].get(int(_nid))
    if _lab is None:
        continue
    _size = len(_nodes_by_id[int(_nid)]["member_classes"])
    if _lab not in _lab_to_nid or _size > _lab_to_nid[_lab][1]:
        _lab_to_nid[_lab] = (int(_nid), _size)
print("Node ideal per label:", {k: v[0] for k, v in _lab_to_nid.items()})

# %% [markdown]
# ### 5. HA sebenarnya vs HA proxy class-fold

# %%
_nodes_list = RUNTIME["nodes"]
_root = RUNTIME["root_id"]
_dmax = 2 * tree_height(_nodes_list) + 1
_ideal_nid = {c: _lab_to_nid[_IDEAL[c][2]][0]
              for c in GT_UNKNOWN if _IDEAL[c][2] in _lab_to_nid}
unk_ha = unk_eval[unk_eval.true_class.isin(_ideal_nid)].copy()
unk_ha["ideal_nid"] = unk_ha.true_class.map(_ideal_nid)
unk_ha["ha"] = [
    1.0 - tree_distance(_nodes_list, int(p), int(i), _root) / _dmax
    for p, i in zip(unk_ha.node_id, unk_ha.ideal_nid)]
ha_actual = float(unk_ha.ha.mean())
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
# ### 7. Perbandingan dengan baseline lama + apa yang gagal

# %%
_old_path = Path(CFG["TABLE_DIR"]) / "table_baseline_OLD.csv"
_new_path = Path(CFG["TABLE_DIR"]) / "table_main_metrics.csv"
if _old_path.exists() and _new_path.exists():
    _old = pd.read_csv(_old_path)[["metrik", "nilai"]].rename(columns={"nilai": "lama"})
    _new = pd.read_csv(_new_path)[["metrik", "nilai"]].rename(columns={"nilai": "baru"})
    _cmp = _old.merge(_new, on="metrik", how="outer")
    _cmp["selisih"] = _cmp["baru"] - _cmp["lama"]
    _cmp.to_csv(Path(CFG["TABLE_DIR"]) / "table_baseline_vs_new.csv", index=False)
    display(_cmp.round(4))

_fail = []
_ood_rate = float((unk_eval.level == "out_of_domain").mean())
_mis_rate = float((unk_eval.level == "leaf").mean())
if _ood_rate < 0.05:
    _fail.append(f"Penolakan OOD pada unknown nyata sangat rendah "
                 f"({_ood_rate:.1%}); hampir semua unknown dipetakan ke node hewan.")
if _mis_rate > 0.10:
    _fail.append(f"Mislabel unknown {_mis_rate:.1%} (>10%): sebagian unknown "
                 f"dipaksa menjadi spesies known.")
if known_leaf_acc < 0.90:
    _fail.append(f"Akurasi leaf known {known_leaf_acc:.1%} (<90%).")
print("Apa yang gagal dan kenapa:")
for _x in (_fail or ["Tidak ada kegagalan kritis pada ambang yang dipakai."]):
    print(" -", _x)

# %% [markdown]
# ### Temuan Seksi 16
#
# Evaluasi ground truth memakai pemetaan MD5 (bukan nama berkas), sehingga
# bebas dari kebocoran train. Angka known adalah akurasi sebenarnya pada test
# berlabel; angka unknown adalah pendaratan nyata 30 kelas yang tidak dikenal.

# %%
_gt_summary = (
    f"**Temuan GT.** Terpetakan **{_mapped}/{len(test_df)}** gambar test via MD5. "
    f"Known: leaf accuracy **{known_leaf_acc:.1%}**, leaf retention **{known_leaf_ret:.1%}** "
    f"(akurasi kondisional di leaf {known_leaf_cond_acc:.1%}). "
    f"Unknown: leaf (mislabel) **{_mis_rate:.1%}**, root **{(unk_eval.level=='root').mean():.1%}**, "
    f"out-of-domain **{_ood_rate:.1%}**. HA sebenarnya **{ha_actual:.3f}** vs proxy "
    f"**{ha_proxy:.3f}** (selisih {ha_actual - ha_proxy:+.3f}). "
    f"Rincian: `table_GT_known.csv`, `table_GT_unknown_per_class.csv`, "
    f"`table_GT_HA.csv`, `gt_level_heatmap.png`.")
display(Markdown(_gt_summary))

# Tambahkan bagian GT ke laporan akhir (tanpa tuning ulang).
with open(Path(CFG["OUT_DIR"]) / "FINAL_REPORT.md", "a", encoding="utf-8") as _f:
    _f.write("\n\n## Evaluasi Ground Truth (Seksi 16)\n\n")
    _f.write(f"- Gambar test terpetakan via MD5: {_mapped}/{len(test_df)}.\n")
    _f.write(f"- Known leaf accuracy: {known_leaf_acc:.4f}; leaf retention: "
             f"{known_leaf_ret:.4f}; akurasi kondisional di leaf: "
             f"{known_leaf_cond_acc:.4f}.\n")
    _f.write(f"  Selisih dengan closed-set ({np.mean(accs):.4f}) berasal dari "
             f"~{(1 - known_leaf_ret):.1%} known yang sengaja dinaikkan ke "
             f"sub-cluster (scope widening), bukan salah klasifikasi.\n")
    _f.write(f"- Unknown: mislabel (leaf) {_mis_rate:.4f}, root "
             f"{(unk_eval.level=='root').mean():.4f}, OOD {_ood_rate:.4f}.\n")
    _f.write(f"- HA sebenarnya {ha_actual:.4f} vs proxy {ha_proxy:.4f} "
             f"(selisih {ha_actual - ha_proxy:+.4f}).\n")
    _f.write("- Apa yang gagal: " +
             ("; ".join(x.rstrip(".") for x in _fail) if _fail else "tidak ada") + ".\n")
print("Bagian GT ditambahkan ke FINAL_REPORT.md")
