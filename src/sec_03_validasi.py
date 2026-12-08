# %% [markdown]
# ## Seksi 3 - Desain Validasi Tanpa Label Test
#
# Ada dua protokol validasi yang dipakai sepanjang proyek:
#
# 1. **5-fold grouped** (`StratifiedGroupKFold`) dengan `groups = dup_group`.
#    Dipakai untuk metrik closed-set dan sebagai dasar estimasi jarak
#    out-of-fold. Duplikat dijamin tidak terpecah antara train dan validasi.
# 2. **12 class-fold berulang (overlap)**: tiap fold menahan 15-20 dari 60
#    kelas sebagai *pseudo-unknown* (default 18), distratifikasi menurut
#    `subgroup`. Karena berulang, kelas bisa menjadi unknown di beberapa fold;
#    ini lebih menyerupai test nyata (30 unknown dari 90 kelas) daripada partisi
#    disjoint 6-fold. Tiap fold dijamin punya subgroup yang masih berkerabat di
#    known dan subgroup yang seluruhnya ditahan.
#
#    Di dalam tiap class-fold, gambar kelas known dibagi lagi menjadi `fit`
#    (membangun prototipe & threshold) dan `probe` (validasi grouped fold,
#    hanya untuk mengukur retention). Dengan begitu retention diukur pada
#    gambar yang tidak ikut membangun prototipe (`hosr.splits.class_fold_indices`).
#
# Semua indeks disimpan di `outputs/cache/splits.json`. Label test tidak pernah
# dipakai untuk menentukan apa pun.

# %%
grouped_splits = make_grouped_splits(train_df, train_df["dup_group"].values,
                                     n_splits=CFG["N_SPLITS"], seed=SEED)
class_folds = make_class_folds_repeated(train_df, taxonomy_df,
                                        n_folds=CFG["N_CLASS_FOLDS"],
                                        held_size=18, seed=SEED)

# Sanity: protokol BERULANG (overlap) - semua kelas pernah menjadi unknown,
# tiap fold menahan 15-20 kelas, dan tiap fold punya subgroup dengan kerabat di
# known sekaligus subgroup yang seluruhnya ditahan (tanpa kerabat di known).
_sub_of = dict(zip(taxonomy_df.class_name, taxonomy_df.subgroup))
_sub_groups = {}
for _c in classes:
    _sub_groups.setdefault(_sub_of.get(_c, "Lain"), set()).add(_c)
_all_held = [c for f in class_folds for c in f["unknown_classes"]]
assert set(_all_held) == set(classes)
for f in class_folds:
    assert set(f["known_classes"]) & set(f["unknown_classes"]) == set()
    assert 15 <= len(f["unknown_classes"]) <= 20, len(f["unknown_classes"])
    _held, _known = set(f["unknown_classes"]), set(f["known_classes"])
    _has_rel = any((cl & _held) and (cl & _known) for cl in _sub_groups.values())
    _no_rel = any(cl <= _held for cl in _sub_groups.values())
    assert _has_rel and _no_rel, f"fold {f['fold']} tidak memenuhi stratifikasi"

# Sanity: duplikat tidak terpecah antar train/val pada 5-fold grouped
leak = 0
for s in grouped_splits:
    gtr = set(train_df.iloc[s["train_idx"]].dup_group)
    gva = set(train_df.iloc[s["val_idx"]].dup_group)
    leak += len(gtr & gva)
print(f"Kebocoran dup_group antar train/val (harus 0): {leak}")

splits = {
    "seed": SEED,
    "n_splits": CFG["N_SPLITS"],
    "n_class_folds": CFG["N_CLASS_FOLDS"],
    "grouped": grouped_splits,
    "class_folds": class_folds,
    "n_train": int(len(train_df)),
    "n_test": int(len(test_df)),
}
save_json(splits, Path(CFG["CACHE_DIR"]) / "splits.json")
print(f"Split tersimpan: {Path(CFG['CACHE_DIR']) / 'splits.json'}")

# %%
# Ringkasan ukuran fold closed-set.
rows = []
for i, s in enumerate(grouped_splits):
    rows.append({"fold": i, "n_train": len(s["train_idx"]),
                 "n_val": len(s["val_idx"]),
                 "n_grup_dup_train": train_df.iloc[s["train_idx"]].dup_group.nunique(),
                 "n_grup_dup_val": train_df.iloc[s["val_idx"]].dup_group.nunique()})
display(pd.DataFrame(rows))

# %%
# Ringkasan komposisi class-fold (kelas yang ditahan / unknown).
rows = []
for f in class_folds:
    rows.append({
        "fold": f["fold"],
        "n_known_kelas": len(f["known_classes"]),
        "n_unknown_kelas": len(f["unknown_classes"]),
        "n_gambar_known": int(train_df.class_name.isin(f["known_classes"]).sum()),
        "n_gambar_unknown": int(train_df.class_name.isin(f["unknown_classes"]).sum()),
        "contoh_unknown": ", ".join(f["unknown_classes"][:5]) + " ...",
    })
fold_df = pd.DataFrame(rows)
display(fold_df)

# %%
# Visual: kelas per fold, diwarnai coarse_group.
fig, ax = plt.subplots(figsize=(13, 4.5))
grp_of = dict(zip(taxonomy_df.class_name, taxonomy_df.coarse_group))
colors = {g: c for g, c in zip(sorted(taxonomy_df.coarse_group.unique()),
                               plt.cm.tab10.colors)}
for fi, f in enumerate(class_folds):
    for j, c in enumerate(f["unknown_classes"]):
        ax.barh(fi, 1, left=j, color=colors[grp_of[c]], edgecolor="white")
    ax.text(10.1, fi, ", ".join(f["unknown_classes"][:3]) + "...",
            va="center", fontsize=7)
ax.set_yticks(range(len(class_folds)))
ax.set_yticklabels([f"Fold {f['fold']}" for f in class_folds])
ax.set_xlabel("Kelas held-out (pseudo-unknown) ke-")
ax.set_title("Komposisi 12 Class-Fold Berulang (18 kelas held-out per fold, stratifikasi subgroup)")
handles = [plt.Rectangle((0, 0), 1, 1, color=colors[g]) for g in colors]
ax.legend(handles, list(colors), title="coarse_group", bbox_to_anchor=(1.01, 1), loc="upper left")
ax.set_xlim(0, 13)
fig.tight_layout(); fig.savefig(FIG / "eda_class_folds.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Temuan Seksi 3
#
# Protokol validasi siap: 5-fold grouped tanpa kebocoran duplikat, dan 12
# class-fold berulang di mana tiap fold menahan 15-20 kelas (14.3-19.0% dari
# 60) sebagai pseudo-unknown, mendekati proporsi test nyata (1/3 unknown).
# Stratifikasi `subgroup` menjaga tiap fold tetap memuat kerabat taksonomi dari
# kelas yang ditahan sekaligus subgroup yang benar-benar asing. Inilah yang
# memungkinkan evaluasi *scope widening* yang adil tanpa label test.

# %%
display(Markdown(
    f"**Temuan.** Terbentuk **{len(grouped_splits)}** fold grouped (kebocoran dup_group = **{leak}**) "
    f"dan **{len(class_folds)}** class-fold berulang. Rata-rata tiap fold memuat "
    f"**{fold_df.n_unknown_kelas.mean():.0f}** kelas unknown dan "
    f"**{fold_df.n_gambar_unknown.mean():.0f}** gambar pseudo-unknown. "
    f"Semua **{len(classes)}** kelas pernah menjadi unknown (berulang); split disimpan di `outputs/cache/splits.json`."
))
