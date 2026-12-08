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
#    disjoint. Tiap fold dijamin punya subgroup yang masih berkerabat di known
#    dan subgroup yang seluruhnya ditahan.
#
#    Di dalam tiap class-fold, gambar kelas known dibagi lagi menjadi `fit`
#    (membangun prototipe & threshold) dan `probe` (validasi grouped fold,
#    hanya untuk mengukur retention). Dengan begitu retention diukur pada
#    gambar yang tidak ikut membangun prototipe (`class_fold_indices`).
#
# Semua indeks disimpan di `outputs/cache/splits.json`. Label test tidak pernah
# dipakai untuk menentukan apa pun.

# %%
# Fungsi bantu: 5-fold grouped dan indeks fit/probe/unknown satu class-fold.
from sklearn.model_selection import StratifiedGroupKFold


def make_grouped_splits(class_names, groups, n_splits=5, seed=42):
    """5-fold stratified-grouped: grup duplikat tidak pernah terpecah."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [{"train_idx": tr.tolist(), "val_idx": va.tolist()}
            for tr, va in sgkf.split(np.zeros(len(class_names)), class_names, groups=groups)]


def class_fold_indices(fold, labels, grouped_splits):
    """Indeks satu class-fold.

    - ``fit``  : gambar kelas known untuk membangun prototipe/threshold.
    - ``probe``: gambar kelas known yang DITAHAN dari ``fit`` (val grouped
      fold ke-``fold % n``), hanya untuk mengukur retention.
    - ``unk``  : seluruh gambar kelas yang ditahan (pseudo-unknown).
    """
    labels = np.asarray(labels)
    known = list(fold["known_classes"])
    is_known = np.isin(labels, known)
    val = np.asarray(grouped_splits[fold["fold"] % len(grouped_splits)]["val_idx"])
    probe = val[is_known[val]]
    fit = np.setdiff1d(np.flatnonzero(is_known), probe)
    unk = np.flatnonzero(np.isin(labels, fold["unknown_classes"]))
    return known, fit, probe, unk


# %%
# Fungsi bantu: class-fold berulang dengan stratifikasi subgroup.
import random


def make_class_folds(classes, subgroup_of, n_folds=12, held_size=18, seed=42):
    """Tiap fold menahan ``held_size`` kelas: satu subgroup kecil (1-3 kelas)
    seluruhnya, sebagian subgroup besar (>=4 kelas), sisanya acak. Setelah itu
    kelas yang belum pernah ditahan ditambahkan agar cakupan penuh."""
    by_sub = {}
    for c in classes:
        by_sub.setdefault(subgroup_of[c], []).append(c)
    small = [s for s, members in by_sub.items() if 1 <= len(members) <= 3]
    big = [s for s, members in by_sub.items() if len(members) >= 4]
    folds = []
    for k in range(n_folds):
        rng = random.Random(seed * 100 + k)
        held = set(by_sub[rng.choice(small)])
        split_sub = by_sub[rng.choice(big)]
        held |= set(rng.sample(split_sub, rng.randint(1, len(split_sub) - 1)))
        remaining = [c for c in classes if c not in held]
        rng.shuffle(remaining)
        held = sorted(held | set(remaining[:max(0, held_size - len(held))]))
        folds.append({"fold": k, "unknown_classes": held,
                      "known_classes": sorted(set(classes) - set(held))})
    uncovered = [c for c in classes if not any(c in f["unknown_classes"] for f in folds)]
    attempt = 0
    for c in uncovered:                 # bergiliran; tiap fold maksimal 20 kelas ditahan
        for _ in range(n_folds):
            f = folds[attempt % n_folds]
            attempt += 1
            if len(f["unknown_classes"]) < 20:
                f["unknown_classes"] = sorted(set(f["unknown_classes"]) | {c})
                f["known_classes"] = sorted(set(classes) - set(f["unknown_classes"]))
                break
    return folds


# %%
grouped_splits = make_grouped_splits(labels, train_df["dup_group"].values,
                                     n_splits=CFG["N_SPLITS"], seed=SEED)
SUBGROUP = dict(zip(taxonomy_df.class_name, taxonomy_df.subgroup))
class_folds = make_class_folds(CLASSES, SUBGROUP, n_folds=CFG["N_CLASS_FOLDS"],
                               held_size=18, seed=SEED)
save_json({"seed": SEED, "grouped": grouped_splits, "class_folds": class_folds},
          Path(CFG["CACHE_DIR"]) / "splits.json")

# Sanity: cakupan penuh, 15-20 kelas ditahan, stratifikasi, dan tanpa kebocoran duplikat.
members_of_sub = {s: set(taxonomy_df.class_name[taxonomy_df.subgroup == s])
                  for s in set(SUBGROUP.values())}
assert {c for f in class_folds for c in f["unknown_classes"]} == set(CLASSES)
for f in class_folds:
    held, known = set(f["unknown_classes"]), set(f["known_classes"])
    assert 15 <= len(held) <= 20 and not held & known
    assert any(m & held and m & known for m in members_of_sub.values())   # punya kerabat
    assert any(m <= held for m in members_of_sub.values())                # tanpa kerabat
dup_leak = sum(len(set(train_df.dup_group.values[s["train_idx"]])
                   & set(train_df.dup_group.values[s["val_idx"]])) for s in grouped_splits)
print(f"Kebocoran dup_group antar train/val (harus 0): {dup_leak}")

# %%
fold_df = pd.DataFrame([{
    "fold": f["fold"], "n_known_kelas": len(f["known_classes"]),
    "n_unknown_kelas": len(f["unknown_classes"]),
    "n_gambar_unknown": int(train_df.class_name.isin(f["unknown_classes"]).sum()),
    "contoh_unknown": ", ".join(f["unknown_classes"][:5]) + " ...",
} for f in class_folds])
display(fold_df)

# %%
# Visual: kelas yang ditahan per fold, diwarnai coarse_group.
group_color = dict(zip(sorted(taxonomy_df.coarse_group.unique()), plt.cm.tab10.colors))
fig, ax = plt.subplots(figsize=(13, 4.5))
for f in class_folds:
    for j, c in enumerate(f["unknown_classes"]):
        ax.barh(f["fold"], 1, left=j, color=group_color[COARSE[c]], edgecolor="white")
ax.set_yticks(range(len(class_folds)))
ax.set_yticklabels([f"Fold {f['fold']}" for f in class_folds])
ax.set_xlabel("Kelas held-out (pseudo-unknown) ke-")
ax.set_title("Komposisi 12 Class-Fold Berulang (15-20 kelas held-out per fold)")
ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in group_color.values()],
          list(group_color), title="coarse_group", bbox_to_anchor=(1.01, 1), loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "eda_class_folds.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Temuan Seksi 3
#
# 5 fold grouped tanpa kebocoran duplikat (0 grup bocor) dan 12 class-fold
# berulang dengan rata-rata 18 kelas (~798 gambar) pseudo-unknown per fold,
# mendekati proporsi test nyata (1/3 unknown). Semua 60 kelas pernah menjadi
# unknown, dan tiap fold memuat kelas yang masih punya kerabat di known
# sekaligus subgroup yang benar-benar asing: syarat evaluasi *scope widening*
# yang adil tanpa label test.
