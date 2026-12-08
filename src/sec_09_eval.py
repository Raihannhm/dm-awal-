# %% [markdown]
# ## Seksi 9 - Evaluasi (Tabel A-E)
#
# Evaluasi dipisahkan menurut sumber data dan status klaimnya:
#
# - **Tabel A** closed-set (5-fold grouped) + leaf retention - hasil sah.
# - **Tabel B** anti-mislabeling (12 class-fold pseudo-unknown) - proxy.
# - **Tabel C** ke mana pseudo-unknown mendarat; **C2** per kelas yang
#   ditahan; **C3** seberapa spesifik label yang tepat - proxy.
# - **Tabel D** out-of-domain: foto non-hewan nyata (CIFAR-10: pesawat,
#   mobil, kapal, truk) - diagnostik.
# - **Tabel E** observasi test tanpa label (bukan akurasi).
#
# Hasil untuk pseudo-unknown: **tepat** = label adalah nenek moyang asli
# kelasnya; **salah cabang** = label kelompok lain; **terlalu umum** = naik
# sampai Hewan; **mislabel** = dicap spesies lain; **ood** = ditolak sebagai
# Non-Hewan. HA = `1 - jarak(prediksi, node ideal) / jarak maksimum` di pohon
# taksonomi; node ideal = node terdalam yang benar dan memuat kelas known.
#
# **Evaluasi nested (tanpa intip).** Seksi 7 memilih threshold & parameter
# rute dari 12 class-fold. Karena itu tiap fold `f` dinilai dengan
# konfigurasi yang dipilih **hanya dari 11 fold lainnya** (aturan pilih sama
# persis). Angka A-C di bawah adalah angka nested ini; artefak final tetap
# memakai pilihan dari ke-12 fold. Evaluasi pada 30 kelas unknown nyata ada
# di Seksi 14.

# %%
# Fungsi bantu: penilaian unknown dan jarak di pohon taksonomi.
OUTCOMES = ["tepat", "salah_cabang", "terlalu_umum", "mislabel", "ood"]


def judge_unknown(level, prediction, true_labels):
    """Hasil satu prediksi untuk gambar UNKNOWN (salah satu dari OUTCOMES)."""
    if level == "leaf":
        return "mislabel"
    if level == "out_of_domain":
        return "ood"
    if level == "root":
        return "terlalu_umum"
    return "tepat" if prediction in set(true_labels) else "salah_cabang"


# %%
# Fungsi bantu: jarak antar node dan node ideal untuk Hierarchical Appropriateness (HA).
def tree_distance(tax, a, b):
    """Jumlah sisi antara dua node; 'OOD' dianggap anak root."""
    def ancestors(x):
        return ["OOD", tax.root_id] if x == "OOD" else path_to_root(tax, x)

    def depth(x):
        return 1 if x == "OOD" else tax.nodes[x].depth

    lca = next(x for x in ancestors(a) if x in set(ancestors(b)))
    return depth(a) + depth(b) - 2 * depth(lca)


def ideal_node(tax, true_labels, known_classes):
    """Node terdalam yang labelnya benar dan memuat minimal satu kelas known."""
    best = tax.root_id
    for label in true_labels:
        node_id = tax.node_of_label.get(label)
        if (node_id is not None and set(known_classes) & set(tax.nodes[node_id].member_classes)
                and tax.nodes[node_id].depth > tax.nodes[best].depth):
            best = node_id
    return best


HA_DMAX = 2 * TAXO.height

# %%
# Fungsi bantu: jalankan metode final (leaf -> OOD -> rute) pada gambar satu fold.
def run_pipeline_on_fold(fold, idx, D, d_root, tau, P_route_fit, route_k, route_alpha):
    known = fold["known"]
    nearest, d1, is_leaf = leaf_decision(D, tau)
    is_ood = ~is_leaf & (d_root > fold["tau_root"])
    need_route = ~is_leaf & ~is_ood
    node = np.full(len(idx), TAXO.root_id)
    share = np.full(len(idx), np.nan)
    if need_route.any():
        node[need_route], share[need_route] = route_taxonomy(
            TAXO, R_train[idx][need_route] @ P_route_fit.T, known, k=route_k, alpha=route_alpha)
    rows = []
    for i in range(len(idx)):
        if is_leaf[i]:
            level, pred = "leaf", known[nearest[i]]
            tax_node = TAXO.leaf_of[pred]
        elif is_ood[i]:
            level, pred, tax_node = "out_of_domain", TAXO.out_label, "OOD"
        else:
            tax_node = int(node[i])
            pred = TAXO.nodes[tax_node].label
            level = "root" if tax_node == TAXO.root_id else "sub_cluster"
        rows.append({"fold": fold["fold"], "image_id": train_df.image_id[idx[i]],
                     "true_class": labels[idx[i]], "level": level, "prediction": pred,
                     "tax_node": tax_node, "route_share": float(share[i]),
                     "d1": float(d1[i]), "tau_leaf": float(tau[nearest[i]])})
    return rows


# %%
# Evaluasi nested: konfigurasi tiap fold dipilih dari 11 fold lain.
known_records, unk_records, nested_params = [], [], []
for fold in FOLDS:
    leaf_cfg = select_leaf_config(leaf_rows[leaf_rows.fold != fold["fold"]])
    route_cfg, _ = select_route_config(route_rows[route_rows.fold != fold["fold"]])
    nested_params.append({"fold": fold["fold"], "k": int(leaf_cfg.k), "gamma": leaf_cfg.gamma,
                          "route_k": int(route_cfg.k), "route_alpha": route_cfg.alpha})
    dist = fold["by_k"][int(leaf_cfg.k)]
    tau = leaf_thresholds(dist["d_own"], labels[fold["fit"]], fold["known"], float(leaf_cfg.gamma))
    P_route_fit, _ = prototypes(R_train[fold["fit"]], labels[fold["fit"]], classes=fold["known"])
    route_params = (P_route_fit, int(route_cfg.k), float(route_cfg.alpha))
    known_records += run_pipeline_on_fold(fold, fold["probe"], dist["D_probe"],
                                          fold["d_root_probe"], tau, *route_params)
    unk_records += run_pipeline_on_fold(fold, fold["unk"], dist["D_unk"],
                                        fold["d_root_unk"], tau, *route_params)

known_df, pu_df = pd.DataFrame(known_records), pd.DataFrame(unk_records)
pu_df["coarse_group"] = pu_df.true_class.map(COARSE)
truths = [ancestor_labels(TAXO, c) for c in pu_df.true_class]
pu_df["hasil"] = [judge_unknown(lv, p, t) for lv, p, t in zip(pu_df.level, pu_df.prediction, truths)]
pu_df["tingkat"] = ["ood" if n == "OOD" else TAXO.nodes[n].level for n in pu_df.tax_node]
known_of_fold = {f["fold"]: f["known"] for f in FOLDS}
pu_df["HA"] = [1.0 - tree_distance(TAXO, n, ideal_node(TAXO, t, known_of_fold[f])) / HA_DMAX
               for n, t, f in zip(pu_df.tax_node, truths, pu_df.fold)]
nested_params_df = pd.DataFrame(nested_params)
display(nested_params_df)

# %%
# Statistik per fold (dasar Tabel B).
def fold_statistics(fold_id, known_part, unk_part):
    d_known, d_unk = known_part.d1.values, unk_part.d1.values
    return {"fold": fold_id,
            "retention": np.mean((known_part.level == "leaf")
                                 & (known_part.prediction == known_part.true_class)),
            "mislabeling": np.mean(unk_part.level == "leaf"),
            "HA": unk_part.HA.mean(),
            "AUROC": roc_auc_score(np.r_[np.zeros(len(d_known)), np.ones(len(d_unk))],
                                   np.r_[d_known, d_unk]),
            "FPR95": float(np.mean(d_known > np.quantile(d_unk, 0.05))),
            "ood_known": np.mean(known_part.level == "out_of_domain"),
            "ood_unknown": np.mean(unk_part.level == "out_of_domain")}


B = pd.DataFrame([fold_statistics(f, known_df[known_df.fold == f], pu_df[pu_df.fold == f])
                  for f in sorted(pu_df.fold.unique())])

# %%
# ---------- Tabel A: closed-set (5-fold grouped) + leaf retention ----------
closed_set = closed_set_scores(Z_train)
known_df["leaf_benar"] = (known_df.level == "leaf") & (known_df.prediction == known_df.true_class)
sample_retention = float(known_df.leaf_benar.mean())
LRR = float((known_df.groupby("true_class").leaf_benar.mean() >= 0.90).mean())
table_A = pd.DataFrame([
    {"metrik": "Closed-set accuracy (5-fold)", "nilai": closed_set.accuracy.mean(),
     "std": closed_set.accuracy.std(ddof=0), "status": "hasil sah"},
    {"metrik": "Closed-set macro-F1 (5-fold)", "nilai": closed_set.macro_f1.mean(),
     "std": closed_set.macro_f1.std(ddof=0), "status": "hasil sah"},
    {"metrik": "Leaf retention sample-level", "nilai": sample_retention,
     "std": B.retention.std(), "status": "proxy nested class-fold"},
    {"metrik": "Leaf Retention Rate (kelas, >=0.90)", "nilai": LRR, "std": np.nan,
     "status": "proxy nested class-fold"},
])
table_A.to_csv(TAB / "table_A_closed_set.csv", index=False)
display(table_A.round(4))

# %%
# ---------- Tabel B: anti-mislabeling (proxy nested) ----------
B_METRICS = ["retention", "mislabeling", "HA", "AUROC", "FPR95", "ood_known", "ood_unknown"]
table_B = pd.DataFrame([{"metrik": m, "mean": B[m].mean(), "std": B[m].std(),
                         "status": "proxy nested class-fold"} for m in B_METRICS])
table_B.to_csv(TAB / "table_B_anti_mislabeling.csv", index=False)
display(table_B.round(4))

# %%
# ---------- Tabel C: ke mana pseudo-unknown mendarat; C3 tingkat label yang tepat ----------
outcome_counts = pu_df.hasil.value_counts()
C = pd.DataFrame([{"hasil": h, "jumlah": int(outcome_counts.get(h, 0)),
                   "proporsi": float(outcome_counts.get(h, 0) / len(pu_df)),
                   "status": "proxy nested class-fold"} for h in OUTCOMES])
C.to_csv(TAB / "table_C_scope_widening.csv", index=False)
display(C.round(4))

correct_pu = pu_df[pu_df.hasil == "tepat"]
C3 = pd.DataFrame([{"tingkat": t,
                    "proporsi_dari_semua_unknown": float((correct_pu.tingkat == t).sum() / len(pu_df)),
                    "status": "proxy nested class-fold"}
                   for t in ["subgroup", "coarse_group", "vertebrate_status"]])
C3.to_csv(TAB / "table_C3_specificity.csv", index=False)
display(C3.round(4))

# %%
# ---------- Tabel C2: hasil & label paling sering per kelas yang ditahan ----------
c2_rows = []
for c, sub in pu_df.groupby("true_class"):
    modal = sub.groupby(["hasil", "prediction"]).size().sort_values(ascending=False)
    (modal_outcome, modal_pred), n_modal = modal.index[0], int(modal.iloc[0])
    c2_rows.append({"held_out_class": c, "coarse_group": COARSE[c], "n": len(sub),
                    "pct_tepat": float((sub.hasil == "tepat").mean()),
                    "modal_hasil": modal_outcome, "modal_prediction": modal_pred,
                    "modal_proporsi": n_modal / len(sub)})
C2 = pd.DataFrame(c2_rows).sort_values("pct_tepat")
C2.to_csv(TAB / "table_C2_per_class_landing.csv", index=False)
display(C2.head(12).round(3))

# %%
# Fungsi bantu: ambil foto CIFAR-10 dari arsip resmi (batch dicek MD5 sebelum di-unpickle).
import pickle
import tarfile

CIFAR10_MD5 = {
    "data_batch_1": "c99cafc152244af753f735de768cd75f",
    "data_batch_2": "d4bba439e000b95fd0a9bffe97cbabec",
    "data_batch_3": "54ebc095f3ab1f0389bbae665268c751",
    "data_batch_4": "634d18415352ddfa80567beed471001a",
    "data_batch_5": "482c414d41f54cd18b22e5b47cb7c3cb",
    "test_batch": "40351d587109b95175f43aff81a1287e",
}
CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]


def load_cifar10_images(tar_path, class_names, per_class=100, seed=42):
    """``per_class`` gambar 32x32 per kelas dari batch utuh pertama; (None, alasan) bila tak ada."""
    batch = None
    try:
        with tarfile.open(tar_path, "r:gz") as tar:
            for member in tar:
                name = Path(member.name).name
                if name in CIFAR10_MD5:
                    raw = tar.extractfile(member).read()
                    if hashlib.md5(raw).hexdigest() == CIFAR10_MD5[name]:
                        batch = pickle.loads(raw, encoding="bytes")
                        break
    except (OSError, EOFError, tarfile.TarError):
        pass   # arsip terpotong: pakai batch yang sempat terbaca utuh
    if batch is None:
        return None, f"tidak ada batch CIFAR-10 utuh di {tar_path}"
    data = np.asarray(batch[b"data"]).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    y = np.asarray(batch[b"labels"])
    rng = np.random.default_rng(seed)
    images, names = [], []
    for name in class_names:
        candidates = np.flatnonzero(y == CIFAR10_CLASSES.index(name))
        for i in rng.choice(candidates, size=min(per_class, len(candidates)), replace=False):
            images.append(data[i])
            names.append(name)
    return np.stack(images), names


# %%
# Fungsi bantu: fitur L2 sebuah backbone untuk daftar berkas gambar.
from extract_features import encode_paths, load_model


def encode_files(backbone, paths):
    model, transform, device, _ = load_model(backbone)
    return l2norm(encode_paths(model, transform, device, paths, batch_size=32))


# %%
# ---------- Tabel D: foto non-hewan nyata (CIFAR-10 kendaraan) ----------
# 100 gambar per kelas disimpan sebagai PNG lalu melewati ekstraksi fitur yang sama
# dengan gambar lain; semuanya seharusnya ditolak sebagai Non-Hewan.
cifar_images, cifar_names = load_cifar10_images(
    Path(CFG["CACHE_DIR"]) / "cifar" / "cifar-10-python.tar.gz",
    ["airplane", "automobile", "ship", "truck"], per_class=100, seed=SEED)
table_D, ood_rejection_real = pd.DataFrame(), np.nan
if cifar_images is None:
    print(f"Tabel D dilewati: {cifar_names}")
else:
    ood_dir = Path(CFG["CACHE_DIR"]) / "ood_probe"
    ood_dir.mkdir(parents=True, exist_ok=True)
    ood_paths = [str(ood_dir / f"{name}_{i:04d}.png") for i, name in enumerate(cifar_names)]
    for img, path in zip(cifar_images, ood_paths):
        Image.fromarray(img).save(path)
    ood_pred = predict_batch(encode_files(BACKBONE_FINAL, ood_paths),
                             encode_files(ROUTE_BACKBONE, ood_paths), RUNTIME)
    ood_df = pd.DataFrame({"jenis": cifar_names, "level": [o["level"] for o in ood_pred]})
    table_D = ood_df.groupby(["jenis", "level"]).size().unstack(fill_value=0).reset_index()
    table_D["n"] = table_D.drop(columns="jenis").sum(axis=1)
    table_D["ood_rejection_rate"] = (table_D.out_of_domain / table_D.n).round(4)
    ood_rejection_real = float((ood_df.level == "out_of_domain").mean())
table_D.to_csv(TAB / "table_D_ood_sanity.csv", index=False)
display(table_D)
print(f"Foto non-hewan nyata ditolak: {ood_rejection_real:.1%}; hewan asli ikut tertolak "
      f"(proxy): known {B.ood_known.mean():.1%}, pseudo-unknown {B.ood_unknown.mean():.1%}.")

# %%
# ---------- Tabel E: observasi test tanpa label ----------
test_level_counts = test_pred_df.level.value_counts()
cross_dup_idx = load_json(Path(CFG["CACHE_DIR"]) / "dup_info.json")["cross_dup_test_idx"]
sanity = float(np.mean(test_pred_df.level[cross_dup_idx] == "leaf"))
table_E = pd.DataFrame(
    [{"aspek": f"level_{k}", "nilai": int(test_level_counts.get(k, 0)),
      "proporsi": float(test_level_counts.get(k, 0) / len(test_pred_df))}
     for k in ["leaf", "sub_cluster", "root", "out_of_domain"]]
    + [{"aspek": "sanity_probe_leaf_fraction", "nilai": sanity, "proporsi": np.nan}])
table_E.to_csv(TAB / "table_E_test_observation.csv", index=False)
display(table_E)

# %% [markdown]
# ### Temuan Seksi 9
#
# Closed-set accuracy 0,963 / macro-F1 0,962. Pseudo-unknown (proxy nested;
# ke-12 fold memilih k = 3, gamma = 1,0 dari 11 fold lainnya): retention known
# 0,853, mislabeling 0,074, AUROC 0,951, HA taksonomi 0,835. Pseudo-unknown
# mendarat: tepat 63,0%, salah cabang 4,8%, terlalu umum 18,4%, mislabel 7,4%,
# ood 6,5%. Foto kendaraan CIFAR-10 ditolak sebagai Non-Hewan 84,5%, tetapi
# 6,5% hewan pseudo-unknown juga ikut tertolak. Pada test, 98,0% gambar
# near-duplicate train (sanity probe) tetap di leaf.
