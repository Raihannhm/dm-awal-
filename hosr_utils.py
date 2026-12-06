"""
hosr_utils.py - Helper I/O, metadata, duplikat, split, dan utilitas umum.

Fungsi inti metode (build_class_hierarchy, compute_node_thresholds,
predict_hierarchical) sengaja ditulis di sel notebook (src/sec_*.py) agar
terbaca, sesuai AGENTS.md. Berkas ini hanya berisi helper yang boleh dipakai
ulang lintas seksi.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def find_dataset(root: Path) -> Path:
    """Cari folder yang berisi train/ dan test/ secara otomatis (tidak hardcode)."""
    root = Path(root)
    candidates = [root / "data", root / "dataset", root]
    for base in candidates:
        if (base / "train").is_dir():
            return base
    for p in root.rglob("train"):
        if p.is_dir() and (p.parent / "test").is_dir():
            return p.parent
    raise FileNotFoundError("Folder dataset berisi train/ dan test/ tidak ditemukan")


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_phash(img, hash_size: int = 8, highfreq_factor: int = 4) -> int:
    """pHash 64-bit memakai DCT (tanpa dependency imagehash)."""
    from PIL import Image
    from scipy.fft import dctn

    size = hash_size * highfreq_factor
    im = img.convert("L").resize((size, size), Image.LANCZOS)
    arr = np.asarray(im, dtype=np.float64)
    dct = dctn(arr, norm="ortho")[:hash_size, :hash_size]
    med = np.median(dct[1:, :])
    bits = dct > med
    value = 0
    for b in bits.flatten():
        value = (value << 1) | int(bool(b))
    return value


def scan_images(dataset_dir: Path, cache_path: Path | None = None, force: bool = False):
    """Scan train/<kelas>/*.jpg dan test/*.jpg -> DataFrame metadata.

    Metadata: image_id, split, class_name, path, width, height, aspect, mode,
    file_size, brightness, sharpness, md5, phash.
    """
    import pandas as pd
    from PIL import Image
    from scipy.ndimage import laplace

    dataset_dir = Path(dataset_dir)
    if cache_path is not None and Path(cache_path).exists() and not force:
        return pd.read_pickle(cache_path)

    rows = []
    train_dir = dataset_dir / "train"
    test_dir = dataset_dir / "test"

    def _scan(path: Path, split: str, cls: str | None):
        try:
            with Image.open(path) as im:
                im.load()
                w, h = im.size
                mode = im.mode
                rgb = im.convert("RGB")
                small = rgb.resize((64, 64))
                arr = np.asarray(small, dtype=np.float32) / 255.0
                brightness = float(arr.mean())
                gray = np.asarray(small.convert("L"), dtype=np.float32) / 255.0
                sharpness = float(laplace(gray).var())
                ph = compute_phash(im)
            rows.append(dict(
                image_id=str(path.relative_to(dataset_dir)).replace("\\", "/"),
                split=split, class_name=cls, path=str(path),
                width=w, height=h, aspect=w / h if h else np.nan, mode=mode,
                file_size=path.stat().st_size, brightness=brightness,
                sharpness=sharpness, md5=_md5(path), phash=ph,
            ))
        except Exception as e:  # gambar rusak dilaporkan, bukan crash
            rows.append(dict(
                image_id=str(path.relative_to(dataset_dir)).replace("\\", "/"),
                split=split, class_name=cls, path=str(path),
                width=np.nan, height=np.nan, aspect=np.nan, mode="ERROR",
                file_size=path.stat().st_size, brightness=np.nan,
                sharpness=np.nan, md5="", phash=0, error=str(e)[:200],
            ))

    if train_dir.is_dir():
        for cdir in sorted([d for d in train_dir.iterdir() if d.is_dir()]):
            for f in sorted(cdir.iterdir()):
                if f.suffix.lower() in IMG_EXTS:
                    _scan(f, "train", cdir.name)
    if test_dir.is_dir():
        for f in sorted(test_dir.iterdir()):
            if f.suffix.lower() in IMG_EXTS:
                _scan(f, "test", None)

    df = pd.DataFrame(rows)
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(cache_path)
    return df


def hamming64(a: int, b: int) -> int:
    return int((int(a) ^ int(b)).bit_count())


def build_dup_groups(train_df, phash_thr: int = 6):
    """Union-find grup duplikat: MD5 identik atau pHash Hamming <= thr.

    Mengembalikan array dup_group untuk baris train_df (urut sesuai indeks).
    Hanya membandingkan pasangan dengan MD5 sama atau pHash dekat; dataset
    ~2.6k sehingga O(n^2) dengan filter tetap wajar.
    """
    n = len(train_df)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    md5s = list(train_df["md5"].values)
    phashes = [int(x) for x in train_df["phash"].values]
    by_md5 = {}
    for i, m in enumerate(md5s):
        if m:
            if m in by_md5:
                union(i, by_md5[m])
            else:
                by_md5[m] = i
    for i in range(n):
        pi = phashes[i]
        for j in range(i + 1, n):
            if hamming64(pi, phashes[j]) <= phash_thr:
                union(i, j)
    roots = {}
    groups = np.empty(n, dtype=int)
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        groups[i] = roots[r]
    return groups


def cross_duplicates(train_df, test_df, phash_thr: int = 6):
    """Indeks test yang near-duplicate dengan train (sanity probe, bukan tuning)."""
    if test_df is None or len(test_df) == 0:
        return []
    tph = [int(x) for x in test_df["phash"].values]
    trph = [int(x) for x in train_df["phash"].values]
    out = []
    for i, p in enumerate(tph):
        for q in trph:
            if hamming64(p, q) <= phash_thr:
                out.append(i)
                break
    return out


def make_grouped_splits(train_df, groups, n_splits: int = 5, seed: int = 42):
    from sklearn.model_selection import StratifiedGroupKFold

    y = train_df["class_name"].values
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = []
    for tr, va in sgkf.split(np.zeros(len(y)), y, groups=groups):
        splits.append({"train_idx": tr.tolist(), "val_idx": va.tolist()})
    return splits


def make_class_folds(train_df, taxonomy, n_folds: int = 6, seed: int = 42):
    """Bagi kelas menjadi n_folds disjoint, seimbang menurut coarse_group.

    Tiap kelas muncul tepat sekali sebagai pseudo-unknown. Distribusi greedy
    round-robin per coarse_group sehingga tiap fold campuran kategori.
    """
    rng = random.Random(seed)
    classes = sorted(train_df["class_name"].unique())
    grp_map = dict(zip(taxonomy["class"], taxonomy["coarse_group"]))
    by_group: dict[str, list[str]] = {}
    for c in classes:
        by_group.setdefault(grp_map.get(c, "Lain"), []).append(c)
    folds = [[] for _ in range(n_folds)]
    order = sorted(by_group.items(), key=lambda kv: -len(kv[1]))
    for g, cls_list in order:
        cls_list = cls_list[:]
        rng.shuffle(cls_list)
        sizes = [len(f) for f in folds]
        for c in cls_list:
            target = min(range(n_folds), key=lambda k: (sizes[k], k))
            folds[target].append(c)
            sizes[target] += 1
    out = []
    for k, held in enumerate(folds):
        held = sorted(held)
        known = sorted([c for c in classes if c not in set(held)])
        out.append({"fold": k, "unknown_classes": held, "known_classes": known})
    return out


def make_class_folds_repeated(train_df, taxonomy, n_folds: int = 12,
                              held_size: int = 18, seed: int = 42):
    """Class-fold BERULANG (overlap) yang lebih menyerupai test nyata.

    Tiap fold menahan 15-20 kelas dari 60 (default 18) sebagai pseudo-unknown,
    distratifikasi menurut `subgroup`. Tiap fold dijamin memuat:
    - >=1 kelas dari subgroup yang masih punya kerabat di known (split subgroup),
    - >=1 kelas dari subgroup yang seluruhnya ditahan (tanpa kerabat di known).
    Karena berulang, satu kelas bisa menjadi unknown di beberapa fold.
    """
    classes = sorted(train_df["class_name"].unique())
    sub_map = dict(zip(taxonomy["class_name"], taxonomy["subgroup"])) \
        if "subgroup" in taxonomy.columns else {}
    by_sub = {}
    for c in classes:
        by_sub.setdefault(sub_map.get(c, "Lain"), []).append(c)
    small = [s for s, cl in by_sub.items() if 1 <= len(cl) <= 3]
    big = [s for s, cl in by_sub.items() if len(cl) >= 4]
    out = []
    for k in range(n_folds):
        rng = random.Random(seed * 100 + k)
        held = set()
        if small:
            s_full = rng.choice(small)
            held |= set(by_sub[s_full])
        if big:
            s_split = rng.choice(big)
            n_split = rng.randint(1, len(by_sub[s_split]) - 1)
            held |= set(rng.sample(by_sub[s_split], n_split))
        remaining = [c for c in classes if c not in held]
        rng.shuffle(remaining)
        need = max(0, held_size - len(held))
        held |= set(remaining[:need])
        held = sorted(held)
        known = sorted(c for c in classes if c not in set(held))
        out.append({"fold": k, "unknown_classes": held, "known_classes": known,
                    "held_size": len(held), "seed": seed * 100 + k})
    # Jamin semua kelas pernah menjadi unknown minimal sekali (cakupan penuh).
    covered = {c for f in out for c in f["unknown_classes"]}
    j = 0
    for c in classes:
        if c in covered:
            continue
        for _ in range(n_folds):
            k = j % n_folds
            j += 1
            if len(out[k]["unknown_classes"]) < 20:
                out[k]["unknown_classes"] = sorted(
                    set(out[k]["unknown_classes"]) | {c})
                out[k]["known_classes"] = sorted(
                    set(classes) - set(out[k]["unknown_classes"]))
                out[k]["held_size"] = len(out[k]["unknown_classes"])
                covered.add(c)
                break
    return out



def l2norm(x):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def cosine_distance_matrix(A, B):
    """1 - cosine, dengan A,B sudah/akan dinormalisasi di sini."""
    A = l2norm(A)
    B = l2norm(B)
    return 1.0 - A @ B.T


def prototypes(Z, labels, classes=None):
    if classes is None:
        classes = sorted(np.unique(labels))
    idx = {c: i for i, c in enumerate(classes)}
    acc = np.zeros((len(classes), Z.shape[1]), dtype=np.float64)
    cnt = np.zeros(len(classes))
    for z, lab in zip(Z, labels):
        j = idx[lab]
        acc[j] += z
        cnt[j] += 1
    cnt[cnt == 0] = 1
    return l2norm(acc / cnt[:, None]).astype(np.float32), list(classes)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dirs(*dirs):
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Struktur pohon & prediksi ringkas (dipakai untuk metrik M5 dan dipakai ulang)
# ---------------------------------------------------------------------------
def build_tree_structure(class_protos, classes, method="average", linkage_matrix=None):
    """Bangun struktur pohon biner penuh dari prototipe kelas.

    class_protos: (n_classes, d) sudah L2.
    node_id 0..n-1 = leaf (urut `classes`), n..2n-2 = internal urut merge scipy.
    Mengembalikan (nodes list, linkage_matrix).
    """
    from scipy.cluster.hierarchy import linkage

    class_protos = l2norm(class_protos)
    n = len(classes)
    if linkage_matrix is None:
        if method == "ward":
            linkage_matrix = linkage(class_protos, method="ward", metric="euclidean")
        else:
            linkage_matrix = linkage(class_protos, method=method, metric="cosine")

    nodes = []
    for i, c in enumerate(classes):
        nodes.append({
            "node_id": i, "parent_id": None, "children_ids": [], "is_leaf": True,
            "class_name": c, "depth": 0, "merge_distance": 0.0,
            "member_classes": [c], "centroid": class_protos[i].copy(),
        })
    for k, row in enumerate(linkage_matrix):
        nid = n + k
        a, b = int(row[0]), int(row[1])
        members = nodes[a]["member_classes"] + nodes[b]["member_classes"]
        proto_idx = [classes.index(c) for c in members]
        centroid = l2norm(class_protos[proto_idx].mean(axis=0, keepdims=True))[0]
        nodes.append({
            "node_id": nid, "parent_id": None, "children_ids": [a, b],
            "is_leaf": False, "class_name": None, "depth": 0,
            "merge_distance": float(row[2]), "member_classes": members,
            "centroid": centroid,
        })
        nodes[a]["parent_id"] = nid
        nodes[b]["parent_id"] = nid
    root = 2 * n - 2

    def _depth(nid):
        d = 0
        while nodes[nid]["parent_id"] is not None:
            nid = nodes[nid]["parent_id"]
            d += 1
        return d

    for node in nodes:
        node["depth"] = _depth(node["node_id"])
    return nodes, linkage_matrix


def tree_height(nodes):
    return max(n["depth"] for n in nodes)


def node_thresholds_default(Z, labels, nodes, classes, q=0.95):
    """Threshold kuantil pada jarak sampel ke centroid node (in-sample).

    Dipakai metrik M5. Kalibrasi final (Seksi 8) memakai jarak out-of-fold.
    """
    classes = list(classes)
    cls_to_leaf = {c: i for i, c in enumerate(classes)}
    D = {n["node_id"]: [] for n in nodes}
    for z, lab in zip(Z, labels):
        for node in nodes:
            if lab in node["member_classes"]:
                d = 1.0 - float(np.dot(l2norm(z[None, :])[0], node["centroid"]))
                D[node["node_id"]].append(d)
    tau = {}
    for node in nodes:
        arr = np.asarray(D[node["node_id"]], dtype=float)
        tau[node["node_id"]] = float(np.quantile(arr, q)) if arr.size else 0.0
    for node in nodes:
        if node["children_ids"]:
            tau[node["node_id"]] = max(tau[node["node_id"]],
                                       max(tau[c] for c in node["children_ids"]))
    return tau


def predict_node(z, nodes, tau, root_id, active_ids=None):
    """Kembalikan (node_id atau 'OOD'). Semua internal aktif jika active_ids None."""
    z = l2norm(np.asarray(z)[None, :])[0]
    leaves = [n for n in nodes if n["is_leaf"]]
    dists = [(1.0 - float(z @ n["centroid"]), n["node_id"]) for n in leaves]
    d_leaf, leaf_id = min(dists)
    if d_leaf <= tau[leaf_id]:
        return leaf_id
    node = nodes[leaf_id]["parent_id"]
    while node is not None:
        if active_ids is None or node in active_ids:
            d = 1.0 - float(z @ nodes[node]["centroid"])
            if d <= tau[node]:
                return node
        node = nodes[node]["parent_id"]
    return "OOD"


def tree_distance(nodes, a, b, root_id=None):
    """Jumlah sisi antara node a dan b; 'OOD' terhubung ke root +1."""
    by_id = {n["node_id"]: n for n in nodes}
    if root_id is None:
        root_id = max(by_id)

    def ancestors(x):
        out = []
        if x == "OOD":
            out.append(("OOD", tree_height(nodes) + 1))
            x = root_id
        while x is not None:
            out.append((x, by_id[x]["depth"]))
            x = by_id[x]["parent_id"]
        return out

    aa = ancestors(a)
    bb = ancestors(b)
    depth_a = dict(aa); depth_b = dict(bb)
    set_b = {x for x, _ in bb}
    lca = next((x for x, _ in aa if x in set_b), root_id)
    da = tree_height(nodes) + 1 if a == "OOD" else by_id[a]["depth"]
    db = tree_height(nodes) + 1 if b == "OOD" else by_id[b]["depth"]
    dl = tree_height(nodes) + 1 if lca == "OOD" else by_id[lca]["depth"]
    return da + db - 2 * dl


def lca_ideal_node(nodes, classes, unknown_class, coarse_group):
    """Node ideal untuk pseudo-unknown menurut coarse_group (Seksi H)."""
    by_leaf = {n["class_name"]: n["node_id"] for n in nodes if n["is_leaf"]}
    root_id = max(n["node_id"] for n in nodes)
    same = [c for c in classes if coarse_group.get(c) == coarse_group.get(unknown_class)]
    same = [c for c in same if c in by_leaf]
    if not same:
        return root_id
    if len(same) == 1:
        return nodes[by_leaf[same[0]]]["parent_id"]
    # LCA semua leaf kerabat
    anc_sets = []
    for c in same:
        ids = []
        x = by_leaf[c]
        while x is not None:
            ids.append(x)
            x = nodes[x]["parent_id"]
        anc_sets.append(ids)
    common = set(anc_sets[0])
    for s in anc_sets[1:]:
        common &= set(s)
    # pilih common dengan depth terbesar
    return max(common, key=lambda x: nodes[x]["depth"])
