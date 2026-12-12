"""Runtime sintetis dan pemuat runtime artefak untuk tes prediksi."""
from pathlib import Path

import numpy as np

from src_loader import load_helpers

ROOT = Path(__file__).resolve().parents[1]
VS = {"vertebrate": "Vertebrata", "invertebrate": "Invertebrata"}

H = load_helpers("sec_00_setup.py", "sec_03_validasi.py", "sec_05_backbone_selection.py",
                 "sec_06_taxonomy.py", "sec_07_thresholds.py", "sec_08_predict.py")


def make_taxonomy():
    rows = [
        ("cat", "Karnivora", "Mamalia", "vertebrate"),
        ("dog", "Karnivora", "Mamalia", "vertebrate"),
        ("goat", "Ungulata", "Mamalia", "vertebrate"),
        ("eagle", "Burung", "Burung", "vertebrate"),
        ("ant", "Serangga", "Serangga", "invertebrate"),
    ]
    cfg = {"label_vertebrate_status": VS,
           "classes": {c: {"subgroup": s, "coarse_group": g, "vertebrate_status": v}
                       for c, s, g, v in rows}}
    return H.build_taxonomy(cfg)


def make_runtime(tax=None, dim=None, leaf_bank=None, tau_leaf=None, root_centroid=None,
                 tau_root=0.9, route_P=None, route_k=2, route_alpha=0.8):
    tax = tax or make_taxonomy()
    classes = list(tax.classes)
    dim = dim or len(classes)
    if leaf_bank is None:
        leaf_bank = np.eye(len(classes), dim, dtype=np.float32)[:, None, :]
    proto = leaf_bank[:, 0, :]
    if tau_leaf is None:
        tau_leaf = np.full(len(classes), 0.01, dtype=np.float32)
    if root_centroid is None:
        root_centroid = H.root_centroid(proto)
    if route_P is None:
        route_P = np.eye(len(classes), dim, dtype=np.float32)
    return {
        "leaf_space": {"backbone": "dummy"},
        "route_space": {"backbone": "dummy"},
        "classes": classes,
        "thresholds": {},
        "leaf_bank": np.asarray(leaf_bank, dtype=np.float32),
        "tau_leaf": np.asarray(tau_leaf, dtype=np.float32),
        "root_centroid": np.asarray(root_centroid, dtype=np.float32),
        "tau_root": float(tau_root),
        "taxonomy": tax,
        "route_P": np.asarray(route_P, dtype=np.float32),
        "route_k": route_k,
        "route_alpha": route_alpha,
    }


def make_level_cases(rt):
    """Z/R sintetis: leaf, sub_cluster, root, out_of_domain (satu baris per kasus)."""
    tax, classes = rt["taxonomy"], rt["classes"]
    dim = len(rt["root_centroid"])
    z = np.zeros((4, dim), dtype=np.float32)
    r = np.zeros((4, dim), dtype=np.float32)
    cat, dog, ant = classes.index("cat"), classes.index("dog"), classes.index("ant")

    z[0, cat] = 1.0                          # tepat di prototipe cat -> leaf
    z[1] = rt["root_centroid"]               # tidak leaf, masih hewan
    z[2] = rt["root_centroid"]
    z[3] = -rt["root_centroid"]              # jauh dari root -> Non-Hewan
    r[0, cat] = 1.0
    r[1, cat], r[1, dog] = 1.0, 0.9          # dua suara Karnivora -> sub_cluster
    r[2, cat], r[2, ant] = 1.0, 1.0          # dua cabang berbeda -> root
    expected = [
        ("cat", "leaf", tax.leaf_of["cat"]),
        ("Karnivora", "sub_cluster", tax.node_of_label["Karnivora"]),
        (tax.nodes[tax.root_id].label, "root", tax.root_id),
        (tax.out_label, "out_of_domain", None),
    ]
    return z, r, expected


def real_runtime():
    """Runtime dari outputs/artifacts/ memakai build_runtime() notebook."""
    g = H.build_runtime.__globals__
    g["ART"] = ROOT / "outputs" / "artifacts"
    g["CFG"] = {"CONFIG_DIR": str(ROOT / "configs")}
    return H.build_runtime()
