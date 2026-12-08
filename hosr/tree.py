"""Pohon agglomerative tingkat kelas.

Sejak metode rute taksonomi, pohon ini tidak lagi menentukan label
sub-cluster. Ia tetap dipakai untuk (1) threshold leaf/root di Seksi 8,
(2) metrik M5 pemilihan backbone, dan (3) analisis "ruang fitur vs taksonomi".
"""
from __future__ import annotations

import numpy as np

from .features import l2norm


def build_class_hierarchy(class_protos, classes, method="average", linkage_matrix=None):
    """Bangun pohon biner penuh dari prototipe kelas.

    node_id 0..n-1 = leaf (urut ``classes``); n..2n-2 = internal sesuai urutan
    merge scipy. Centroid internal = L2(rata-rata prototipe seluruh anggota).
    Mengembalikan ``(nodes, linkage_matrix)``.
    """
    from scipy.cluster.hierarchy import linkage

    protos = l2norm(class_protos)
    classes = list(classes)
    n = len(classes)
    if linkage_matrix is None:
        if method == "ward":
            linkage_matrix = linkage(protos, method="ward", metric="euclidean")
        else:
            linkage_matrix = linkage(protos, method=method, metric="cosine")

    nodes = []
    for i, c in enumerate(classes):
        nodes.append({
            "node_id": i, "parent_id": None, "children_ids": [], "is_leaf": True,
            "class_name": c, "depth": 0, "merge_distance": 0.0,
            "member_classes": [c], "centroid": protos[i].copy(),
        })
    for k, row in enumerate(linkage_matrix):
        nid = n + k
        a, b = int(row[0]), int(row[1])
        members = sorted(nodes[a]["member_classes"] + nodes[b]["member_classes"])
        member_idx = [classes.index(c) for c in members]
        centroid = l2norm(protos[member_idx].mean(axis=0, keepdims=True))[0]
        nodes.append({
            "node_id": nid, "parent_id": None, "children_ids": [a, b],
            "is_leaf": False, "class_name": None, "depth": 0,
            "merge_distance": float(row[2]), "member_classes": members,
            "centroid": centroid,
        })
        nodes[a]["parent_id"] = nid
        nodes[b]["parent_id"] = nid
    set_depths(nodes)
    return nodes, linkage_matrix


def set_depths(nodes):
    """Isi ``depth`` tiap node (jarak ke root) di tempat."""
    for node in nodes:
        depth, x = 0, node["node_id"]
        while nodes[x]["parent_id"] is not None:
            x = nodes[x]["parent_id"]
            depth += 1
        node["depth"] = depth
    return nodes


def tree_height(nodes):
    return max(n["depth"] for n in nodes)


def node_thresholds_default(Z, labels, nodes, classes, q=0.95):
    """Threshold kuantil jarak sampel ke centroid node (in-sample).

    Hanya untuk metrik cepat M5 (Seksi 5). Kalibrasi final (Seksi 8) memakai
    jarak out-of-fold.
    """
    D = {n["node_id"]: [] for n in nodes}
    for z, lab in zip(Z, labels):
        zz = l2norm(z[None, :])[0]
        for node in nodes:
            if lab in node["member_classes"]:
                D[node["node_id"]].append(1.0 - float(np.dot(zz, node["centroid"])))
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
    """Scope widening sederhana: node_id pertama yang lolos, atau 'OOD'."""
    z = l2norm(np.asarray(z)[None, :])[0]
    leaves = [n for n in nodes if n["is_leaf"]]
    d_leaf, leaf_id = min((1.0 - float(z @ n["centroid"]), n["node_id"]) for n in leaves)
    if d_leaf <= tau[leaf_id]:
        return leaf_id
    node = nodes[leaf_id]["parent_id"]
    while node is not None:
        if active_ids is None or node in active_ids:
            if 1.0 - float(z @ nodes[node]["centroid"]) <= tau[node]:
                return node
        node = nodes[node]["parent_id"]
    return "OOD"


def tree_distance(nodes, a, b, root_id=None):
    """Jumlah sisi antara node a dan b; 'OOD' dianggap anak root (+1)."""
    by_id = {n["node_id"]: n for n in nodes}
    if root_id is None:
        root_id = max(by_id)
    h_ood = tree_height(nodes) + 1

    def ancestors(x):
        out = []
        if x == "OOD":
            out.append("OOD")
            x = root_id
        while x is not None:
            out.append(x)
            x = by_id[x]["parent_id"]
        return out

    set_b = set(ancestors(b))
    lca = next((x for x in ancestors(a) if x in set_b), root_id)
    da = h_ood if a == "OOD" else by_id[a]["depth"]
    db = h_ood if b == "OOD" else by_id[b]["depth"]
    dl = h_ood if lca == "OOD" else by_id[lca]["depth"]
    return da + db - 2 * dl


def lca_ideal_node(nodes, classes, unknown_class, coarse_group):
    """Node ideal pseudo-unknown: LCA semua kerabat se-coarse_group yang known."""
    by_leaf = {n["class_name"]: n["node_id"] for n in nodes if n["is_leaf"]}
    root_id = max(n["node_id"] for n in nodes)
    same = [c for c in classes
            if coarse_group.get(c) == coarse_group.get(unknown_class) and c in by_leaf]
    if not same:
        return root_id
    if len(same) == 1:
        return nodes[by_leaf[same[0]]]["parent_id"]
    common = None
    for c in same:
        ids, x = set(), by_leaf[c]
        while x is not None:
            ids.add(x)
            x = nodes[x]["parent_id"]
        common = ids if common is None else common & ids
    return max(common, key=lambda x: nodes[x]["depth"])
