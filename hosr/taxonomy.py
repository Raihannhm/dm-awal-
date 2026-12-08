"""Pohon taksonomi biologis + rute unknown lewat voting tetangga terdekat.

Pohon: Hewan -> Vertebrata/Invertebrata -> coarse_group -> subgroup -> spesies.
Subgroup yang namanya sama dengan coarse_group-nya (mis. Serangga, Ikan,
Reptil) tidak dibuat node terpisah.

Rute (dipakai untuk gambar yang TIDAK lolos threshold leaf dan bukan OOD):
ambil ``k`` prototipe kelas known paling mirip, beri suara berbobot
kemiripan, lalu periksa tingkat dari yang paling spesifik
(subgroup -> coarse_group -> vertebrate_status). Tingkat pertama yang porsi
suaranya >= ``alpha`` menjadi keluaran; jika tidak ada, keluaran = root.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ROUTE_LEVELS = ("subgroup", "coarse_group", "vertebrate_status")


@dataclass
class TaxNode:
    node_id: int
    label: str
    level: str                      # root | vertebrate_status | coarse_group | subgroup | leaf
    parent_id: int | None
    depth: int
    member_classes: list = field(default_factory=list)
    children_ids: list = field(default_factory=list)

    @property
    def is_leaf(self):
        return self.level == "leaf"


class Taxonomy:
    """Pohon taksonomi untuk sekumpulan kelas known."""

    def __init__(self, table: pd.DataFrame, vs_labels: dict, root_label="Hewan",
                 out_of_domain_label="Non-Hewan"):
        need = {"class_name", "coarse_group", "subgroup", "vertebrate_status"}
        missing = need - set(table.columns)
        if missing:
            raise ValueError(f"kolom taksonomi kurang: {missing}")
        self.table = table.sort_values("class_name").reset_index(drop=True)
        self.vs_labels = dict(vs_labels)
        self.root_label = root_label
        self.out_label = out_of_domain_label
        self.classes = list(self.table.class_name)
        self._build()

    # ------------------------------------------------------------------ build
    @classmethod
    def from_config(cls, cfg: dict):
        rows = [{"class_name": c, **v} for c, v in cfg["classes"].items()]
        return cls(pd.DataFrame(rows), cfg["label_vertebrate_status"],
                   cfg.get("root_label", "Hewan"),
                   cfg.get("out_of_domain_label", "Non-Hewan"))

    def level_labels(self, row) -> list:
        """Label (subgroup, coarse_group, vertebrate_status) satu kelas, berurutan
        dari spesifik ke umum, tanpa duplikat berurutan."""
        labs = [row["subgroup"], row["coarse_group"], self.vs_labels[row["vertebrate_status"]]]
        out = []
        for lab in labs:
            if lab is not None and (not out or out[-1] != lab):
                out.append(lab)
        return out

    def _build(self):
        nodes = [TaxNode(0, self.root_label, "root", None, 0, list(self.classes))]
        by_key = {}

        def child(parent, label, level):
            key = (parent, label)
            if key not in by_key:
                nid = len(nodes)
                nodes.append(TaxNode(nid, label, level, parent, nodes[parent].depth + 1))
                nodes[parent].children_ids.append(nid)
                by_key[key] = nid
            return by_key[key]

        self.leaf_of = {}
        for _, r in self.table.iterrows():
            p = child(0, self.vs_labels[r.vertebrate_status], "vertebrate_status")
            p = child(p, r.coarse_group, "coarse_group")
            if r.subgroup != r.coarse_group:
                p = child(p, r.subgroup, "subgroup")
            leaf = len(nodes)
            nodes.append(TaxNode(leaf, r.class_name, "leaf", p, nodes[p].depth + 1,
                                 [r.class_name]))
            nodes[p].children_ids.append(leaf)
            self.leaf_of[r.class_name] = leaf
            x = p
            while x is not None:
                if x != 0:
                    nodes[x].member_classes.append(r.class_name)
                x = nodes[x].parent_id
        self.nodes = nodes
        self.node_of_label = {n.label: n.node_id for n in nodes if not n.is_leaf}
        if len(self.node_of_label) != sum(not n.is_leaf for n in nodes):
            raise ValueError("label node internal taksonomi harus unik")
        # Matriks label per tingkat (urut self.classes) untuk voting cepat.
        t = self.table.set_index("class_name")
        self._level_arr = {
            "subgroup": np.array([t.at[c, "subgroup"] for c in self.classes], dtype=object),
            "coarse_group": np.array([t.at[c, "coarse_group"] for c in self.classes], dtype=object),
            "vertebrate_status": np.array([self.vs_labels[t.at[c, "vertebrate_status"]]
                                           for c in self.classes], dtype=object),
        }
        self._cidx = {c: i for i, c in enumerate(self.classes)}

    # ------------------------------------------------------------ navigasi
    @property
    def root_id(self):
        return 0

    @property
    def height(self):
        return max(n.depth for n in self.nodes)

    def path_to_root(self, node_id) -> list:
        out, x = [], node_id
        while x is not None:
            out.append(int(x))
            x = self.nodes[x].parent_id
        return out

    def distance(self, a, b) -> int:
        """Jumlah sisi antara dua node; 'OOD' dianggap anak root."""
        def anc(x):
            return ["OOD", *self.path_to_root(0)] if x == "OOD" else self.path_to_root(x)

        def dep(x):
            return 1 if x == "OOD" else self.nodes[x].depth

        sb = set(anc(b))
        lca = next(x for x in anc(a) if x in sb)
        return dep(a) + dep(b) - 2 * dep(lca)

    def ideal_node(self, true_labels: list, known_classes) -> int:
        """Node ideal untuk sebuah kelas: node taksonomi terdalam yang (1) labelnya
        ada di ``true_labels`` dan (2) memuat minimal satu kelas known.

        ``true_labels`` = label nenek moyang kelas itu (spesifik -> umum).
        """
        known = set(known_classes)
        best = self.root_id
        for lab in true_labels:
            nid = self.node_of_label.get(lab)
            if nid is None:
                continue
            if known & set(self.nodes[nid].member_classes):
                if self.nodes[nid].depth > self.nodes[best].depth:
                    best = nid
        return best

    def ancestor_labels(self, class_name) -> list:
        """Label nenek moyang (tanpa root) sebuah kelas known."""
        return [self.nodes[x].label for x in self.path_to_root(self.leaf_of[class_name])[1:-1]]

    # ----------------------------------------------------------------- rute
    def route(self, sims, known_classes, k=5, alpha=0.6):
        """Rute taksonomi berbasis voting k tetangga terdekat.

        sims: (n, len(known_classes)) kemiripan cosine ke prototipe kelas known.
        Mengembalikan ``(node_ids, shares)``: node internal taksonomi (atau
        root) dan porsi suara pemenang di tingkat itu (NaN bila jatuh ke root).
        """
        sims = np.atleast_2d(np.asarray(sims, dtype=np.float64))
        kidx = np.array([self._cidx[c] for c in known_classes])
        k = min(k, sims.shape[1])
        top = np.argsort(-sims, axis=1)[:, :k]
        out = np.full(len(sims), self.root_id, dtype=int)
        shares = np.full(len(sims), np.nan)
        for i, row in enumerate(top):
            w = np.maximum(sims[i, row], 0.0) + 1e-9
            w = w / w.sum()
            for lv in ROUTE_LEVELS:
                score = {}
                for lab, wi in zip(self._level_arr[lv][kidx[row]], w):
                    score[lab] = score.get(lab, 0.0) + wi
                lab, s = max(score.items(), key=lambda kv: kv[1])
                if s >= alpha:
                    out[i] = self.node_of_label[lab]
                    shares[i] = s
                    break
        return out, shares


# --------------------------------------------------------------- penilaian
OUTCOMES = ("tepat", "salah_cabang", "terlalu_umum", "mislabel", "ood")


def judge_unknown(level, pred_label, true_labels):
    """Nilai satu prediksi untuk gambar UNKNOWN.

    level: leaf | sub_cluster | root | out_of_domain.
    true_labels: label nenek moyang yang dianggap benar (lihat
    ``unknown_true_labels``). Hasil salah satu dari ``OUTCOMES``.
    """
    if level == "leaf":
        return "mislabel"
    if level == "out_of_domain":
        return "ood"
    if level == "root":
        return "terlalu_umum"
    return "tepat" if pred_label in set(true_labels) else "salah_cabang"


def unknown_true_labels(entry: dict, vs_labels: dict) -> list:
    """Label benar (spesifik -> umum) untuk satu kelas unknown dari config GT."""
    labs = []
    for lab in [entry.get("subgroup"), *entry.get("also_correct", []),
                entry.get("coarse_group"), vs_labels[entry["vertebrate_status"]]]:
        if lab and lab not in labs:
            labs.append(lab)
    return labs


def specificity(level_name):
    """Peta tingkat node -> nama tingkat spesifisitas untuk laporan."""
    return {"subgroup": "sub-kelompok", "coarse_group": "kelompok",
            "vertebrate_status": "vertebrata/invertebrata",
            "root": "root", "leaf": "spesies"}.get(level_name, level_name)
