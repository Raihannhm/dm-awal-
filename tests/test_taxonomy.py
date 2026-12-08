import json
from pathlib import Path

import numpy as np
import pytest

from src_loader import load_helpers

H = load_helpers("sec_06_taxonomy.py", "sec_09_eval.py", "sec_14_gt_eval.py")
ROOT = Path(__file__).resolve().parents[1]
VS = {"vertebrate": "Vertebrata", "invertebrate": "Invertebrata"}


@pytest.fixture
def tax():
    rows = [
        ("cat", "Karnivora", "Mamalia", "vertebrate"),
        ("dog", "Karnivora", "Mamalia", "vertebrate"),
        ("goat", "Ungulata", "Mamalia", "vertebrate"),
        ("eagle", "Burung", "Burung", "vertebrate"),   # subgroup == coarse -> diciutkan
        ("ant", "Serangga", "Serangga", "invertebrate"),
    ]
    cfg = {"label_vertebrate_status": VS,
           "classes": {c: {"subgroup": s, "coarse_group": g, "vertebrate_status": v}
                       for c, s, g, v in rows}}
    return H.build_taxonomy(cfg)


def test_structure(tax):
    labels = {n.label: n for n in tax.nodes}
    assert labels["Hewan"].level == "root"
    assert labels["Karnivora"].level == "subgroup"
    assert tax.nodes[labels["eagle"].parent_id].label == "Burung"   # tanpa node subgroup
    assert H.ancestor_labels(tax, "cat") == ["Karnivora", "Mamalia", "Vertebrata"]
    assert sorted(labels["Mamalia"].member_classes) == ["cat", "dog", "goat"]
    assert tax.height == 4


def test_distance(tax):
    cat, dog = tax.leaf_of["cat"], tax.leaf_of["dog"]
    assert H.tree_distance(tax, cat, cat) == 0
    assert H.tree_distance(tax, cat, dog) == 2
    assert H.tree_distance(tax, "OOD", tax.root_id) == 1
    assert H.tree_distance(tax, cat, "OOD") == tax.nodes[cat].depth + 1


def test_ideal_node_needs_known_member(tax):
    true = ["Karnivora", "Mamalia", "Vertebrata"]
    assert tax.nodes[H.ideal_node(tax, true, ["cat", "goat"])].label == "Karnivora"
    assert tax.nodes[H.ideal_node(tax, true, ["goat", "ant"])].label == "Mamalia"


def _sims(tax, weights):
    return np.array([[weights.get(c, 0.0) for c in tax.classes]])


def test_route_specific_level(tax):
    node, share = H.route_taxonomy(tax, _sims(tax, {"cat": 0.9, "dog": 0.9, "goat": 0.1}),
                                   tax.classes, k=3, alpha=0.6)
    assert tax.nodes[node[0]].label == "Karnivora" and share[0] >= 0.6


def test_route_falls_back_to_general_level(tax):
    # cat vs goat seimbang: subgroup gagal, tapi keduanya Mamalia
    node, _ = H.route_taxonomy(tax, _sims(tax, {"cat": 0.8, "goat": 0.8}), tax.classes, k=2,
                               alpha=0.6)
    assert tax.nodes[node[0]].label == "Mamalia"


def test_route_root_when_no_agreement(tax):
    node, share = H.route_taxonomy(tax, _sims(tax, {"cat": 0.8, "ant": 0.8}), tax.classes, k=2,
                                   alpha=0.6)
    assert node[0] == tax.root_id and np.isnan(share[0])


def test_route_respects_known_subset(tax):
    known = ["goat", "eagle", "ant"]   # cat/dog ditahan sebagai unknown
    sims = _sims(tax, {"goat": 0.9, "eagle": 0.2, "ant": 0.1})[:, [tax.classes.index(c)
                                                                    for c in known]]
    node, _ = H.route_taxonomy(tax, sims, known, k=1, alpha=0.6)
    assert tax.nodes[node[0]].label == "Ungulata"


def test_judge_unknown():
    true = ["Karnivora", "Mamalia", "Vertebrata"]
    assert H.judge_unknown("sub_cluster", "Mamalia", true) == "tepat"
    assert H.judge_unknown("sub_cluster", "Burung", true) == "salah_cabang"
    assert H.judge_unknown("root", "Hewan", true) == "terlalu_umum"
    assert H.judge_unknown("leaf", "cat", true) == "mislabel"
    assert H.judge_unknown("out_of_domain", "Non-Hewan", true) == "ood"


def test_unknown_true_labels():
    e = {"subgroup": "Karnivora", "coarse_group": "Mamalia", "vertebrate_status": "vertebrate",
         "also_correct": ["Mamalia_Laut"]}
    assert H.unknown_true_labels(e, VS) == ["Karnivora", "Mamalia_Laut", "Mamalia", "Vertebrata"]
    e = {"subgroup": None, "coarse_group": "Mamalia", "vertebrate_status": "vertebrate"}
    assert H.unknown_true_labels(e, VS) == ["Mamalia", "Vertebrata"]


def test_project_configs_consistent():
    cfg = json.loads((ROOT / "configs" / "taxonomy.json").read_text(encoding="utf-8"))
    tax = H.build_taxonomy(cfg)
    assert len(tax.classes) == 60
    gt = json.loads((ROOT / "configs" / "gt_unknown_taxonomy.json").read_text(encoding="utf-8"))
    assert len(gt["classes"]) == 30
    assert not set(gt["classes"]) & set(tax.classes)
    for c, e in gt["classes"].items():
        for lab in H.unknown_true_labels(e, cfg["label_vertebrate_status"]):
            assert lab in tax.node_of_label, (c, lab)
