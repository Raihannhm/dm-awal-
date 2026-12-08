import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hosr.taxonomy import Taxonomy, judge_unknown, unknown_true_labels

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
    df = pd.DataFrame(rows, columns=["class_name", "subgroup", "coarse_group", "vertebrate_status"])
    return Taxonomy(df, VS)


def test_structure(tax):
    labels = {n.label: n for n in tax.nodes}
    assert labels["Hewan"].level == "root"
    assert labels["Karnivora"].level == "subgroup"
    # Burung tidak punya node subgroup terpisah
    assert tax.nodes[labels["eagle"].parent_id].label == "Burung"
    assert tax.ancestor_labels("cat") == ["Karnivora", "Mamalia", "Vertebrata"]
    assert tax.height == 4


def test_distance(tax):
    cat, dog = tax.leaf_of["cat"], tax.leaf_of["dog"]
    assert tax.distance(cat, cat) == 0
    assert tax.distance(cat, dog) == 2
    assert tax.distance("OOD", tax.root_id) == 1
    assert tax.distance(cat, "OOD") == tax.nodes[cat].depth + 1


def _sims(tax, weights):
    return np.array([[weights.get(c, 0.0) for c in tax.classes]])


def test_route_specific_level(tax):
    node, share = tax.route(_sims(tax, {"cat": 0.9, "dog": 0.9, "goat": 0.1}),
                            tax.classes, k=3, alpha=0.6)
    assert tax.nodes[node[0]].label == "Karnivora"
    assert share[0] >= 0.6


def test_route_falls_back_to_general_level(tax):
    # cat vs goat seimbang: subgroup gagal, tapi keduanya Mamalia
    node, _ = tax.route(_sims(tax, {"cat": 0.8, "goat": 0.8}), tax.classes, k=2, alpha=0.6)
    assert tax.nodes[node[0]].label == "Mamalia"


def test_route_root_when_no_agreement(tax):
    node, share = tax.route(_sims(tax, {"cat": 0.8, "ant": 0.8}), tax.classes, k=2, alpha=0.6)
    assert node[0] == tax.root_id and np.isnan(share[0])


def test_route_respects_known_subset(tax):
    known = ["goat", "eagle", "ant"]   # cat/dog ditahan sebagai unknown
    sims = _sims(tax, {"goat": 0.9, "eagle": 0.2, "ant": 0.1})[:, [tax.classes.index(c) for c in known]]
    node, _ = tax.route(sims, known, k=1, alpha=0.6)
    assert tax.nodes[node[0]].label == "Ungulata"


def test_judge_unknown():
    true = ["Karnivora", "Mamalia", "Vertebrata"]
    assert judge_unknown("sub_cluster", "Mamalia", true) == "tepat"
    assert judge_unknown("sub_cluster", "Burung", true) == "salah_cabang"
    assert judge_unknown("root", "Hewan", true) == "terlalu_umum"
    assert judge_unknown("leaf", "cat", true) == "mislabel"
    assert judge_unknown("out_of_domain", "Non-Hewan", true) == "ood"


def test_unknown_true_labels():
    e = {"subgroup": "Karnivora", "coarse_group": "Mamalia", "vertebrate_status": "vertebrate",
         "also_correct": ["Mamalia_Laut"]}
    assert unknown_true_labels(e, VS) == ["Karnivora", "Mamalia_Laut", "Mamalia", "Vertebrata"]
    e = {"subgroup": None, "coarse_group": "Mamalia", "vertebrate_status": "vertebrate"}
    assert unknown_true_labels(e, VS) == ["Mamalia", "Vertebrata"]


def test_project_configs_consistent():
    cfg = json.loads((ROOT / "configs" / "taxonomy.json").read_text(encoding="utf-8"))
    tax = Taxonomy.from_config(cfg)
    assert len(tax.classes) == 60
    gt = json.loads((ROOT / "configs" / "gt_unknown_taxonomy.json").read_text(encoding="utf-8"))
    assert len(gt["classes"]) == 30
    assert not set(gt["classes"]) & set(tax.classes)
    for c, e in gt["classes"].items():
        for lab in unknown_true_labels(e, cfg["label_vertebrate_status"]):
            assert lab in tax.node_of_label, (c, lab)
