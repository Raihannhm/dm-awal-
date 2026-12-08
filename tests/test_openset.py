import numpy as np

from hosr.openset import bank_distances, leaf_decision, leaf_thresholds, root_centroid
from hosr.splits import class_fold_indices


def test_bank_distances_takes_nearest_prototype():
    bank = np.array([[[1, 0], [0, 1]],      # kelas 0: dua prototipe
                     [[-1, 0], [-1, 0]]],   # kelas 1
                    dtype=np.float32)
    D = bank_distances(np.array([[0, 1.0]]), bank)
    assert np.allclose(D, [[0.0, 1.0]])


def test_leaf_decision_threshold_and_margin():
    D = np.array([[0.10, 0.50],     # dekat kelas 0, jauh dari kelas 1
                  [0.10, 0.12],     # dekat kelas 0 tapi ambigu
                  [0.60, 0.70]])    # terlalu jauh dari semua kelas
    tau = np.array([0.3, 0.3])
    nearest, d1, ok = leaf_decision(D, tau)
    assert nearest.tolist() == [0, 0, 0] and ok.tolist() == [True, True, False]
    assert np.allclose(d1, [0.10, 0.10, 0.60])
    _, _, ok_margin = leaf_decision(D, tau, margin=0.05)
    assert ok_margin.tolist() == [True, False, False]


def test_leaf_thresholds_formulas():
    d = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    y = np.array(["a"] * 5)
    assert np.isclose(leaf_thresholds(d, y, ["a"], "A", 0.5)[0], 0.3)
    mad = np.median(np.abs(d - 0.3))
    assert np.isclose(leaf_thresholds(d, y, ["a"], "B", 2.0)[0], 0.3 + 2 * 1.4826 * mad)
    assert np.isclose(leaf_thresholds(d, y, ["a"], "C", 1.0)[0], d.mean() + d.std())


def test_root_centroid_is_unit_vector():
    c = root_centroid(np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert np.isclose(np.linalg.norm(c), 1.0) and np.allclose(c, [2 ** -0.5, 2 ** -0.5])


def test_class_fold_indices_disjoint():
    labels = np.array(["a", "a", "b", "b", "c", "c"])
    fold = {"fold": 0, "known_classes": ["a", "b"], "unknown_classes": ["c"]}
    grouped = [{"train_idx": [1, 3, 4, 5], "val_idx": [0, 2]}]
    known, fit, probe, unk = class_fold_indices(fold, labels, grouped)
    assert known == ["a", "b"]
    assert probe.tolist() == [0, 2] and fit.tolist() == [1, 3] and unk.tolist() == [4, 5]
    assert not set(fit) & set(probe)
