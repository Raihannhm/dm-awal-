import numpy as np

from src_loader import load_helpers

H = load_helpers("sec_03_validasi.py", "sec_05_backbone_selection.py", "sec_07_thresholds.py")


def test_bank_distances_takes_nearest_prototype():
    bank = np.array([[[1, 0], [0, 1]],      # kelas 0: dua prototipe
                     [[-1, 0], [-1, 0]]],   # kelas 1
                    dtype=np.float32)
    D = H.bank_distances(np.array([[0, 1.0]]), bank)
    assert np.allclose(D, [[0.0, 1.0]])


def test_leaf_decision_threshold():
    D = np.array([[0.10, 0.50],     # dekat kelas 0
                  [0.40, 0.12],     # dekat kelas 1
                  [0.60, 0.70]])    # terlalu jauh dari semua kelas
    nearest, d1, ok = H.leaf_decision(D, np.array([0.3, 0.3]))
    assert nearest.tolist() == [0, 1, 0] and ok.tolist() == [True, True, False]
    assert np.allclose(d1, [0.10, 0.12, 0.60])


def test_leaf_thresholds_zscore():
    d = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.9])
    y = np.array(["a"] * 5 + ["b"])
    tau = H.leaf_thresholds(d, y, ["a", "b"], 1.5)
    assert np.isclose(tau[0], d[:5].mean() + 1.5 * d[:5].std())
    assert np.isclose(tau[1], 0.9)      # satu sampel: std 0


def test_class_prototype_bank_shapes():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(20, 4)).astype(np.float32)
    y = np.array(["a"] * 10 + ["b"] * 10)
    bank = H.class_prototype_bank(Z, y, ["a", "b"], k=3)
    assert bank.shape == (2, 3, 4)
    assert np.allclose(H.class_prototype_bank(Z, y, ["a", "b"], k=1)[0, 0], Z[:10].mean(axis=0))


def test_root_centroid_is_unit_vector():
    c = H.root_centroid(np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert np.isclose(np.linalg.norm(c), 1.0) and np.allclose(c, [2 ** -0.5, 2 ** -0.5])


def test_class_fold_indices_disjoint():
    labels = np.array(["a", "a", "b", "b", "c", "c"])
    fold = {"fold": 0, "known_classes": ["a", "b"], "unknown_classes": ["c"]}
    grouped = [{"train_idx": [1, 3, 4, 5], "val_idx": [0, 2]}]
    known, fit, probe, unk = H.class_fold_indices(fold, labels, grouped)
    assert known == ["a", "b"]
    assert probe.tolist() == [0, 2] and fit.tolist() == [1, 3] and unk.tolist() == [4, 5]
    assert not set(fit) & set(probe)


def test_make_class_folds_covers_all_classes():
    classes = [f"c{i:02d}" for i in range(30)]
    subgroup = {c: ("kecil" if i < 3 else f"besar{i % 3}") for i, c in enumerate(classes)}
    folds = H.make_class_folds(classes, subgroup, n_folds=4, held_size=10, seed=1)
    assert {c for f in folds for c in f["unknown_classes"]} == set(classes)
    for f in folds:
        assert not set(f["unknown_classes"]) & set(f["known_classes"])
        assert len(f["unknown_classes"]) <= 20
