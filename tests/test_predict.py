from pathlib import Path

import numpy as np
import pytest

from predict_support import H, VS, make_level_cases, make_runtime, real_runtime

ROOT = Path(__file__).resolve().parents[1]


def test_leaf_threshold_inclusive_and_slightly_above():
    tax = H.build_taxonomy({
        "label_vertebrate_status": VS,
        "classes": {"cat": {"subgroup": "Karnivora", "coarse_group": "Mamalia",
                            "vertebrate_status": "vertebrate"}},
    })
    rt = make_runtime(tax=tax, dim=2, leaf_bank=np.array([[[1.0, 0.0]]]),
                      tau_leaf=np.array([1.0]), root_centroid=np.array([1.0, 0.0]),
                      tau_root=0.1, route_P=np.array([[1.0, 0.0]]))
    eps = 1e-3
    z = np.array([[0.0, 1.0],                              # jarak cosine tepat 1.0 = threshold
                  [-eps, np.sqrt(1.0 - eps ** 2)]])        # jarak 1.001, sedikit di atas
    r = np.array([[1.0, 0.0], [1.0, 0.0]])
    out = H.predict_batch(z, r, rt)
    assert np.isclose(out[0]["distance"], 1.0)
    assert out[0]["level"] == "leaf" and out[0]["prediction"] == "cat"
    assert np.isclose(out[1]["distance"], 1.0 + eps)
    assert out[1]["level"] != "leaf"


def test_synthetic_case_per_level():
    rt = make_runtime()
    tax = rt["taxonomy"]
    z, r, expected = make_level_cases(rt)
    records = H.predict_batch(z, r, rt)
    assert [rec["level"] for rec in records] == [e[1] for e in expected]

    for rec, (prediction, level, node_id) in zip(records, expected):
        assert rec["prediction"] == prediction
        assert rec["level"] == level
        expected_node = -1 if node_id is None else int(node_id)
        assert rec["node_id"] == expected_node
        expected_path = [] if node_id is None else H.path_to_root(tax, node_id)
        assert rec["path"] == expected_path


def test_restrict_runtime_only_keeps_known_classes():
    rt = real_runtime()
    known = rt["classes"][:40]
    held_out = rt["classes"][40:]
    sub = H.restrict_runtime(rt, known)
    assert sub["classes"] == known
    assert sub["leaf_bank"].shape[0] == len(known)
    assert sub["tau_leaf"].shape == (len(known),)
    assert sub["route_P"].shape[0] == len(known)
    assert not set(sub["classes"]) & set(held_out)


@pytest.mark.slow
def test_predict_image_matches_predict_batch(monkeypatch):
    test_dir = ROOT / "data" / "test"
    images = sorted(p for p in test_dir.glob("*.jpg")) if test_dir.is_dir() else []
    if not images:
        pytest.skip("tidak ada data/test/*.jpg untuk membandingkan predict_image")

    import extract_features

    rt = real_runtime()
    names = [rt["leaf_space"]["backbone"], rt["route_space"]["backbone"]]
    cache = {}
    original_load = extract_features.load_model

    def cached_load(name):
        if name not in cache:
            cache[name] = original_load(name)
        return cache[name]

    monkeypatch.setattr(extract_features, "load_model", cached_load)
    try:
        models = {name: cached_load(name) for name in names}
    except Exception as exc:      # bobot tidak tersedia / tanpa jaringan
        pytest.skip(f"backbone tidak dapat dimuat: {exc}")

    def features(name, path):
        model, transform, device, _ = models[name]
        return H.normalize(extract_features.encode_paths(
            model, transform, device, [str(path)], batch_size=1))

    image = images[0]
    # predict_image (memuat lewat cached_load) vs predict_batch dari fitur yang sama.
    direct = H.predict_image(image, rt)
    batch = H.predict_batch(features(names[0], image), features(names[1], image), rt)[0]
    for key in ("prediction", "level", "node_id", "path"):
        assert direct[key] == batch[key], key
