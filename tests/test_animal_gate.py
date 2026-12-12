import numpy as np

from app.animal_gate import apply_animal_gate, prompt_margin


class _Taxonomy:
    out_label = "Non-Hewan"


def _score(margin, is_animal):
    return {"margin": margin, "threshold": -0.025, "is_animal": is_animal,
            "animal_similarity": 0.2, "nonanimal_similarity": 0.3}


def test_prompt_margin_uses_best_nonanimal_prompt():
    texts = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]])
    margin, animal, nonanimal = prompt_margin(
        np.array([1.0, 0.0]), texts, animal_index=0, nonanimal_indices=[1, 2])
    np.testing.assert_allclose([margin, animal, nonanimal], [0.2, 1.0, 0.8])


def test_gate_can_override_leaf_to_nonanimal():
    runtime = {"taxonomy": _Taxonomy()}
    record = {"prediction": "cat", "level": "leaf", "node_id": 7, "path": [7],
              "distance": 0.3, "threshold": 0.5, "nearest_leaf": "cat"}
    out = apply_animal_gate(record, runtime, _score(-0.1, False))
    assert out["prediction"] == "Non-Hewan"
    assert out["level"] == "out_of_domain"
    assert out["node_id"] == -1
    assert out["path"] == []
    assert out["pipeline_level"] == "leaf"
    assert out["pipeline_prediction"] == "cat"
    assert out["rejection_source"] == "gate"
    assert out["animal_gate_reject"] is True
    assert record["level"] == "leaf"


def test_gate_pass_keeps_animal_level():
    runtime = {"taxonomy": _Taxonomy()}
    record = {"prediction": "Hewan", "level": "root", "node_id": 1, "path": [1]}
    out = apply_animal_gate(record, runtime, _score(0.1, True))
    assert out["level"] == "root"
    assert out["prediction"] == "Hewan"
    assert out["animal_gate_pass"] is True
    assert out["rejection_source"] is None


def test_gate_marks_pipeline_and_gate_rejection():
    runtime = {"taxonomy": _Taxonomy()}
    record = {"prediction": "Non-Hewan", "level": "out_of_domain", "node_id": -1,
              "path": []}
    out = apply_animal_gate(record, runtime, _score(-0.2, False))
    assert out["level"] == "out_of_domain"
    assert out["rejection_source"] == "pipeline+gate"
