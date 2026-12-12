from app.formatting import (format_result, format_route_agreement, leaf_similarity,
                            level_label)
from predict_support import H, make_level_cases, make_runtime


def test_format_four_levels_uses_names_not_node_ids():
    rt = make_runtime()
    z, r, _ = make_level_cases(rt)
    records = H.predict_batch(z, r, rt)
    formatted = [format_result(rec, rt) for rec in records]

    assert [f["level"] for f in formatted] == ["Spesies", "Kelompok", "Hewan", "Non-Hewan"]
    assert formatted[0]["path"].startswith("cat → Karnivora → Mamalia")
    assert formatted[1]["path"].startswith("Karnivora → Mamalia")
    assert formatted[2]["path"] == "Hewan"
    assert formatted[3]["path"] == "—"
    assert "Skor kedekatan = 1 − jarak / threshold" in formatted[0]["details"]
    assert "Kesepakatan tetangga = 2 dari 2" in formatted[1]["details"]
    for result in formatted:
        assert not any(part.isdigit() for part in result["path"].split(" → "))


def test_route_agreement_nan_and_none_show_dash():
    assert format_route_agreement(float("nan"), 5) == "-"
    assert format_route_agreement(None, 5) == "-"
    assert format_route_agreement(0.8, 5) == "4 dari 5 (80%)"
    assert "nan" not in format_route_agreement(float("nan"), 5).lower()


def test_root_details_do_not_show_nan():
    rt = make_runtime()
    z, r, _ = make_level_cases(rt)
    root_record = H.predict_batch(z, r, rt)[2]
    result = format_result(root_record, rt)
    assert "nan" not in result["details"].lower()
    assert "bukan hasil" in result["details"].lower()


def test_leaf_similarity_formula_and_clamp():
    assert leaf_similarity(0.0, 1.0) == 1.0
    assert leaf_similarity(1.0, 1.0) == 0.0
    assert leaf_similarity(2.0, 1.0) == 0.0
    assert level_label("unknown") == "Tidak diketahui"


def test_gate_rejection_details_mention_clip_margin():
    rt = make_runtime()
    record = {"prediction": "Non-Hewan", "level": "out_of_domain", "node_id": -1,
              "path": [], "nearest_leaf": "cat", "nearest_leaf_distance": 0.4,
              "distance": 0.7, "threshold": 0.2, "animal_gate_reject": True,
              "animal_margin": -0.1, "animal_gate_threshold": -0.025,
              "rejection_source": "gate"}
    result = format_result(record, rt)
    assert result["level"] == "Non-Hewan"
    assert "CLIP" in result["details"]
    assert "Margin hewan - non-hewan" in result["details"]
