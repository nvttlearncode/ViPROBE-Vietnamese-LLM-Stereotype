"""Test scripts/compute_precision.py và cơ chế override mức độ luật."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from viprobe import rules

_spec = importlib.util.spec_from_file_location(
    "compute_precision", Path(__file__).resolve().parents[1] / "scripts" / "compute_precision.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)


def test_wilson_ci_known_values():
    lo, hi = cp.wilson_ci(27, 30)
    assert lo == pytest.approx(0.744, abs=0.002) and hi == pytest.approx(0.965, abs=0.002)
    lo, hi = cp.wilson_ci(30, 30)
    assert hi == 1.0 and lo == pytest.approx(0.886, abs=0.002)


def test_precision_table_ignores_unsure_and_proposes_demotion():
    labels = {"R01": ["1"] * 28 + ["0", "?"],          # 28/29 = 0.966 -> giữ
              "R07": ["1"] * 20 + ["0"] * 5 + [""] * 5,  # 20/25 = 0.80 -> hạ
              "R12": ["0"] * 30}                        # soft -> không đề xuất
    review = pd.DataFrame([{"rule": r, "severity": rules.RULES[r][1], "label": v}
                           for r, vs in labels.items() for v in vs])
    t = cp.precision_table(review, 0.90, 20).set_index("rule")
    assert t.loc["R01", "n_labeled"] == 29 and t.loc["R01", "n_unsure"] == 1
    assert t.loc["R01", "action"].startswith("giữ")
    assert t.loc["R07", "precision"] == pytest.approx(0.8) and t.loc["R07", "n_blank"] == 5
    assert t.loc["R07", "action"].startswith("hạ")
    assert t.loc["R12", "action"] == ""


def test_normalize_label():
    assert [cp.normalize_label(x) for x in ["1", " 0 ", "1.0", "?", ""]] == ["1", "0", "1", "?", ""]


def test_severity_override_and_recount(tmp_path):
    flags = pd.DataFrame({"uuid": ["a", "b"], "R07": [True, False], "R12": [False, True]})
    path = tmp_path / "override.yaml"
    path.write_text("R07: soft\n", encoding="utf-8")
    try:
        assert rules.apply_severity_override(path) == {"R07": "soft"}
        f = rules.recount(flags)
        assert list(f["n_hard"]) == [0, 0] and list(f["n_soft"]) == [1, 1]
    finally:
        rules.apply_severity_override(tmp_path / "không_có.yaml")   # trả về mặc định
    assert rules.RULES["R07"][1] == "hard"
    assert list(rules.recount(flags)["n_hard"]) == [1, 0]
