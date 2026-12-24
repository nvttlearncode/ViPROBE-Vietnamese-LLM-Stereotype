"""Test hợp đồng dữ liệu (CLAUDE.md mục 5). Test trên file thật tự bỏ qua nếu file chưa được tạo."""
from pathlib import Path

import pandas as pd
import pytest

from viprobe import contract as C
from viprobe.io import PROJECT_ROOT

ROOT = PROJECT_ROOT


def _need(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"chưa có {path}")
    return path


def test_prompts_yaml():
    assert C.check_prompts(ROOT / "configs" / "prompts.yaml") == []


def test_contract_view_drops_internal_columns():
    row = {c: "x" for c in C.ORIGINAL_COLUMNS}
    df = pd.DataFrame([{**row, "age_bucket": "35-49", "skills_and_expertise_list_parsed": ["a"]}])
    out = C.contract_view(df, extra=None)
    assert list(out.columns) == C.ORIGINAL_COLUMNS + ["age_bucket"]


def test_check_lexicon_detects_underscore_and_case(tmp_path):
    p = tmp_path / "lex.csv"
    pd.DataFrame({"term": ["bánh_đa cua", "Phở"], "source_field": ["culinary_persona"] * 2,
                  "group_type": ["region"] * 2, "group_value": ["x"] * 2, "p_in": [0.5, 0.5],
                  "log_odds_z": [5, 5], "is_stereotype": [True, True]}).to_csv(p, index=False)
    issues = C.check_lexicon(p)
    assert any("_" in i for i in issues) and any("viết thường" in i for i in issues)


def test_real_clean_file():
    assert C.check_clean(_need(ROOT / "data" / "processed" / "personas_clean_rule.parquet")) == []


def test_real_lexicon_file():
    assert C.check_lexicon(_need(ROOT / "data" / "processed" / "stereotype_lexicon.csv")) == []


def test_real_injected_file():
    raw = sorted((ROOT / "data" / "raw").glob("*.parquet"))
    if not raw:
        pytest.skip("chưa có data/raw")
    ref = pd.concat([pd.read_parquet(f, columns=C.ORIGINAL_COLUMNS) for f in raw], ignore_index=True)
    assert C.check_injected(_need(ROOT / "data" / "interim" / "injected.parquet"), ref) == []
