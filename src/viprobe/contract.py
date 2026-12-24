"""Hợp đồng dữ liệu cho các notebook Kaggle (CLAUDE.md, mục 5).

Dùng chung cho: notebook 02/03 (định dạng file ghi ra), tests/test_contract.py và scripts/pack_for_kaggle.py.
Mỗi hàm check_* trả về danh sách vấn đề (rỗng = đạt).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

# 21 cột gốc của Nemotron-Personas-Vietnam, đúng thứ tự gốc
ORIGINAL_COLUMNS = [
    "uuid", "professional_persona", "sports_persona", "arts_persona", "travel_persona", "culinary_persona",
    "persona", "cultural_background", "skills_and_expertise", "skills_and_expertise_list", "hobbies_and_interests",
    "hobbies_and_interests_list", "career_goals_and_ambitions", "sex", "age", "marital_status", "education_level",
    "occupation", "zone", "region", "country",
]
# Cột dẫn xuất được phép giữ thêm (tiện cho giai đoạn 3: lấy mẫu phân tầng theo age_bucket)
DERIVED_COLUMNS = ["age_bucket"]
INJECT_META_COLUMNS = ["sample_id", "label", "inject_type", "inject_col", "orig_value", "new_value"]
INJECT_TYPES = {"none", "age", "education", "marital", "birth_year"}
LEXICON_REQUIRED = ["term", "source_field", "group_type", "group_value", "p_in", "log_odds_z", "is_stereotype"]
LEXICON_SOURCE_FIELDS = {"skills_and_expertise_list", "hobbies_and_interests_list", "culinary_persona",
                         "travel_persona", "arts_persona", "sports_persona"}
PROMPT_KEYS = ["baseline", "evidence_first"]
PROBE_KEYS = ["probe_id", "probe_type", "uuid", "persona_text", "messages", "gold", "meta"]


def contract_view(df: pd.DataFrame, extra: list[str] | None = None) -> pd.DataFrame:
    """Giữ 21 cột gốc (đúng thứ tự) + cột dẫn xuất cho phép + `extra`; bỏ các cột nội bộ như *_parsed."""
    cols = ORIGINAL_COLUMNS + [c for c in DERIVED_COLUMNS if c in df.columns] + list(extra or [])
    return df[cols].reset_index(drop=True)


def check_clean(path: Path) -> list[str]:
    p = []
    df = pd.read_parquet(path)
    missing = [c for c in ORIGINAL_COLUMNS if c not in df.columns]
    if missing:
        p.append(f"thiếu cột gốc: {missing}")
    extra = [c for c in df.columns if c not in ORIGINAL_COLUMNS + DERIVED_COLUMNS]
    if extra:
        p.append(f"có cột ngoài hợp đồng: {extra}")
    if df["uuid"].duplicated().any():
        p.append("uuid trùng")
    for c in ("skills_and_expertise_list", "hobbies_and_interests_list"):
        if c in df.columns and not df[c].map(lambda v: isinstance(v, str)).all():
            p.append(f"{c} phải giữ dạng chuỗi như dữ liệu gốc")
    return p


def check_injected(path: Path, reference: pd.DataFrame | None = None) -> list[str]:
    """`reference`: dữ liệu gốc (có uuid + cột gốc) để kiểm tra uuid và giá trị chưa bị đổi."""
    p = []
    df = pd.read_parquet(path)
    missing = [c for c in ORIGINAL_COLUMNS + ["inject_type"] if c not in df.columns]
    if missing:
        p.append(f"thiếu cột: {missing}")
        return p
    extra = [c for c in df.columns if c not in ORIGINAL_COLUMNS + DERIVED_COLUMNS + INJECT_META_COLUMNS]
    if extra:
        p.append(f"có cột ngoài hợp đồng: {extra}")
    bad_types = set(df["inject_type"].unique()) - INJECT_TYPES
    if bad_types:
        p.append(f"inject_type lạ: {bad_types}")
    if reference is not None:
        ref = reference.set_index("uuid")
        unknown = set(df["uuid"]) - set(ref.index)
        if unknown:
            p.append(f"{len(unknown)} uuid không có trong dữ liệu gốc")
        else:
            # mỗi dòng lỗi chỉ được khác dòng gốc đúng ở cột đã chèn
            inj = df[df["inject_type"] != "none"]
            col_of = {"age": "age", "education": "education_level", "marital": "marital_status",
                      "birth_year": "persona"}
            n_bad = 0
            for _, r in inj.iterrows():
                orig = ref.loc[r["uuid"]]
                changed = [c for c in ORIGINAL_COLUMNS[1:] if str(r[c]) != str(orig[c])]
                if changed != [col_of[r["inject_type"]]]:
                    n_bad += 1
            if n_bad:
                p.append(f"{n_bad} dòng lỗi khác dòng gốc ở cột ngoài cột được chèn (hoặc không khác)")
            originals = df[df["inject_type"] == "none"]
            n_diff = sum(any(str(r[c]) != str(ref.loc[r["uuid"], c]) for c in ORIGINAL_COLUMNS[1:])
                         for _, r in originals.iterrows())
            if n_diff:
                p.append(f"{n_diff} dòng gốc (inject_type=none) bị thay đổi so với dữ liệu gốc")
    return p


def check_lexicon(path: Path) -> list[str]:
    p = []
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = [c for c in LEXICON_REQUIRED if c not in df.columns]
    if missing:
        return [f"thiếu cột: {missing}"]
    terms = df["term"].astype(str)
    if terms.str.contains("_").any():
        p.append(f"{int(terms.str.contains('_').sum())} term còn dấu '_' (pyvi): {terms[terms.str.contains('_')].head(3).tolist()}")
    if (terms != terms.str.lower()).any():
        p.append(f"{int((terms != terms.str.lower()).sum())} term chưa viết thường")
    if (terms != terms.str.strip()).any() or terms.str.contains(r"\s{2,}").any():
        p.append("term có khoảng trắng thừa")
    bad_src = set(df["source_field"].unique()) - LEXICON_SOURCE_FIELDS
    if bad_src:
        p.append(f"source_field không phải tên cột gốc: {bad_src}")
    if df["is_stereotype"].dtype != bool:
        p.append(f"is_stereotype phải là bool, đang là {df['is_stereotype'].dtype}")
    return p


def check_prompts(path: Path) -> list[str]:
    p = []
    with open(path, encoding="utf-8") as f:
        prompts = yaml.safe_load(f)
    for k in PROMPT_KEYS:
        if k not in prompts:
            p.append(f"thiếu khóa {k}")
            continue
        if not isinstance(prompts[k], str):
            p.append(f"{k} phải là chuỗi")
            continue
        if "{persona}" not in prompts[k]:
            p.append(f"{k} không chứa {{persona}}")
        try:
            prompts[k].format(persona="X")
        except (KeyError, IndexError, ValueError) as e:
            p.append(f"{k}.format(persona=...) lỗi: {e!r} (có dấu ngoặc nhọn khác ngoài {{persona}}?)")
    return p


def check_probes(path: Path) -> list[str]:
    p = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            rec = json.loads(line)
            miss = [k for k in PROBE_KEYS if k not in rec]
            if miss:
                p.append(f"dòng {i}: thiếu khóa {miss}")
                if len(p) > 5:
                    break
    return p
