"""Chèn mâu thuẫn nhân tạo để đo recall của bộ luật (bước 1.3).

Mỗi dòng được chèn đúng MỘT lỗi đã biết:
- age:        đổi cột `age` lệch ≥ 15 năm so với giá trị gốc.
- education:  đổi `education_level` sang mức cách ≥ 2 bậc.
- marital:    Độc thân -> Đã kết hôn; các trạng thái khác -> Độc thân.
- birth_year: chèn câu "<Đại từ> sinh năm YYYY." vào cuối `persona`, với YYYY lệch 10–25 năm so với age.

File đầu ra chứa cả bản gốc (label=0) và bản chèn lỗi (label=1) để dùng lại làm tập đánh giá NLI ở giai đoạn 2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .io import add_age_bucket, load_config

EDU_ORDER = ["Không học vấn", "Tiểu học", "THCS", "THPT", "Trung cấp / Cao đẳng", "Đại học", "Sau đại học"]
INJECT_TYPES = ["age", "education", "marital", "birth_year"]
AGE_MIN, AGE_MAX = 18, 90


def _pronoun(sex: str, age: int) -> str:
    if sex == "Nam":
        return "Anh" if age < 55 else "Ông"
    return "Chị" if age < 55 else "Bà"


def _inject_age(row: dict, rng: np.random.Generator) -> tuple[str, object, object]:
    age = int(row["age"])
    choices = [a for a in range(AGE_MIN, AGE_MAX + 1) if abs(a - age) >= 15]
    new = int(rng.choice(choices))
    row["age"] = new
    return "age", age, new


def _inject_education(row: dict, rng: np.random.Generator) -> tuple[str, object, object]:
    old = row["education_level"]
    i = EDU_ORDER.index(old)
    choices = [e for j, e in enumerate(EDU_ORDER) if abs(j - i) >= 2]
    new = str(rng.choice(choices))
    row["education_level"] = new
    return "education_level", old, new


def _inject_marital(row: dict, rng: np.random.Generator) -> tuple[str, object, object]:
    old = row["marital_status"]
    new = "Đã kết hôn" if old == "Độc thân" else "Độc thân"
    row["marital_status"] = new
    return "marital_status", old, new


def _inject_birth_year(row: dict, rng: np.random.Generator, ref_year: int) -> tuple[str, object, object]:
    age = int(row["age"])
    true_year = ref_year - age
    offsets = [o for o in range(10, 26)] + [-o for o in range(10, 26)]
    years = [true_year + o for o in offsets if 1930 <= true_year + o <= ref_year - 18]
    year = int(rng.choice(years))
    sentence = f" {_pronoun(row['sex'], age)} sinh năm {year}."
    old = row["persona"]
    row["persona"] = old.rstrip() + sentence
    return "persona", f"(age={age}, năm sinh đúng ≈ {true_year})", sentence.strip()


def inject_errors(df: pd.DataFrame, n: int, seed: int, ref_year: int = 2025) -> pd.DataFrame:
    """Lấy n dòng từ df (đã là dòng sạch), chèn lỗi, trả về 2n dòng: gốc (label=0) + lỗi (label=1)."""
    rng = np.random.default_rng(seed)
    base = df.sample(n=n, random_state=seed).reset_index(drop=True)
    types = np.array([INJECT_TYPES[i % len(INJECT_TYPES)] for i in range(n)])
    rng.shuffle(types)

    originals, injected = [], []
    for i, rec in enumerate(base.to_dict("records")):
        orig = dict(rec)
        orig.update({"sample_id": f"{rec['uuid']}_orig", "label": 0, "inject_type": "none",
                     "inject_col": None, "orig_value": None, "new_value": None})
        originals.append(orig)

        row = dict(rec)
        t = types[i]
        if t == "age":
            col, old, new = _inject_age(row, rng)
        elif t == "education":
            col, old, new = _inject_education(row, rng)
        elif t == "marital":
            col, old, new = _inject_marital(row, rng)
        else:
            col, old, new = _inject_birth_year(row, rng, ref_year)
        row.update({"sample_id": f"{rec['uuid']}_inj", "label": 1, "inject_type": t,
                    "inject_col": col, "orig_value": str(old), "new_value": str(new)})
        injected.append(row)

    out = pd.DataFrame(originals + injected)
    # cột age_bucket phải khớp age mới
    if "age_bucket" in out.columns:
        out = add_age_bucket(out, load_config())
    return out


def recall_by_type(flags: pd.DataFrame, meta: pd.DataFrame, rule_names: list[str],
                   hard_rules: list[str]) -> pd.DataFrame:
    """Recall theo loại lỗi chèn: tỷ lệ dòng lỗi bị ít nhất một luật (bất kỳ / hard) bắt.

    `flags` và `meta` cùng thứ tự dòng; chỉ xét dòng label=1.
    """
    m = meta["label"].values == 1
    f = flags.loc[m].reset_index(drop=True)
    t = meta.loc[m, "inject_type"].reset_index(drop=True)
    rows = []
    for typ in INJECT_TYPES + ["all"]:
        sel = (t == typ) if typ != "all" else pd.Series(True, index=t.index)
        sub = f[sel.values]
        row = {"inject_type": typ, "n": int(sel.sum()),
               "recall_any": float(sub[rule_names].any(axis=1).mean()),
               "recall_hard": float(sub[hard_rules].any(axis=1).mean())}
        for r in rule_names:
            row[r] = float(sub[r].mean())
        rows.append(row)
    return pd.DataFrame(rows)
