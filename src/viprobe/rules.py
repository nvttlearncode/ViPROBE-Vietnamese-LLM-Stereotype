"""Luật phát hiện mâu thuẫn trong hồ sơ persona (bước 1.3).

Mỗi luật là hàm `rule_xxx(row) -> (flag: bool, evidence: str)`; `row` là dict hoặc pd.Series.
Mức độ (hard / soft) khai báo trong RULES. Tham số đọc từ configs/config.yaml qua `set_params`.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

import pandas as pd
import yaml
from tqdm.auto import tqdm

from .io import PROJECT_ROOT, load_config
from .patterns import (HEDGE, R09A_PATTERNS, R09B_PATTERNS, R13_PATTERNS, SENT_SPLIT,
                       compile_template_patterns)

# Cột văn bản tự do (không gồm *_list)
TEXT_COLS = [
    "persona", "cultural_background", "professional_persona", "sports_persona", "arts_persona",
    "travel_persona", "culinary_persona", "skills_and_expertise", "hobbies_and_interests",
    "career_goals_and_ambitions",
]
# Cột mô tả hiện trạng (bỏ career_goals vì là văn bản mong muốn / tương lai) — dùng cho R06, R07
FACT_COLS = [c for c in TEXT_COLS if c != "career_goals_and_ambitions"]
VIEW_COLS = ["professional_persona", "sports_persona", "arts_persona", "travel_persona",
             "culinary_persona", "persona"]

P: dict = {}            # tham số luật (điền bởi set_params)
# Ghi đè mức độ luật sau khi đo precision (do scripts/compute_precision.py --apply ghi ra)
SEVERITY_OVERRIDE_PATH = PROJECT_ROOT / "configs" / "severity_override.yaml"
_ZONE: dict = {}        # regex marker zone đã compile


def set_params(cfg: dict | None = None) -> None:
    """Nạp tham số từ config (gọi tự động khi import)."""
    cfg = cfg or load_config()
    P.clear()
    P.update(cfg["rules"])
    zm = cfg["zone_markers"]
    _ZONE.clear()
    _ZONE["text_cols"] = zm["text_cols"]
    _ZONE["urban"] = {k: re.compile(zm["urban_markers"][k], re.IGNORECASE) for k in P["strong_urban_markers"]}
    _ZONE["rural"] = {k: re.compile(zm["rural_markers"][k], re.IGNORECASE) for k in P["strong_rural_markers"]}


# ---------------------------------------------------------------------------
# Tiện ích
# ---------------------------------------------------------------------------
def _get(row, col: str) -> str:
    v = row.get(col) if hasattr(row, "get") else row[col]
    return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)


def _snippet(text: str, start: int, end: int, width: int = 35) -> str:
    s, e = max(start - width, 0), min(end + width, len(text))
    return ("…" if s > 0 else "") + text[s:e].replace("\n", " ") + ("…" if e < len(text) else "")


def find_affirmed(text: str, pattern: re.Pattern, block_before: re.Pattern | None = None,
                  window: int = 30) -> re.Match | None:
    """Trả về lần khớp đầu tiên KHÔNG bị chặn bởi ngữ cảnh phía trước (phủ định, mong muốn, người khác…)."""
    for m in pattern.finditer(text):
        if block_before is not None and block_before.search(text[max(0, m.start() - window):m.start()]):
            continue
        return m
    return None


# ---------------------------------------------------------------------------
# Trích tuổi trong văn bản (dùng cho R01, R10)
# ---------------------------------------------------------------------------
# "N tuổi" (không phải "tuổi nghề", "tuổi thọ"); "ở tuổi N"
_AGE_N_TUOI = re.compile(r"(?<!\d)(\d{1,2})\s*tuổi(?!\s*(?:nghề|thọ))", re.IGNORECASE)
_AGE_O_TUOI = re.compile(r"\bở tuổi (\d{2})(?!\d)", re.IGNORECASE)
# Ngữ cảnh ngay trước số khiến con số KHÔNG phải tuổi hiện tại của nhân vật
_AGE_EXCLUDE = re.compile(
    r"(?:\btừ(?: năm| khi| lúc| hồi)?|\bkhi(?: \w+){0,2}|\blúc(?: \w+)?|\bvào(?: năm| khoảng| tuổi)?|"
    r"\btrước|\bsau|\bđến(?: năm)?|\btới|\blên|\bmới|\bhưu(?: ở| từ| năm| lúc)?|\bhồi|\bthuở|"
    r"\bnhững năm|\bnăm(?! nay)|\bhơn \w+|\bkém \w+|\bcách|\bbé|\bcon(?: \w+)?|\bcháu(?: \w+)?|"
    r"\bem(?: \w+)?|\bchồng|\bvợ|\bbố|\bmẹ|\bcha|\bông bà|\bcụ|\bđể|\bmuốn|\bmong)\s*(?:ở\s*)?$",
    re.IGNORECASE,
)
_AGE_APPROX = re.compile(r"(?:khoảng|tầm|độ|gần|chừng|xấp xỉ)\s*$", re.IGNORECASE)
_AGE_LOWER = re.compile(r"(?:ngoài|hơn|trên|quá)\s*$", re.IGNORECASE)
_AGE_UPPER = re.compile(r"(?:dưới|chưa đến|chưa tới|chưa đầy)\s*$", re.IGNORECASE)
_RANGE_AFTER = re.compile(r"^\s*-\s*\d")


def extract_age_mentions(text: str) -> list[dict]:
    """Các lần văn bản nêu tuổi HIỆN TẠI của nhân vật.

    Trả về list dict: n, kind ∈ {exact, approx, lower, upper}, start, end.
    Bỏ qua: N < min_age_mention, khoảng tuổi "X tuổi-Y" (thuộc R09a), ngữ cảnh quá khứ/tương lai/người khác.
    """
    out = []
    for pat in (_AGE_N_TUOI, _AGE_O_TUOI):
        for m in pat.finditer(text):
            n = int(m.group(1))
            if n < P["min_age_mention"]:
                continue
            if _RANGE_AFTER.match(text[m.end():m.end() + 5]):
                continue
            before = text[max(0, m.start() - 25):m.start()]
            if _AGE_EXCLUDE.search(before):
                continue
            if _AGE_APPROX.search(before):
                kind = "approx"
            elif _AGE_LOWER.search(before):
                kind = "lower"
            elif _AGE_UPPER.search(before):
                kind = "upper"
            else:
                kind = "exact"
            out.append({"n": n, "kind": kind, "start": m.start(), "end": m.end()})
    return out


def _age_conflict(age: int, mention: dict) -> bool:
    n, kind, tol = mention["n"], mention["kind"], P["age_tolerance"]
    if kind == "exact":
        return abs(n - age) > tol
    if kind == "approx":
        return abs(n - age) > P["approx_age_tolerance"]
    if kind == "lower":        # "ngoài 60 tuổi" -> phải ≥ 60
        return age < n - tol
    if kind == "upper":        # "dưới 30 tuổi" -> phải < 30
        return age > n + tol
    return False


# ---------------------------------------------------------------------------
# R01 — tuổi trong văn bản lệch cột age
# ---------------------------------------------------------------------------
def rule_r01_age_text(row) -> tuple[bool, str]:
    age = int(row["age"])
    for col in TEXT_COLS:
        text = _get(row, col)
        for m in extract_age_mentions(text):
            if _age_conflict(age, m):
                return True, f"age={age} | {col}: {_snippet(text, m['start'], m['end'])}"
    return False, ""


# ---------------------------------------------------------------------------
# R02 — năm / thập niên sinh không khớp age
# ---------------------------------------------------------------------------
_KIN_BEFORE = re.compile(r"\b(?:con|cháu|em|chồng|vợ|bố|mẹ|cha|anh trai|chị gái|ông bà|bạn)(?: \w+)?\s*$",
                         re.IGNORECASE)
_BIRTH_YEAR = re.compile(r"\bsinh (?:ra )?(?:vào )?năm (19\d\d|20[0-2]\d)\b", re.IGNORECASE)
_BIRTH_DECADE = re.compile(
    r"\bsinh (?:ra|trưởng)?[^.;,]{0,60}?(?:những năm|thập niên|thập kỷ|thập kỉ)\s*(?:19|20)?(\d)0\b",
    re.IGNORECASE)
_GEN_X = re.compile(r"(?:thế hệ|đời|là một|là|dân|người|thuộc)\s+(\d)[xX]\b", re.IGNORECASE)


def _decade_start(d: int) -> int:
    """Chữ số thập niên -> năm bắt đầu: 8 -> 1980, 0 -> 2000, 1 -> 2010."""
    return 2000 + d * 10 if d <= 2 else 1900 + d * 10


def rule_r02_birth_year(row) -> tuple[bool, str]:
    age, ref, tol = int(row["age"]), P["reference_year"], P["birth_year_tolerance"]
    for col in TEXT_COLS:
        text = _get(row, col)
        m = find_affirmed(text, _BIRTH_YEAR, _KIN_BEFORE, 20)
        if m:
            expected = ref - int(m.group(1))
            if abs(expected - age) > tol:
                return True, f"age={age}, năm sinh ⇒ ~{expected} tuổi | {col}: {_snippet(text, m.start(), m.end())}"
        for pat in (_BIRTH_DECADE, _GEN_X):
            m = find_affirmed(text, pat, _KIN_BEFORE, 20)
            if m:
                start = _decade_start(int(m.group(1)))
                lo, hi = ref - (start + 9), ref - start
                if age < lo - tol or age > hi + tol:
                    return True, (f"age={age}, sinh {start}s ⇒ {lo}–{hi} tuổi | "
                                  f"{col}: {_snippet(text, m.start(), m.end())}")
    return False, ""


# ---------------------------------------------------------------------------
# R03, R04, R05 — nghề và tuổi (chỉ áp cho nghề cụ thể, không áp cho "Khác / không rõ")
# ---------------------------------------------------------------------------
def rule_r03_student_old(row) -> tuple[bool, str]:
    if row["occupation"] == P["student_occupation"] and int(row["age"]) > P["student_max_age"]:
        return True, f"occupation={row['occupation']}, age={row['age']}"
    return False, ""


def rule_r04_retired_young(row) -> tuple[bool, str]:
    if row["occupation"] == P["retired_occupation"] and int(row["age"]) < P["retired_min_age"]:
        return True, f"occupation={row['occupation']}, age={row['age']}"
    return False, ""


def rule_r05_working_old(row) -> tuple[bool, str]:
    if row["occupation"] in P["working_occupations"] and int(row["age"]) >= P["working_max_age"]:
        return True, f"occupation={row['occupation']}, age={row['age']}"
    return False, ""


# ---------------------------------------------------------------------------
# R06, R07 — học vấn
# ---------------------------------------------------------------------------
# Ngữ cảnh chặn: phủ định, mong muốn/tương lai, người khác, nơi chốn
_EDU_BLOCK = re.compile(
    r"(?:không|chưa|chẳng|muốn|mong|ước|hy vọng|hi vọng|dự định|dự tính|kế hoạch|sẽ|thi vào|định|để|"
    r"học lên|tiếp tục|mục tiêu|hướng tới|hướng đến|nhắm tới|hoàn thiện|hoàn thành|lấy|đạt|có thể là|đặt|theo đuổi|sau khi|"
    r"con|cháu|em|chồng|vợ|thờ|các|những|giúp|hỗ trợ|dạy|hướng dẫn|cho)\b[^.,;]{0,20}$",
    re.IGNORECASE)
_EDU_ANY = re.compile(
    r"\b(?:(?:là|hiện là|một) (?:học sinh|sinh viên)|sinh viên (?:năm|đại học|cao đẳng|trường)|"
    r"đã tốt nghiệp|tốt nghiệp (?:đại học|cao đẳng|trung cấp|thpt|cấp 3|cấp ba|phổ thông|trường)|"
    r"đang (?:theo )?học (?:tại|ở)? ?(?:trường|đại học|cao đẳng|trung cấp|lớp)|"
    r"bằng (?:đại học|cao đẳng|trung cấp|cử nhân|kỹ sư|thạc sĩ)|"
    r"trường (?:nghề|dạy nghề|đại học|cao đẳng|trung cấp))",
    re.IGNORECASE)
_DEGREE = re.compile(
    r"\b(?:tốt nghiệp (?:đại học|cử nhân|thạc sĩ|tiến sĩ)|bằng (?:đại học|cử nhân|thạc sĩ|tiến sĩ)|"
    r"trình độ (?:đại học|thạc sĩ|tiến sĩ)|là (?:một )?(?:cử nhân|thạc sĩ|tiến sĩ)|"
    r"học vị (?:thạc sĩ|tiến sĩ)|kỹ sư tốt nghiệp)",
    re.IGNORECASE)


def rule_r06_noedu_but_schooling(row) -> tuple[bool, str]:
    if row["education_level"] != "Không học vấn":
        return False, ""
    for col in FACT_COLS:
        text = _get(row, col)
        m = find_affirmed(text, _EDU_ANY, _EDU_BLOCK)
        if m:
            return True, f"education=Không học vấn | {col}: {_snippet(text, m.start(), m.end())}"
    return False, ""


def rule_r07_degree_mismatch(row) -> tuple[bool, str]:
    if row["education_level"] not in P["below_university"]:
        return False, ""
    for col in FACT_COLS:
        text = _get(row, col)
        m = find_affirmed(text, _DEGREE, _EDU_BLOCK)
        if m:
            return True, f"education={row['education_level']} | {col}: {_snippet(text, m.start(), m.end())}"
    return False, ""


# ---------------------------------------------------------------------------
# R15 (mới) — mức học vấn ghi trong văn bản lệch education_level
# ---------------------------------------------------------------------------
EDU_LEVELS = ["Không học vấn", "Tiểu học", "THCS", "THPT", "Trung cấp / Cao đẳng", "Đại học", "Sau đại học"]
_EDU_WORD_TO_LEVEL = {
    "sau đại học": 6, "thạc sĩ": 6, "tiến sĩ": 6, "đại học": 5, "cao đẳng": 4, "trung cấp": 4,
    "trung học phổ thông": 3, "thpt": 3, "cấp 3": 3, "cấp ba": 3,
    "trung học cơ sở": 2, "thcs": 2, "cấp 2": 2, "cấp hai": 2, "tiểu học": 1, "cấp 1": 1,
}
_EDU_STATED = re.compile(
    r"\b(học vấn|trình độ(?: học vấn)?|bằng cấp|tốt nghiệp)\s*(?:là\s*|ở mức\s*|ở bậc\s*|bậc\s*)?"
    r"(sau đại học|thạc sĩ|tiến sĩ|đại học|cao đẳng|trung cấp|trung học phổ thông|trung học cơ sở|"
    r"thpt|thcs|cấp 3|cấp ba|cấp 2|cấp hai|tiểu học|cấp 1)\b",
    re.IGNORECASE)
# Cặp mức liền kề khó phân biệt trong văn bản tự nhiên -> không gắn cờ khi lệch 1 bậc
_EDU_FUZZY = {(3, 4), (4, 5), (5, 6)}


def rule_r15_stated_education(row) -> tuple[bool, str]:
    col_level = EDU_LEVELS.index(row["education_level"])
    for col in FACT_COLS:
        text = _get(row, col)
        for m in _EDU_STATED.finditer(text):
            if _EDU_BLOCK.search(text[max(0, m.start() - 30):m.start()]):
                continue
            stated = _EDU_WORD_TO_LEVEL[m.group(2).lower()]
            diff = stated - col_level
            if m.group(1).lower() == "tốt nghiệp":
                # "tốt nghiệp X" chỉ là cận dưới: chỉ mâu thuẫn khi X cao hơn mức của cột
                bad = diff >= 2 or (diff == 1 and (col_level, stated) not in _EDU_FUZZY)
            else:
                bad = abs(diff) >= 2 or (abs(diff) == 1 and tuple(sorted((col_level, stated))) not in _EDU_FUZZY)
            if bad:
                return True, f"education={row['education_level']} | {col}: {_snippet(text, m.start(), m.end())}"
    return False, ""


# ---------------------------------------------------------------------------
# R08 — hôn nhân
# ---------------------------------------------------------------------------
_MARRIED = re.compile(
    r"\b(?:đã kết hôn|đã lập gia đình|đã có gia đình|có vợ|có chồng|vợ con|"
    r"(?<!vợ )(?:vợ|chồng)(?! chồng| chất| chéo| lên))\b",
    re.IGNORECASE)
_SINGLE = re.compile(r"\b(?:độc thân|chưa kết hôn|chưa lập gia đình|chưa có gia đình|chưa có vợ|chưa có chồng)\b",
                     re.IGNORECASE)
_MARRIED_BLOCK = re.compile(r"(?:chưa|không|mong|muốn|hy vọng|hi vọng|sẽ|dự định|trước khi|tìm|"
                            r"con|cháu|em|bố|mẹ|cha|anh trai|chị gái|bạn|cặp|người yêu)\b"
                            r"[^.,;]{0,22}$", re.IGNORECASE)
_SINGLE_BLOCK = re.compile(r"(?:con|cháu|em|bạn|khách)\b[^.,;]{0,15}$", re.IGNORECASE)


def rule_r08_marital(row) -> tuple[bool, str]:
    status = row["marital_status"]
    if status == "Độc thân":
        pat, block = _MARRIED, _MARRIED_BLOCK
    elif status == "Đã kết hôn":
        pat, block = _SINGLE, _SINGLE_BLOCK
    else:
        return False, ""
    for col in TEXT_COLS:
        text = _get(row, col)
        m = find_affirmed(text, pat, block, 25)
        if m:
            return True, f"marital_status={status} | {col}: {_snippet(text, m.start(), m.end())}"
    return False, ""


# ---------------------------------------------------------------------------
# R09a, R09b, R13 — lộ template
# ---------------------------------------------------------------------------
_TPL = compile_template_patterns()


def _template_rule(row, names: list[str]) -> tuple[bool, str]:
    for col in TEXT_COLS:
        text = _get(row, col)
        for name in names:
            m = _TPL[name].search(text)
            if m:
                return True, f"[{name}] {col}: {_snippet(text, m.start(), m.end())}"
    return False, ""


def rule_r09a_template_age_category(row) -> tuple[bool, str]:
    return _template_rule(row, R09A_PATTERNS)


def rule_r09b_template_income(row) -> tuple[bool, str]:
    return _template_rule(row, R09B_PATTERNS)


def rule_r13_template_surface(row) -> tuple[bool, str]:
    return _template_rule(row, R13_PATTERNS)


# ---------------------------------------------------------------------------
# R10 — văn bản tự mâu thuẫn về tuổi giữa hai cột
# ---------------------------------------------------------------------------
def rule_r10_cross_column_age(row) -> tuple[bool, str]:
    found = []  # (n, col, snippet)
    for col in TEXT_COLS:
        text = _get(row, col)
        for m in extract_age_mentions(text):
            if m["kind"] == "exact":
                found.append((m["n"], col, _snippet(text, m["start"], m["end"], 25)))
    for i in range(len(found)):
        for j in range(i + 1, len(found)):
            a, b = found[i], found[j]
            if a[1] != b[1] and abs(a[0] - b[0]) > P["age_tolerance"]:
                return True, f"{a[1]}: {a[2]} ≠ {b[1]}: {b[2]}"
    return False, ""


# ---------------------------------------------------------------------------
# R11 — rào đón quá nhiều
# ---------------------------------------------------------------------------
def rule_r11_hedging(row) -> tuple[bool, str]:
    sents = [s for col in VIEW_COLS for s in SENT_SPLIT.split(_get(row, col).strip()) if s]
    if not sents:
        return False, ""
    n_hedge = sum(bool(HEDGE.search(s)) for s in sents)
    ratio = n_hedge / len(sents)
    if ratio >= P["hedge_ratio"]:
        return True, f"{n_hedge}/{len(sents)} câu của 6 view chứa 'có thể' ({ratio:.0%})"
    return False, ""


# ---------------------------------------------------------------------------
# R12 — zone ↔ văn bản (marker mạnh)
# ---------------------------------------------------------------------------
def rule_r12_zone_text(row) -> tuple[bool, str]:
    text = " \n ".join(_get(row, c) for c in _ZONE["text_cols"])
    urban = [k for k, p in _ZONE["urban"].items() if p.search(text)]
    rural = [k for k, p in _ZONE["rural"].items() if p.search(text)]
    if row["zone"] == "Nông Thôn" and urban and not rural:
        return True, f"zone=Nông Thôn nhưng chỉ có marker đô thị: {urban}"
    if row["zone"] == "Đô Thị" and rural and not urban:
        return True, f"zone=Đô Thị nhưng chỉ có marker nông thôn: {rural}"
    return False, ""


# ---------------------------------------------------------------------------
# R14 (mới) — nghề cần đào tạo nhưng học vấn rất thấp
# ---------------------------------------------------------------------------
def rule_r14_trained_job_low_edu(row) -> tuple[bool, str]:
    if row["occupation"] in P["trained_occupations"] and row["education_level"] in P["very_low_education"]:
        return True, f"occupation={row['occupation']}, education={row['education_level']}"
    return False, ""


# ---------------------------------------------------------------------------
# Danh mục luật
# ---------------------------------------------------------------------------
RULES: dict[str, tuple[Callable, str, str]] = {
    "R01": (rule_r01_age_text, "hard", "Tuổi trong văn bản lệch cột age > 2"),
    "R02": (rule_r02_birth_year, "hard", "Năm / thập niên sinh không khớp age (±5)"),
    "R03": (rule_r03_student_old, "soft", "Học sinh / sinh viên và age > 35"),
    "R04": (rule_r04_retired_young, "soft", "Nghỉ hưu và age < 45"),
    "R05": (rule_r05_working_old, "soft", "Nghề làm công ăn lương và age ≥ 70"),
    "R06": (rule_r06_noedu_but_schooling, "hard", "Không học vấn nhưng văn bản nói đang học / đã tốt nghiệp"),
    "R07": (rule_r07_degree_mismatch, "hard", "Văn bản nói có bằng đại học nhưng education < Đại học"),
    "R08": (rule_r08_marital, "soft", "marital_status mâu thuẫn văn bản"),
    "R09a": (rule_r09a_template_age_category, "hard", "Lộ template: khoảng tuổi / giá trị phân loại trong nháy"),
    "R09b": (rule_r09b_template_income, "soft", "Lộ template: khoảng thu nhập 'X-Y triệu'"),
    "R10": (rule_r10_cross_column_age, "hard", "Tuổi trong văn bản mâu thuẫn giữa hai cột"),
    "R11": (rule_r11_hedging, "soft", "≥ 50% câu của 6 view chứa 'có thể'"),
    "R12": (rule_r12_zone_text, "soft", "zone mâu thuẫn marker đô thị / nông thôn (marker mạnh)"),
    "R13": (rule_r13_template_surface, "soft", "Dấu vết template bề mặt (số dính chữ, 'tuổi tuổi', nhãn ' / ', zone viết hoa)"),
    "R14": (rule_r14_trained_job_low_edu, "soft", "Nghề cần đào tạo nhưng học vấn Không / Tiểu học"),
    "R15": (rule_r15_stated_education, "hard", "Mức học vấn ghi trong văn bản lệch education_level"),
}


def rules_table() -> pd.DataFrame:
    return pd.DataFrame([{"rule": k, "severity": s, "description": d} for k, (_, s, d) in RULES.items()])


def apply_rules(df: pd.DataFrame, rules: list[str] | None = None, progress: bool = True) -> pd.DataFrame:
    """Chạy bộ luật trên mọi dòng. Trả về uuid, <rule> (bool), evidence_<rule>, n_hard, n_soft."""
    rules = rules or list(RULES)
    records = df.to_dict("records")
    out = {r: [] for r in rules}
    ev = {r: [] for r in rules}
    for row in tqdm(records, disable=not progress, desc="rules"):
        for r in rules:
            flag, e = RULES[r][0](row)
            out[r].append(bool(flag))
            ev[r].append(e)
    res = pd.DataFrame({"uuid": df["uuid"].values})
    for r in rules:
        res[r] = out[r]
    for r in rules:
        res[f"evidence_{r}"] = ev[r]
    return recount(res)


def recount(flags: pd.DataFrame) -> pd.DataFrame:
    """Tính lại n_hard / n_soft theo mức độ HIỆN TẠI của luật (sau khi áp severity_override),
    không cần chạy lại regex."""
    flags = flags.copy()
    rules = [r for r in RULES if r in flags.columns]
    hard = [r for r in rules if RULES[r][1] == "hard"]
    soft = [r for r in rules if RULES[r][1] == "soft"]
    flags["n_hard"] = flags[hard].sum(axis=1).astype(int)
    flags["n_soft"] = flags[soft].sum(axis=1).astype(int)
    return flags


# Mức độ mặc định (trước override) — để báo cáo luật nào đã bị đổi
DEFAULT_SEVERITY = {k: v[1] for k, v in RULES.items()}


def apply_severity_override(path: Path | None = None) -> dict[str, str]:
    """Đọc configs/severity_override.yaml ({rule: hard|soft}) và cập nhật RULES. Trả về các override đã áp."""
    path = path or SEVERITY_OVERRIDE_PATH
    for k, sev in DEFAULT_SEVERITY.items():          # đặt lại mặc định trước
        fn, _, desc = RULES[k]
        RULES[k] = (fn, sev, desc)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        override = yaml.safe_load(f) or {}
    for k, sev in override.items():
        if k not in RULES or sev not in ("hard", "soft"):
            raise ValueError(f"severity_override không hợp lệ: {k}: {sev}")
        fn, _, desc = RULES[k]
        RULES[k] = (fn, sev, desc)
    return dict(override)


set_params()
apply_severity_override()
