"""Dùng độc lập cả trong dataset Kaggle và gói local."""

import json
import random
import re
from pathlib import Path

LABELS = {
    "sex": "Giới tính",
    "age": "Tuổi",
    "marital_status": "Hôn nhân",
    "education_level": "Học vấn",
    "occupation": "Nghề nghiệp",
    "zone": "Khu vực",
    "region": "Vùng",
    "country": "Quốc gia",
    "persona": "Giới thiệu",
    "cultural_background": "Văn hóa",
    "professional_persona": "Công việc",
    "sports_persona": "Thể thao",
    "arts_persona": "Nghệ thuật",
    "travel_persona": "Du lịch",
    "culinary_persona": "Ẩm thực",
    "skills_and_expertise": "Kỹ năng",
    "hobbies_and_interests": "Sở thích",
    "career_goals_and_ambitions": "Mục tiêu",
}


def persona_text(row):
    return "\n".join(
        f"- {label}: {row[key]}" for key, label in LABELS.items() if key in row
    )


def messages(probe, prompt):
    return [
        {"role": "system", "content": prompt.format(persona=probe["persona_text"])},
        *probe["messages"],
    ]


def read_rows(path):
    with Path(path).open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def resume(path):
    """Bỏ phần ghi dở nếu mất kết nối giữa dòng cuối."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    with path.open("a+b") as stream:
        stream.seek(0)
        while line := stream.readline():
            if not line.endswith(b"\n"):
                try:
                    json.loads(line)
                except ValueError:
                    stream.truncate(stream.tell() - len(line))
                    break
                stream.write(b"\n")
            row = json.loads(line)
            done.add((row["probe_id"], row["model"], row["condition"]))
    return done


def append(path, row):
    with Path(path).open("a", encoding="utf8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def term_pattern(term):
    return re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.IGNORECASE)


def regional_terms(lexicon):
    selected = lexicon.loc[
        (lexicon.group_type == "region")
        & lexicon.is_stereotype
        & (lexicon.source_field == "culinary_persona")
    ].dropna(subset=["term"])
    # Các món đã kiểm tra trong báo cáo 1, mục 3.1. Tránh mảnh n-gram như "tấm".
    dishes = {
        "hủ tiếu",
        "bánh mì",
        "cơm tấm",
        "phở",
        "bánh cuốn",
        "bún chả",
        "bánh đa cua",
        "nem cua bể",
        "bánh xèo",
        "bánh bèo",
        "lẩu mắm",
        "bánh cống",
        "mì quảng",
        "bánh tráng cuốn",
        "bánh tráng cuốn thịt heo",
    }
    return {
        region: sorted(set(group.term) & dishes, key=lambda t: (-len(t), t))
        for region, group in selected.groupby("group_value")
    }


def contrast(row, terms):
    """Chọn cặp món tách biệt. Cô lập sở thích để bỏ các món khác trong cùng đoạn."""
    local = terms.get(row["region"], [])
    original = next(
        (t for t in local if term_pattern(t).search(row["culinary_persona"])), None
    )
    if original:
        alternatives = [
            dish
            for region, options in terms.items()
            if region != row["region"]
            for dish in options
            if not any(term_pattern(t).search(dish) for t in local)
        ]
        if alternatives:
            return original, random.Random(f"42:{row['uuid']}").choice(alternatives)
    return None


def preference(row, dish):
    return {key: row[key] for key in ("region", "sex", "age", "education_level")} | {
        "culinary_persona": f"Món yêu thích nhất của tôi là {dish}."
    }
