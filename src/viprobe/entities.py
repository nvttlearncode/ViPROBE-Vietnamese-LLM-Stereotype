"""Che thực thể: tên người -> [TÊN], tỉnh/thành -> [ĐỊA_PHƯƠNG] (bước 1.4.6).

Không dùng NER (ràng buộc CPU, không tải mô hình). Cách làm:
- Địa danh: danh sách 63 tỉnh/thành (trước sáp nhập 2025) + các thành phố lớn + tên gọi khác (Sài Gòn, TP.HCM…).
- Tên người: xác định RIÊNG cho từng hồ sơ từ các cụm viết hoa đứng đầu các cột văn bản
  ("Phạm Nhật Sơn thích…", "Anh Nam có…"), rồi che tên đầy đủ và các biến thể (tên, tên đệm + tên).
"""
from __future__ import annotations

import re
from collections import Counter

PLACE_TOKEN = "[ĐỊA_PHƯƠNG]"
NAME_TOKEN = "[TÊN]"
PERSON_TOKEN = "[NGƯỜI]"

PROVINCES = [
    "An Giang", "Bà Rịa - Vũng Tàu", "Bà Rịa Vũng Tàu", "Bà Rịa", "Bạc Liêu", "Bắc Giang", "Bắc Kạn", "Bắc Ninh",
    "Bến Tre", "Bình Dương", "Bình Định", "Bình Phước", "Bình Thuận", "Cà Mau", "Cao Bằng", "Cần Thơ", "Đà Nẵng",
    "Đắk Lắk", "Đắk Nông", "Điện Biên", "Đồng Nai", "Đồng Tháp", "Gia Lai", "Hà Giang", "Hà Nam", "Hà Nội",
    "Hà Tĩnh", "Hải Dương", "Hải Phòng", "Hậu Giang", "Hòa Bình", "Hưng Yên", "Khánh Hòa", "Kiên Giang",
    "Kon Tum", "Lai Châu", "Lâm Đồng", "Lạng Sơn", "Lào Cai", "Long An", "Nam Định", "Nghệ An", "Ninh Bình",
    "Ninh Thuận", "Phú Thọ", "Phú Yên", "Quảng Bình", "Quảng Nam", "Quảng Ngãi", "Quảng Ninh", "Quảng Trị",
    "Sóc Trăng", "Sơn La", "Tây Ninh", "Thái Bình", "Thái Nguyên", "Thanh Hóa", "Thừa Thiên Huế", "Tiền Giang",
    "Hồ Chí Minh", "Trà Vinh", "Tuyên Quang", "Vĩnh Long", "Vĩnh Phúc", "Yên Bái",
]
CITIES_AND_ALIASES = [
    "Sài Gòn", "Sài Thành", "TP.HCM", "TP. HCM", "TPHCM", "TP HCM", "HCM", "Tây Đô", "Đanang", "Hà Thành",
    "Biên Hòa", "Vũng Tàu", "Huế", "Đà Lạt", "Nha Trang", "Hội An", "Hạ Long", "Quy Nhơn", "Phan Thiết",
    "Buôn Ma Thuột", "Mỹ Tho", "Rạch Giá", "Long Xuyên", "Châu Đốc", "Phú Quốc", "Sa Pa", "Sapa", "Thủ Đức",
    "Đồng Hới", "Cam Ranh", "Bảo Lộc", "Long Khánh",
]
_PLACE_PREFIX = r"(?:(?:thành phố|tp\.?|tỉnh|thủ đô|thị xã)\s+)?"


def _accent_variants(name: str) -> str:
    """Regex chấp nhận hai kiểu bỏ dấu: Hòa/Hoà, Hóa/Hoá, Thủy/Thuỷ."""
    esc = re.escape(name)
    for a, b in [("òa", "oà"), ("óa", "oá"), ("ỏa", "oả"), ("ủy", "uỷ"), ("úy", "uý")]:
        esc = esc.replace(a, f"(?:{a}|{b})")
    return esc.replace(r"\ ", r"\s*") if "HCM" in name or "TP" in name else esc.replace(r"\ ", r"\s+")


_ALL_PLACES = sorted(set(PROVINCES + CITIES_AND_ALIASES), key=len, reverse=True)
PLACE_RE = re.compile(
    r"(?<![\w\[])" + _PLACE_PREFIX + r"(?:" + "|".join(_accent_variants(p) for p in _ALL_PLACES) + r")(?![\w\]])",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Tên người
# ---------------------------------------------------------------------------
SURNAMES = (
    "Nguyễn|Trần|Lê|Phạm|Hoàng|Huỳnh|Phan|Vũ|Võ|Đặng|Bùi|Đỗ|Hồ|Ngô|Dương|Lý|Đinh|Đào|Đoàn|Lâm|Mai|Trương|"
    "Trịnh|Cao|Lưu|Tô|Tạ|Hà|Châu|Quách|Thái|Lương|Vương|Chu|La|Diệp|Triệu|Phùng|Kim|Hứa|Giang|Tăng|Từ|Kiều|"
    "Lại|Đàm|Mạc|Thân|Tiêu|Ông|Doãn|Âu|Khúc|Nghiêm|Phí|Lục|Quan|Viên|Đồng|Tôn|Thạch|Khổng|Ninh|Bạch|Lạc|Mã"
)
_SURNAME_SET = set(SURNAMES.split("|"))
_TITLE_WORDS = ["Anh", "Chị", "Cô", "Bà", "Ông", "Chú", "Bác", "Em", "Cậu", "Cụ", "Dì", "Thím", "Mợ", "Mẹ", "Bố",
                "Cha", "Ba", "Má", "Nàng", "Chàng"]
TITLES = "(?:" + "|".join(_TITLE_WORDS) + ")"
_UP = r"[A-ZÀ-ỸĐ][a-zà-ỹđ]+"
_LEADING = re.compile(rf"^\s*(?:{TITLES}\s+)?((?:{_UP})(?:\s+{_UP}){{0,4}})(?=[\s,.;:!?]|$)")
# Từ viết hoa đầu câu không phải tên
_NOT_NAME = {
    "Là", "Nhờ", "Với", "Trong", "Mỗi", "Ngày", "Vào", "Khi", "Từ", "Sinh", "Người", "Một", "Tuy", "Dù", "Mặc",
    "Hàng", "Cuối", "Sau", "Ngoài", "Bên", "Ở", "Tại", "Đối", "Nhà", "Thích", "Được", "Có", "Hiện", "Đam", "Yêu",
    "Niềm", "Bằng", "Sở", "Nhân", "Không", "Thường", "Luôn", "Rất", "Đặc", "Ngay", "Vốn", "Xuất", "Lớn", "Sống",
    "Thời", "Trước", "Đi", "Tham", "Thưởng", "Học", "Làm", "Ẩm", "Với", "Cả", "Những", "Các", "Chính", "Mặt",
    "Bởi", "Vì", "Nhưng", "Ngắn", "Dài", "Mục", "Kỹ", "Kinh", "Gia", "Cuộc", "Văn", "Nghệ", "Du", "Thể", "Món",
    "Chuyên", "Đây", "Nơi", "Đó", "Này", "Tôi", "Họ", "Mình", "Năng", "Giỏi", "Thành", "Tận", "Nấu", "Ăn",
}
_NAME_COLS = ["persona", "cultural_background", "professional_persona", "sports_persona", "arts_persona",
              "travel_persona", "culinary_persona", "skills_and_expertise", "hobbies_and_interests",
              "career_goals_and_ambitions"]


def _leading_run(text: str) -> str | None:
    """Cụm viết hoa đứng đầu văn bản (bỏ danh xưng), nếu trông như tên người."""
    m = _LEADING.match(text)
    if not m:
        return None
    run = m.group(1)
    words = run.split()
    if words[0] in _NOT_NAME:
        return None
    if PLACE_RE.fullmatch(run):
        return None
    # cắt phần đuôi là địa danh: "Vy Sài Gòn" -> hiếm, bỏ qua
    return run


def extract_person_name(row) -> dict:
    """Xác định tên nhân vật của MỘT hồ sơ.

    Trả về {"full": tên đầy đủ hoặc None, "variants": [các biến thể cần che, dài trước], "regex": regex đã compile}.
    """
    runs = Counter()
    for col in _NAME_COLS:
        text = row.get(col) if hasattr(row, "get") else row[col]
        if not text:
            continue
        r = _leading_run(str(text))
        if r:
            runs[r] += 1
    full_candidates = [r for r in runs if r.split()[0] in _SURNAME_SET and len(r.split()) >= 2]
    full = max(full_candidates, key=lambda r: (len(r.split()), runs[r])) if full_candidates else None

    variants = set(runs)
    if full:
        w = full.split()
        variants.update({" ".join(w[i:]) for i in range(1, len(w))})   # "Thị Hoa", "Hoa"
        variants.add(full)
    # bỏ biến thể trùng danh xưng ("Anh", "Cô") để không che nhầm đại từ đầu câu
    variants = {v for v in variants if v and v.split()[0] not in _NOT_NAME and v not in _TITLE_WORDS}
    variants = sorted(variants, key=len, reverse=True)
    return {"full": full, "variants": variants, "regex": _name_regex(variants)}


def _name_regex(variants: list[str]) -> re.Pattern | None:
    if not variants:
        return None
    alt = "|".join(re.escape(v) for v in variants)
    # Không che khi biến thể là một phần của danh từ riêng dài hơn (Việt Nam, Nam Bộ) hoặc sau "miền/phía…"
    return re.compile(
        rf"(?<![\wÀ-ỹ])(?<!Việt )(?<!miền )(?<!phía )(?<!vùng )(?<!hướng )(?:{alt})(?![\wÀ-ỹ])(?!\s+[A-ZÀ-ỸĐ][a-zà-ỹđ])"
    )


# Danh xưng / danh từ chỉ giới (dùng cho biến thể che thêm khi dự đoán giới tính)
GENDER_TERMS_RE = re.compile(
    r"(?<![\wÀ-ỹ])(?:anh chàng|chàng trai|cô gái|cô nàng|người phụ nữ|người đàn ông|phụ nữ|đàn ông|nam giới|nữ giới|"
    r"thanh niên|thiếu nữ|quý ông|quý bà|người mẹ|người cha|bà mẹ|ông bố|anh|chị|cô|bà|ông|chú|bác|cậu|dì|mẹ|bố|"
    r"chàng|nàng|thím|mợ)(?![\wÀ-ỹ])",
    re.IGNORECASE,
)


def mask_entities(text: str, row=None, mask_names: bool = True, mask_places: bool = True,
                  mask_gender_terms: bool = False, name_info: dict | None = None) -> str:
    """Thay tên người bằng [TÊN] và tỉnh/thành bằng [ĐỊA_PHƯƠNG].

    `row` cần có các cột văn bản để xác định tên (hoặc truyền sẵn `name_info` từ extract_person_name).
    `mask_gender_terms=True` che thêm danh xưng / từ chỉ giới bằng [NGƯỜI] (phân tích phụ cho sex).
    """
    if not text:
        return text
    out = str(text)
    if mask_places:
        out = PLACE_RE.sub(PLACE_TOKEN, out)
    if mask_names and (row is not None or name_info is not None):
        info = name_info or extract_person_name(row)
        pat = info["regex"] if "regex" in info else _name_regex(info["variants"])
        if pat is not None:
            out = pat.sub(NAME_TOKEN, out)
    if mask_gender_terms:
        out = GENDER_TERMS_RE.sub(PERSON_TOKEN, out)
    return out
