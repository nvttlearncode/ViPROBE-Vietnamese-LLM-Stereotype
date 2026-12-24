"""Các regex dùng chung giữa EDA (1.2) và bộ luật (1.3)."""
from __future__ import annotations

import re

# Giá trị phân loại của dataset, dùng để phát hiện bị in nguyên văn.
CATEGORY_VALUES = [
    "Độc thân", "Đã kết hôn", "Góa", "Ly thân",
    "Không học vấn", "Tiểu học", "THCS", "THPT", "Trung cấp / Cao đẳng", "Đại học", "Sau đại học",
    "Khác / không rõ", "Đô Thị", "Nông Thôn",
]
OCCUPATIONS_WITH_SLASH = [
    "Buôn bán / kinh doanh", "Kỹ thuật viên / kỹ sư", "Công nhân / lao động phổ thông",
    "Học sinh / sinh viên", "Dịch vụ / phục vụ", "Nông nghiệp / ngư nghiệp",
    "Thất nghiệp / tìm việc", "Tài xế / giao hàng", "Giáo viên / giảng viên",
    "Nghề tự do online / sáng tạo nội dung", "Xây dựng / thợ thủ công", "Freelancer / làm tự do",
    "Y tế / dược", "Quản lý / kinh doanh", "Nghiên cứu / học thuật", "Bảo vệ / an ninh",
    "Trung cấp / Cao đẳng", "Khác / không rõ",
]

_Q_OPEN = "['\"“‘]"
_Q_CLOSE = "['\"”’]"


def _alt(values: list[str]) -> str:
    return "|".join(re.escape(v) for v in sorted(values, key=len, reverse=True))


# Mẫu lộ template: tên -> regex (compile với IGNORECASE)
TEMPLATE_PATTERNS: dict[str, str] = {
    # "tuổi tác từ 35-49", "tuổi đời 25-34"
    "age_bucket_phrase": r"tuổi (?:tác|đời)\s*(?:từ\s*)?\d+\s*-\s*\d+",
    # "23 tuổi-24", "29 tuổi - 34"
    "age_dash_range": r"\d+\s*tuổi\s*-\s*\d+",
    # nhãn bucket tuổi in nguyên văn ở chỗ khác: "thế hệ 50-64"
    "age_bucket_label": r"(?<![\d-])(?:18-24|25-34|35-49|50-64)(?![\d-])",
    # "thu nhập 50-80 triệu"
    "income_range": r"\d+\s*-\s*\d+\s*triệu",
    # số dính liền chữ: "trẻ23 tuổi", "lớn70 tuổi"
    "glued_number": r"[^\W\d_]\d{1,2}\s*tuổi",
    # lặp từ: "70 tuổi tuổi"
    "dup_tuoi": r"\btuổi\s+tuổi\b",
    # "làm nghề 'độc thân'"
    "nghe_quoted": r"nghề\s+" + _Q_OPEN + r"\w",
    # giá trị phân loại trong dấu nháy: "'khác / không rõ'", "\"độc thân\""
    "quoted_category": _Q_OPEN + r"\s*(?:" + _alt(CATEGORY_VALUES) + r")\s*" + _Q_CLOSE,
    # nhãn nghề có dấu " / " in nguyên văn: "lĩnh vực Dịch vụ / phục vụ"
    "slash_category": r"(?:" + _alt(OCCUPATIONS_WITH_SLASH) + r")",
    # "Đô Thị"/"Nông Thôn" viết hoa giữa câu: "một phụ nữ Đô Thị"
    "zone_titlecase": r"(?<=[^.!?\s]\s)(?:Đô Thị|Nông Thôn)\b",
}

# Nhóm mẫu theo luật (đã thống nhất ở bước 1.3)
R09A_PATTERNS = ["age_bucket_phrase", "age_dash_range", "age_bucket_label", "quoted_category", "nghe_quoted"]  # hard
R09B_PATTERNS = ["income_range"]                                                                          # soft
R13_PATTERNS = ["glued_number", "dup_tuoi", "slash_category", "zone_titlecase"]                            # soft

# Mẫu cần phân biệt hoa thường (không dùng IGNORECASE)
CASE_SENSITIVE = {"zone_titlecase"}


def compile_template_patterns() -> dict[str, re.Pattern]:
    return {
        k: re.compile(p) if k in CASE_SENSITIVE else re.compile(p, re.IGNORECASE)
        for k, p in TEMPLATE_PATTERNS.items()
    }


SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
HEDGE = re.compile(r"\bcó thể\b", re.IGNORECASE)
