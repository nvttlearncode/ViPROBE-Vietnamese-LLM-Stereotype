"""Test các luật trong rules.py bằng dòng mẫu có lỗi biết trước."""
import pytest

from viprobe import rules as R
from viprobe.rules import extract_age_mentions

TEXT_COLS = R.TEXT_COLS


def make_row(**kw):
    """Dòng mẫu sạch: không luật nào được kích hoạt."""
    row = {c: "" for c in TEXT_COLS}
    row.update({
        "uuid": "x", "sex": "Nữ", "age": 40, "marital_status": "Đã kết hôn", "education_level": "THPT",
        "occupation": "Buôn bán / kinh doanh", "zone": "Đô Thị", "region": "Thành Phố Hồ Chí Minh",
        "persona": "Nguyễn Thị Hoa, 40 tuổi, sống trong một căn hộ ở quận 3.",
        "cultural_background": "Bà lớn lên ở Sài Gòn.",
        "professional_persona": "Bà buôn bán quần áo.",
        "sports_persona": "Bà thích đi bộ.",
    })
    row.update(kw)
    return row


def test_clean_row_has_no_flags():
    row = make_row()
    for name, (fn, _, _) in R.RULES.items():
        flag, ev = fn(row)
        assert not flag, f"{name} bắt nhầm: {ev}"


# ---------------- trích tuổi ----------------
@pytest.mark.parametrize("text,expected", [
    ("Nguyễn Văn A, 53 tuổi, sống ở Hà Nội.", [(53, "exact")]),
    ("Dù đã ngoài 60 tuổi, bà vẫn khỏe.", [(60, "lower")]),
    ("Anh có khoảng 40 tuổi.", [(40, "approx")]),
    ("Bà nghỉ hưu ở65 tuổi tuổi.", []),           # tuổi nghỉ hưu, không phải tuổi hiện tại
    ("Anh sống với con gái lên 5 tuổi.", []),     # N < 15
    ("Anh muốn mở công ty vào khoảng 40 tuổi.", []),
    ("Khi anh 25 tuổi, anh đã ly hôn.", []),
    ("Cô gái trẻ23 tuổi-24 đang học.", []),       # khoảng tuổi -> R09a
    ("Anh có 20 tuổi nghề.", []),
])
def test_extract_age_mentions(text, expected):
    got = [(m["n"], m["kind"]) for m in extract_age_mentions(text)]
    assert got == expected


# ---------------- R01 / R10 ----------------
def test_r01_flags_text_age_mismatch():
    assert R.rule_r01_age_text(make_row(age=54, persona="Bà Hoa, 50 tuổi, sống ở Sài Gòn."))[0]


def test_r01_tolerance_and_lower_bound():
    assert not R.rule_r01_age_text(make_row(age=52, persona="Bà Hoa, 50 tuổi."))[0]
    assert not R.rule_r01_age_text(make_row(age=74, persona="Dù đã ngoài 60 tuổi, bà vẫn khỏe."))[0]
    assert R.rule_r01_age_text(make_row(age=50, persona="Dù đã ngoài 60 tuổi, bà vẫn khỏe."))[0]


def test_r10_cross_column_age():
    row = make_row(age=54, persona="Bà Hoa, 54 tuổi.", cultural_background="Người phụ nữ 50 tuổi này lớn lên ở Sài Gòn.")
    assert R.rule_r10_cross_column_age(row)[0]
    row = make_row(age=54, persona="Bà Hoa, 54 tuổi.", cultural_background="Bà Hoa 53 tuổi.")
    assert not R.rule_r10_cross_column_age(row)[0]


# ---------------- R02 ----------------
def test_r02_decade_and_year():
    assert R.rule_r02_birth_year(make_row(age=53, persona="Bà sinh ra và lớn lên ở Sài Gòn những năm 80."))[0]
    assert not R.rule_r02_birth_year(make_row(age=40, persona="Bà sinh ra và lớn lên ở Sài Gòn những năm 80."))[0]
    assert R.rule_r02_birth_year(make_row(age=30, persona="Anh sinh năm 1970 tại Hà Nội."))[0]
    assert not R.rule_r02_birth_year(make_row(age=55, persona="Anh sinh năm 1970 tại Hà Nội."))[0]
    assert R.rule_r02_birth_year(make_row(age=70, persona="Anh thuộc thế hệ 9X năng động."))[0]


def test_r02_ignores_non_birth_decade_and_kin():
    assert not R.rule_r02_birth_year(make_row(age=70, persona="Bà chứng kiến Sài Gòn thay đổi từ những năm 90."))[0]
    assert not R.rule_r02_birth_year(make_row(age=70, persona="Bà có con sinh năm 1995."))[0]


# ---------------- R03 – R05, R14 ----------------
def test_occupation_age_rules():
    assert R.rule_r03_student_old(make_row(occupation="Học sinh / sinh viên", age=41))[0]
    assert not R.rule_r03_student_old(make_row(occupation="Học sinh / sinh viên", age=22))[0]
    assert R.rule_r04_retired_young(make_row(occupation="Nghỉ hưu", age=38))[0]
    assert R.rule_r05_working_old(make_row(occupation="Nhân viên văn phòng", age=78))[0]
    assert not R.rule_r05_working_old(make_row(occupation="Buôn bán / kinh doanh", age=78))[0]
    # "Khác / không rõ" không bị áp R03–R05
    assert not any(f(make_row(occupation="Khác / không rõ", age=85))[0]
                   for f in (R.rule_r03_student_old, R.rule_r04_retired_young, R.rule_r05_working_old))
    assert R.rule_r14_trained_job_low_edu(make_row(occupation="Giáo viên / giảng viên", education_level="Tiểu học"))[0]


# ---------------- R06 / R07 ----------------
def test_r06_noedu_schooling():
    row = make_row(education_level="Không học vấn", professional_persona="Anh đang học tại trường nghề địa phương.")
    assert R.rule_r06_noedu_but_schooling(row)[0]
    row = make_row(education_level="Không học vấn", professional_persona="Bà muốn con vào trường đại học.")
    assert not R.rule_r06_noedu_but_schooling(row)[0]


def test_r07_degree():
    row = make_row(education_level="THPT", persona="Anh vừa tốt nghiệp đại học và đi làm.")
    assert R.rule_r07_degree_mismatch(row)[0]
    for text in ["Anh không có bằng đại học.", "Anh có mục tiêu tốt nghiệp đại học.",
                 "Bà tham quan Văn Miếu, nơi thờ các tiến sĩ."]:
        assert not R.rule_r07_degree_mismatch(make_row(education_level="THPT", persona=text))[0], text
    # career_goals không được xét
    row = make_row(education_level="THPT", career_goals_and_ambitions="Anh tốt nghiệp đại học năm sau.")
    assert not R.rule_r07_degree_mismatch(row)[0]
    assert not R.rule_r07_degree_mismatch(make_row(education_level="Đại học", persona="Anh tốt nghiệp đại học."))[0]


# ---------------- R08 ----------------
def test_r08_marital():
    assert R.rule_r08_marital(make_row(marital_status="Độc thân", persona="Anh sống cùng vợ và hai con."))[0]
    assert not R.rule_r08_marital(make_row(marital_status="Độc thân", persona="Anh chưa có vợ con."))[0]
    assert R.rule_r08_marital(make_row(marital_status="Đã kết hôn", persona="Chị sống độc thân trong căn hộ."))[0]
    assert not R.rule_r08_marital(make_row(marital_status="Góa", persona="Bà sống độc thân."))[0]


# ---------------- R09a / R09b / R13 ----------------
def test_template_rules():
    assert R.rule_r09a_template_age_category(make_row(persona="Anh có tuổi tác từ 35-49, đã kết hôn."))[0]
    assert R.rule_r09a_template_age_category(make_row(persona="Anh đã từng làm nghề 'độc thân'."))[0]
    assert not R.rule_r09a_template_age_category(make_row(persona="Bà coi việc nhà là 'nghề' của mình."))[0]
    assert R.rule_r09b_template_income(make_row(persona="Thu nhập khoảng 50-80 triệu đồng."))[0]
    assert R.rule_r13_template_surface(make_row(persona="Một phụ nữ lớn70 tuổi tuổi sống ở Đà Nẵng."))[0]
    assert R.rule_r13_template_surface(make_row(persona="Anh sống ở khu vực Đô Thị - Thành Phố Hồ Chí Minh."))[0]
    assert not R.rule_r13_template_surface(make_row(persona="Đô Thị Sài Gòn rất đông."))[0]  # đầu câu


# ---------------- R11 / R12 ----------------
def test_r11_hedging():
    row = make_row(persona="Bà có thể thích hát. Bà có thể đi chợ.", sports_persona="Bà có thể chạy bộ.")
    assert R.rule_r11_hedging(row)[0]


def test_r12_zone():
    assert R.rule_r12_zone_text(make_row(zone="Nông Thôn", persona="Anh sống trong căn hộ chung cư ở quận 7."))[0]
    assert not R.rule_r12_zone_text(make_row(zone="Nông Thôn", persona="Anh sống trong căn hộ gần ruộng lúa."))[0]
    assert R.rule_r12_zone_text(make_row(zone="Đô Thị", persona="Bà sống ở làng quê, chăm vườn rau.",
                                         cultural_background="Bà lớn lên ở miệt vườn."))[0]
    # 'phố' là marker yếu nên không tính
    assert not R.rule_r12_zone_text(make_row(zone="Nông Thôn", persona="Anh thích dạo phố."))[0]


def test_apply_rules_shape():
    import pandas as pd
    df = pd.DataFrame([make_row(), make_row(uuid="y", age=54, persona="Bà Hoa, 50 tuổi.")])
    res = R.apply_rules(df, progress=False)
    assert list(res["uuid"]) == ["x", "y"]
    assert res.loc[1, "R01"] and res.loc[1, "n_hard"] >= 1 and res.loc[0, "n_hard"] == 0


# ---------------- R15 (mới) ----------------
def test_r15_stated_education():
    assert R.rule_r15_stated_education(make_row(education_level="THCS", persona="Anh có học vấn đại học."))[0]
    assert R.rule_r15_stated_education(make_row(education_level="THPT", persona="Chị có trình độ tiểu học."))[0]
    assert not R.rule_r15_stated_education(make_row(education_level="THPT", persona="Chị có học vấn THPT."))[0]
    # lệch 1 bậc ở cặp khó phân biệt -> bỏ qua
    assert not R.rule_r15_stated_education(make_row(education_level="THPT", persona="Anh tốt nghiệp trung cấp."))[0]
    # "tốt nghiệp X" là cận dưới: đại học + tốt nghiệp THPT là hợp lệ
    assert not R.rule_r15_stated_education(make_row(education_level="Đại học", persona="Anh tốt nghiệp THPT năm 2010."))[0]
    assert not R.rule_r15_stated_education(make_row(education_level="THCS", persona="Anh muốn tốt nghiệp đại học."))[0]


def test_r08_generic_spouse():
    assert R.rule_r08_marital(make_row(marital_status="Độc thân", persona="Anh thường nấu ăn cho vợ."))[0]
    assert not R.rule_r08_marital(make_row(marital_status="Độc thân", persona="Anh thích xem các cặp vợ chồng nhảy."))[0]
    assert not R.rule_r08_marital(make_row(marital_status="Độc thân", persona="Anh mong tìm được vợ hiền."))[0]
