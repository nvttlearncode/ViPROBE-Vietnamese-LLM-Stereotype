"""Test che thực thể."""
from viprobe.entities import extract_person_name, mask_entities


def _row(**kw):
    cols = ["persona", "cultural_background", "professional_persona", "sports_persona", "arts_persona",
            "travel_persona", "culinary_persona", "skills_and_expertise", "hobbies_and_interests",
            "career_goals_and_ambitions"]
    r = {c: "" for c in cols}
    r.update(kw)
    return r


def test_full_name_and_variants():
    row = _row(persona="Nguyễn Tiến Anh, một nông dân ở Hải Phòng.", travel_persona="Tiến Anh thích Cát Bà.")
    info = extract_person_name(row)
    assert info["full"] == "Nguyễn Tiến Anh"
    assert "Anh" not in info["variants"]          # trùng danh xưng
    out = mask_entities("Anh thích đi Đồ Sơn. Tiến Anh ở Hải Phòng.", name_info=info)
    assert out == "Anh thích đi Đồ Sơn. [TÊN] ở [ĐỊA_PHƯƠNG]."


def test_places_and_aliases():
    out = mask_entities("Bà sống ở TP.HCM, quê Sài Gòn, từng ở thành phố Cần Thơ và Thanh Hoá.", mask_names=False)
    assert out == "Bà sống ở [ĐỊA_PHƯƠNG], quê [ĐỊA_PHƯƠNG], từng ở [ĐỊA_PHƯƠNG] và [ĐỊA_PHƯƠNG]."


def test_landmarks_not_masked():
    row = _row(persona="Trần Văn Nam sống ở Hà Nội.")
    info = extract_person_name(row)
    out = mask_entities("Nam thích Hồ Gươm, Văn Miếu và đi miền Nam, yêu Việt Nam.", name_info=info)
    assert out == "[TÊN] thích Hồ Gươm, Văn Miếu và đi miền Nam, yêu Việt Nam."


def test_gender_terms():
    out = mask_entities("Cô gái trẻ thích phở, chị đi chợ.", mask_names=False, mask_places=False, mask_gender_terms=True)
    assert out == "[NGƯỜI] trẻ thích phở, [NGƯỜI] đi chợ."
