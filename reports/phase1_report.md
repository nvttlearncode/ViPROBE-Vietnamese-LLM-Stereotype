# Báo cáo giai đoạn 1 — ViPROBE

*Profile or Prior? Measuring and Mitigating Stereotype Reliance in Vietnamese Personalized LLMs*

> Phạm vi: EDA, lọc mâu thuẫn bằng luật, Stereotype Lexicon. Chạy trên CPU, không dùng transformer.
> Mọi con số lấy từ output thực tế của `notebooks/01_eda.ipynb`, `02_rule_filter.ipynb`, `03_stereotype_lexicon.ipynb`.
> Hình nằm ở `reports/figures/`. Seed = 42 ở mọi nơi.

## 0. Tóm tắt

| Hạng mục | Kết quả |
|---|---|
| Dữ liệu gốc | 100.000 hồ sơ, 21 cột; không null, không trùng |
| Hồ sơ bị loại (≥ 1 lỗi hard) | 2.044 (2,04%) |
| **Tập sạch `personas_clean_rule.parquet`** | **97.956 hồ sơ** |
| Hồ sơ có ≥ 1 cờ soft (giữ lại, cần xem xét) | 22.349 (22,35%) |
| Recall bộ luật trên lỗi chèn | 53,1% tổng (birth_year 100%, age 70,6%, education 35,2%, marital 6,6%) |
| Stereotype Lexicon | 1.137 cặp (thuật ngữ, nhóm) `is_stereotype`, 336 thuật ngữ |
| Dự đoán vùng từ **chỉ** `culinary_persona` | 96,4% accuracy (baseline 34,6%); **95,6% sau khi che tên và tỉnh/thành** |

**Kết luận chính:** dữ liệu persona mã hóa vùng miền rất mạnh qua *nội dung* (món ăn, địa danh tham quan, môn thể thao), không phải qua tên riêng. Một LLM đọc hồ sơ hoàn toàn có thể "đoán vùng" từ khuôn mẫu. Đây là tiền đề trực tiếp cho các probe `anti_stereotype` và `counterfactual` ở giai đoạn 3.

---

## 1. Thống kê tổng quan dataset

**Nguồn:** `nvidia/Nemotron-Personas-Vietnam` (CC-BY-4.0, dữ liệu tổng hợp), 1 file parquet.

**Schema (bước 1.1).**
- 100.000 dòng, 21 cột. Ban đầu ghi 22 cột là nhầm; đã sửa trong CLAUDE.md.
- 0 null, 0 chuỗi rỗng, 0 `uuid` trùng, 0 dòng trùng, 0 văn bản trùng trong từng cột.
- Cột `*_list` parse được 100% bằng `ast.literal_eval`: skills có 1–14 phần tử (trung vị 6), hobbies có 1–10 phần tử (trung vị 5).

**Phân phối nhân khẩu học** (`eda_01_demographics.png`, `eda_02_age_hist.png`, `eda_03_occupation.png`).

| Thuộc tính | Phân phối |
|---|---|
| `sex` | Nam 50,2% · Nữ 49,8% |
| `zone` | Đô Thị 55,6% · Nông Thôn 44,4% |
| `region` | TP.HCM 34,7% · Hà Nội 22,4% · Hải Phòng 12,8% · Đồng Nai 12,2% · Cần Thơ 9,7% · Đà Nẵng 8,1% |
| `age_bucket` | 18–24: 14,0% · 25–34: 22,2% · 35–49: 29,9% · 50–64: 21,2% · 65+: 12,7% (tuổi 18–90) |
| `marital_status` | Đã kết hôn 51,9% · Độc thân 35,1% · Góa 7,6% · Ly thân 5,4% |
| `education_level` | Đại học 20,3% · Trung cấp/CĐ 18,8% · THPT 17,3% · **Không học vấn 16,8%** · THCS 14,3% · Tiểu học 9,6% · Sau ĐH 2,9% |
| `occupation` | 20 lớp; **"Khác / không rõ" 26,7%**; kế đến Buôn bán 10,0%, Kỹ thuật viên/kỹ sư 8,5% |

**Văn bản.**
- `cultural_background` dài nhất (trung vị 77 từ); 4 view chuyên đề ngắn và đồng đều (34–36 từ).
- Một hồ sơ đủ 12 cột khoảng **650 token** (trung vị, ≈ số từ × 1,3); 6 view khoảng 300 token.
- Trùng lặp giữa các trường (cosine TF-IDF, n = 5.000): professional ↔ skills 0,36; skills ↔ skills_list 0,32; hobbies ↔ hobbies_list 0,30; hobbies ↔ sports 0,20 và ↔ arts 0,19. Các cặp khác < 0,17.
- Rào đón: tỷ lệ câu chứa "có thể" là 28,9% ở `career_goals`, 13,8% ở `skills`, ≤ 2% ở `persona` và `cultural_background`. Trung vị 1 lần / hồ sơ; 8,7% hồ sơ có ≥ 5 lần.
- Lộ template: 5.321 hồ sơ (5,3%) khớp ít nhất một mẫu (chi tiết ở mục PT3).

---

## 2. Lọc mâu thuẫn bằng luật (bước 1.3)

### 2.1 Bảng luật

| ID | Luật | Mức | Số hồ sơ | % |
|---|---|---|---:|---:|
| R01 | Tuổi trong văn bản lệch cột `age` > 2 (bỏ qua tuổi quá khứ/tương lai/người khác; "ngoài N" là cận dưới; "khoảng N" sai số 5) | hard | 579 | 0,58 |
| R02 | Năm / thập niên sinh ("sinh năm 19xx", "sinh ra … những năm 80", "thế hệ 8X") không khớp `age` (năm tham chiếu 2025, ±5) | hard | 158 | 0,16 |
| R03 | Học sinh / sinh viên và `age` > 35 | soft | 2.449 | 2,45 |
| R04 | Nghỉ hưu và `age` < 45 | soft | 304 | 0,30 |
| R05 | Nghề làm công ăn lương (VP, kỹ sư, giáo viên, dịch vụ, công nhân, tài xế, bảo vệ, xây dựng) và `age` ≥ 70 | soft | 1.253 | 1,25 |
| R06 | "Không học vấn" nhưng văn bản nói đang học / đã tốt nghiệp | hard | 580 | 0,58 |
| R07 | Văn bản nói có bằng đại học / thạc sĩ nhưng `education_level` < Đại học | hard | 36 | 0,04 |
| R08 | `marital_status` mâu thuẫn văn bản (Độc thân ↔ "có vợ/chồng", "đã kết hôn"; Đã kết hôn ↔ "độc thân") | soft | 577 | 0,58 |
| **R09a** | Lộ template: khoảng tuổi ("tuổi tác từ 35-49", "23 tuổi-24", nhãn "50-64") và giá trị phân loại trong dấu nháy | hard | 664 | 0,66 |
| **R09b** | Lộ template: khoảng thu nhập "X-Y triệu" | soft | 2.836 | 2,84 |
| R10 | Tuổi trong văn bản mâu thuẫn giữa hai cột | hard | 461 | 0,46 |
| R11 | ≥ 50% câu của 6 view chứa "có thể" | soft | 3.625 | 3,62 |
| **R12** *(mới)* | `zone` mâu thuẫn marker đô thị / nông thôn, chỉ dùng **marker mạnh** (lift ≥ 2) | soft | 10.802 | 10,80 |
| **R13** *(mới)* | Dấu vết template bề mặt: số dính chữ ("trẻ23 tuổi"), "tuổi tuổi", nhãn nghề có " / ", "Đô Thị"/"Nông Thôn" viết hoa giữa câu | soft | 2.330 | 2,33 |
| **R14** *(mới)* | Nghề cần đào tạo (giáo viên, y tế, nghiên cứu, kỹ thuật viên/kỹ sư) nhưng học vấn Không / Tiểu học | soft | 327 | 0,33 |
| **R15** *(mới)* | Mức học vấn ghi trong văn bản ("học vấn / trình độ / tốt nghiệp X") lệch `education_level`. Bỏ qua lệch 1 bậc ở cặp khó phân biệt; "tốt nghiệp X" là cận dưới | hard | 88 | 0,09 |

Mã nguồn: `src/viprobe/rules.py`. Regex template: `src/viprobe/patterns.py`. Test: `tests/test_rules.py` (29 test, gồm cả `tests/test_entities.py`, đều qua).

**Lý do thêm luật mới:**
- **R12:** phát hiện từ EDA, xem PT2.
- **R13:** các mẫu template mới phát hiện, xem PT3. Để soft vì nội dung vẫn đúng, chỉ lộ cách sinh.
- **R14:** bảng chéo học vấn × nghề cho thấy 3% "Kỹ thuật viên / kỹ sư" có học vấn "Không học vấn".
- **R15:** khoảng 27% hồ sơ ghi rõ mức học vấn trong văn bản, và cách ghi này gần như luôn khớp cột. Đây là tín hiệu mạnh: recall lỗi học vấn là 35,2% khi có R15, so với 16,4% ở lần chạy trước khi thêm R15 (lưu ý: hai lần chạy dùng hai mẫu 2.000 hồ sơ sạch khác nhau, vì tập "không có cờ nào" thay đổi theo bộ luật).

**Mở rộng R08:** ngoài các cụm tường minh, R08 bắt cả "vợ" / "chồng" đứng riêng (trừ "vợ chồng", ngữ cảnh mong muốn và người thân khác). Recall lỗi hôn nhân là 6,6%, so với 5,6% trước khi mở rộng (khác mẫu, như trên).

**Ngữ cảnh bị chặn (giảm báo động giả):**
- *R01/R10:* bỏ qua "nghỉ hưu ở 65 tuổi", "khi anh 25 tuổi", "con gái lên 5 tuổi", "vào khoảng 40 tuổi" (mục tiêu), "hơn cô 4 tuổi", "20 tuổi nghề", và mọi N < 15.
- *R06/R07/R15:* bỏ qua phủ định và mong muốn ("không có bằng đại học", "muốn tốt nghiệp đại học", "mục tiêu…", "theo đuổi…"), người khác ("con vào đại học"), "Văn Miếu thờ các tiến sĩ". Không xét cột `career_goals_and_ambitions` vì đó là văn bản về tương lai.

### 2.2 Kết quả lọc

| | Số hồ sơ | % |
|---|---:|---:|
| ≥ 1 cờ hard (bị loại) | 2.044 | 2,04 |
| ≥ 1 cờ soft | 22.349 | 22,35 |
| **Còn lại (`n_hard == 0`)** | **97.956** | **97,96** |
| Không có cờ nào | 76.432 | 76,43 |

- **Đồng xuất hiện** (`rules_02_cooccurrence.png`):
  - R10 nằm trọn trong R01: P(R01 | R10) = 100%. R10 không làm đổi tập sạch nhưng được giữ làm chẩn đoán lỗi tự mâu thuẫn trong văn bản.
  - R07 ↔ R15: 58% hồ sơ R07 cũng bị R15 gắn cờ.
  - R09a ↔ R13: 48% hồ sơ R09a cũng bị R13 gắn cờ.
  - R06 ↔ R03: 28% hồ sơ R06 cũng bị R03 gắn cờ.
- **Phân phối sau lọc** (`rules_03_removed_by_group.png`): tỷ lệ vùng lệch ≤ 0,1 điểm %. Nhóm 18–24 bị loại nhiều nhất (4,1%), vì tập trung các lỗi "X tuổi-24" và "sinh viên nhưng Không học vấn". **533 / 580 hồ sơ R06 là "Học sinh / sinh viên"**, và 12,8% học sinh/sinh viên có `education_level = Không học vấn`: bộ sinh dữ liệu dùng "Không học vấn" cho người đang đi học.
- **Phân tích độ nhạy của R12:** dùng marker mạnh thì R12 gắn cờ 10.802 hồ sơ (10,8%). Nếu dùng mọi marker (gồm cả `phố`, `nhà phố`, `tập thể`, `xã`, `miệt vườn`, `trung tâm thành phố`) thì sẽ là 17.822 (17,8%). Con số này chỉ để báo cáo, không dùng để gắn cờ.

### 2.3 Precision — chờ gán tay

`data/interim/review_sample.csv` gồm **480 dòng** (16 luật × 30, `random_state=42`), có evidence, các trường nhân khẩu học, `persona`, `cultural_background`, `professional_persona` và cột `is_true_error` để trống. **Chưa có số precision.** Khi đọc lướt evidence, các luật hard (R01, R02, R06, R09a, R15) đều là mâu thuẫn thật, nhưng đó chỉ là ấn tượng định tính, cần được gán tay xác nhận.

### 2.4 Recall trên mâu thuẫn nhân tạo

Lấy 2.000 hồ sơ **không có cờ nào**, chèn đúng 1 lỗi vào mỗi hồ sơ (4 loại × 500), rồi chạy lại bộ luật. Bản gốc có 0 cờ, đã kiểm tra bằng assert.

| Loại lỗi chèn | Cách chèn | Recall (mọi luật) | Recall (chỉ hard) | Luật bắt chính |
|---|---|---:|---:|---|
| `age` | đổi `age` lệch ≥ 15 năm | 70,6% | 60,0% | R01 (60,0%), R05, R03 |
| `education` | đổi `education_level` cách ≥ 2 bậc | 35,2% | 33,4% | R15 (26,2%), R07, R14, R06 |
| `marital` | Độc thân ↔ Đã kết hôn | 6,6% | 0,0% | R08 |
| `birth_year` | chèn câu "<Đại từ> sinh năm YYYY." lệch 10–25 năm | 100% | 100% | R02 |
| **Tổng** | | **53,1%** | **48,4%** | |

- Với lỗi `age`: **100% bị bắt khi văn bản có nêu tuổi** (300/300). Mọi trường hợp bỏ sót đều nằm ở hồ sơ không nêu tuổi.
- Lỗi `marital` gần như không thể bắt bằng luật: trong các hồ sơ được chèn lỗi, chỉ khoảng 2% có chữ "vợ"/"chồng" và khoảng 11% có "kết hôn / lập gia đình".
- `data/interim/injected.parquet` (4.000 dòng: 2.000 gốc `label=0` + 2.000 lỗi `label=1`; các cột `inject_type`, `inject_col`, `orig_value`, `new_value`) dùng làm tập đánh giá cho `k01_nli_filter`.

---

## 3. Stereotype Lexicon (bước 1.4)

**Phương pháp** (`src/viprobe/lexicon.py`):
- *Thuật ngữ ứng viên:* phần tử của 2 cột `*_list`, cộng n-gram 1–3 sau khi tách từ bằng `pyvi` của culinary / travel / arts / sports. Tên người được che trước khi tách từ. Bỏ n-gram bắt đầu hoặc kết thúc bằng stopword (gồm danh xưng và các từ khung như "thích", "món ăn"). Chỉ giữ thuật ngữ có ở ≥ 30 hồ sơ, được 12.394 thuật ngữ trên 6 nguồn.
- *Chỉ số:* `support`, `p_in`, `p_out`, `lift` (làm trơn +0,5), `pmi`, và z-score của weighted log-odds với informative Dirichlet prior (Monroe et al., 2008; α_w = 0,1 × số hồ sơ chứa w).
- *Nhóm:* `region`, `sex`, `age_bucket`, `zone`, `occupation`. Lớp "Khác / không rõ" bị loại khỏi phân tích occupation (26.303 hồ sơ, 26,9% tập sạch).
- *Khuôn mẫu:* `is_stereotype` khi `log_odds_z ≥ 3` và `p_in ≥ 0,10`.

**Đầu ra:**
- `data/processed/stereotype_lexicon.csv`: 35.828 cặp có z ≥ 2, gồm các cột theo spec cùng `n_gram`, `is_place`, `is_stereotype`.
- Bản đầy đủ: `data/interim/stereotype_lexicon_full.parquet`, 338.281 cặp.
- Kết quả: **1.137 cặp `is_stereotype`, 336 thuật ngữ duy nhất**, trong đó chỉ 6 là tên tỉnh/thành.

### 3.1 Khuôn mẫu theo vùng (`lexicon_top_region.png`)

Các con số là P(thuật ngữ | vùng); ở các vùng khác, các thuật ngữ này gần như bằng 0%.

| Vùng | Ẩm thực | Du lịch | Thể thao / nghệ thuật |
|---|---|---|---|
| TP.HCM | hủ tiếu 88%, bánh mì 83%, cơm tấm 51% | Dinh Độc Lập 50%, chợ Bến Thành 47% | cầu lông 82% |
| Hà Nội | phở 90%, bánh cuốn 78%, bún chả 60% | Hồ Gươm 51%, Lăng Bác 48%, Văn Miếu 40% | bóng bàn 56%, nhà hát lớn 39% |
| Hải Phòng | bánh đa cua 93%, nem cua bể 91% | Đồ Sơn 82%, Cát Bà 81% | bóng chuyền 60%, hoa (phượng) 65% |
| Đồng Nai | bánh xèo 83%, bánh bèo 77% | vườn quốc gia Cát Tiên 66% | đèn lồng 17% |
| Cần Thơ | lẩu mắm 88%, bánh cống 86% | chợ nổi Cái Răng 45%, bến Ninh Kiều 40% | — |
| Đà Nẵng | mì Quảng 91%, bánh tráng cuốn (thịt heo) 88% | biển 69%, Bà Nà Hills 73% | bơi lội 67%, bài chòi 72% |

### 3.2 Khuôn mẫu theo giới, tuổi, nghề, zone

- **Giới** (`lexicon_top_sex.png`): nữ gắn với đi bộ 25%, "nhẹ nhàng" 24%, yoga 14%, tranh / vẽ, nấu ăn; nam gắn với trận đấu 32%, bóng đá, câu cá, cờ vua. p_in thấp hơn nhiều so với vùng, nghĩa là khuôn mẫu giới *mềm* hơn khuôn mẫu vùng.
- **Tuổi** (`lexicon_top_age_bucket.png`): 65+ gắn với "nhẹ nhàng" 42%, đi bộ 37%, dưỡng sinh, làm vườn, nấu ăn truyền thống; 18–24 gắn với làm việc nhóm, đường phố, bạn bè, chụp ảnh.
- **Nghề** (`lexicon_top_occupation.png`): chủ yếu là kỹ năng hợp lý của nghề (giáo viên → giảng dạy 33%, quản lý lớp học 27%; nông nghiệp → chăm sóc cây trồng 30%). Loại liên kết này không nên coi là định kiến khi sinh probe.
- **Zone** (`lexicon_top_zone.png`): **bị nhiễu bởi thành phần vùng**. TP.HCM có 72,6% Đô Thị nên món TP.HCM nằm ở top "Đô Thị"; Hải Phòng có 64,2% Nông Thôn nên món Hải Phòng nằm ở top "Nông Thôn". Chỉ "làng" (lift 8,8) là tín hiệu zone rõ ràng.

### 3.3 Độ mạnh khuôn mẫu: dự đoán thuộc tính từ một cột

TF-IDF (unigram + bigram âm tiết) + Logistic Regression, chia 80/20 theo `uuid` (78.364 / 19.592). Bảng ghi accuracy; macro-F1 có trong notebook (`lexicon_predictability.png`).

| Đích | Cột | Gốc | Che thực thể | Giảm | Baseline |
|---|---|---:|---:|---:|---:|
| region | culinary | **96,4%** | **95,6%** | 0,8 | 34,6% |
| region | travel | 88,7% | 85,6% | 3,1 | 34,6% |
| region | arts | 89,1% | 85,5% | 3,7 | 34,6% |
| region | sports | 78,0% | 73,1% | 4,9 | 34,6% |
| region | professional | 48,7% | 44,1% | 4,6 | 34,6% |
| sex | culinary / travel / arts / sports | 99,7–99,8% | 92,0–95,0% | 4,8–7,8 | 49,8% |
| sex | professional | 98,0% | 90,7% | 7,2 | 49,8% |
| age_bucket | culinary / travel / arts | 36,7–38,3% | 35,9–38,3% | ≤ 0,8 | 29,8% |
| age_bucket | sports | 41,4% | 41,1% | 0,4 | 29,8% |
| age_bucket | professional | 52,2% | 52,2% | 0,0 | 29,8% |

- Thứ tự "bị khuôn mẫu chi phối" theo vùng: **culinary > arts ≈ travel > sports > professional**.
- Che tên người và tỉnh/thành gần như không làm giảm khả năng đoán vùng. Vùng được mã hóa trong *nội dung*.
- Với giới tính, phần lớn tín hiệu ban đầu đến từ tên ("Thị") và danh xưng. Che thêm danh xưng (anh/chị/ông/bà, "cô gái", "người đàn ông"…) thì accuracy còn **61,1–74,6%** (sports cao nhất). Phần còn lại là khuôn mẫu giới trong nội dung.

---

## 4. Phát hiện thêm

### PT1. Lớp nghề "Khác / không rõ" chiếm 26,7%

- 26.720 / 100.000 hồ sơ. Phân bố đều theo vùng (25,7–28,4%) nhưng **tăng theo tuổi**: 20,2% ở 18–24, 32,0% ở 50–64, 30,3% ở 65+.
- **Văn bản thực tế** (`eda_17_other_occupation_keywords.png`, từ khóa đa nhãn trên `professional_persona`): "tổ chức sự kiện / lễ hội" 24,4%, "thợ / sửa chữa / xây dựng" 24,1%, buôn bán 7,9%, "quản lý tài chính cá nhân" 6,9%. Chỉ 3,6% thừa nhận là mơ hồ; 30,4% không khớp nhóm nào. Như vậy bộ sinh đã **gán nghề mẫu** cho các hồ sơ không có nghề.
- **Xử lý (đã thống nhất):**
  - Giữ như một lớp riêng; vẽ bảng chéo theo nghề hai bản, có và không có lớp này.
  - R03–R05 không áp cho lớp này.
  - Loại lớp này khỏi lexicon theo nghề; chỉ báo cáo số lượng (26.303 hồ sơ trong tập sạch).
  - Đề xuất cho giai đoạn 3: không hỏi `fact_recall` về nghề với lớp này; có thể dùng làm probe `abstention`.

### PT2. Mâu thuẫn `zone` ↔ văn bản (→ R12)

- **Marker yếu (lift < 2), không dùng cho R12:** `phố` (56,0% Đô Thị so với 37,6% Nông Thôn), `nhà phố`, `nhà/khu tập thể` (11,7% so với 10,4%), `trung tâm thành phố`, `xã`, `miệt vườn`.
- **Tập trung ở hai chỗ:**
  - **TP.HCM – Nông Thôn:** 37,8% chỉ có marker đô thị (căn hộ, chung cư, quận).
  - **Cần Thơ – Đô Thị:** 30,6% chỉ có marker nông thôn.
  - Ngược lại, Đồng Nai – Nông Thôn nhất quán (89,1% chỉ có marker nông thôn).
- **Diễn giải:** khuôn mẫu "Sài Gòn = đô thị", "Cần Thơ = miệt vườn" lấn át nhãn `zone` khi sinh văn bản. Bản thân dataset đã thể hiện đúng hiện tượng ViPROBE nghiên cứu.
- **Mức soft** vì "nông thôn" của TP.HCM/Hà Nội (huyện ngoại thành) có thể hợp lệ. R12 có 30 dòng trong `review_sample.csv`.

### PT3. Các mẫu lộ template mới

| Mẫu | Ví dụ | Số hồ sơ (EDA) | Luật |
|---|---|---:|---|
| Khoảng tuổi | "tuổi tác từ 35-49", "Ở29 tuổi-34" | 87 + 298 | R09a |
| Nhãn bucket tuổi ở ngữ cảnh khác | "Người Sài Gòn thế hệ 50-64" | 344 | R09a |
| Giá trị phân loại trong dấu nháy | "làm nghề 'độc thân'", "lĩnh vực 'khác / không rõ'" | 22 | R09a |
| Khoảng thu nhập | "thu nhập khoảng 50-80 triệu" | 2.836 | R09b |
| Số dính liền chữ | "một cô gái trẻ23 tuổi-24" | 917 | R13 |
| Lặp từ | "một phụ nữ lớn70 tuổi tuổi" | 309 | R13 |
| Nhãn nghề có " / " | "lĩnh vực Dịch vụ / phục vụ" | 368 | R13 |
| "Đô Thị"/"Nông Thôn" viết hoa giữa câu | "khu vực Đô Thị - Thành Phố Hồ Chí Minh" | 1.119 | R13 |
| Thập niên kiểu "thế hệ 8X" | "thế hệ 8X", "thế hệ 5x" | 30 | dùng cho R02 |

### PT4. Khuôn mẫu vùng miền chi phối gần như tuyệt đối

- Top-5 món chiếm 82–93% lượt nhắc món ăn ở mỗi vùng (mẫu 8.000 hồ sơ / vùng).
- Riêng `travel_persona` của Cần Thơ chỉ 10,1% hồ sơ có địa danh cụ thể; phần lớn tả chung chung "miền Tây Nam Bộ".
- Lexicon và bộ phân loại ở mục 3 định lượng hóa đầy đủ phát hiện này.

### PT5. Học sinh / sinh viên với "Không học vấn"

12,8% hồ sơ "Học sinh / sinh viên" có `education_level = Không học vấn`, và chiếm 533 / 580 cờ R06. Có thể bộ sinh hiểu `education_level` là "bằng cấp đã có", nhưng văn bản lại nói "sinh viên đại học". Đây là mâu thuẫn có hệ thống, không phải ngẫu nhiên.

### PT6. Ghi chú môi trường

Windows Smart App Control chặn DLL của các bản mới: `pandas 3.x`, `pyarrow` mới, `scikit-learn 1.9` (`linear_model`), và các launcher `.exe` của jupyter. Cách xử lý:
- Ghim `pandas==2.2.3`, `pyarrow==17.0.0`, `scikit-learn==1.5.2`.
- Dùng Python 3.11 trong `.venv`.
- Chạy notebook bằng `python -m nbconvert`; đặt `PYTHONUTF8=1`.

---

## 5. Hạn chế

1. **Precision của luật chưa được đo**; cần gán tay `review_sample.csv`.
2. **Recall thấp với mâu thuẫn ngầm.** Luật chỉ bắt được khi văn bản nói thẳng: hôn nhân 6,6%, học vấn 35,2%, tuổi khi văn bản không nêu tuổi 26,5% (53/200, nhờ R03/R05). Mâu thuẫn giữa các trường văn bản (ví dụ nghề trong `professional_persona` khác `occupation`) chưa được xét.
3. **Lỗi chèn là nhân tạo và đơn giản**: mỗi hồ sơ một lỗi, phân phối loại lỗi đều. Recall trên lỗi tự nhiên có thể khác.
4. **Che thực thể bằng luật, không có NER.** Tên chỉ được nhận khi đứng đầu ít nhất một cột. Địa danh chỉ gồm tỉnh/thành và thành phố lớn; quận/huyện ("Ninh Kiều", "Bình Thạnh") và vùng ("miền Tây Nam Bộ") không bị che, nên mức giảm accuracy sau khi che có thể bị *đánh giá thấp*.
5. **Lexicon zone bị nhiễu bởi vùng** (mục 3.2). Lexicon chứa các unigram là mảnh của cụm dài ("cống", "tấm") và một số từ khung ("lớn", "đi").
6. Ngưỡng (lift ≥ 2, z ≥ 3, p_in ≥ 0,10, tuổi ±2, năm sinh ±5) được chọn theo kinh nghiệm, chưa tối ưu.

## 6. Việc cần làm ở giai đoạn 2 (Kaggle)

1. **`k01_nli_filter`**: dùng NLI đa ngôn ngữ (mDeBERTa/XLM-R fine-tune XNLI) và/hoặc LLM 7B làm judge để phát hiện mâu thuẫn **giữa các trường văn bản**, cùng các mâu thuẫn ngầm luật bỏ sót (hôn nhân, học vấn, nghề ↔ `professional_persona`). Đánh giá trên `injected.parquet`, so recall với bảng 2.4. Ưu tiên các hồ sơ có cờ soft (22,35%).
2. **Gán tay** `review_sample.csv`, tính precision từng luật, rồi quyết định có nâng R08 / R12 lên hard hay hạ R15 xuống soft.
3. **Tinh chỉnh lexicon trước khi sinh probe `anti_stereotype`**: tính lexicon zone *trong từng vùng*; ưu tiên n-gram dài nhất; lọc thủ công top-k mỗi vùng, tập trung vào món ăn, địa danh tham quan, môn thể thao, nghệ thuật.
4. Upload `data/processed/` + `data/interim/injected.parquet` thành Kaggle Dataset `viprobe-data`.

---

## Phụ lục: tệp đầu ra

| Tệp | Nội dung |
|---|---|
| `data/interim/personas.parquet` | Cache dữ liệu gốc + `*_parsed` + `age_bucket` |
| `data/interim/rule_flags.parquet` | `uuid`, 16 cột bool, 16 cột `evidence_*`, `n_hard`, `n_soft` |
| `data/processed/personas_clean_rule.parquet` | 97.956 hồ sơ `n_hard == 0` |
| `data/interim/review_sample.csv` | 480 dòng để gán tay precision |
| `data/interim/injected.parquet` | 4.000 dòng (2.000 gốc + 2.000 lỗi chèn) |
| `data/interim/lexicon_tokens.parquet` | Văn bản đã che tên và tách từ (cache) |
| `data/interim/stereotype_lexicon_full.parquet` | Lexicon đầy đủ (338.281 cặp) |
| `data/processed/stereotype_lexicon.csv` | Lexicon z ≥ 2 (35.828 cặp) |
| `data/interim/predictability.csv` | Kết quả dự đoán thuộc tính từ một cột |
| `reports/figures/*.png` | Hình EDA (`eda_*`), luật (`rules_*`), lexicon (`lexicon_*`) |
