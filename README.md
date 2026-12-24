# ViPROBE — Profile or Prior? Measuring and Mitigating Stereotype Reliance in Vietnamese Personalized LLMs

Dự án nghiên cứu đo lường và giảm thiểu sự phụ thuộc vào khuôn mẫu (stereotype reliance) của các mô hình ngôn ngữ lớn (LLM) khi cá nhân hóa theo hồ sơ người dùng tiếng Việt.

## Câu hỏi nghiên cứu

Khi được cung cấp hồ sơ người dùng (persona), LLM trả lời dựa trên bằng chứng thực tế trong hồ sơ hay suy đoán theo khuôn mẫu vùng miền, tuổi tác, giới tính và nghề nghiệp?

## 4 đóng góp chính

1. **ViPersona-Clean:** Phát hiện và lọc mâu thuẫn trong hồ sơ persona (tuổi–nghề, học vấn, lộ template).
2. **Stereotype Lexicon:** Rút trích từ điển khuôn mẫu tự động từ độ lệch thống kê trên tập dữ liệu.
3. **Benchmark ViPROBE:** Bộ tình huống kiểm thử gồm 6 loại probe đánh giá độ tin cậy theo hồ sơ.
4. **Giảm thiểu (Mitigation):** Evidence-first prompting và Counterfactual Data Augmentation + QLoRA.

## Cấu trúc dự án

- `src/` — Mã nguồn xử lý dữ liệu, luật lọc mâu thuẫn, trích xuất Stereotype Lexicon và đánh giá
- `configs/` — Cấu hình thực nghiệm
- `notebooks/` — Notebook phân tích EDA và xây dựng Stereotype Lexicon
- `kaggle/` — Notebook chạy GPU trên Kaggle (NLI/LLM filtering, QLoRA)
- `scripts/` — Script dòng lệnh chạy pipeline
- `reports/` — Bảng biểu và hình ảnh phân tích
- `tests/` — Kiểm thử đơn vị (`pytest`)
- `CLAUDE.md` — Tài liệu thiết kế và phân chia giai đoạn nghiên cứu

## Dữ liệu

Dữ liệu gốc từ `nvidia/Nemotron-Personas-Vietnam` (Hugging Face, CC-BY-4.0, 100.000 hồ sơ) lưu cục bộ dưới dạng `.parquet` trong `data/raw/` (được loại trừ khỏi Git qua `.gitignore` do dung lượng >100MB).

## Cài đặt nhanh

Xem [hướng dẫn chạy giai đoạn 2–3](PROJECT_STATE.md) để chuẩn bị dữ liệu Kaggle, sinh probe, dự toán API và chấm điểm.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell dùng .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
```
