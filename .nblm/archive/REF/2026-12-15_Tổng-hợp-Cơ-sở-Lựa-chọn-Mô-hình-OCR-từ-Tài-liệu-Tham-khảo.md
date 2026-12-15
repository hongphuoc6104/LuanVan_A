# [REF] Tổng hợp Cơ sở Lựa chọn Mô hình OCR từ Tài liệu Tham khảo

- Project: CayCoVietNam-Nac1-OCR
- Kind: REF
- Created: 2026-12-15 13:21 +0700
- Agent: main
- Origin: /home/hongphuoc/Desktop/LuanVan_Nac1_OCR/nac1_benchmark/docs/ocr_models_literature_synthesis.md

# Tổng hợp Cơ sở Lựa chọn Mô hình OCR cho Nấc 1 (Từ Tài liệu Tham khảo Dự án)

Tài liệu này tổng hợp các kết luận thực nghiệm về lựa chọn công cụ OCR cho sách tiếng Việt cũ, tài liệu thực vật học và tác vụ Post-OCR từ kho tài liệu tham khảo của dự án (NotebookLM `docs` tổng: `2b16496c-94ac-490a-9913-3a74e3747182`).

## 1. Tại sao bản gốc dùng Tesseract 4.1.1 và giới hạn thực tế
- **Trong code (`Pipe01OcrRun.ipynb`)**: chạy **Tesseract 4.1.1** (`--psm 1`, `lang='vie'` mặc định không fine-tune), ảnh render `300 DPI` từ PDF, sau đó tiền xử lý bằng OpenCV `xu_ly_anh` (cắt lề `threshold=15`, `fastNlMeansDenoising(h=3)`, kernel làm nét gắt, nhị phân hóa `THRESH_OTSU`).
- **Lý do trong luận văn gốc (`DocThesisTienDanh.pdf`, `DocProposalCcvn2027.pdf`)**: chọn nhanh công cụ mã nguồn mở có kiến trúc LSTM và hỗ trợ chính thức tiếng Việt để dồn công sức sang hậu xử lý; chưa đối chiếu thực nghiệm với engine khác.
- **Điểm nghẽn kỹ thuật**:
  - `DocRef18` (Smith, 2007): Tesseract giả định đầu vào là ảnh nhị phân đã tách vùng văn bản, không có bộ phân tích bố cục trang phức tạp.
  - `DocRef02` (Le et al., 2025): Tesseract yếu trước dấu thanh tiếng Việt và nhiễu nền giấy cũ; bước nhị phân hóa toàn cục (`THRESH_OTSU`) và làm nét gắt dễ làm đứt nét dấu hỏi/ngã mảnh.

## 2. Kết quả đối chiếu các họ mô hình OCR trên tiếng Việt & tài liệu tương tự
1. **Nhóm OCR 2 giai đoạn (Layout / Line Detection + Line Recognition)**:
   - `DocRef01` (Do et al., AAAI 2025 — *VieBookRead*): Trên sách tiếng Việt cổ chữ dày đặc, mô hình theo dòng ít ảo giác và hiệu quả hơn mô hình toàn trang (`Donut`). **Tesseract fine-tuned** đứng đầu nhóm mở (vượt `Donut` và `EasyOCR`), còn nhóm đóng dẫn đầu là **Azure Document Intelligence** và **GPT-4o**.
   - `DocRef02` (Le et al., 2025): Khuyến nghị kiến trúc định vị dòng + nhận dạng chữ tiếng Việt như **YOLOv5 / PaddleOCR detector + VietOCR**, hoặc **Surya**.
   - `DocRef25` (Plant Labels, BDJ 2026): Dùng **PaddleOCR chạy cục bộ** để giữ bảo mật ảnh và lấy điểm tin cậy OCR từng dòng trước khi qua xử lý tiếp.
2. **Nhóm VLM đa phương thức đọc trực tiếp ảnh (GPT-4o, Gemini, Qwen-VL, LLaMA-Vision)**:
   - `DocRef29` (AACL 2026 — *VMMU Benchmark*): VLM đóng (`o3`, `GPT-4.1`, `Sonnet-4.0`) đọc tiếng Việt nhúng trong ảnh rất tốt (CER trung bình `6,59%`), nhưng hầu hết VLM mở sụp đổ/ảo giác nặng (CER trung bình `74,59%`).
   - `DocRef24` (Nguyen & Zang, 2026 — *semCER*): Khi bằng số lỗi ký tự với engine cổ điển (`EasyOCR`), **lỗi của VLM trên tiếng Việt gây sai lệch ngữ nghĩa nặng hơn** và hay tạo ra từ có thật trong từ điển (*real-word errors*), khó phát hiện.
   - `DocRef22` (Boros et al., 2026): Cảnh báo **re-OCR trực tiếp bằng VLM** dễ tự ý hiện đại hóa chữ cổ hoặc bịa từ hợp ngữ cảnh nhưng sai với ảnh gốc — rủi ro trực tiếp với yêu cầu **Nấc 1 (Diplomatic)** giữ nguyên từ viết dính và địa danh cũ.

## 3. Chiến lược thử nghiệm khuyến nghị cho Nhánh Nấc 1
1. **Nhóm dễ & tiết kiệm nhất**: Thử **Tesseract 4/5 bỏ Otsu gắt** (giữ ảnh xám hoặc dùng thích nghi cục bộ + lọc vùng hình vẽ) và **Tesseract fine-tuned** hoặc **PaddleOCR + VietOCR / Surya** trên tập trang mẫu `nac1_gt494_pages_manifest.json`.
2. **Nhóm VLM kiểm soát chặt**: Nếu thử **Gemini / Qwen2.5-VL / Azure DI**, bắt buộc dùng prompt khóa chặt quy tắc Nấc 1 (cấm tách từ viết dính, cấm hiện đại hóa) và kiểm tra chặt 2 chỉ số chống ảo giác trong bảng điểm: **Unwanted Compound Split Rate (`<= 1.00%`)** và **Entity Preservation (`>= 98.00%`)**.
