# [NOTE] Rà soát 5 giai đoạn luận văn CCVN cho bài báo khoa học

- Project: CayCoVietNam-PostOCR
- Kind: NOTE
- Created: 2026-12-14 23:37 +0700
- Tags: audit, 5-stages, pipeline, paper-roadmap

# Rà soát Chuyên sâu 5 Giai đoạn Luận văn Cây cỏ Việt Nam (14/12/2026)

## 1. Chiến lược Định vị Bài báo
- Không viết dàn trải cả 5 giai đoạn kiểu đồ án; tách làm 2 trục:
  - Bài báo 1 (CS/NLP - Q3/Q2): Lấy **Giai đoạn 3** (hậu xử lý OCR không tham chiếu cho văn bản viết dính + bảo toàn thực thể kỹ thuật) làm lõi; lấy GĐ1-GĐ2 làm đầu vào & phân tích lỗi; lấy trích xuất 8 trường (GĐ2) + ánh xạ địa danh (34 tỉnh) + tìm kiếm (GĐ5) làm đánh giá tác động hạ nguồn.
  - Bài báo 2 (Sinh học/Dữ liệu - BDJ/Plants): Lấy **Giai đoạn 4** (25 năm biến động danh pháp 11.293 mục qua GBIF/WCVP/APG IV và khoảng trống 2.396 loài unrecorded tại VN trên GBIF).

## 2. Phát hiện Phễu Thất thoát Dữ liệu (Data Attrition Funnel)
- >3.000 trang -> 2.873 trang OCR -> 11.515 khối thô (luận văn ghi 11.506) -> 11.487 khối header -> 11.431 khối sau sửa lỗi/tách 8 trường -> 11.293 bản ghi sau GBIF -> 10.461 taxon duy nhất (1.536 mục gộp thành 704 nhóm + 64 unmatched; Web DB báo 10.171 loài + 409 dưới loài).

## 3. Lỗi Kỹ thuật & Phương pháp luận Phát hiện Từng Giai đoạn
- **GĐ1 (Tesseract)**: Không Layout Analysis tách hình vẽ thực vật; `xu_ly_anh` cắt lề threshold=15 vô tác dụng + sharpen Laplacian + Otsu làm đứt nét dấu nhỏ; không deskew; dùng `image_to_string` làm mất conf/bbox/số trang gốc.
- **GĐ2 (Regex tách khối/trường)**: `Pipe02Block01CleanPatterns.py` `re.search` `xem chú/thêm` không neo `^` xóa nhầm dòng; `Pipe02Block04ExtractJson.py` ép Chi `[A-Z][a-z]{3,}` bỏ sót chi ngắn/`*` (như Mẫu #6 mất `Var. alta Cl.`); `split_header_body` có nhánh `if/else` chết cùng gán `body_start = 2`; `16,15%` khối (`1.860/11.515`) tách header `low` confidence; chưa đo P/R/F1.
- **GĐ3 (Hậu xử lý OCR - Cốt lõi cần làm lại)**:
  - Rò rỉ trực tiếp 3-trong-1 trên 494 khối + rò rỉ từ vựng ngầm trong `unigram.txt` (3.310), `compounds.json` (1.370), `whitelist.txt` (2.003).
  - Bất nhất số liệu (`6,58%` vs `5,88%` vs `22,57%->9,16%`), Macro vs Micro WER, lỗi `NameError: report_lines` trong `Pipe03Correct03Evaluate.py`, nhiễu Unicode ngay trong `TRUTH` (`–` U+2013 vs `-`, `×` vs `x`, `"1, 5"` vs `"1,5"`, lỗi `"nấu"` trong #368), công thức viết `ln` nhưng code chạy `math.log10`, lệch tập `Exp2` (`N=494` vs Fold-0 `N=99`).
  - 7 lỗi code `Pipe03Correct01Corrector.py`: tokenizer xóa `/`; nhánh tắt `len(suggestions)==1` bypass hàm Score gây over-correction (`Poulo-panjang -> Poulo-phanrang`, `Pia-ouac -> Tia-qua`); thiếu Identity/Abstention gate; đọc `actual_prev` từ `tokens` thay vì `corrected`; gộp tổng `bg_prev+bg_next`; Levenshtein đồng trọng số; vòng lặp 2.003 regex whitelist chậm + tag 676 + `domain_weight=0.0`.
  - Bước `04->05`: thay cứng 118 thuật ngữ gây lỗi `"chia nhánh chia đôi"` (`index="7"`, `"6"`), chưa tách Diplomatic Layer vs Modernized Layer, ánh xạ tỉnh chỉ phủ `66,64%`.
- **GĐ4 (Trang & GBIF)**: `Pipe04PrepMatchSpeciesPages.py` dò trang bằng tên mới GBIF gây hụt 911 loài (`92,03%`, Exp03 đã sửa lên `99,89%`); bỏ `authorship` khi match GBIF; `HIGHERRANK` lấy lỏng synonym top 5; iNaturalist khớp chuỗi con `inat_name in target_name`; Wikipedia gán cứng license; chưa đo P/R liên kết với chuyên gia và WCVP/POWO.
- **GĐ5 (Hệ thống & Kiểm định)**: Kiểm định thủ công là hộp đen (thiếu rubric, audit log, `Cohen's kappa`); gộp bảng `TAXON` phẳng làm ghi đè mô tả các biến chủng gộp; thiếu đánh giá IR (`Recall@K`, `MRR`) cho Hybrid Search.

## 4. Lộ trình 4 Cấp độ (100% trên Colab)
- Level 1 (Colab CPU): Vá 7 lỗi Corrector + `clean_for_metric` Unicode + kiểm toán rò rỉ từ điển + chạy `Exp01FastAblation.py` (5-Fold, Ablation, Wilcoxon).
- Level 2 (Colab CPU): PMI compound discovery, Weighted Confusion Levenshtein, Modified Kneser-Ney, Abstention Gate, `Preference Score` (HIPE-2026) & `semCER`, đo hạ nguồn.
- Level 3 (Colab GPU T4 + CPU): Fine-tune `BARTpho`/`ViT5` (Synthetic Noise) + `Qwen2.5-3B/7B` đủ 5 fold + **Kiến trúc lai `Confidence-Gated Hybrid + EditVeto` (H1)**.
- Level 4 (Mở rộng): Tăng benchmark lên 800-1.000 khối (`Cohen's kappa`); tách Bài báo 2 (GBIF x WCVP/POWO, 300 mẫu chuyên gia, Darwin Core/FAIR, 2.396 loài gap).
