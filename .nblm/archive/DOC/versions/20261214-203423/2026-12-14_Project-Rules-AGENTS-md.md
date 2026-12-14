Source: bf9d05a5-ad90-43f1-8f74-40d7a3773656
Title: [DOC] Project Rules (AGENTS.md)
Characters: 5,687

Content:
[DOC] Project Rules (AGENTS.md)
Project: CayCoVietNam-PostOCR
Kind: DOC
Created: 2026-12-14 20:14 +0700
Tags: rules
Origin: /home/hongphuoc/Desktop/luận văn /AGENTS.md

--------------------------------------------------------------------------------

description: Quy tắc bắt buộc của dự án nghiên cứu & viết bài báo khoa học từ bộ
sách Cây Cỏ Việt Nam — thực thi toàn bộ tác vụ tính toán qua Google Colab CLI.
Project Rules — Dự án Bài báo Khoa học "Cây Cỏ Việt Nam"
1. Nguyên tắc Thực thi Tính toán (BẮT BUỘC 100% TRÊN COLAB CLI)
TUYỆT ĐỐI KHÔNG
 chạy các tác vụ xử lý dữ liệu, huấn luyện, suy luận (inference), đánh giá mô 
hình (CER/WER, GridSearch, K-Fold, Ablation, Regex batch, API crawling...) trên 
phần cứng máy thật (local CPU/GPU/RAM).
Máy thật 
chỉ
 dùng để:
Soạn thảo mã nguồn/script (
.py
, 
.ipynb
), tài liệu, báo cáo, bản thảo bài báo.
Thao tác Git nhẹ và gọi lệnh điều phối 
colab
 / 
colab-profile
 (
upload
, 
exec
, 
run
, 
download
, 
sessions
, 
status
, 
stop
).
Mọi tác vụ tính toán phải đẩy lên VM của Google Colab thông qua 
colab
 hoặc 
colab-profile <alias> ...
.
2. Lựa chọn Phần cứng Colab theo Tác vụ (CPU vs GPU)
Dùng Colab CPU
 (
colab-profile <alias> new -s <name>
 hoặc 
colab-profile <alias> run -s <name> <script.py>
, 
không
 gắn cờ 
--gpu
) cho:
Xử lý văn bản thống kê, SymSpell + N-gram, K-Fold Cross-Validation, GridSearch, 
Ablation Study.
Phân tách khối văn bản (Regex / Aho-Corasick), khớp trang sách (
match_species_to_pages
), thống kê dịch chuyển danh pháp GBIF / phân bố địa lý.
Tiết kiệm hạn ngạch GPU và Compute Units cho tài khoản.
Dùng Colab GPU
 (
--gpu T4
, hoặc 
L4
/
A100
 nếu cần và tài khoản hỗ trợ) 
chỉ khi
:
Chạy Baselines / Fine-tuning các mô hình Deep Learning & Transformer tiếng Việt 
(
BARTpho
, 
ByT5
, 
PhoBERT
, 
Qwen
, 
VietOCR
, 
PaddleOCR
, 
Surya OCR
...).
Nếu gặp lỗi hết quota GPU trên một profile (
400
 / quota exhausted), chuyển sang profile Colab khác qua 
colab-profile <alias>
 hoặc thông báo ngay cho người dùng.
3. Quản

... (3,687 more chars, use -o to save full content)

