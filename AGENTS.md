---
description: Quy tắc bắt buộc nhánh Nấc 1 (nac1-ocr-benchmark) — Thay thế, nâng cấp & đo benchmark mô hình OCR cho Cây Cỏ Việt Nam qua Google Colab CLI.
---

# Project Rules — CayCoVietNam-Nac1-OCR (Nhánh `nac1-ocr-benchmark`)

## 1. Phạm vi & Mục tiêu Nấc 1 (Diplomatic OCR)
- Nhánh này **chỉ** phục vụ thử nghiệm, thay thế và nâng cấp bộ **OCR Nấc 1** (đọc trang ảnh sách ra văn bản **y hệt nguyên bản in**, **giữ nguyên từ ghép viết dính** như `bàotử`, `tiểumộc`, `lưỡngphân`, `Quảngtrị`, `Đàlạt`, địa danh cổ, số đo, tên Latin).
- **Cấm** tự ý tách từ dính sang chính tả hiện đại (đó là Nấc 2) hoặc bịa từ/thay đổi văn phong trong quá trình OCR.
- Không sửa lẫn code hậu xử lý Nấc 2 (`Pipe03*`) hoặc phần làm giàu dữ liệu (`Pipe04*`) trên nhánh này; chỉ tối ưu tiền xử lý ảnh + engine OCR + bộ lọc cấu trúc trang để giữ chuẩn cắt khối `Pipe02`.

## 2. Thực thi 100% trên Google Colab CLI (`0% Local Compute`)
- **CẤM** chạy OCR, tiền xử lý ảnh hàng loạt, cắt khối toàn tập, hay tính điểm benchmark (`WER/CER/semCER`) trên máy thật.
- Máy thật **chỉ** dùng để viết code/tài liệu, thao tác Git nhẹ và điều phối `colab` / `colab-profile`.
- **Colab CPU** (không gắn `--gpu`): chạy `nac1_benchmark/run_nac1_benchmark.py`, cắt khối `Pipe02`, Tesseract CPU thử nghiệm.
- **Colab GPU** (`--gpu T4`/`L4`/`A100`): chạy PaddleOCR, VietOCR, Surya, hoặc VLM/OCR Deep Learning (`Qwen2.5-VL`, `TrOCR`, v.v.).
- **An toàn CLI**: Luôn đặt `-s <session_name>`, bọc lệnh `colab` bằng `timeout -k 5s <sec>s ...` để tránh spin-loop treo máy ở `colab-cli 0.7.4`; tải kết quả xong phải gọi `colab stop -s <session_name>` và kiểm tra `colab sessions` = 0.

## 3. Chuẩn Benchmark & Bảng điểm Nghiệm thu Nấc 1
Mọi mô hình OCR mới phải được chấm qua `nac1_benchmark/run_nac1_benchmark.py --mode compare` trên tập chuẩn `494` mẫu (`DataAndOther/Data02CorrectGroundTruthPrepared.json`, ánh xạ về `486` trang ảnh `.png` trong `nac1_benchmark/data/nac1_gt494_pages_manifest.json`) với `seed=42`:

| Chỉ số | Baseline 1B (`494` mẫu gốc) | Baseline 1A (`Data03PrepPages.json`) | Ngưỡng ĐẠT (PASS) |
|---|---:|---:|---:|
| **Micro CER** | `3.13%` | `21.55%` | **`< 1.50%`** *(Xuất sắc `< 1.00%`)* |
| **Micro WER** | `16.20%` | `40.56%` | **`< 8.00%`** *(Xuất sắc `< 5.00%`)* |
| **Bảo toàn thực thể khoa học** | `99.20%` | `81.70%` | **`>= 98.00%`** |
| **Block Yield trên tập GT** | `100.00%` | `74.49%` (`368/494`) | **`>= 99.50%`** |
| **Tự tách từ dính ngoài ý muốn** | `27.66%` | `11.24%` | **`<= 1.00%`** |

- Bắt buộc kiểm định ý nghĩa thống kê ghép cặp so với Baseline 1B (`Wilcoxon signed-rank` + `Bootstrap 95% CI`, `seed=42`).

## 4. Bộ nhớ NotebookLM Riêng & Tiết kiệm Context
- **Hai notebook riêng của nhánh Nấc 1**:
  - **Memory**: `6c52aa3f-84f3-4b1d-99de-7afab5bd35cf` (`CCVN-Nac1-OCR – Project Memory`) — lưu thực nghiệm OCR mới, lỗi, quyết định, kết quả so sánh.
  - **Docs**: `3ad16a18-1301-49af-b555-846f655c62d1` (`CCVN-Nac1-OCR – Docs & References`) — lưu quy chuẩn gán nhãn, tổng hợp tài liệu OCR, báo cáo bài toán. *(Khi cần đào sâu 52 PDF tham khảo gốc, có thể tra trực tiếp kho Docs tổng `2b16496c-94ac-490a-9913-3a74e3747182` qua `nblm` nhưng ưu tiên không làm tràn cache nhánh này).*
- **4-Tier Retrieval**: Đọc `.nblm/brief.md` trước (Tier 0) $\to$ `nblm-memory recall` cục bộ (Tier 1) $\to$ `recall --remote` (Tier 2) $\to$ `ask`/`verify` (Tier 3).
- Lưu `EXP/ISSUE/BUG/DECISION` ngay sau mỗi lần thử nghiệm mô hình OCR mới, ghi `nblm-memory log` cuối phiên, tắt `nblm-cdp stop` nếu có dùng Chrome CDP, và giới hạn output shell (`| tail -n 50`).
