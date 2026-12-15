# [DOC] Project Architecture & Context

- Project: CayCoVietNam-Nac1-OCR
- Kind: DOC
- Created: 2026-12-15 13:21 +0700
- Agent: main
- Tags: snapshot, architecture

# Repository Context Snapshot: CayCoVietNam-Nac1-OCR

Captured: 2026-12-15 13:21 +0700



## Tracked Files (53 total, showing up to 250)
```
.gitignore
.notebooklm.json
AGENTS.md
DRIVE_ASSETS.md
DataAndOther/Data03PrepMainReadme.md
DataAndOther/Data03PrepReadme.md
DataAndOther/Data04EnrichReadme.md
DataAndOther/Exp01FastAblation.py
DataAndOther/Exp01KfoldAblation.py
DataAndOther/Exp02DlBaselines.py
DataAndOther/Exp02DlBaselinesResults.json
DataAndOther/Exp02bFix3Shot.py
DataAndOther/Exp02bFix3ShotResults.json
DataAndOther/Exp03TaxonomyIePages.py
DataAndOther/Exp03TaxonomyIePagesResults.json
DataAndOther/Report01Summary.tex
DataAndOther/Report02PaperProposal.tex
DataAndOther/Report02PaperProposalQ3.tex
DataAndOther/Report03ProblemExplain.tex
Pipe01OcrRun.ipynb
Pipe02Block01CleanPatterns.py
Pipe02Block02ScanUnusualChars.py
Pipe02Block03Extractor.py
Pipe02Block04ExtractJson.py
Pipe03Correct01Corrector.py
Pipe03Correct02GridSearch.py
Pipe03Correct03Evaluate.py
Pipe03Correct05Test.py
Pipe04CrawlBatch.py
Pipe04CrawlSingle.py
Pipe04PrepMatchSpeciesPages.py
PipeLogicTxt/Pipe02Block01CleanPatterns.txt
PipeLogicTxt/Pipe02Block02ScanUnusualChars.txt
PipeLogicTxt/Pipe02Block03Extractor.txt
PipeLogicTxt/Pipe02Block04ExtractJson.txt
PipeLogicTxt/Pipe03Correct01Corrector.txt
PipeLogicTxt/Pipe03Correct02GridSearch.txt
PipeLogicTxt/Pipe03Correct03Evaluate.txt
PipeLogicTxt/Pipe03Correct05Test.txt
PipeLogicTxt/Pipe04CrawlBatch.txt
PipeLogicTxt/Pipe04CrawlSingle.txt
PipeLogicTxt/Pipe04PrepMatchSpeciesPages.txt
PipeRequirements.txt
README_NAC1.md
nac1_benchmark/data/nac1_gt494_pages_manifest.csv
nac1_benchmark/data/nac1_gt494_pages_manifest.json
nac1_benchmark/docs/annotation_rubric_diplomatic.md
nac1_benchmark/docs/ocr_models_literature_synthesis.md
nac1_benchmark/metrics_nac1.py
nac1_benchmark/ocr_colab_template.py
nac1_benchmark/results/BASELINE_NAC1_REPORT.md
nac1_benchmark/results/baseline_nac1_tesseract411.json
nac1_benchmark/run_nac1_benchmark.py
```

## AGENTS.md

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

## Recent Git Commits (last 15)
```
5d642c9 Initial commit: CayCoVietNam-PostOCR (code, configs & reports)
 .gitignore                                         |   20 +
 .nblm/archive/CHAT/2026-12-14_2026-12.md           |   82 +
 .../CODE/2026-12-14_Pipeline-Scripts-Snapshot.md   | 2073 ++++++++++++++++++++
 .../2026-12-14_Pipeline-Scripts-Snapshot.md        |   91 +
 ...241n-c\341\273\247a-d\341\273\261-\303\241n.md" |   16 +
 .nblm/archive/DOC/2026-12-14_Data-Overview.md      |  135 ++
 .nblm/archive/DOC/2026-12-14_Pipeline-Logic.md     | 1932 ++++++++++++++++++
 .../DOC/2026-12-14_Project-Rules-AGENTS-md.md      |   57 +
 .../2026-12-14_Project-Rules-AGENTS-md.md          |  106 +
 .../INDEX/2026-12-14_Project-Memory-Index.md       |   28 +
 ...273\221ng-khoa-h\341\273\215c-Post-OCR-CCVN.md" |   25 +
 ...o-b\303\240i-b\303\241o-khoa-h\341\273\215c.md" |   33 +
 .nblm/brief.md                                     |   20 +
 .nblm/brief_core.md                                |    4 +
 .nblm/migrate_v1_v2.py                             |   48 +
 .nblm/notebooklm.v1.json                           |    6 +
 .nblm/registry.json                                |  392 ++++
 .notebooklm.json                                   |   16 +
 AGENTS.md                                          |   27 +
 DRIVE_ASSETS.md                                    |   18 +
 DataAndOther/Data03PrepMainReadme.md               |   29 +
 DataAndOther/Data03PrepReadme.md                   |   19 +
 DataAndOther/Data04EnrichReadme.md                 |   40 +
 DataAndOther/Exp01FastAblation.py                  |  284 +++
 DataAndOther/Exp01KfoldAblation.py                 |  819 ++++++++
 DataAndOther/Exp02DlBaselines.py                   |  324 +++
 DataAndOther/Exp02DlBaselinesResults.json          |  183 ++
 DataAndOther/Exp02bFix3Shot.py                     |  172 ++
 DataAndOther/Exp02bFix3ShotResults.json            |   20 +
 DataAndOther/Exp03TaxonomyIePages.py               |  486 +++++
 DataAndOther/Exp03TaxonomyIePagesResults.json      |  297 +++
 DataAndOther/Report01Summary.pdf                   |  Bin 0 -> 90943 bytes
 DataAndOther/Report01Summary.tex                   |  172 ++
 DataAndOther/Report02PaperProposal.pdf             |  Bin 0 -> 130619 bytes
 DataAndOther/Report02PaperProposal.tex             |  238 +++
 DataAndOther/Report02PaperProposalQ3.pdf           |  Bin 0 -> 119476 bytes
 DataAndOther/Report02PaperProposalQ3.tex           |  161 ++
 DataAndOther/Report03ProblemExplain.pdf            |  Bin 0 -> 143739 bytes
 DataAndOther/Report03ProblemExplain.tex            |  279 +++
 Pipe01OcrRun.ipynb                                 |    1 +
 Pipe02Block01CleanPatterns.py                      |   33 +
 Pipe02Block02ScanUnusualChars.py                   |   69 +
 Pipe02Block03Extractor.py                          |  360 ++++
 Pipe02Block04ExtractJson.py                        |   33 +
 Pipe03Correct01Corrector.py                        |  363 ++++
 Pipe03Correct02GridSearch.py                       |   79 +
 Pipe03Correct03Evaluate.py                         |  144 ++
 Pipe03Correct05Test.py                             |   30 +
 Pipe04CrawlBatch.py                                |  132 ++
 Pipe04CrawlSingle.py                               |  497 +++++
 Pipe04PrepMatchSpeciesPages.py                     |  140 ++
 PipeLogicTxt/Pipe02Block01CleanPatterns.txt        |   33 +
 PipeLogicTxt/Pipe02Block02ScanUnusualChars.txt     |   69 +
 PipeLogicTxt/Pipe02Block03Extractor.txt            |  360 ++++
 PipeLogicTxt/Pipe02Block04ExtractJson.txt          |   33 +
 PipeLogicTxt/Pipe03Correct01Corrector.txt          |  363 ++++
 PipeLogicTxt/Pipe03Correct02GridSearch.txt         |   79 +
 PipeLogicTxt/Pipe03Correct03Evaluate.txt           |  144 ++
 PipeLogicTxt/Pipe03Correct05Test.txt               |   30 +
 PipeLogicTxt/Pipe04CrawlBatch.txt                  |  132 ++
 PipeLogicTxt/Pipe04CrawlSingle.txt                 |  497 +++++
 PipeLogicTxt/Pipe04PrepMatchSpeciesPages.txt       |  140 ++
 PipeRequirements.txt                               |    2 +
 63 files changed, 12415 insertions(+)
```
