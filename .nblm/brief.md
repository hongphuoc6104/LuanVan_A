# Project Context Cache — CayCoVietNam-Nac1-OCR
Updated: 2026-12-15 13:21 +0700 | Memory: 6c52aa3f (7/50) | Docs: 3ad16a18 (3/50)

## Core Context
Nhánh nac1-ocr-benchmark (Nấc 1 - Diplomatic OCR): Thay thế/nâng cấp OCR để đọc nguyên bản sách Cây cỏ Việt Nam (giữ từ viết dính & thực thể). Baseline Tesseract 4.1.1 trên 494 mẫu GT (486 trang ảnh manifest): 1B Micro CER=3.13%, Micro WER=16.20%, Entity=99.20%, Stickiness=52.84%; 1A (Pages.json->Pipe02) Yield=74.49% (368/494), CER=21.55%. Ngưỡng PASS: CER<1.50%, WER<8.00%, Entity>=98.0%, BlockYield>=99.5%, UnwantedSplit<=1.0%. Mọi eval/OCR chạy 100% trên Google Colab.

## Open / Active Items
- [in-progress] [PLAN] Kế hoạch Thử nghiệm & Nâng cấp Mô hình OCR Nấc 1 (2026-12-15)

## Key Decisions
- [DECISION] Quy chuẩn Bảng điểm 5 Tiêu chí Nghiệm thu OCR Nấc 1 (Diplomatic Layer): Đánh giá trên 494 mẫu GT (Data02CorrectGroundTruthPrepared.json, tương ứng 486 trang ảnh duy nhất trong nac1_gt494_pages_manifest.json), seed=42, chạy 100% trên Colab CPU qua nac1…

## Latest Notes & Experiments
- [EXP] Baseline Nấc 1 — Tesseract 4.1.1 Diplomatic OCR (1A Page-Level & 1B Frozen 494): {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {'jupytext': {'notebook_metadata_filter': '-all', 'cell_metadata_filter': '-all', 'text_representation': {'extension': '.md', 'for…

## Recent Sessions (last 3)
- Session 2026-12-15 13:21 +0700 — Khởi tạo nhánh nac1-ocr-benchmark, NotebookLM mới & Baseline Nấc 1: Đã clone repo ra /home/hongphuoc/Desktop/LuanVan_Nac1_OCR trên nhánh nac1-ocr-benchmark, thiết lập AGENTS.md, README_NAC1.md, bộ công cụ nac1_benchmark/ và chạy Baseline Nấc 1 trên Colab CPU: Baseline 1B (494 mẫu) Micro…
