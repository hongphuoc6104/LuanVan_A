# [PLAN] Kế hoạch Thử nghiệm & Nâng cấp Mô hình OCR Nấc 1

- Project: CayCoVietNam-Nac1-OCR
- Kind: PLAN
- Created: 2026-12-15 13:20 +0700
- Agent: main
- Status: in-progress
- Tags: plan, ocr, colab

Lộ trình thử nghiệm thay Tesseract 4.1.1 ở Nấc 1: (1) Thử Tesseract không Otsu gắt / adaptive thresholding trên 486 trang ảnh manifest (Colab CPU); (2) Thử kiến trúc 2 giai đoạn Layout/Line + Recognition (PaddleOCR + VietOCR hoặc Surya) trên Colab GPU; (3) Thử VLM đa phương thức (Gemini / Qwen2.5-VL) với NAC1_DIPLOMATIC_VLM_PROMPT khóa chặt quy tắc giữ từ dính và từ cổ; (4) Chấm điểm đối chiếu bằng run_nac1_benchmark.py --mode compare trên Colab CPU.
