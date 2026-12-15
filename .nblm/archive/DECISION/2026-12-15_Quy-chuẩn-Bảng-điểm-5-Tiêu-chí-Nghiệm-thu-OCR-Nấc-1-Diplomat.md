# [DECISION] Quy chuẩn Bảng điểm 5 Tiêu chí Nghiệm thu OCR Nấc 1 (Diplomatic Layer)

- Project: CayCoVietNam-Nac1-OCR
- Kind: DECISION
- Created: 2026-12-15 13:19 +0700
- Agent: main
- Status: accepted
- Tags: rubric, metrics, nac1

Đánh giá trên 494 mẫu GT (Data02CorrectGroundTruthPrepared.json, tương ứng 486 trang ảnh duy nhất trong nac1_gt494_pages_manifest.json), seed=42, chạy 100% trên Colab CPU qua nac1_benchmark/run_nac1_benchmark.py. 5 ngưỡng PASS bắt buộc: (1) Micro CER < 1.50% (xuất sắc < 1.00%); (2) Micro WER < 8.00% (xuất sắc < 5.00%); (3) Bảo toàn thực thể khoa học >= 98.00%; (4) Block Extraction Yield qua Pipe02 trên tập GT >= 99.50%; (5) Tỷ lệ tự tách từ dính ngoài ý muốn <= 1.00%. Kiểm định ghép cặp với Baseline 1B bằng Wilcoxon signed-rank + Bootstrap 95% CI.
