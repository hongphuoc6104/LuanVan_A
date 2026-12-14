# Project Context Cache — CayCoVietNam-PostOCR
Updated: 2026-12-14 23:38 +0700 | Memory: 88461df6 | Docs: 2b16496c

## Core Context
- **Mục tiêu**: Bài báo Q3 (ưu tiên VJCS SJR 0.308; dự phòng Informatica / IJACSA) về hậu xử lý OCR thực vật chí lịch sử tiếng Việt (*Cây Cỏ Việt Nam*, 11.506 khối loài, kế thừa luận văn Danh B2205858).
- **Cấu trúc dự án**: `Pipe01..04*.py` (OCR → tách khối → sửa OCR → khớp trang/GBIF), `DataAndOther/` (332 MB dữ liệu + `Exp01..03*` + `Report01..03*`), 22 PDF `Doc*.pdf` ở root (đã lập chỉ mục trong NotebookLM `docs` `2b16496c`).
- **Mốc số liệu & lưu ý phương pháp**: Trên `N=494` khối GT, OCR thô WER `22,57%`, tách từ dính `M0b` (`compounds.json`) giảm còn `9,16%`, `vietnamese-correction-v2` `18,08%`; `Qwen2.5-3B` 3-shot đạt `10,42%` trên Fold 0 (`N=99`, OCR thô `21,60%`, `M0b` `9,56%`, ~12h T4 `batch_size=1`). Luận văn gốc bị rò rỉ dữ liệu (Bigram + GridSearch + eval trên cùng 494 khối).
- **Việc chính còn lại**: Chạy `Exp01` K-Fold trên Colab CPU; baseline BARTpho/ViT5/Qwen + lai trên Colab GPU; mở rộng benchmark; cập nhật đường dẫn mới trong `Report03`; chốt thứ tự tác giả.

## Key Decisions
- [DECISION] NotebookLM là bộ nhớ dài hạn của dự án: Bối cảnh: cần một nơi duy nhất lưu tài liệu, lịch sử hội thoại, kế hoạch, vấn đề, lỗi, quyết định và kết quả thực nghiệm để agent truy xuất lại giữa các phiên. Quyết định: dùng no…

## Latest Notes & Experiments
- Rà soát Chuyên sâu 5 Giai đoạn Luận văn Cây cỏ Việt Nam (14/12/2026): ## 1. Chiến lược Định vị Bài báo - Không viết dàn trải cả 5 giai đoạn kiểu đồ án; tách làm 2 trục: - Bài báo 1 (CS/NLP - Q3/Q2): Lấy **Giai đoạn 3** (hậu xử lý OCR không tham chiế…
- [NOTE] Kiểm chứng khoảng trống khoa học Post-OCR CCVN: Kết quả đối chiếu đoạn văn khoảng trống khoa học với 31 tài liệu trong notebook Bài báo luận văn + công bố quốc gia/quốc tế: 1. 'Đều cần văn bản tham chiếu hoặc mô hình văn bản hi…

## Recent Sessions (last 3)
- Session 2026-12-14 23:37 +0700 — Rà soát toàn diện 5 giai đoạn luận văn CCVN từ cơ bản đến nâng cao để viết bài báo: Yêu cầu: Đọc 5 giai đoạn luận văn Cây cỏ Việt Nam, dùng NotebookLM vừa tổng hợp vừa đối chiếu tài liệu quốc tế/trong nước để soi kỹ từng ngóc ngách xem chỗ nào cũ, chỗ nào sai cần làm lại, chỗ nào cải tiến và chỗ nào mớ…
- Session 2026-12-14 23:35 +0700 — Tối ưu context window & thiết kế local cache .nblm/brief.md: Yêu cầu: kiểm tra lãng phí context window và thiết kế local cache nạp đầu mỗi cuộc trò chuyện. Đã làm: (1) Tắt notebooklm-mcp thừa (39 lazy tool -> 0) trong mcp_config.json; (2) Rút gọn AGENTS.md (5.986 -> ~2.160 ký tự)…
- Session 2026-12-14 22:53 +0700 — Kiểm chứng khoảng trống khoa học Post-OCR CCVN qua NotebookLM: Dùng NotebookLM (notebook Bài báo luận văn 2b16496c + CCVN Project Memory) kết hợp tra cứu công bố quốc gia/quốc tế và đối chiếu số liệu Exp2/luận văn gốc để kiểm chứng từng luận điểm trong đoạn văn khoảng trống khoa họ…
