# [DECISION] NotebookLM là bộ nhớ dài hạn của dự án

- Project: CayCoVietNam-PostOCR
- Kind: DECISION
- Created: 2026-12-14 20:16 +0700

Bối cảnh: cần một nơi duy nhất lưu tài liệu, lịch sử hội thoại, kế hoạch, vấn đề, lỗi, quyết định và kết quả thực nghiệm để agent truy xuất lại giữa các phiên.
Quyết định: dùng notebook 'Bài báo luận văn' (2b16496c…) trên NotebookLM (tài khoản phuocnguyen010204@gmail.com) làm bộ nhớ dự án. Truy cập qua plugin notebooklm: nblm-cdp (Chrome CDP headless trên GPU NVIDIA, lấy cookie từ Chrome Profile 10) + notebooklm-py (RPC) + nblm-memory (quy ước [KIND] tiêu đề, cùng tiêu đề thì append khối Update).
Hệ quả: mọi phiên bắt đầu bằng recall, kết thúc bằng log; bản sao cục bộ ở .nblm/archive/; không lưu bí mật/dữ liệu thô lớn.


---
## Update 2026-12-14 20:34 +0700 — status: accepted

Nâng cấp v2: (1) Tách 2 notebook: Memory ('CCVN – Project Memory', 88461df6…) và Docs ('Bài báo luận văn', 2b16496c… chỉ chứa tài liệu tham khảo). (2) Loại snapshot (DOC/CODE/REF) tự động thay thế và lưu bản cũ vào .nblm/archive/<KIND>/versions/. (3) Dùng nhãn gốc NotebookLM cho loại và status + lệnh open/status. (4) Thêm hooks.json (SessionStart nhắc việc mở, PostToolUse + Stop bắt buộc ghi log cuối phiên). (5) Cache registry.json + chạy song song label/index + xoay vòng (part N) khi vượt 350k ký tự.

