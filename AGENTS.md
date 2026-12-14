---
description: Quy tắc bắt buộc dự án Cây Cỏ Việt Nam — thực thi tính toán qua Google Colab CLI & quản lý bộ nhớ/context.
---

# Project Rules — CayCoVietNam-PostOCR

## 1. Thực thi 100% trên Google Colab CLI
- **CẤM** chạy xử lý dữ liệu, huấn luyện, inference, eval (CER/WER, GridSearch, K-Fold, Ablation, Regex batch, API crawl...) trên máy thật.
- Máy thật **chỉ** soạn code/tài liệu, thao tác Git nhẹ, và điều phối `colab` / `colab-profile <alias> ...`.

## 2. Chọn CPU vs GPU Colab
- **Colab CPU** (không gắn `--gpu`): xử lý văn bản, SymSpell+N-gram, K-Fold, GridSearch, Ablation, Regex/Aho-Corasick, khớp trang, GBIF.
- **Colab GPU** (`--gpu T4`/`L4`/`A100`): chỉ khi chạy Deep Learning/Transformer (`BARTpho`, `ByT5`, `PhoBERT`, `Qwen`, OCR DL). Hết quota → đổi profile hoặc báo user.

## 3. Session, Drive & Tài nguyên
- Luôn đặt `-s <session_name>`. Sau khi `download` kết quả, gọi `stop -s <session_name>` (hoặc dùng `colab run`) và `manage_task: kill`.
- Cấm chạy lệnh TTY treo máy (`repl`, `console`, `auth`, `drivemount` không pipe). Cần Drive shortcut / quyền repo / login → gửi rõ email, link và đường dẫn đích.

## 4. Chuẩn mực Thực nghiệm
- **Zero Data Leakage**: tách chặt Train/Val/Test (xây Bigram riêng trong từng fold K-Fold).
- **Reproducibility**: cố định `random_seed`, lưu script vào `experiments/` và tải `.json/.csv/.md` về máy.

## 5. Bộ nhớ & Tiết kiệm Context Window
- **Cache đầu phiên**: `.nblm/brief.md` tự nạp ở `SessionStart`; không gọi lại `nblm-memory open`/`recall` nếu chưa cần đào sâu.
- **Hai notebook** (`phuocnguyen010204@gmail.com`): **Memory** (`88461df6-867f-47dd-8400-128e3ac87d15`) lưu tiến độ/lỗi/thực nghiệm; **Docs** (`2b16496c-94ac-490a-9913-3a74e3747182`) chỉ lưu PDF tham khảo.
- Lưu `PLAN/ISSUE/BUG/DECISION/EXP` khi phát sinh, ghi `nblm-memory log` cuối phiên làm việc thực chất (tự cập nhật `.nblm/brief.md`). Không lưu bí mật hoặc dữ liệu thô lớn; hỏi trước khi xóa/`--replace` log.
- **Chống tràn context**: KHÔNG `read_file` trực tiếp `Doc*.pdf` (tra qua `nblm-memory recall --scope docs` / `ask --scope docs`); KHÔNG `grep` rộng vào `DataAndOther/`, `.nblm/`, `PipeLogicTxt/`; luôn giới hạn output shell/Colab (`| tail -n 50` hoặc ghi file); KHÔNG dùng `nblm source search` dạng bảng (luôn dùng `nblm-memory recall` hoặc `--json`).
