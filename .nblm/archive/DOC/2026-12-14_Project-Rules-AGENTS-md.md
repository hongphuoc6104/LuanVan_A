# [DOC] Project Rules (AGENTS.md)

- Project: CayCoVietNam-PostOCR
- Kind: DOC
- Created: 2026-12-14 20:34 +0700
- Tags: rules
- Origin: /home/hongphuoc/Desktop/luận văn /AGENTS.md

---
description: Quy tắc bắt buộc của dự án nghiên cứu & viết bài báo khoa học từ bộ sách Cây Cỏ Việt Nam — thực thi toàn bộ tác vụ tính toán qua Google Colab CLI.
---

# Project Rules — Dự án Bài báo Khoa học "Cây Cỏ Việt Nam"

## 1. Nguyên tắc Thực thi Tính toán (BẮT BUỘC 100% TRÊN COLAB CLI)
- **TUYỆT ĐỐI KHÔNG** chạy các tác vụ xử lý dữ liệu, huấn luyện, suy luận (inference), đánh giá mô hình (CER/WER, GridSearch, K-Fold, Ablation, Regex batch, API crawling...) trên phần cứng máy thật (local CPU/GPU/RAM).
- Máy thật **chỉ** dùng để:
  1. Soạn thảo mã nguồn/script (`.py`, `.ipynb`), tài liệu, báo cáo, bản thảo bài báo.
  2. Thao tác Git nhẹ và gọi lệnh điều phối `colab` / `colab-profile` (`upload`, `exec`, `run`, `download`, `sessions`, `status`, `stop`).
- Mọi tác vụ tính toán phải đẩy lên VM của Google Colab thông qua `colab` hoặc `colab-profile <alias> ...`.

## 2. Lựa chọn Phần cứng Colab theo Tác vụ (CPU vs GPU)
- **Dùng Colab CPU** (`colab-profile <alias> new -s <name>` hoặc `colab-profile <alias> run -s <name> <script.py>`, **không** gắn cờ `--gpu`) cho:
  - Xử lý văn bản thống kê, SymSpell + N-gram, K-Fold Cross-Validation, GridSearch, Ablation Study.
  - Phân tách khối văn bản (Regex / Aho-Corasick), khớp trang sách (`match_species_to_pages`), thống kê dịch chuyển danh pháp GBIF / phân bố địa lý.
  - Tiết kiệm hạn ngạch GPU và Compute Units cho tài khoản.
- **Dùng Colab GPU** (`--gpu T4`, hoặc `L4`/`A100` nếu cần và tài khoản hỗ trợ) **chỉ khi**:
  - Chạy Baselines / Fine-tuning các mô hình Deep Learning & Transformer tiếng Việt (`BARTpho`, `ByT5`, `PhoBERT`, `Qwen`, `VietOCR`, `PaddleOCR`, `Surya OCR`...).
  - Nếu gặp lỗi hết quota GPU trên một profile (`400` / quota exhausted), chuyển sang profile Colab khác qua `colab-profile <alias>` hoặc thông báo ngay cho người dùng.

## 3. Quản lý Tài khoản Colab, Google Drive & Giải phóng Tài nguyên
- **Luôn đặt tên session rõ ràng** bằng cờ `-s <session_name>` (ví dụ: `-s ccvn-cpu`, `-s ccvn-gpu`).
- **Giải phóng tài nguyên ngay khi xong việc**: Bắt buộc gọi `colab-profile <alias> stop -s <session_name>` (hoặc dùng `colab run` tự hủy VM) ngay sau khi tải kết quả (`download`) về máy thật và tắt mọi background task không cần thiết (`manage_task: kill`).
- **Tương tác & Yêu cầu hỗ trợ từ người dùng**:
  - Không tự chạy các lệnh cần TTY tương tác treo máy (`colab repl`, `colab console`, `colab auth`, `colab drivemount` không pipe).
  - Khi cần truy cập dữ liệu lớn trên Google Drive (ví dụ thư mục ảnh/PDF gốc OCR), hoặc cần thêm lối tắt (shortcut) Drive, cấp quyền repo, hay đăng nhập thêm tài khoản Colab mới: **gửi rõ cho người dùng** tên tài khoản (`email`), link Google Drive / GitHub repo cần thêm lối tắt, và đường dẫn đích mong muốn trên Drive.

## 4. Chuẩn mực Thực nghiệm Khoa học (Phục vụ Bài báo)
- **Không rò rỉ dữ liệu (Zero Data Leakage)**: Tập xây dựng từ điển/huấn luyện (`Train`), tinh chỉnh trọng số (`Val`) và đánh giá (`Test`) phải tách biệt hoàn toàn (hoặc dùng K-Fold Cross-Validation xây lại Bigram riêng trong từng fold).
- **Khả năng tái lập (Reproducibility)**: Cố định `random_seed`, lưu đầy đủ script thực nghiệm vào thư mục `experiments/` và xuất kết quả định lượng (`.json`, `.csv`, `.md`) tải từ Colab về lưu trữ cục bộ để đối chiếu vào bài báo.

## 5. Bộ nhớ Dự án trên NotebookLM (BẮT BUỘC)
- **Hai notebook** (tài khoản `phuocnguyen010204@gmail.com`, khai báo trong `.notebooklm.json`):
  - **Memory** — "CCVN – Project Memory" (`88461df6-867f-47dd-8400-128e3ac87d15`): lịch sử hội thoại, kế hoạch, vấn đề, lỗi, quyết định, thực nghiệm, docs & snapshot mã nguồn dự án.
  - **Docs** — "Bài báo luận văn" (`2b16496c-94ac-490a-9913-3a74e3747182`): **chỉ** tài liệu tham khảo khoa học (PDF, `[REF]`) — giữ sạch để hỏi đáp/trích dẫn cho bài báo. Không lưu log/chat/bug vào đây.
- Công cụ duy nhất: `nblm-memory` (skill `notebooklm`), chạy ngầm headless trên GPU, không mở UI. Registry/cache cục bộ: `.nblm/registry.json`; bản sao mọi thứ đã lưu: `.nblm/archive/`.
- **Quy ước tiêu đề + nhãn**: `[INDEX]` mục lục (+ `[INDEX] Log YYYY-MM`) · `[CHAT] YYYY-MM` · `[PLAN]` · `[ISSUE]` · `[BUG]` · `[DECISION]` · `[EXP]` · `[NOTE]` (loại *log*: lưu lại cùng tiêu đề ⇒ nối khối "Update", tự xoay vòng sang "(part N)" khi quá ~350k ký tự) · `[DOC]` · `[CODE]` · `[REF]` (loại *snapshot*: lưu lại ⇒ **thay thế** bản trên notebook, bản cũ tự lưu ở `.nblm/archive/<KIND>/versions/` — không cần hỏi). Mỗi nguồn tự gắn nhãn loại (vd. "🐞 BUG") và nhãn trạng thái `status: open|in-progress|blocked|resolved|done|accepted|superseded|wontfix`.
- **Đầu phiên / trước tác vụ** (hook SessionStart sẽ nhắc): `nblm-memory open` (việc còn mở) + `nblm-memory recall "<chủ đề>" [--kind PLAN|ISSUE|BUG|DECISION|EXP] [--scope memory|docs|all]`; đọc chi tiết bằng `nblm-memory read "<tiêu đề>"`. Không tự đoán lại điều đã ghi.
- **Trong khi làm** — lưu ngay khi phát sinh:
  - Kế hoạch → `nblm-memory save PLAN "<tên>" --status in-progress --text "..."`; xong → `nblm-memory status "<tên>" done --note "..."`.
  - Lỗi → `save BUG "<tên>" --status open --text "<triệu chứng + traceback>"`; sửa xong → `status "<tên>" resolved --note "<nguyên nhân + cách sửa>"`.
  - Vấn đề/câu hỏi cho người dùng → `save ISSUE ... --status open`; quyết định đã chốt → `save DECISION ... --status accepted`.
  - Kết quả thực nghiệm từ Colab → `save EXP "<tên>" --file experiments/<kết quả>.md|.json` (kèm seed, cấu hình, số liệu).
  - Docs/script thay đổi lớn → `save DOC|CODE "<tên>" --file <file hoặc thư mục>` (snapshot, tự thay bản cũ). Tài liệu tham khảo mới → `save REF "<tên>" --file <pdf>` (vào notebook Docs).
- **Cuối mỗi phiên** (hook Stop sẽ chặn kết thúc nếu chưa ghi): `nblm-memory log --topic "<chủ đề>" --text "<yêu cầu, việc đã làm, file thay đổi, kết quả, việc còn dở>"`.
- **Không lưu** bí mật (cookie, token, mật khẩu, API key) hoặc dữ liệu thô lớn (`DataAndOther/*.json`, `.jsonl`); chỉ lưu README/mô tả/thống kê.
- Hỏi người dùng trước khi xóa nguồn hoặc dùng `--replace` cho loại *log*.
