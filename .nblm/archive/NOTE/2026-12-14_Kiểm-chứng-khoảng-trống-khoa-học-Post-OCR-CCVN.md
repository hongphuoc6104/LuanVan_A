# [NOTE] Kiểm chứng khoảng trống khoa học Post-OCR CCVN

- Project: CayCoVietNam-PostOCR
- Kind: NOTE
- Created: 2026-12-14 22:53 +0700
- Tags: research-gap, audit, literature-review

Kết quả đối chiếu đoạn văn khoảng trống khoa học với 31 tài liệu trong notebook Bài báo luận văn + công bố quốc gia/quốc tế:
1. 'Đều cần văn bản tham chiếu hoặc mô hình văn bản hiện đại': Cần bỏ từ tuyệt đối 'đều' hoặc diễn đạt chuẩn xác hơn — Do et al. (AAAI 2025, VieBookRead) đúng là cần ebook tham chiếu; nhưng tiếng Việt đã có hướng KHÔNG giám sát/không cần bản tham chiếu như Hoang & Aw (EACL Workshop 2012) và Nguyen et al. (IEEE Access 2023, Hill Climbing), song cả hai vẫn dựa trên từ vựng/n-gram tiếng Việt phổ thông hiện đại (VTB/tin tức), chưa xử lý thực vật chí lịch sử. Ngoài ra có Nguyen et al. (SoICT 2019; AIP 2021) cho chữ viết tay VNOnDB, Tran et al. (SOICT) cho chữ Nôm.
2. 'Chưa có nghiên cứu nào giải quyết văn bản khoa học lịch sử không có bản tham chiếu': Nói quá ở bình diện quốc tế! Quốc tế đã có Wen (BDJ 2026, PaddleOCR+DeepSeek cho nhãn mẫu vật thực vật lịch sử), Teich et al. (PLOS ONE 2026, tài liệu động vật học TK19 liên kết GBIF), Springmann & Lüdeling (2017, RIDGES thảo dược lịch sử), Madarász et al. (2024, khoa học lịch sử tiếng Hungary), Boros et al. (2024), Kanerva et al. (2025), HIPE-OCRepair (ICDAR 2026). Khoảng trống ĐÚNG là ở giao điểm: thực vật chí/văn bản khoa học lịch sử TIẾNG VIỆT (Quốc ngữ trước chuẩn hóa) không có bản tham chiếu.
3. 'Ba đặc thù chưa được xử lý' + số liệu WER (22,57% -> 9,16% vs 18,08%; Qwen2.5-3B 10,42% & 12h GPU):
   - Lối viết dính có chủ đích ('bàotử', 'tiểumộc') là điểm mới rất mạnh cho tiếng Việt chuyên ngành lịch sử, nhưng lưu ý  (22,57% -> 9,16% trên N=494) dùng từ điển  xây thủ công (cần kiểm tra rò rỉ từ tập 494).
   - Bất nhất mẫu đánh giá trong cùng một đoạn: 22,57% -> 9,16% và 18,08% () đo trên N=494 khối, trong khi Qwen2.5-3B 3-shot  chỉ đo trên Fold 0 ( khối, nơi OCR thô là 21,60% và tách từ dính là 9,56%). Con số  là suy diễn tuần tự  trên 1 GPU Tesla T4 (721,5 phút cho 11.506 khối), nếu dùng continuous batching (vLLM) sẽ nhanh hơn nhiều => phải ghi rõ cấu hình phần cứng & batch=1 hoặc đo lại công bằng.
4. 'Sửa quá tay số đo, ký hiệu, tên Latin': Hiện tượng ĐÚNG và được quốc tế xác nhận (Boros 2024, Kanerva 2025, HIPE-OCRepair 2026, Hespi/BDJ 2026), nhưng quốc tế ĐÃ có giải pháp giảm sửa quá tay (EditVeto - Cacho 2026; constrained decoding - Sastre 2025; entity-preserving prompts tại HIPE-OCRepair 2026). Cần định vị là chưa được đánh giá/tích hợp cho hậu OCR chuyên ngành tiếng Việt.
5. 'Chưa có đánh giá độ chính xác - chi phí CPU vs LLM': Quốc tế đã có (Greif et al. 2025, Konstantinidis et al. CIKM 2026, Boros et al. 2026); trong nước Đặng Hải Đăng & Lưu Tiến Trung (HOUJS 2025) đã so sánh chi phí/nguồn lực OCR văn bằng tiếng Việt. Chỉ đúng khi giới hạn ở hậu xử lý OCR thuần văn bản tiếng Việt lịch sử/chuyên ngành.
6. 'Lĩnh vực này chưa có bộ dữ liệu kiểm chuẩn công khai và chưa có cách đánh giá tách riêng train/test': SAI NẶNG nếu viết chung chung! Quốc tế có ICDAR 2017/2019, HIPE-OCRepair 2026 (17+ bộ trong Nguyen et al. ACM CSUR 2021) đều tách train/dev/test hoặc 10-fold CV (Rijhwani 2020, 2021). Việt Nam đã có VieBookRead (25.585 trang sách cổ, AAAI 2025) và VNOnDB (tách train/val/test rõ ràng trong Nguyen et al. 2019, 2023). Phải sửa rõ: 'chưa có bộ kiểm chuẩn công khai cho văn bản khoa học/thực vật học tiếng Việt lịch sử', và việc gộp chung 494 khối (xây Bigram + GridSearch + chấm điểm, trong khi Unigram xây từ toàn bộ văn bản thô) là hạn chế riêng của nghiên cứu tiền đề (luận văn gốc), KHÔNG phải của toàn lĩnh vực.


---
## Update 2026-12-14 22:54 +0700

Đính chính số liệu chi tiết của điểm 3 (tránh mất ký tự backtick):
- Cấu hình `M0b` (chỉ tách từ dính bằng `compounds.json`) giảm WER từ `22,57%` xuống `9,16%`, trong khi `bmd1905/vietnamese-correction-v2` đạt `18,08%` — cả ba số này đo trên `N = 494` khối (`Exp02DlBaselinesResults.json`).
- `Qwen2.5-3B-Instruct` 3-shot đạt WER `10,42%` (`Exp02bFix3ShotResults.json`) nhưng chỉ đo trên Fold 0 (`N = 99` khối, nơi OCR thô là `21,60%` và `M0b` là `9,56%`), với thời gian suy diễn tuần tự `batch_size=1` trên 1 GPU Tesla T4 ước tính `721,53 phút` (~`12 giờ GPU`) cho `11.506` khối.

