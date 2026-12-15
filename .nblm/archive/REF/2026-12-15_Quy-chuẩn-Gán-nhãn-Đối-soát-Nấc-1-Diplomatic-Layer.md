# [REF] Quy chuẩn Gán nhãn & Đối soát Nấc 1 (Diplomatic Layer)

- Project: CayCoVietNam-Nac1-OCR
- Kind: REF
- Created: 2026-12-15 13:20 +0700
- Agent: main
- Origin: /home/hongphuoc/Desktop/LuanVan_Nac1_OCR/nac1_benchmark/docs/annotation_rubric_diplomatic.md

# Quy chuẩn Gán nhãn & Hiệu đính Bộ Kiểm chuẩn *Cây cỏ Việt Nam* (Diplomatic Layer — Tầng 1)

Mục tiêu của bộ quy chuẩn này là đảm bảo **tính nhất quán tuyệt đối** giữa các người gán nhãn (*Inter-Annotator Agreement*, đo bằng `Cohen's κ`) và tách bạch rạch ròi giữa **sửa lỗi nhận dạng OCR (Tầng 1 — Diplomatic)** với **hiện đại hóa chính tả (Tầng 2 — Modernized)**.

---

## 1. Nguyên tắc Cốt lõi: Chỉ sửa lỗi máy đọc (OCR), Bảo toàn 100% Văn phong Nguyên tác

1. **Giữ nguyên lối viết dính chủ đích của GS. Phạm Hoàng Hộ** (nếu đánh giá ở dạng Diplomatic nguyên tác; bước tách khoảng trắng để tạo bản Spaced sẽ thực hiện tự động qua từ điển):
   - Ví dụ giữ nguyên: `đạimộc`, `tiểumộc`, `bàotử`, `bàotửnang`, `bàotửdiệp`, `láđài`, `cánhhoa`, `tiểunhụy`, `noãnsào`, `lưỡngphân`, `cănhành`, `căntrạng`, `thứdiệp`, `tamdiệp`, `nangquần`.
   - *Lưu ý lỗi hay mắc*: Không tự ý dính các từ vốn viết rời trong sách (`"đứng cao"` không đổi thành `"đứngcao"`, `"cao bằng"` không đổi thành `"caobằng"`, `"bầu bầudục"` không đổi thành `"bầubầu dục"`).
2. **Giữ nguyên từ cổ, phương ngữ Nam Bộ, từ mượn Pháp và từ láy nguyên bản**:
   - Giữ nguyên: `pháthãn`, `sube`, `dựa lộ`, `trái` (không đổi thành `quả`), `hột` (không đổi thành `hạt`), `bìa` (không đổi thành `mép`), `chánh` (không đổi thành `chính`), `cọng` (không đổi thành `cuống hoa`), `nhánh`, `lọt`/`lợt`, `nâu` (chú ý sửa lỗi OCR `"nấu"` $\to$ `"nâu"` khi mô tả màu sắc), `trongtrong`, `mốcmốc`, `cưngcứng`, `depdẹp`/`dẹp`.
   - *Cấm diễn giải*: Không tự thay `"vảy trongtrong"` thành `"vảy trong suốt"` hay `"mốcmốc"` thành `"mốc"`.
3. **Giữ nguyên 100% số đo, ký hiệu khoa học, chữ số La Mã và danh pháp Latin**:
   - Bảo toàn: phân số `1/2`, `2/3`; khoảng kích thước `3-6 mm`, `8-17 × 2,5-6 cm`; ngoặc biến thiên `3(4) lần`, `20(100) cm`; nhiễm sắc thể `2n=200`, `2n = 24, 30`; tháng La Mã `I-XII`; công thức hóa học `B-sitosterol` / `β-sitosterol`; biến chủng `Var. alta Cl.`, `var. parvifolia Evt.`, `f. demersum`.
   - Chuẩn hóa gạch ngang & dấu nhân nhất quán: dùng `-` cho khoảng số (`3-6 mm`), `×` (hoặc `x` thống nhất theo bảng mã UTF-8) cho phép nhân kích thước.
4. **Sửa triệt để 4 nhóm lỗi do OCR gây ra**:
   - *(a) Lỗi dấu thanh & dấu phụ tiếng Việt*: `Cô` $\to$ `Cỏ`, `trăng` $\to$ `trắng`, `chỉ` $\to$ `chỉ`/`chì`, `duới` $\to$ `dưới`, `nấu` $\to$ `nâu`, `thơn` $\to$ `thon`, `vày` $\to$ `vảy`, `mành` $\to$ `mảnh`.
   - *(b) Lỗi nhầm ký tự hình dáng*: `dạibàotử` $\to$ `đạibàotử`, `tiểubàotừ` $\to$ `tiểubàotử`, `Chúa` $\to$ `Chứa`, `Trícttinh` $\to$ `Tríchtinh`, `cườm` $\to$ `cổ`/`cườm` (chỉ sửa nếu đối chiếu ảnh trang sách cho thấy in là `cổ` hay `cườm`).
   - *(c) Lỗi dính/tách khoảng trắng ngoài ý muốn*: `thay thế` $\to$ `thaythế` (nếu là từ ghép viết dính của sách), `lợikinh`, `cầmmáu`; hoặc các từ bị OCR dính nhầm cần tách lại.
   - *(d) Ký tự rác & dấu câu*: xóa `_` thừa, khôi phục dấu chấm/phẩy bị rụng, khôi phục chữ mất đầu/cuối khối (như `Var. alta Cl.` ở Mẫu #6 nếu có trong nguyên tác).
5. **Chính tả địa danh lịch sử**:
   - Giữ đúng tên địa danh thời điểm 1999–2000 trong nguyên tác (`Hàtuyên`, `Hàsonbình`/`Hàsơnbình`, `Binhtrithiên`, `Sôngbé`, `Phúkhánh`, `Nghệtĩnh`, `Láithiêu`, `Poulo-panjang`, `Pia-ouac`, `BTN`, `BT`). Tuyệt đối **không** tự cập nhật tên tỉnh mới trong Tầng 1.

---

## 2. Quy trình Chấm chéo 100 Khối Đo `Cohen's κ` (`Task 1.3`)

1. Lấy tệp mù `experiments/data/p1_iaa_100_blind.json` (chỉ gồm `index`, `scientific_name`, `original` — **không nhìn** cột `truth` cũ).
2. Người gán nhãn thứ 2 đọc kỹ Mục 1 ở trên và tự hiệu đính độc lập toàn bộ `100` khối, lưu vào cột `truth_annotator2`.
3. Chạy hàm kiểm tra độ đồng thuận trên Colab CPU để tính:
   - Tỷ lệ đồng thuận mức token (`Observed Agreement` $P_o$) và **`Cohen's κ`** trên quyết định *giữ nguyên vs. sửa từ* cũng như nhãn sửa cuối cùng;
   - **Human–Human CER & WER** giữa 2 người gán nhãn;
   - Đối soát xử lý các ca bất đồng (`disagreement adjudication`) để hoàn thiện bộ chuẩn `ground_truth_v2.json`.
