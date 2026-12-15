# Nhánh Thử nghiệm & Nâng cấp OCR Nấc 1 (`nac1-ocr-benchmark`)

Workspace này được tách riêng tại `/home/hongphuoc/Desktop/LuanVan_Nac1_OCR` (nhánh `nac1-ocr-benchmark`) để thử nghiệm các mô hình OCR thay thế **Tesseract 4.1.1** ở **Nấc 1 (Diplomatic OCR)** — đọc ảnh trang sách ra văn bản giống hệt bản in gốc, giữ nguyên từ viết dính (`bàotử`, `tiểumộc`, `Quảngtrị`...) và thực thể khoa học.

---

## 1. Số liệu Baseline Nấc 1 hiện tại (đo trên Colab CPU)

Chi tiết đầy đủ xem tại [BASELINE_NAC1_REPORT.md](nac1_benchmark/results/BASELINE_NAC1_REPORT.md) và [baseline_nac1_tesseract411.json](nac1_benchmark/results/baseline_nac1_tesseract411.json).

- **Baseline 1B** (`Data02CorrectGroundTruthPrepared.json`, `494` mẫu gốc):
  - Micro CER: **`3.13%`** | Micro WER: **`16.20%`** | semCER: **`2.02%`**
  - Bảo toàn thực thể khoa học: **`99.20%`**
  - Giữ nguyên từ dính (`Compounds`): **`52.84%`** | Tự tách từ dính ngoài ý muốn: **`27.66%`**
- **Baseline 1A** (`Data03PrepPages.json`, đầu ra `Pipe01OcrRun.ipynb` chạy thẳng qua `Pipe02`):
  - Block Yield trên GT: **`74.49%`** (`368/494` mẫu khớp chỉ số)
  - Micro CER: **`21.55%`** | Micro WER: **`40.56%`**

---

## 2. Quy trình Thay mô hình OCR mới & Đo Benchmark trên Colab

### Bước 1: Chuẩn bị ảnh trang sách trên Google Drive
- Toàn bộ `493/494` mẫu kiểm chuẩn đã được ánh xạ về **`486` trang ảnh `.png` duy nhất** trong:
  - [nac1_gt494_pages_manifest.json](nac1_benchmark/data/nac1_gt494_pages_manifest.json)
  - [nac1_gt494_pages_manifest.csv](nac1_benchmark/data/nac1_gt494_pages_manifest.csv)
- Nguồn Drive thư mục OCR gốc (theo `Data03PrepReadme.md`): `https://drive.google.com/drive/folders/1GBdYO42hNUY8vqYAfFbuPYdzh25rxtE8?usp=sharing` (khi mount Drive trên Colab, đường dẫn mặc định trong `Pipe01OcrRun.ipynb` là `/content/drive/MyDrive/THESIS/OCR/VOL{1,2,3}/images/vol{v}_pXXXX.png`).

### Bước 2: Chạy thử mô hình OCR mới trên Colab
Dùng khung [ocr_colab_template.py](nac1_benchmark/ocr_colab_template.py) (đã cài sẵn ví dụ `tesseract_clean` bỏ Otsu gắt và `NAC1_DIPLOMATIC_VLM_PROMPT` cho VLM), xuất ra file JSON định dạng:
```json
[
  {"page": "vol1_p0022", "content": "...nội dung OCR toàn trang..."},
  {"page": "vol1_p0029", "content": "..."}
]
```
*(Có thể test nhanh với `--limit 50` trang đầu trước khi chạy đủ `486` trang).*

### Bước 3: Chấm điểm & So sánh với Baseline trên Colab CPU
Upload file kết quả `pages_<model>.json` cùng code lên Colab CPU và chạy:
```bash
python3 nac1_benchmark/run_nac1_benchmark.py \
  --mode compare \
  --name "<TenMoHinhOCR>" \
  --pred-pages <duong_dan_pages_model.json>
```
*(Nếu mô hình xuất thẳng theo từng khối loài `[{"index": "1", "description_vi": "..."}]`, truyền `--pred-blocks <blocks.json>` thay cho `--pred-pages`).*

Kết quả tự động lưu vào `nac1_benchmark/results/compare_<slug>.json` và `compare_<slug>.md`, kèm kiểm tra PASS/FAIL 5 tiêu chí và kiểm định Wilcoxon + Bootstrap 95% CI so với Baseline 1B.

---

## 3. Tài liệu & Cấu trúc thư mục `nac1_benchmark/`
- `nac1_benchmark/metrics_nac1.py`: Bộ metric Nấc 1 (CER/WER, semCER, Entity Preservation, Diplomatic Compound Fidelity, Taxonomy 4 nhóm lỗi, Wilcoxon/Bootstrap).
- `nac1_benchmark/run_nac1_benchmark.py`: Script chạy `--mode build-baseline` và `--mode compare`.
- `nac1_benchmark/ocr_colab_template.py`: Khung chạy OCR mới trên tập 486 trang ảnh manifest.
- `nac1_benchmark/docs/annotation_rubric_diplomatic.md`: Quy chuẩn Nấc 1 (những gì phải giữ nguyên vs. những gì phải sửa).
- `nac1_benchmark/docs/ocr_models_literature_synthesis.md`: Tổng hợp bài học chọn engine OCR từ tài liệu tham khảo của dự án.
