#!/usr/bin/env python3
"""
Template chạy thử mô hình OCR mới trên Google Colab (CPU hoặc GPU) cho Nấc 1.
Đọc danh sách trang ảnh từ nac1_benchmark/data/nac1_gt494_pages_manifest.json,
chạy OCR trên tập trang ảnh .png tại Google Drive và xuất file JSON chuẩn [{"page", "content"}]
để chấm điểm bằng:
  python3 nac1_benchmark/run_nac1_benchmark.py --mode compare --name "<ModelName>" --pred-pages <out.json>
"""
import argparse
import json
import os
from tqdm import tqdm


# Prompt chuẩn hóa Nấc 1 nếu thử nghiệm với VLM (Gemini / Qwen-VL / GPT-4o)
NAC1_DIPLOMATIC_VLM_PROMPT = """Bạn là hệ thống số hóa sách thực vật học tiếng Việt cổ (bộ sách Cây cỏ Việt Nam, 1999-2000).
Hãy chép lại NGUYÊN VĂN 100% văn bản trong trang ảnh theo đúng quy tắc Nấc 1 (Diplomatic Transcription):
1. Đọc đúng từng ký tự, dấu thanh tiếng Việt, tên khoa học tiếng Latin kèm tên tác giả có dấu Âu, số đo, đơn vị (mm, cm, μ), phân số (1/2), công thức (2n=200), số La Mã (I-XII), và phần tóm tắt tiếng Anh ở cuối mỗi loài.
2. TUYỆT ĐỐI GIỮ NGUYÊN các từ ghép viết dính trong sách (ví dụ: bàotử, đạimộc, tiểumộc, lưỡngphân, Quảngtrị, Đàlạt...). KHÔNG được tự ý tách ra thành từ có dấu cách.
3. KHÔNG được hiện đại hóa chính tả cổ (giữ nguyên: chánh, trái, hột, bìa, pháthãn, dựa lộ...).
4. Giữ nguyên số thứ tự loài ở đầu dòng (ví dụ: "1 - ", "28 - ") và cấu trúc xuống dòng.
5. Bỏ qua hình vẽ minh họa cây cỏ, không sinh ký tự rác. Chỉ trả về văn bản thuần túy."""


def ocr_page_tesseract_clean(img_path: str) -> str:
    """Ví dụ A: Tesseract 4/5 nhưng bỏ bước lọc Otsu gắt để tránh đứt dấu hỏi/ngã."""
    import cv2
    import pytesseract

    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return ""
    # Chỉ khử nhiễu nhẹ và giữ ảnh xám 8-bit cho bộ LSTM của Tesseract
    img = cv2.fastNlMeansDenoising(img, h=3)
    return pytesseract.image_to_string(img, lang="vie", config=r"--psm 1").strip()


def ocr_page_custom_placeholder(img_path: str) -> str:
    """
    Thay hàm này bằng mô hình OCR bạn muốn thử nghiệm (PaddleOCR, VietOCR, Surya, Qwen2.5-VL, Gemini...).
    """
    raise NotImplementedError("Hãy cài đặt logic gọi mô hình OCR mới tại đây hoặc chọn --engine tesseract_clean.")


def main():
    parser = argparse.ArgumentParser(description="Chạy OCR thử nghiệm Nấc 1 trên danh sách trang manifest")
    parser.add_argument("--manifest", default="nac1_benchmark/data/nac1_gt494_pages_manifest.json")
    parser.add_argument("--drive-ocr-root", default="/content/drive/MyDrive/THESIS/OCR")
    parser.add_argument("--engine", choices=["tesseract_clean", "custom"], default="tesseract_clean")
    parser.add_argument("--limit", type=int, default=0, help="Giới hạn số trang chạy thử (0 = toàn bộ manifest)")
    parser.add_argument("--out", default="nac1_benchmark/results/pages_candidate.json")
    args = parser.parse_args()

    manifest = json.load(open(args.manifest, encoding="utf-8"))
    pages = manifest["unique_pages_sorted"]
    if args.limit > 0:
        pages = pages[:args.limit]

    results = []
    for page_name in tqdm(pages, desc=f"OCR ({args.engine})"):
        vol_num = page_name.split("_")[0].replace("vol", "")
        img_path = os.path.join(args.drive_ocr_root, f"VOL{vol_num}", "images", f"{page_name}.png")
        if not os.path.exists(img_path):
            print(f"[CANH BAO] Khong thay anh: {img_path}")
            continue
        if args.engine == "tesseract_clean":
            txt = ocr_page_tesseract_clean(img_path)
        else:
            txt = ocr_page_custom_placeholder(img_path)
        results.append({"page": page_name, "content": txt})

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Da xuat {len(results)} trang vao {args.out}")


if __name__ == "__main__":
    main()
