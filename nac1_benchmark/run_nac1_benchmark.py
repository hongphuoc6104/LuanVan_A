#!/usr/bin/env python3
"""
Benchmark chuẩn cho Nấc 1 (Diplomatic OCR — giữ nguyên văn bản in gốc & từ viết dính như sách).
Chạy trên Google Colab CPU:
  1) --mode build-baseline : đóng băng số liệu Baseline (1A Page-level & 1B Frozen 494) và tạo manifest trang ảnh GT.
  2) --mode compare        : chấm điểm một mô hình OCR mới (--pred-pages hoặc --pred-blocks) so với baseline theo 5 tiêu chí.
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Pipe02Block03Extractor import parse_species_block
from nac1_benchmark.metrics_nac1 import (
    compute_4group_error_taxonomy,
    compute_cmer_and_semcer,
    compute_corpus_and_macro_metrics,
    compute_diplomatic_compound_fidelity,
    compute_entity_preservation,
    paired_stat_tests,
)

GT_PATH = os.path.join(ROOT_DIR, "DataAndOther", "Data02CorrectGroundTruthPrepared.json")
COMPOUNDS_PATH = os.path.join(ROOT_DIR, "DataAndOther", "Data02CorrectCompounds.json")
UNIGRAM_PATH = os.path.join(ROOT_DIR, "DataAndOther", "Data02CorrectUnigram.txt")
WHITELIST_PATH = os.path.join(ROOT_DIR, "DataAndOther", "Data02CorrectWhitelist.txt")
PAGES_PATH = os.path.join(ROOT_DIR, "DataAndOther", "Data03PrepPages.json")
SPECIES_PAGES_PATH = os.path.join(ROOT_DIR, "DataAndOther", "Exp03SpeciesWithPagesV2.json")

DATA_OUT_DIR = os.path.join(ROOT_DIR, "nac1_benchmark", "data")
RES_OUT_DIR = os.path.join(ROOT_DIR, "nac1_benchmark", "results")

THRESHOLDS = {
    "micro_cer_pass_lt": 1.50,
    "micro_cer_excellent_lt": 1.00,
    "micro_wer_pass_lt": 8.00,
    "micro_wer_excellent_lt": 5.00,
    "entity_pres_pass_ge": 98.00,
    "block_yield_pass_ge": 99.50,
    "unwanted_split_pass_le": 1.00,
}

# Các mẫu regex làm sạch đầu/cuối trang theo Pipe02Block01CleanPatterns.py (có neo đầu dòng cho notes)
_PAT_BOOK_TITLE = re.compile(
    r"^(?:\d{1,4}\s*[-.]?\s*)?(?:C[âaậyanyhy]+|Chy)\s*c[ỏoóọõ]\s*V[iệeê]+t\s*n[aâ]m(?:\s*[-.]?\s*\d{1,4})?\s*$",
    re.IGNORECASE,
)
_PAT_FAMILY_HDR = re.compile(
    r"^\s*[a-z]+(?:aceae|idae|ales|eae|iferae|oideae)\s*[-.]?\s*\d{1,4}\b",
    re.IGNORECASE,
)
_PAT_APPENDIX = re.compile(r"^Phụ\s*trang\s*\d+$", re.IGNORECASE)
_PAT_NOTES = re.compile(r"^\s*\**\s*\(?\s*xem\s*(?:chú|thêm)", re.IGNORECASE)
_BLOCK_HDR_RE = re.compile(r"^(\d+(?:\.\d+)?[a-z]?)\s*[-.]?\s*([A-Z][a-z]{3,}(?:\s+[a-z\-]+)+)", re.MULTILINE)


def normalize_idx(val) -> str:
    return re.sub(r"[^\w]", "", str(val or "")).lower()


def parse_book_num(idx_str):
    m = re.match(r"(\d+)", str(idx_str or ""))
    return int(m.group(1)) if m else None


def volume_bucket(idx_str) -> str:
    n = parse_book_num(idx_str) or 0
    if 1 <= n <= 4175:
        return "Vol1 (1-4175)"
    if 4176 <= n <= 8158:
        return "Vol2 (4176-8158)"
    return "Vol3 (8159+)"


def volume_from_page(page_str: str) -> int | None:
    m = re.match(r"vol(\d+)_p\d+", str(page_str or ""), re.IGNORECASE)
    return int(m.group(1)) if m else None


def drive_img_from_page(page_str: str) -> str:
    v = volume_from_page(page_str)
    if v is None:
        return ""
    return f"/content/drive/MyDrive/THESIS/OCR/VOL{v}/images/{page_str}.png"


def load_vocab_and_compounds():
    compounds_map = json.load(open(COMPOUNDS_PATH, encoding="utf-8"))
    vocab = set(compounds_map.keys())
    for ln in open(UNIGRAM_PATH, encoding="utf-8"):
        parts = ln.strip().split()
        if parts:
            vocab.add(parts[0].lower())
    for ln in open(WHITELIST_PATH, encoding="utf-8"):
        w = ln.strip().lower()
        if w:
            vocab.add(w)
    return compounds_map, vocab


def clean_page_lines(content: str) -> str:
    kept = []
    for ln in (content or "").splitlines():
        s = ln.strip()
        if _PAT_BOOK_TITLE.match(s) or _PAT_FAMILY_HDR.match(s) or _PAT_APPENDIX.match(s) or _PAT_NOTES.match(s):
            continue
        kept.append(ln)
    return "\n".join(kept)


def extract_blocks_from_pages(pages_list):
    """
    Chạy Pipe02Block01 + Pipe02Block04 + Pipe02Block03 trên danh sách các trang [{"page":..., "content":...}].
    Trả về (parsed_blocks, extraction_stats).
    """
    chunks = []
    page_spans = []  # (start_char, end_char, page_name)
    cursor = 0
    for rec in pages_list:
        page_name = rec.get("page", "")
        cleaned = clean_page_lines(rec.get("content", ""))
        if not cleaned.endswith("\n"):
            cleaned += "\n"
        start = cursor
        chunks.append(cleaned)
        cursor += len(cleaned)
        page_spans.append((start, cursor, page_name))

    full_text = "".join(chunks)
    matches = list(_BLOCK_HDR_RE.finditer(full_text))

    # Con trỏ tìm page bắt đầu của mỗi match theo thứ tự tăng dần
    span_idx = 0
    n_spans = len(page_spans)

    parsed_blocks = []
    sep_counts = Counter()
    conf_counts = Counter()
    blocks_by_index = {}

    for i, m in enumerate(matches):
        start_pos = m.start()
        end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        raw_block = full_text[start_pos:end_pos].strip()

        while span_idx + 1 < n_spans and page_spans[span_idx][1] <= start_pos:
            span_idx += 1
        start_page = page_spans[span_idx][2] if n_spans else ""

        parsed = parse_species_block(raw_block)
        if not parsed:
            continue
        parsed["page"] = start_page
        parsed["raw_block"] = raw_block
        parsed_blocks.append(parsed)
        sep_counts[parsed.get("_sep", "none")] += 1
        conf_counts[parsed.get("_confidence", "low")] += 1

        idx_norm = normalize_idx(parsed["index"])
        if idx_norm and idx_norm not in blocks_by_index:
            blocks_by_index[idx_norm] = parsed

    stats = {
        "input_pages_count": len(pages_list),
        "raw_regex_matches": len(matches),
        "parsed_blocks_count": len(parsed_blocks),
        "blocks_with_nonempty_desc_vi": sum(1 for b in parsed_blocks if b.get("description_vi", "").strip()),
        "separator_distribution": dict(sep_counts),
        "confidence_distribution": dict(conf_counts),
    }
    return parsed_blocks, blocks_by_index, stats


def evaluate_predictions(name, preds, truths, compounds_map, real_word_vocab, indices, block_yield_info=None, ref_raws_for_baseline=None):
    corpus_m = compute_corpus_and_macro_metrics(truths, preds)
    ent_m = compute_entity_preservation(truths, preds)
    comp_m = compute_diplomatic_compound_fidelity(preds, truths, compounds_map)
    sem_m = compute_cmer_and_semcer(preds, truths, real_word_vocab=real_word_vocab)
    tax_m = compute_4group_error_taxonomy(preds, truths, top_k=15)

    # Phân tầng theo Tập 1 / 2 / 3
    by_vol = defaultdict(lambda: {"preds": [], "truths": []})
    for idx_s, p, t in zip(indices, preds, truths):
        vb = volume_bucket(idx_s)
        by_vol[vb]["preds"].append(p)
        by_vol[vb]["truths"].append(t)

    vol_breakdown = {}
    for vb, grp in sorted(by_vol.items()):
        vm = compute_corpus_and_macro_metrics(grp["truths"], grp["preds"])
        ve = compute_entity_preservation(grp["truths"], grp["preds"])
        vc = compute_diplomatic_compound_fidelity(grp["preds"], grp["truths"], compounds_map)
        vol_breakdown[vb] = {
            "n_samples": vm["n_samples"],
            "micro_cer_pct": vm["micro_cer_pct"],
            "micro_wer_pct": vm["micro_wer_pct"],
            "macro_cer_pct": vm["macro_cer_pct"],
            "macro_wer_pct": vm["macro_wer_pct"],
            "entity_preservation_pct": ve["entity_preservation_pct"],
            "compound_stickiness_preservation_pct": vc["compound_stickiness_preservation_pct"],
            "unwanted_compound_split_rate_pct": vc["unwanted_compound_split_rate_pct"],
        }

    # Loại bỏ mảng chi tiết từng mẫu khỏi bản lưu gọn nhưng giữ lại để test thống kê
    sample_cers = corpus_m.pop("sample_cers")
    sample_wers = corpus_m.pop("sample_wers")

    out = {
        "model_name": name,
        "overall": {
            **corpus_m,
            **sem_m,
            **ent_m,
            "compound_stickiness_preservation_pct": comp_m["compound_stickiness_preservation_pct"],
            "unwanted_compound_split_rate_pct": comp_m["unwanted_compound_split_rate_pct"],
            "total_diplomatic_compounds": comp_m["total_diplomatic_compounds"],
            "preserved_sticky_compounds": comp_m["preserved_sticky_compounds"],
            "unwanted_split_compounds": comp_m["unwanted_split_compounds"],
        },
        "by_volume": vol_breakdown,
        "error_taxonomy": tax_m,
        "unwanted_split_examples": comp_m["unwanted_split_examples"],
    }
    if block_yield_info is not None:
        out["block_extraction_yield"] = block_yield_info

    # Kiểm tra PASS/FAIL theo 5 tiêu chí Nấc 1
    cer_val = out["overall"]["micro_cer_pct"]
    wer_val = out["overall"]["micro_wer_pct"]
    ent_val = out["overall"]["entity_preservation_pct"]
    split_val = out["overall"]["unwanted_compound_split_rate_pct"]
    yield_val = (block_yield_info or {}).get("gt_index_coverage_pct")

    checks = {
        "1_micro_cer_lt_1_50": cer_val < THRESHOLDS["micro_cer_pass_lt"],
        "2_micro_wer_lt_8_00": wer_val < THRESHOLDS["micro_wer_pass_lt"],
        "3_entity_preservation_ge_98_00": ent_val >= THRESHOLDS["entity_pres_pass_ge"],
        "4_block_yield_ge_99_50": (yield_val >= THRESHOLDS["block_yield_pass_ge"]) if yield_val is not None else None,
        "5_unwanted_compound_split_le_1_00": split_val <= THRESHOLDS["unwanted_split_pass_le"],
    }
    required_bools = [v for v in checks.values() if v is not None]
    out["acceptance_gate"] = {
        "thresholds": THRESHOLDS,
        "checks": checks,
        "all_passed": all(required_bools),
    }

    if ref_raws_for_baseline is not None:
        ref_m = compute_corpus_and_macro_metrics(truths, ref_raws_for_baseline)
        out["stat_test_vs_baseline_1B"] = {
            "cer_paired_test": paired_stat_tests(ref_m["sample_cers"], sample_cers, seed=42),
            "wer_paired_test": paired_stat_tests(ref_m["sample_wers"], sample_wers, seed=42),
        }

    return out, sample_cers, sample_wers


def build_gt_page_manifest(gt_data, blocks_by_index_1a):
    sp_pages = json.load(open(SPECIES_PAGES_PATH, encoding="utf-8"))
    page_by_norm_idx = {}
    for rec in sp_pages:
        k = normalize_idx(rec.get("index"))
        if k and rec.get("page"):
            page_by_norm_idx[k] = rec["page"]

    manifest = []
    unique_pages = set()
    missing_page_count = 0

    for i, item in enumerate(gt_data):
        raw_idx = str(item.get("index", ""))
        norm_idx = normalize_idx(raw_idx)
        page = page_by_norm_idx.get(norm_idx) or (blocks_by_index_1a.get(norm_idx) or {}).get("page") or ""
        if page:
            unique_pages.add(page)
        else:
            missing_page_count += 1
        vol = volume_from_page(page)
        manifest.append({
            "gt_pos": i,
            "index": raw_idx,
            "norm_index": norm_idx,
            "scientific_name": item.get("scientific_name", ""),
            "volume_bucket": volume_bucket(raw_idx),
            "volume": vol,
            "page": page,
            "drive_img_path": drive_img_from_page(page),
            "in_pipe02_from_pages": norm_idx in blocks_by_index_1a,
        })

    manifest_summary = {
        "total_gt_samples": len(gt_data),
        "mapped_with_page": len(gt_data) - missing_page_count,
        "missing_page": missing_page_count,
        "unique_pages_needed": len(unique_pages),
        "unique_pages_sorted": sorted(unique_pages),
        "samples": manifest,
    }
    return manifest_summary


def render_baseline_markdown(b1b, b1a, manifest_summary, pipe02_full_stats):
    o1b = b1b["overall"]
    o1a = b1a["overall"]
    lines = [
        "# Báo cáo Baseline Nấc 1 (Diplomatic OCR) — Tesseract 4.1.1",
        "",
        "Tài liệu này đóng băng kết quả thực nghiệm đo trên Google Colab CPU làm mốc chuẩn đối chiếu khi thử nghiệm các mô hình OCR mới ở Nấc 1 (đọc nguyên bản sách giấy, giữ nguyên từ ghép viết dính).",
        "",
        "## 1. Hai mốc Baseline hiện có của dự án",
        "- **Baseline 1B (`Thesis_Frozen_Block_OCR_494`)**: Cột `original` trong `Data02CorrectGroundTruthPrepared.json` (`494` mẫu — mốc chuẩn luận văn dùng để đánh giá).",
        f"- **Baseline 1A (`Pipe01_PageLevel_Otsu_OCR`)**: Văn bản cắt tự động từ `Data03PrepPages.json` (`{pipe02_full_stats['input_pages_count']}` trang OCR từ `Pipe01OcrRun.ipynb`) qua bộ cắt khối `Pipe02` trên các mẫu khớp chỉ số (`{o1a['n_samples']}/494` mẫu).",
        f"- **Phạm vi ảnh cần OCR lại khi test mô hình mới**: `{manifest_summary['mapped_with_page']}/494` mẫu GT đã ánh xạ được về **`{manifest_summary['unique_pages_needed']}` trang ảnh `.png` duy nhất** (xem `nac1_benchmark/data/nac1_gt494_pages_manifest.json`).",
        "",
        "## 2. Bảng tổng hợp Chỉ số Baseline vs. Ngưỡng Nghiệm thu Nấc 1",
        "",
        "| Chỉ số Nấc 1 | Baseline 1B (494 mẫu gốc) | Baseline 1A (Cắt từ Pages.json) | Ngưỡng ĐẠT (PASS) | Ngưỡng Xuất sắc |",
        "|---|---:|---:|---:|---:|",
        f"| **Micro CER (%)** | `{o1b['micro_cer_pct']:.2f}%` | `{o1a['micro_cer_pct']:.2f}%` | **`< 1.50%`** | **`< 1.00%`** |",
        f"| **Macro CER (%)** | `{o1b['macro_cer_pct']:.2f}%` | `{o1a['macro_cer_pct']:.2f}%` | — | — |",
        f"| **Micro WER (%)** | `{o1b['micro_wer_pct']:.2f}%` | `{o1a['micro_wer_pct']:.2f}%` | **`< 8.00%`** | **`< 5.00%`** |",
        f"| **Macro WER (%)** | `{o1b['macro_wer_pct']:.2f}%` | `{o1a['macro_wer_pct']:.2f}%` | — | — |",
        f"| **semCER (%)** | `{o1b['semcer_pct']:.2f}%` | `{o1a['semcer_pct']:.2f}%` | `< 1.50%` | `< 1.00%` |",
        f"| **Bảo toàn thực thể khoa học (%)** | `{o1b['entity_preservation_pct']:.2f}%` | `{o1a['entity_preservation_pct']:.2f}%` | **`>= 98.00%`** | `>= 99.00%` |",
        f"| **Giữ nguyên từ dính (`Compounds`) (%)** | `{o1b['compound_stickiness_preservation_pct']:.2f}%` | `{o1a['compound_stickiness_preservation_pct']:.2f}%` | `>= 97.00%` | `>= 99.00%` |",
        f"| **Tỷ lệ tự tách từ dính ngoài ý muốn (%)** | `{o1b['unwanted_compound_split_rate_pct']:.2f}%` | `{o1a['unwanted_compound_split_rate_pct']:.2f}%` | **`<= 1.00%`** | `<= 0.50%` |",
        f"| **Block Yield trên tập GT (%)** | `100.00%` (đã cắt sẵn) | `{b1a['block_extraction_yield']['gt_index_coverage_pct']:.2f}%` | **`>= 99.50%`** | `100.00%` |",
        "",
        "## 3. Phân tầng Baseline 1B theo từng Tập sách",
        "",
        "| Tập sách | Số mẫu | Micro CER | Micro WER | Macro CER | Macro WER | Entity Pres. | Giữ từ dính |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for vb, vm in b1b["by_volume"].items():
        lines.append(
            f"| {vb} | {vm['n_samples']} | `{vm['micro_cer_pct']:.2f}%` | `{vm['micro_wer_pct']:.2f}%` "
            f"| `{vm['macro_cer_pct']:.2f}%` | `{vm['macro_wer_pct']:.2f}%` | `{vm['entity_preservation_pct']:.2f}%` "
            f"| `{vm['compound_stickiness_preservation_pct']:.2f}%` |"
        )

    lines.extend([
        "",
        "## 4. Phân loại 4 Nhóm Lỗi OCR trên Baseline 1B (494 mẫu)",
        "",
        "| Nhóm lỗi OCR | Số từ lỗi | Tỷ trọng |",
        "|---|---:|---:|",
    ])
    tot_w_err = max(b1b["error_taxonomy"]["total_error_words"], 1)
    for k, cnt in sorted(b1b["error_taxonomy"]["word_error_taxonomy_counts"].items()):
        lines.append(f"| `{k}` | {cnt} | `{cnt / tot_w_err * 100:.2f}%` |")

    lines.extend([
        "",
        "## 5. Thống kê Pipe02 Block Extraction trên toàn bộ 2.873 trang (`Data03PrepPages.json`)",
        f"- Tổng số trang đầu vào: `{pipe02_full_stats['input_pages_count']}`",
        f"- Số khối khớp Regex đầu mục loài: `{pipe02_full_stats['raw_regex_matches']}`",
        f"- Số khối phân tích thành công qua `parse_species_block`: `{pipe02_full_stats['parsed_blocks_count']}`",
        f"- Số khối có `description_vi` khác rỗng: `{pipe02_full_stats['blocks_with_nonempty_desc_vi']}`",
        f"- Phân bố separator: `{pipe02_full_stats['separator_distribution']}`",
        "",
    ])
    return "\n".join(lines)


def render_compare_markdown(res, baseline_1b):
    o = res["overall"]
    b = baseline_1b["overall"]
    gate = res["acceptance_gate"]
    st = res.get("stat_test_vs_baseline_1B", {})
    lines = [
        f"# Báo cáo So sánh Mô hình OCR Nấc 1: `{res['model_name']}`",
        "",
        f"**Kết luận Nghiệm thu 5 Tiêu chí:** **{'ĐẠT (PASS)' if gate['all_passed'] else 'CHƯA ĐẠT (FAIL)'}**",
        "",
        "| Chỉ số | Baseline 1B (Tesseract) | Mô hình Mới | Chênh lệch | Tiêu chí PASS |",
        "|---|---:|---:|---:|---|",
        f"| **Micro CER (%)** | `{b['micro_cer_pct']:.2f}%` | `{o['micro_cer_pct']:.2f}%` | `{o['micro_cer_pct'] - b['micro_cer_pct']:+.2f}%` | `< 1.50%` ({'PASS' if gate['checks']['1_micro_cer_lt_1_50'] else 'FAIL'}) |",
        f"| **Micro WER (%)** | `{b['micro_wer_pct']:.2f}%` | `{o['micro_wer_pct']:.2f}%` | `{o['micro_wer_pct'] - b['micro_wer_pct']:+.2f}%` | `< 8.00%` ({'PASS' if gate['checks']['2_micro_wer_lt_8_00'] else 'FAIL'}) |",
        f"| **Entity Preservation (%)** | `{b['entity_preservation_pct']:.2f}%` | `{o['entity_preservation_pct']:.2f}%` | `{o['entity_preservation_pct'] - b['entity_preservation_pct']:+.2f}%` | `>= 98.00%` ({'PASS' if gate['checks']['3_entity_preservation_ge_98_00'] else 'FAIL'}) |",
        f"| **Unwanted Split Rate (%)** | `{b['unwanted_compound_split_rate_pct']:.2f}%` | `{o['unwanted_compound_split_rate_pct']:.2f}%` | `{o['unwanted_compound_split_rate_pct'] - b['unwanted_compound_split_rate_pct']:+.2f}%` | `<= 1.00%` ({'PASS' if gate['checks']['5_unwanted_compound_split_le_1_00'] else 'FAIL'}) |",
    ]
    if "block_extraction_yield" in res:
        yv = res["block_extraction_yield"].get("gt_index_coverage_pct", 0.0)
        lines.append(
            f"| **Block Yield trên GT (%)** | `100.00%` | `{yv:.2f}%` | `{yv - 100.0:+.2f}%` | `>= 99.50%` ({'PASS' if gate['checks']['4_block_yield_ge_99_50'] else 'FAIL'}) |"
        )
    if st:
        cer_st = st["cer_paired_test"]
        wer_st = st["wer_paired_test"]
        lines.extend([
            "",
            "## Kiểm định Thống kê Ghép cặp so với Baseline 1B",
            f"- **CER diff (Baseline - New):** `{cer_st['mean_diff_pct_pts']:+.3f}` điểm %, `Wilcoxon p = {cer_st['wilcoxon_p']:.3e}`, 95% CI `{cer_st['bootstrap_95ci']}`",
            f"- **WER diff (Baseline - New):** `{wer_st['mean_diff_pct_pts']:+.3f}` điểm %, `Wilcoxon p = {wer_st['wilcoxon_p']:.3e}`, 95% CI `{wer_st['bootstrap_95ci']}`",
        ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Benchmark Nấc 1 (Diplomatic OCR)")
    parser.add_argument("--mode", choices=["build-baseline", "compare"], required=True)
    parser.add_argument("--name", default="CandidateOCR", help="Tên mô hình OCR mới (khi --mode compare)")
    parser.add_argument("--pred-pages", default="", help="JSON danh sách [{page, content}]")
    parser.add_argument("--pred-blocks", default="", help="JSON danh sách [{index, description_vi|ocr_pred}]")
    args = parser.parse_args()

    os.makedirs(DATA_OUT_DIR, exist_ok=True)
    os.makedirs(RES_OUT_DIR, exist_ok=True)

    gt_data = json.load(open(GT_PATH, encoding="utf-8"))
    compounds_map, real_word_vocab = load_vocab_and_compounds()

    indices_all = [str(item.get("index", "")) for item in gt_data]
    raws_all = [item.get("original", "") for item in gt_data]
    truths_all = [item.get("truth", "").replace("_", "") for item in gt_data]

    if args.mode == "build-baseline":
        print("[1/4] Đang chạy Pipe02 trên Data03PrepPages.json (2.873 trang)...")
        pages_data = json.load(open(PAGES_PATH, encoding="utf-8"))
        _, blocks_by_idx_1a, pipe02_stats = extract_blocks_from_pages(pages_data)

        print("[2/4] Đang đánh giá Baseline 1B (494 mẫu gốc)...")
        b1b, _, _ = evaluate_predictions(
            "Baseline_1B_Tesseract411_Frozen494",
            raws_all,
            truths_all,
            compounds_map,
            real_word_vocab,
            indices_all,
            block_yield_info={"gt_index_coverage_pct": 100.0, "matched_gt_samples": len(gt_data), "total_gt_samples": len(gt_data)},
        )

        print("[3/4] Đang đánh giá Baseline 1A (cắt từ Data03PrepPages.json)...")
        idx_1a, pred_1a, truth_1a = [], [], []
        for item in gt_data:
            k = normalize_idx(item.get("index"))
            blk = blocks_by_idx_1a.get(k)
            if blk and blk.get("description_vi", "").strip():
                idx_1a.append(str(item.get("index", "")))
                pred_1a.append(blk["description_vi"])
                truth_1a.append(item.get("truth", "").replace("_", ""))

        yield_1a = {
            **pipe02_stats,
            "matched_gt_samples": len(idx_1a),
            "total_gt_samples": len(gt_data),
            "gt_index_coverage_pct": round(len(idx_1a) / max(len(gt_data), 1) * 100.0, 2),
        }
        b1a, _, _ = evaluate_predictions(
            "Baseline_1A_Tesseract411_PageLevelPipe02",
            pred_1a,
            truth_1a,
            compounds_map,
            real_word_vocab,
            idx_1a,
            block_yield_info=yield_1a,
        )

        print("[4/4] Đang xuất manifest trang ảnh GT & báo cáo Baseline...")
        manifest_summary = build_gt_page_manifest(gt_data, blocks_by_idx_1a)

        manifest_json = os.path.join(DATA_OUT_DIR, "nac1_gt494_pages_manifest.json")
        with open(manifest_json, "w", encoding="utf-8") as f:
            json.dump(manifest_summary, f, ensure_ascii=False, indent=2)

        manifest_csv = os.path.join(DATA_OUT_DIR, "nac1_gt494_pages_manifest.csv")
        with open(manifest_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["gt_pos", "index", "norm_index", "scientific_name", "volume_bucket", "volume", "page", "drive_img_path", "in_pipe02_from_pages"],
            )
            writer.writeheader()
            writer.writerows(manifest_summary["samples"])

        baseline_bundle = {
            "seed": 42,
            "baseline_1B": b1b,
            "baseline_1A": b1a,
            "pipe02_full_corpus_stats": pipe02_stats,
            "gt_manifest_stats": {
                "total_gt_samples": manifest_summary["total_gt_samples"],
                "mapped_with_page": manifest_summary["mapped_with_page"],
                "missing_page": manifest_summary["missing_page"],
                "unique_pages_needed": manifest_summary["unique_pages_needed"],
            },
        }
        base_json_path = os.path.join(RES_OUT_DIR, "baseline_nac1_tesseract411.json")
        with open(base_json_path, "w", encoding="utf-8") as f:
            json.dump(baseline_bundle, f, ensure_ascii=False, indent=2)

        base_md_path = os.path.join(RES_OUT_DIR, "BASELINE_NAC1_REPORT.md")
        with open(base_md_path, "w", encoding="utf-8") as f:
            f.write(render_baseline_markdown(b1b, b1a, manifest_summary, pipe02_stats))

        print(f"Hoan tat! Baseline 1B: Micro CER={b1b['overall']['micro_cer_pct']}% | Micro WER={b1b['overall']['micro_wer_pct']}%")
        print(f"Baseline 1A ({len(idx_1a)}/{len(gt_data)} mau): Micro CER={b1a['overall']['micro_cer_pct']}% | Micro WER={b1a['overall']['micro_wer_pct']}%")
        print(f"So trang anh duy nhat can OCR cho 494 mau GT: {manifest_summary['unique_pages_needed']}")
        return

    # Chế độ compare
    base_json_path = os.path.join(RES_OUT_DIR, "baseline_nac1_tesseract411.json")
    baseline_bundle = json.load(open(base_json_path, encoding="utf-8"))
    baseline_1b = baseline_bundle["baseline_1B"]

    pred_map = {}
    yield_info = None
    if args.pred_pages:
        pages_in = json.load(open(args.pred_pages, encoding="utf-8"))
        _, blocks_by_idx, pstats = extract_blocks_from_pages(pages_in)
        for k, blk in blocks_by_idx.items():
            if blk.get("description_vi", "").strip():
                pred_map[k] = blk["description_vi"]
        yield_info = pstats
    elif args.pred_blocks:
        blocks_in = json.load(open(args.pred_blocks, encoding="utf-8"))
        for blk in blocks_in:
            k = normalize_idx(blk.get("index"))
            txt = blk.get("description_vi") or blk.get("ocr_pred") or blk.get("text") or ""
            if k and txt.strip():
                pred_map[k] = txt.strip()
        yield_info = {"input_blocks_count": len(blocks_in)}
    else:
        raise SystemExit("Cần truyền --pred-pages hoặc --pred-blocks khi dùng --mode compare.")

    # Chỉ chấm trên các mẫu có mặt trong dự đoán nếu test tập con trang, hoặc toàn bộ 494 nếu khớp đủ
    matched_idx, matched_raw, matched_pred, matched_truth = [], [], [], []
    for item in gt_data:
        k = normalize_idx(item.get("index"))
        if k in pred_map:
            matched_idx.append(str(item.get("index", "")))
            matched_raw.append(item.get("original", ""))
            matched_pred.append(pred_map[k])
            matched_truth.append(item.get("truth", "").replace("_", ""))

    if not matched_pred:
        raise SystemExit("Không khớp được mẫu GT nào theo chỉ số (index).")

    if yield_info is None:
        yield_info = {}
    yield_info["matched_gt_samples"] = len(matched_pred)
    yield_info["total_gt_samples"] = len(gt_data)
    yield_info["gt_index_coverage_pct"] = round(len(matched_pred) / max(len(gt_data), 1) * 100.0, 2)

    res, _, _ = evaluate_predictions(
        args.name,
        matched_pred,
        matched_truth,
        compounds_map,
        real_word_vocab,
        matched_idx,
        block_yield_info=yield_info,
        ref_raws_for_baseline=matched_raw,
    )

    slug = re.sub(r"[^a-z0-9_]+", "_", args.name.lower()).strip("_")
    out_json = os.path.join(RES_OUT_DIR, f"compare_{slug}.json")
    out_md = os.path.join(RES_OUT_DIR, f"compare_{slug}.md")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(render_compare_markdown(res, baseline_1b))

    print(f"[{args.name}] Matched={len(matched_pred)}/{len(gt_data)} | Micro CER={res['overall']['micro_cer_pct']}% | Micro WER={res['overall']['micro_wer_pct']}% | PASS={res['acceptance_gate']['all_passed']}")


if __name__ == "__main__":
    main()
