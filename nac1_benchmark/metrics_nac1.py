#!/usr/bin/env python3
"""
Bộ chỉ số đánh giá chuẩn hóa cho Nấc 1 (Diplomatic OCR — giữ nguyên nguyên bản sách):
- clean_for_metric (chuẩn hóa Unicode dash, dấu nhân ×, khoảng trắng dấu thập phân, bỏ '_')
- Micro & Macro WER / CER (toàn tập & phân tầng theo Tập 1 / Tập 2 / Tập 3)
- Bảo toàn thực thể khoa học (Entity Preservation: phân số, kích thước, đơn vị, La Mã, 2n=, dưới loài)
- Bảo toàn từ ghép viết dính chủ đích (Diplomatic Compound Fidelity & Unwanted Compound Split Rate)
- Phân loại lỗi 4 nhóm (Diacritic/Tone, Visual Char Confusion, Whitespace Split/Merge, Junk/Symbol) + Top cặp nhầm ký tự
- cMER & semCER (Severity-Weighted CER)
- Kiểm định ý nghĩa thống kê ghép cặp: Wilcoxon signed-rank + Bootstrap 95% CI (seed=42)
"""
import re
from collections import Counter
import numpy as np
from scipy.stats import wilcoxon
from jiwer import wer, cer
from rapidfuzz.distance import Levenshtein


VIET_ACCENT_SRC = "àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
VIET_ACCENT_DST = "aaaaaaaaaaaaaaaaaeeeeeeeeeeeiiiiiooooooooooooooooouuuuuuuuuuuyyyyyd"
_TRANS_TABLE = str.maketrans(VIET_ACCENT_SRC, VIET_ACCENT_DST)

TECH_ENTITY_RE = re.compile(
    r"\b\d+/\d+\b"
    r"|\b\d+\(\d+\)"
    r"|\b\d+(?:,\d+)?(?:-\d+(?:,\d+)?)?\b"
    r"|\b(?:cm|mm|m|km|kg|g|ml|l|µm|μm|µ|μ|dm|°c)\b"
    r"|\b(?:i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)\b"
    r"|\b(?:\d*n|x)\s*=\s*\d+"
    r"|\b(?:var|subsp|ssp|f)\.\s*[a-z-]+"
    r"|\b[a-z]+-[a-z-]+\b",
    re.IGNORECASE,
)


def remove_diacritics(text: str) -> str:
    if not text:
        return ""
    return text.lower().translate(_TRANS_TABLE)


def clean_for_metric(text: str) -> str:
    """Chuẩn hóa định dạng kỹ thuật nhẹ, giữ nguyên ranh giới khoảng trắng giữa các từ."""
    if not text:
        return ""
    text = text.replace("_", "").lower().strip()
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    text = text.replace("×", "x")
    text = re.sub(r"(\d+)\s*/\s*(\d+)", r"\1/\2", text)
    text = re.sub(r"(\d+),\s+(\d+)", r"\1,\2", text)
    text = re.sub(r"([a-z0-9à-ỹ])\s*-\s*([a-z0-9à-ỹ])", r"\1-\2", text)
    text = re.sub(r"(\d+)\s*[xX]\s*(\d+)", r"\1x\2", text)
    text = re.sub(r"\s+([,.!?:;])", r"\1", text)
    text = re.sub(r"([([{])\s+", r"\1", text)
    text = re.sub(r"\s+([)\]}])", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _safe_wer(t: str, p: str) -> float:
    if not t and not p:
        return 0.0
    if not t:
        return 1.0
    return float(wer(t, p))


def _safe_cer(t: str, p: str) -> float:
    if not t and not p:
        return 0.0
    if not t:
        return 1.0
    return float(cer(t, p))


def compute_corpus_and_macro_metrics(truths, preds):
    c_truths = [clean_for_metric(t) for t in truths]
    c_preds = [clean_for_metric(p) for p in preds]

    micro_wer = float(wer(c_truths, c_preds)) * 100.0
    micro_cer = float(cer(c_truths, c_preds)) * 100.0

    sample_wers = [_safe_wer(tc, pc) for tc, pc in zip(c_truths, c_preds)]
    sample_cers = [_safe_cer(tc, pc) for tc, pc in zip(c_truths, c_preds)]

    macro_wer = float(np.mean(sample_wers)) * 100.0
    macro_cer = float(np.mean(sample_cers)) * 100.0

    return {
        "n_samples": len(truths),
        "micro_wer_pct": round(micro_wer, 2),
        "micro_cer_pct": round(micro_cer, 2),
        "macro_wer_pct": round(macro_wer, 2),
        "macro_cer_pct": round(macro_cer, 2),
        "sample_wers": sample_wers,
        "sample_cers": sample_cers,
    }


def compute_entity_preservation(truths, preds):
    tot_ent = 0
    pres_ent = 0
    for t_txt, p_txt in zip(truths, preds):
        te = TECH_ENTITY_RE.findall(clean_for_metric(t_txt))
        pe = Counter(TECH_ENTITY_RE.findall(clean_for_metric(p_txt)))
        tot_ent += len(te)
        for e in te:
            if pe[e] > 0:
                pres_ent += 1
                pe[e] -= 1
    return {
        "total_entities": tot_ent,
        "preserved_entities": pres_ent,
        "entity_preservation_pct": round(pres_ent / max(tot_ent, 1) * 100.0, 2),
    }


def compute_diplomatic_compound_fidelity(preds, truths, compounds_map):
    """
    Đo khả năng giữ nguyên từ ghép viết dính chủ đích ở Nấc 1 (Diplomatic Layer):
    - compound_stickiness_preservation_pct: tỷ lệ từ ghép viết dính trong truth được giữ nguyên dạng dính ở pred.
    - unwanted_compound_split_rate_pct: tỷ lệ từ dính ở truth bị mô hình OCR tự ý tách rời thành dạng có dấu cách.
    """
    norm_map = {
        str(k).strip().lower(): re.sub(r"\s+", " ", str(v).strip().lower())
        for k, v in compounds_map.items()
        if str(k).strip() and str(v).strip()
    }
    sticky_keys = set(norm_map.keys())

    total_sticky = 0
    preserved_sticky = 0
    unwanted_splits = 0
    split_examples = []

    for idx, (p_raw, t_raw) in enumerate(zip(preds, truths)):
        t_clean = clean_for_metric(t_raw)
        p_clean = clean_for_metric(p_raw)

        t_tokens = [tok.strip(",.!?:;()[]{}") for tok in t_clean.split()]
        p_tokens = [tok.strip(",.!?:;()[]{}") for tok in p_clean.split()]

        t_sticky_counts = Counter(tok for tok in t_tokens if tok in sticky_keys)
        p_sticky_counts = Counter(tok for tok in p_tokens if tok in sticky_keys)

        p_plain = " " + re.sub(r"[,.!?:;()\[\]{}]", " ", p_clean) + " "
        t_plain = " " + re.sub(r"[,.!?:;()\[\]{}]", " ", t_clean) + " "

        for sticky_w, t_cnt in t_sticky_counts.items():
            total_sticky += t_cnt
            p_cnt = p_sticky_counts.get(sticky_w, 0)
            kept = min(t_cnt, p_cnt)
            preserved_sticky += kept
            missing = t_cnt - kept
            if missing > 0:
                spaced_w = norm_map[sticky_w]
                if " " in spaced_w:
                    p_sp = p_plain.count(f" {spaced_w} ")
                    t_sp = t_plain.count(f" {spaced_w} ")
                    extra_sp = max(0, p_sp - t_sp)
                    n_split = min(missing, extra_sp)
                    if n_split > 0:
                        unwanted_splits += n_split
                        if len(split_examples) < 15:
                            split_examples.append({
                                "sample_idx": idx,
                                "truth_sticky": sticky_w,
                                "pred_spaced": spaced_w,
                            })

    return {
        "total_diplomatic_compounds": total_sticky,
        "preserved_sticky_compounds": preserved_sticky,
        "compound_stickiness_preservation_pct": round(preserved_sticky / max(total_sticky, 1) * 100.0, 2),
        "unwanted_split_compounds": unwanted_splits,
        "unwanted_compound_split_rate_pct": round(unwanted_splits / max(total_sticky, 1) * 100.0, 2),
        "unwanted_split_examples": split_examples,
    }


def compute_4group_error_taxonomy(preds, truths, top_k=20):
    """Phân loại lỗi OCR Nấc 1 thành 4 nhóm + thống kê Top cặp nhầm ký tự."""
    word_groups = Counter()
    char_confusions = Counter()
    char_ops = Counter()
    total_truth_words = 0
    total_truth_chars = 0

    for p_raw, t_raw in zip(preds, truths):
        p_c = clean_for_metric(p_raw)
        t_c = clean_for_metric(t_raw)
        total_truth_chars += len(t_c)

        for op, i, j in Levenshtein.editops(p_c, t_c):
            char_ops[op] += 1
            if op == "replace":
                ch_p = p_c[i]
                ch_t = t_c[j]
                if ch_p != ch_t:
                    char_confusions[(ch_p, ch_t)] += 1

        p_toks = p_c.split()
        t_toks = t_c.split()
        total_truth_words += len(t_toks)

        for tag, i1, i2, j1, j2 in Levenshtein.opcodes(p_toks, t_toks):
            if tag == "equal":
                continue
            p_span = p_toks[i1:i2]
            t_span = t_toks[j1:j2]
            n_err = max(len(t_span), len(p_span), 1)
            if tag in ("insert", "delete") or len(p_span) != len(t_span):
                word_groups["3_whitespace_split_or_merge"] += n_err
            else:
                for pw, tw in zip(p_span, t_span):
                    if remove_diacritics(pw) == remove_diacritics(tw):
                        word_groups["1_diacritic_or_tone"] += 1
                    elif re.search(r"[^\w\sà-ỹ.,;:!?()/%\-]", pw) and not re.search(r"[^\w\sà-ỹ.,;:!?()/%\-]", tw):
                        word_groups["4_junk_or_symbol_noise"] += 1
                    else:
                        word_groups["2_visual_char_confusion"] += 1

    return {
        "total_truth_words": total_truth_words,
        "total_truth_chars": total_truth_chars,
        "total_error_words": sum(word_groups.values()),
        "word_error_taxonomy_counts": dict(word_groups),
        "char_edit_ops_counts": dict(char_ops),
        "top_char_confusions": [
            {"pred_char": a, "truth_char": b, "count": cnt}
            for (a, b), cnt in char_confusions.most_common(top_k)
        ],
    }


def compute_cmer_and_semcer(preds, truths, real_word_vocab=None):
    total_chars = 0
    total_cmer_edits = 0
    total_sem_cost = 0.0

    for p_raw, t_raw in zip(preds, truths):
        p = clean_for_metric(p_raw)
        t = clean_for_metric(t_raw)
        total_chars += len(t)
        total_cmer_edits += Levenshtein.distance(p, t)

        real_word_mask = None
        if real_word_vocab is not None and p != t:
            real_word_mask = [False] * max(len(p), 1)
            p_toks_set = set(p.split()) - set(t.split())
            if p_toks_set:
                for m in re.finditer(r"[^\s]+", p):
                    tok = m.group(0).strip(",.!?:;()[]{}")
                    if tok in p_toks_set and tok in real_word_vocab:
                        for pos in range(m.start(), m.end()):
                            real_word_mask[pos] = True

        for op, src_i, dst_j in Levenshtein.editops(p, t):
            ch_p = p[src_i] if src_i < len(p) else ""
            ch_t = t[dst_j] if dst_j < len(t) else ""
            if op == "replace":
                if ch_p.isdigit() or ch_t.isdigit() or ch_p == "/" or ch_t == "/":
                    w = 1.50
                elif ch_p in " ,.!?:;()[]-" and ch_t in " ,.!?:;()[]-":
                    w = 0.25
                elif remove_diacritics(ch_p) == remove_diacritics(ch_t):
                    w = 0.75
                else:
                    w = 1.00
                if real_word_mask and src_i < len(real_word_mask) and real_word_mask[src_i]:
                    w *= 1.25
            else:
                ch = ch_p or ch_t
                if ch.isdigit() or ch == "/":
                    w = 1.50
                elif ch in " ,.!?:;()[]-":
                    w = 0.25
                else:
                    w = 1.00
                if real_word_mask and src_i < len(real_word_mask) and real_word_mask[src_i]:
                    w *= 1.25
            total_sem_cost += w

    return {
        "cmer_pct": round(total_cmer_edits / max(total_chars, 1) * 100.0, 2),
        "semcer_pct": round(total_sem_cost / max(total_chars, 1) * 100.0, 2),
    }


def paired_stat_tests(values_a, values_b, seed=42, n_boot=10000):
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    diffs = (a - b) * 100.0

    if np.allclose(diffs, 0.0):
        return {"mean_diff_pct_pts": 0.0, "wilcoxon_p": 1.0, "bootstrap_95ci": [0.0, 0.0]}

    try:
        _, pval = wilcoxon(a, b, zero_method="wilcox")
        pval = float(pval)
    except Exception:
        pval = 1.0

    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return {
        "mean_diff_pct_pts": round(float(diffs.mean()), 3),
        "wilcoxon_p": pval,
        "bootstrap_95ci": [round(float(ci_low), 3), round(float(ci_high), 3)],
    }
