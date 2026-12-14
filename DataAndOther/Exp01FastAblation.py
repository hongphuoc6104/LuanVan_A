#!/usr/bin/env python3
"""
Fast Parallelized Execution of Experiment 1 on Colab CPU (Multiprocessing across CPU cores):
Identical leak-free 5-Fold Cross-Validation, Nested Val GridSearch, Bootstrapped Unlabeled Bigram LM (10,847 disjoint blocks),
12-Configuration Ablation Study, Dual Evaluation (Compound & Spaced), Wilcoxon tests, and Error Category Analysis.
"""
import subprocess
import sys

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "symspellpy", "pyahocorasick", "jiwer", "scipy", "numpy"]
)

import os
import re
import json
import time
import random
import concurrent.futures
import numpy as np
from scipy.stats import wilcoxon
from jiwer import wer, cer

# Reuse ModularCorrector, setup_colab_data, clean_for_metric, analyze_word_errors by importing or inline
sys.path.insert(0, "/content")


def _worker_clean_chunk(args):
    data_dir, texts = args
    try:
        from Exp01KfoldAblation import ModularCorrector
    except ImportError:
        from exp1_mod import ModularCorrector
    mc = ModularCorrector(data_dir)
    out = []
    for txt in texts:
        out.append(mc.correct_text(
            txt,
            use_masking=True, use_compound_join=True, use_window_merge=True,
            context_mode="none", use_phonetic=True, passes=1, expand_compounds=False
        ))
    return out


def main():
    t0 = time.time()
    # Import exp1_kfold_ablation module uploaded alongside or embedded
    print("[1/5] Preparing repository & pipeline data on Colab CPU VM...", flush=True)
    if not os.path.exists("/content/data-preparation"):
        subprocess.check_call([
            "git", "clone", "--filter=blob:none",
            "https://github.com/nhtdanh/data-preparation.git",
            "/content/data-preparation"
        ])
    if not os.path.exists("/content/pipeline_goc/SỬA LỖI"):
        os.makedirs("/content/pipeline_goc", exist_ok=True)
        cmd = 'cd /content/data-preparation && git archive 2b5f813 "SỬA LỖI" "TÁCH BLOCK" | tar -x -C /content/pipeline_goc'
        subprocess.check_call(["bash", "-c", cmd])

    try:
        from Exp01KfoldAblation import ModularCorrector, clean_for_metric, analyze_word_errors
    except ImportError:
        from exp1_mod import ModularCorrector, clean_for_metric, analyze_word_errors

    data_dir = "/content/pipeline_goc/SỬA LỖI/data"
    gt_data = json.load(open(os.path.join(data_dir, "grouth_truth_prepared.json"), encoding="utf-8"))
    blocks03 = json.load(open("/content/data-preparation/main_data_files/03_species_blocks.json", encoding="utf-8"))

    mc = ModularCorrector(data_dir)
    gt_indices = {str(x.get("index", "")).strip() for x in gt_data}
    gt_raw_prefixes = {x.get("original", "")[:60].strip() for x in gt_data}
    unlabeled_texts = []
    for b in blocks03:
        b_idx = str(b.get("index", "")).strip()
        desc = b.get("description_vi", "").strip()
        if desc and b_idx not in gt_indices and desc[:60] not in gt_raw_prefixes:
            unlabeled_texts.append(desc)

    n_workers = max(2, os.cpu_count() or 2)
    print(f"    Loaded {len(gt_data)} GT samples & {len(unlabeled_texts)} disjoint blocks (CPU workers={n_workers}).", flush=True)

    print("[2/5] Parallel bootstrapping unsupervised Bigram LM...", flush=True)
    tb0 = time.time()
    chunks = [unlabeled_texts[i::n_workers] for i in range(n_workers)]
    pseudo_clean = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_worker_clean_chunk, [(data_dir, c) for c in chunks]):
            pseudo_clean.extend(res)
    unlabeled_bigram = mc.build_bigram_from_texts(pseudo_clean, min_count=2)
    print(f"    Built {len(unlabeled_bigram)} unlabeled Bigrams in {time.time()-tb0:.1f}s.", flush=True)

    rng = random.Random(42)
    indices = list(range(len(gt_data)))
    rng.shuffle(indices)
    K = 5
    folds = [indices[i::K] for i in range(K)]

    print("[3/5] Running Nested Validation GridSearch across 5 folds (zero test leakage)...", flush=True)
    grid = [
        (err, ctx, ph)
        for err in [-4.0, -4.5]
        for ctx in [2.0, 2.5]
        for ph in [2.5, 3.0]
    ]
    fold_optimal_weights = []
    for f_idx in range(K):
        test_set_idx = set(folds[f_idx])
        dev_indices = [i for i in indices if i not in test_set_idx]
        split_pt = int(0.8 * len(dev_indices))
        sub_train_idx, sub_val_idx = dev_indices[:split_pt], dev_indices[split_pt:]
        sub_bg = mc.build_bigram_from_texts([gt_data[i]["truth"] for i in sub_train_idx], min_count=1)
        mc.set_bigram_model(sub_bg)

        best_w, best_val_wer = (-4.0, 2.5, 2.5), 1e9
        for (ew, cw, pw) in grid:
            w_sum = 0.0
            for i in sub_val_idx:
                t_c = clean_for_metric(gt_data[i]["truth"].replace("_", ""))
                p_c = clean_for_metric(mc.correct_text(
                    gt_data[i]["original"],
                    error_weight=ew, context_weight=cw, phonetic_weight=pw,
                    passes=2, expand_compounds=False
                ))
                w_sum += wer(t_c, p_c)
            avg_w = w_sum / len(sub_val_idx)
            if avg_w < best_val_wer:
                best_val_wer, best_w = avg_w, (ew, cw, pw)
        fold_optimal_weights.append(best_w)
        print(f"    Fold {f_idx+1}/5 Best Val Weights: {best_w} (Val WER={best_val_wer*100:.2f}%)", flush=True)

    print("[4/5] Running 12-Configuration Ablation & Leakage Audit...", flush=True)
    configs = [
        ("M0_Raw_OCR", "Tesseract OCR thô (Baseline)", None),
        ("Leaky_Thesis_Ref", "Mô hình Luận văn gốc (Data Leakage - tham chiếu)", {"bigram": "leaky", "use_masking": True, "use_compound_join": True, "use_window_merge": True, "context_mode": "bidir_sum_log", "use_lookahead": True, "use_phonetic": True, "passes": 2}),
        ("M1_SymSpell_Vanilla", "SymSpell thuần (Unigram, k=2)", {"bigram": "fold", "use_masking": False, "use_compound_join": False, "use_window_merge": False, "context_mode": "none", "use_lookahead": False, "use_phonetic": False, "passes": 1}),
        ("M2_Plus_Masking", "+ Masking thực thể & Whitelist (2.003 từ)", {"bigram": "fold", "use_masking": True, "use_compound_join": False, "use_window_merge": False, "context_mode": "none", "use_lookahead": False, "use_phonetic": False, "passes": 1}),
        ("M3_Plus_Compound_Merge", "+ Gom từ ghép Aho-Corasick & Nối âm tiết", {"bigram": "fold", "use_masking": True, "use_compound_join": True, "use_window_merge": True, "context_mode": "none", "use_lookahead": False, "use_phonetic": False, "passes": 1}),
        ("M4_Plus_Left_Bigram", "+ Ngữ cảnh Bigram 1 chiều (Left-only, Fold-CV)", {"bigram": "fold", "use_masking": True, "use_compound_join": True, "use_window_merge": True, "context_mode": "left_only", "use_lookahead": False, "use_phonetic": False, "passes": 1}),
        ("M5_Plus_Bidir_NoLookahead", "+ Bigram 2 chiều (chưa Lookahead, Fold-CV)", {"bigram": "fold", "use_masking": True, "use_compound_join": True, "use_window_merge": True, "context_mode": "bidir_sum_log", "use_lookahead": False, "use_phonetic": False, "passes": 1}),
        ("M6_Plus_Bidir_Lookahead", "+ Bigram 2 chiều + Quick Lookahead (Fold-CV)", {"bigram": "fold", "use_masking": True, "use_compound_join": True, "use_window_merge": True, "context_mode": "bidir_sum_log", "use_lookahead": True, "use_phonetic": False, "passes": 1}),
        ("M7_Plus_Phonetic_1Pass", "+ Điểm thưởng khung không dấu Phonetic (1-Pass)", {"bigram": "fold", "use_masking": True, "use_compound_join": True, "use_window_merge": True, "context_mode": "bidir_sum_log", "use_lookahead": True, "use_phonetic": True, "passes": 1}),
        ("M8_Full_LeakFree_2Pass", "+ Quét 2 lượt (Full Leak-Free 5-Fold CV)", {"bigram": "fold", "use_masking": True, "use_compound_join": True, "use_window_merge": True, "context_mode": "bidir_sum_log", "use_lookahead": True, "use_phonetic": True, "passes": 2}),
        ("M8b_SepLog_2Pass", "Biến thể Log tách rời ln(bg_prev+1)+ln(bg_next+1)", {"bigram": "fold", "use_masking": True, "use_compound_join": True, "use_window_merge": True, "context_mode": "bidir_sep_log", "use_lookahead": True, "use_phonetic": True, "passes": 2}),
        ("M9_Bootstrapped_Corpus_2Pass", "+ Bootstrapped Bigram (10.847 khối không nhãn + Fold-CV)", {"bigram": "hybrid", "use_masking": True, "use_compound_join": True, "use_window_merge": True, "context_mode": "bidir_sum_log", "use_lookahead": True, "use_phonetic": True, "passes": 2}),
    ]

    fold_bigrams, hybrid_bigrams = [], []
    for f_idx in range(K):
        test_set_idx = set(folds[f_idx])
        f_bg = mc.build_bigram_from_texts([gt_data[i]["truth"] for i in indices if i not in test_set_idx], min_count=1)
        fold_bigrams.append(f_bg)
        h_bg = dict(unlabeled_bigram)
        for pair, cnt in f_bg.items():
            h_bg[pair] = h_bg.get(pair, 0) + cnt * 3
        hybrid_bigrams.append(h_bg)

    results_table, per_sample_wers, saved_preds_compound = [], {}, {}
    truths_compound = [gt_data[i]["truth"].replace("_", "") for i in range(len(gt_data))]
    truths_spaced = [mc.restore_compounds(t) for t in truths_compound]
    raws = [gt_data[i]["original"] for i in range(len(gt_data))]
    tech_re = re.compile(r"\b\d+[.,]?\d*(?:-\d+[.,]?\d*)?\b|\b(?:cm|mm|km|kg|µm|μm|II|III|IV|VI|VII|VIII|IX|XI|XII)\b|2n\s*=\s*\d+", re.I)

    for code, label, cfg in configs:
        tc0 = time.time()
        preds_comp = [""] * len(gt_data)
        preds_spac = [""] * len(gt_data)
        if cfg is None:
            preds_comp = list(raws)
            preds_spac = [mc.restore_compounds(r) for r in raws]
        else:
            bg_type = cfg["bigram"]
            run_kwargs = {k: v for k, v in cfg.items() if k != "bigram"}
            for f_idx in range(K):
                if bg_type == "leaky":
                    mc.set_bigram_model(mc.leaky_bigram)
                    ew, cw, pw = -4.0, 2.5, 2.5
                elif bg_type == "fold":
                    mc.set_bigram_model(fold_bigrams[f_idx])
                    ew, cw, pw = fold_optimal_weights[f_idx]
                else:
                    mc.set_bigram_model(hybrid_bigrams[f_idx])
                    ew, cw, pw = fold_optimal_weights[f_idx]
                for sample_i in folds[f_idx]:
                    p_c = mc.correct_text(
                        raws[sample_i],
                        error_weight=ew, context_weight=cw, phonetic_weight=pw,
                        expand_compounds=False, **run_kwargs
                    )
                    preds_comp[sample_i] = p_c
                    preds_spac[sample_i] = mc.restore_compounds(p_c)

        elapsed = time.time() - tc0
        saved_preds_compound[code] = preds_comp
        w_comp_list, c_comp_list, w_spac_list, c_spac_list = [], [], [], []
        tot_ent, pres_ent = 0, 0
        for i in range(len(gt_data)):
            tc, pc = clean_for_metric(truths_compound[i]), clean_for_metric(preds_comp[i])
            ts, ps = clean_for_metric(truths_spaced[i]), clean_for_metric(preds_spac[i])
            w_comp_list.append(wer(tc, pc))
            c_comp_list.append(cer(tc, pc))
            w_spac_list.append(wer(ts, ps))
            c_spac_list.append(cer(ts, ps))
            te = tech_re.findall(ts)
            pe = list(tech_re.findall(ps))
            tot_ent += len(te)
            for e in te:
                if e in pe:
                    pres_ent += 1
                    pe.remove(e)

        per_sample_wers[code] = w_comp_list
        fold_wers_comp = [float(np.mean([w_comp_list[i] for i in folds[f]])) for f in range(K)]
        fold_wers_spac = [float(np.mean([w_spac_list[i] for i in folds[f]])) for f in range(K)]
        f0 = folds[0]
        f0_tot, f0_pres = 0, 0
        for i in f0:
            te = tech_re.findall(clean_for_metric(truths_spaced[i]))
            pe = list(tech_re.findall(clean_for_metric(preds_spac[i])))
            f0_tot += len(te)
            for e in te:
                if e in pe:
                    f0_pres += 1
                    pe.remove(e)

        row = {
            "code": code,
            "label": label,
            "wer_compound_mean": round(float(np.mean(w_comp_list)) * 100, 2),
            "wer_compound_std_fold": round(float(np.std(fold_wers_comp)) * 100, 2),
            "cer_compound_mean": round(float(np.mean(c_comp_list)) * 100, 2),
            "wer_spaced_mean": round(float(np.mean(w_spac_list)) * 100, 2),
            "wer_spaced_std_fold": round(float(np.std(fold_wers_spac)) * 100, 2),
            "cer_spaced_mean": round(float(np.mean(c_spac_list)) * 100, 2),
            "tech_entity_preservation_pct": round(pres_ent / max(tot_ent, 1) * 100, 2),
            "fold0_wer_spaced_pct": round(float(np.mean([w_spac_list[i] for i in f0])) * 100, 2),
            "fold0_cer_spaced_pct": round(float(np.mean([c_spac_list[i] for i in f0])) * 100, 2),
            "fold0_entity_preservation_pct": round(f0_pres / max(f0_tot, 1) * 100, 2),
            "latency_total_sec": round(elapsed, 2),
            "ms_per_block": round((elapsed / len(gt_data)) * 1000, 2),
            "projected_minutes_full_book_11506": round(((elapsed / len(gt_data)) * 11506) / 60.0, 2),
        }
        results_table.append(row)
        print(f"    {code:30s} | Comp WER: {row['wer_compound_mean']:5.2f}% (CER {row['cer_compound_mean']:4.2f}%) | Spaced WER: {row['wer_spaced_mean']:5.2f}% (CER {row['cer_spaced_mean']:4.2f}%) | {row['ms_per_block']:5.1f} ms/blk", flush=True)

    print("[5/5] Statistical significance & Error Breakdown...", flush=True)
    stat_tests = {}
    for a, b in [
        ("M0_Raw_OCR", "M8_Full_LeakFree_2Pass"),
        ("M1_SymSpell_Vanilla", "M8_Full_LeakFree_2Pass"),
        ("M3_Plus_Compound_Merge", "M8_Full_LeakFree_2Pass"),
        ("M8_Full_LeakFree_2Pass", "M9_Bootstrapped_Corpus_2Pass"),
        ("M8_Full_LeakFree_2Pass", "M8b_SepLog_2Pass"),
    ]:
        diffs = np.array(per_sample_wers[a]) - np.array(per_sample_wers[b])
        _, pval = (0.0, 1.0) if np.all(diffs == 0) else wilcoxon(per_sample_wers[a], per_sample_wers[b])
        stat_tests[f"{a}_vs_{b}"] = {"mean_wer_diff_pct": round(float(np.mean(diffs)) * 100, 3), "wilcoxon_p_value": float(pval)}

    raw_wc, raw_cc, raw_ws = results_table[0]["wer_compound_mean"], results_table[0]["cer_compound_mean"], results_table[0]["wer_spaced_mean"]
    for r in results_table:
        r["wer_compound_rel_improv_pct"] = round((raw_wc - r["wer_compound_mean"]) / raw_wc * 100, 2)
        r["cer_compound_rel_improv_pct"] = round((raw_cc - r["cer_compound_mean"]) / raw_cc * 100, 2)
        r["wer_spaced_rel_improv_pct"] = round((raw_ws - r["wer_spaced_mean"]) / raw_ws * 100, 2)

    output = {
        "experiment": "Exp1_5Fold_Ablation_PostOCR",
        "num_gt_samples": len(gt_data),
        "num_disjoint_unlabeled_blocks": len(unlabeled_texts),
        "unlabeled_bootstrapped_bigrams": len(unlabeled_bigram),
        "avg_fold_bigram_size": round(float(np.mean([len(x) for x in fold_bigrams])), 1),
        "leaky_bigram_size": len(mc.leaky_bigram),
        "nested_cv_optimal_weights": fold_optimal_weights,
        "ablation_results": results_table,
        "statistical_tests": stat_tests,
        "error_analysis_M8": analyze_word_errors(raws, saved_preds_compound["M8_Full_LeakFree_2Pass"], truths_compound),
        "error_analysis_M9": analyze_word_errors(raws, saved_preds_compound["M9_Bootstrapped_Corpus_2Pass"], truths_compound),
        "total_runtime_sec": round(time.time() - t0, 2),
    }
    with open("/content/exp1_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"[DONE] Saved /content/exp1_results.json in {output['total_runtime_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
