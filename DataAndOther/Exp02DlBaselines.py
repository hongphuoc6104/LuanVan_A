#!/usr/bin/env python3
"""
Experiment 2 (Colab GPU T4):
Modern Deep Learning & LLM Baselines for Post-OCR Correction on "Cây Cỏ Việt Nam"
- Baseline B1: Pretrained Vietnamese Neural Seq2Seq Corrector (bmd1905/vietnamese-correction-v2)
- Baseline B2: Instruction-Tuned Open LLM Zero-Shot (Qwen/Qwen2.5-3B-Instruct, FP16 on T4 GPU)
- Baseline B3: Instruction-Tuned Open LLM Few-Shot Domain-Adapted (strictly leak-free Fold-0 split & full evaluation)
- Metrics: Spaced Vietnamese WER, CER, Technical/Numeric Entity Preservation Rate (%), Latency (ms/block), Full-Book Time (11,506 blocks)
"""
import subprocess
import sys

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "transformers>=4.40.0", "accelerate", "sentencepiece", "jiwer", "numpy"
])

import os
import re
import json
import time
import random
import torch
import numpy as np
from jiwer import wer, cer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM


def setup_colab_data():
    if not os.path.exists("/content/data-preparation"):
        subprocess.check_call([
            "git", "clone", "--filter=blob:none",
            "https://github.com/nhtdanh/data-preparation.git",
            "/content/data-preparation"
        ])
    if not os.path.exists("/content/pipeline_goc/SỬA LỖI"):
        os.makedirs("/content/pipeline_goc", exist_ok=True)
        cmd = 'cd /content/data-preparation && git archive 2b5f813 "SỬA LỖI" | tar -x -C /content/pipeline_goc'
        subprocess.check_call(["bash", "-c", cmd])


def clean_for_metric(text):
    if not text:
        return ""
    text = text.lower().strip()
    text = re.sub(r'(\d+),\s+(\d+)', r'\1,\2', text)
    text = re.sub(r'([a-z0-9à-ỹ])\s*-\s*([a-z0-9à-ỹ])', r'\1-\2', text)
    text = re.sub(r'\s+([,.!?:;])', r'\1', text)
    text = re.sub(r'([([{])\s+', r'\1', text)
    text = re.sub(r'\s+([)\]}])', r'\1', text)
    text = re.sub(r'(\d+)\s*[xX×]\s*(\d+)', r'\1x\2', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def restore_compounds(text, compounds_map):
    def get_case(w):
        if w.isupper():
            return "upper"
        if w[0].isupper():
            return "title"
        return "lower"

    def apply_case(w, st):
        if st == "upper":
            return w.upper()
        if st == "title":
            return (w[0].upper() + w[1:]) if len(w) > 1 else w.upper()
        return w.lower()

    def repl(m):
        t = m.group(0)
        st, tl = get_case(t), t.lower()
        if tl in compounds_map:
            return apply_case(compounds_map[tl], st)
        return t

    return re.sub(r"[a-zA-Zà-ỹÀ-Ỹ]+", repl, text)


TECH_ENTITY_RE = re.compile(
    r"\b\d+[.,]?\d*(?:-\d+[.,]?\d*)?\b|\b(?:cm|mm|km|kg|µm|μm|II|III|IV|VI|VII|VIII|IX|XI|XII)\b|2n\s*=\s*\d+",
    re.I
)


def compute_entity_preservation(truth_texts, pred_texts):
    """Measure % of numeric measurements, Roman months, chromosome numbers preserved accurately."""
    total_ents = 0
    preserved_ents = 0
    for t_txt, p_txt in zip(truth_texts, pred_texts):
        t_clean = clean_for_metric(t_txt)
        p_clean = clean_for_metric(p_txt)
        t_ents = TECH_ENTITY_RE.findall(t_clean)
        p_ents_bag = list(TECH_ENTITY_RE.findall(p_clean))
        total_ents += len(t_ents)
        for e in t_ents:
            if e in p_ents_bag:
                preserved_ents += 1
                p_ents_bag.remove(e)
    return round(preserved_ents / max(total_ents, 1) * 100, 2)


def evaluate_predictions(name, truths_spaced, preds_spaced, elapsed_sec, eval_indices=None):
    if eval_indices is None:
        eval_indices = list(range(len(truths_spaced)))
    t_sub = [truths_spaced[i] for i in eval_indices]
    p_sub = [preds_spaced[i] for i in eval_indices]
    wers = [wer(clean_for_metric(t), clean_for_metric(p)) for t, p in zip(t_sub, p_sub)]
    cers = [cer(clean_for_metric(t), clean_for_metric(p)) for t, p in zip(t_sub, p_sub)]
    ent_pres = compute_entity_preservation(t_sub, p_sub)
    ms_per_blk = (elapsed_sec / max(len(eval_indices), 1)) * 1000.0
    proj_min_11506 = (ms_per_blk * 11506) / 1000.0 / 60.0
    return {
        "model": name,
        "num_evaluated": len(eval_indices),
        "wer_spaced_pct": round(float(np.mean(wers)) * 100, 2),
        "cer_spaced_pct": round(float(np.mean(cers)) * 100, 2),
        "tech_entity_preservation_pct": ent_pres,
        "latency_total_sec": round(elapsed_sec, 2),
        "ms_per_block": round(ms_per_blk, 2),
        "projected_minutes_full_book_11506": round(proj_min_11506, 2),
    }


def run_seq2seq_vietnamese_correction(raws_spaced, device):
    model_id = "bmd1905/vietnamese-correction-v2"
    print(f"[B1] Loading pretrained Vietnamese Seq2Seq corrector: {model_id} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
    model.eval()

    preds = []
    batch_size = 16
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(raws_spaced), batch_size):
            batch = raws_spaced[start:start + batch_size]
            # Split by sentence so Seq2Seq max_length doesn't truncate long blocks
            batch_preds = [""] * len(batch)
            all_sents, sent_owners = [], []
            for b_i, text in enumerate(batch):
                sents = [s.strip() for s in re.split(r'(?<=[.;])\s+', text) if s.strip()]
                for s in sents:
                    all_sents.append(s)
                    sent_owners.append(b_i)

            sub_bs = 32
            corrected_sents = []
            for sb in range(0, len(all_sents), sub_bs):
                sub_chunk = all_sents[sb:sb + sub_bs]
                inputs = tokenizer(sub_chunk, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
                outputs = model.generate(**inputs, max_new_tokens=256, num_beams=2)
                decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
                corrected_sents.extend(decoded)

            grouped = [[] for _ in range(len(batch))]
            for owner, cs in zip(sent_owners, corrected_sents):
                grouped[owner].append(cs.strip())
            for g in grouped:
                preds.append(" ".join(g))

            if (start // batch_size) % 5 == 0:
                print(f"    B1 progress: {min(start + batch_size, len(raws_spaced))}/{len(raws_spaced)} ({time.time()-t0:.1f}s)")

    elapsed = time.time() - t0
    del model
    torch.cuda.empty_cache()
    return preds, elapsed, model_id


def run_llm_qwen_baselines(raws_orig, truths_spaced, folds, device):
    model_id = "Qwen/Qwen2.5-3B-Instruct"
    print(f"[B2 & B3] Loading Open Instruction LLM: {model_id} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto"
    )
    model.eval()

    # Use Fold 0 (99 unseen test blocks, matching Exp1 seed=42!) + pick 3 few-shot examples strictly from Fold 1
    test_indices = folds[0]
    train_example_indices = folds[1][:3]

    sys_prompt_zero = (
        "Bạn là chuyên gia hiệu đính văn bản OCR tiếng Việt cho sách thực vật học 'Cây cỏ Việt Nam' của GS. Phạm Hoàng Hộ. "
        "Hãy sửa lỗi chính tả OCR và tách khoảng trắng cho các thuật ngữ tiếng Việt viết dính (ví dụ: 'bàotử' -> 'bào tử', 'láđài' -> 'lá đài'). "
        "TUYỆT ĐỐI GIỮ NGUYÊN các con số, kích thước, đơn vị (cm, mm, μ), số La Mã, tên khoa học/hóa chất và KHÔNG thêm bớt hay diễn giải lại từ vựng gốc. "
        "Chỉ xuất ra đúng đoạn văn đã sửa, không giải thích."
    )

    few_shot_msgs = [{"role": "system", "content": sys_prompt_zero}]
    for ex_i in train_example_indices:
        few_shot_msgs.append({"role": "user", "content": raws_orig[ex_i]})
        few_shot_msgs.append({"role": "assistant", "content": truths_spaced[ex_i]})

    def run_mode(mode_name, base_messages, indices_to_run):
        preds_map = {}
        batch_size = 8
        t0 = time.time()
        with torch.no_grad():
            for start in range(0, len(indices_to_run), batch_size):
                batch_idx = indices_to_run[start:start + batch_size]
                prompts = []
                for idx in batch_idx:
                    msgs = list(base_messages) + [{"role": "user", "content": raws_orig[idx]}]
                    prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

                inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(device)
                input_len = inputs["input_ids"].shape[1]
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=320,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=tokenizer.pad_token_id,
                )
                new_tokens = gen_ids[:, input_len:]
                decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                for idx, out_txt in zip(batch_idx, decoded):
                    clean_out = out_txt.strip().split("\n")[0].strip()
                    preds_map[idx] = clean_out if clean_out else raws_orig[idx]
                print(f"    {mode_name} progress: {min(start + batch_size, len(indices_to_run))}/{len(indices_to_run)} ({time.time()-t0:.1f}s)")
        return preds_map, time.time() - t0

    print("    Running B2: Qwen2.5-3B-Instruct Zero-Shot on Fold-0 (99 unseen test blocks)...")
    zero_preds_map, zero_time = run_mode("Zero-Shot", [{"role": "system", "content": sys_prompt_zero}], test_indices)

    print("    Running B3: Qwen2.5-3B-Instruct 3-Shot Domain-Adapted on Fold-0 (99 unseen test blocks)...")
    few_preds_map, few_time = run_mode("Few-Shot (3-shot)", few_shot_msgs, test_indices)

    del model
    torch.cuda.empty_cache()
    return test_indices, zero_preds_map, zero_time, few_preds_map, few_time, model_id


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"Running Exp2 on device={device} ({gpu_name})")

    setup_colab_data()
    data_dir = "/content/pipeline_goc/SỬA LỖI/data"
    gt_data = json.load(open(f"{data_dir}/grouth_truth_prepared.json", encoding="utf-8"))
    compounds_map = json.load(open(f"{data_dir}/compounds.json", encoding="utf-8"))

    # Exact same seed=42 5-fold split as Exp1!
    rng = random.Random(42)
    indices = list(range(len(gt_data)))
    rng.shuffle(indices)
    folds = [indices[i::5] for i in range(5)]
    fold0_idx = folds[0]

    raws_orig = [x["original"] for x in gt_data]
    # Expand known compounds on raw OCR too for fair comparison with spaced-Vietnamese neural baseline B1
    raws_pre_spaced = [restore_compounds(x, compounds_map) for x in raws_orig]
    truths_spaced = [restore_compounds(x["truth"].replace("_", ""), compounds_map) for x in gt_data]

    baseline_rows_full494 = []
    baseline_rows_fold0 = []

    # Raw OCR metrics
    baseline_rows_full494.append(evaluate_predictions("M0_Raw_OCR_Original", truths_spaced, raws_orig, 0.0))
    baseline_rows_full494.append(evaluate_predictions("M0b_Raw_OCR_CompoundDictExpanded", truths_spaced, raws_pre_spaced, 0.0))
    baseline_rows_fold0.append(evaluate_predictions("M0_Raw_OCR_Original", truths_spaced, raws_orig, 0.0, fold0_idx))
    baseline_rows_fold0.append(evaluate_predictions("M0b_Raw_OCR_CompoundDictExpanded", truths_spaced, raws_pre_spaced, 0.0, fold0_idx))

    # B1: bmd1905/vietnamese-correction-v2 on both raw_orig and raw_pre_spaced across ALL 494 samples!
    b1_preds_raw, b1_time_raw, b1_id = run_seq2seq_vietnamese_correction(raws_orig, device)
    b1_preds_presp, b1_time_presp, _ = run_seq2seq_vietnamese_correction(raws_pre_spaced, device)

    baseline_rows_full494.append(evaluate_predictions(f"B1a_{b1_id}_on_Raw", truths_spaced, b1_preds_raw, b1_time_raw))
    baseline_rows_full494.append(evaluate_predictions(f"B1b_{b1_id}_on_CompoundExpanded", truths_spaced, b1_preds_presp, b1_time_presp))

    fold0_scale = len(fold0_idx) / len(gt_data)
    baseline_rows_fold0.append(evaluate_predictions(f"B1a_{b1_id}_on_Raw", truths_spaced, b1_preds_raw, b1_time_raw * fold0_scale, fold0_idx))
    baseline_rows_fold0.append(evaluate_predictions(f"B1b_{b1_id}_on_CompoundExpanded", truths_spaced, b1_preds_presp, b1_time_presp * fold0_scale, fold0_idx))

    # B2 & B3: Qwen2.5-3B-Instruct Zero-Shot & 3-Shot on Fold 0 (99 unseen test blocks)
    test_idx, zero_map, zero_time, few_map, few_time, llm_id = run_llm_qwen_baselines(raws_orig, truths_spaced, folds, device)
    zero_full_arr = [zero_map.get(i, "") for i in range(len(gt_data))]
    few_full_arr = [few_map.get(i, "") for i in range(len(gt_data))]

    baseline_rows_fold0.append(evaluate_predictions(f"B2_{llm_id}_ZeroShot", truths_spaced, zero_full_arr, zero_time, test_idx))
    baseline_rows_fold0.append(evaluate_predictions(f"B3_{llm_id}_3Shot_Domain", truths_spaced, few_full_arr, few_time, test_idx))

    # Qualitative examples comparing Raw vs B1 vs B2 vs B3 vs Truth
    qual_samples = []
    for idx in test_idx[:8]:
        qual_samples.append({
            "sample_idx": idx,
            "scientific_name": gt_data[idx].get("scientific_name"),
            "raw_ocr": raws_orig[idx],
            "truth_spaced": truths_spaced[idx],
            "B1_seq2seq": b1_preds_presp[idx],
            "B2_qwen_zeroshot": zero_map[idx],
            "B3_qwen_3shot": few_map[idx],
        })

    out = {
        "experiment": "Exp2_GPU_DeepLearning_and_LLM_Baselines",
        "gpu_device": gpu_name,
        "full_494_comparison": baseline_rows_full494,
        "fold0_99_unseen_comparison": baseline_rows_fold0,
        "qualitative_examples": qual_samples,
        "total_runtime_sec": round(time.time() - t0, 2),
    }

    with open("/content/exp2_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("\n=== SUMMARY EXP 2 (FOLD-0 UNSEEN 99 SAMPLES) ===")
    for r in baseline_rows_fold0:
        print(f"  {r['model']:45s} | WER: {r['wer_spaced_pct']:6.2f}% | CER: {r['cer_spaced_pct']:5.2f}% | EntityPres: {r['tech_entity_preservation_pct']:5.1f}% | {r['ms_per_block']:7.1f} ms/blk")


if __name__ == "__main__":
    main()
