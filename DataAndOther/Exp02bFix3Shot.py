#!/usr/bin/env python3
"""
Patch for Exp2 B3 (Qwen2.5-3B-Instruct 3-Shot):
Fixes prompt truncation (max_length=1536 -> 4096, no truncation) so the 3-shot LLM baseline is evaluated 100% fairly on Fold-0 (99 unseen blocks).
"""
import subprocess
import sys

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "transformers>=4.40.0", "accelerate", "jiwer", "numpy"
])

import os
import re
import json
import time
import random
import torch
import numpy as np
from jiwer import wer, cer
from transformers import AutoTokenizer, AutoModelForCausalLM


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
        if w.isupper(): return "upper"
        if w[0].isupper(): return "title"
        return "lower"
    def apply_case(w, st):
        if st == "upper": return w.upper()
        if st == "title": return (w[0].upper() + w[1:]) if len(w) > 1 else w.upper()
        return w.lower()
    def repl(m):
        t = m.group(0)
        st, tl = get_case(t), t.lower()
        return apply_case(compounds_map[tl], st) if tl in compounds_map else t
    return re.sub(r"[a-zA-Zà-ỹÀ-Ỹ]+", repl, text)


TECH_ENTITY_RE = re.compile(
    r"\b\d+[.,]?\d*(?:-\d+[.,]?\d*)?\b|\b(?:cm|mm|km|kg|µm|μm|II|III|IV|VI|VII|VIII|IX|XI|XII)\b|2n\s*=\s*\d+",
    re.I
)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    setup_colab_data()
    data_dir = "/content/pipeline_goc/SỬA LỖI/data"
    gt_data = json.load(open(f"{data_dir}/grouth_truth_prepared.json", encoding="utf-8"))
    compounds_map = json.load(open(f"{data_dir}/compounds.json", encoding="utf-8"))

    rng = random.Random(42)
    indices = list(range(len(gt_data)))
    rng.shuffle(indices)
    folds = [indices[i::5] for i in range(5)]
    test_indices = folds[0]
    train_example_indices = folds[1][:3]

    raws_orig = [x["original"] for x in gt_data]
    truths_spaced = [restore_compounds(x["truth"].replace("_", ""), compounds_map) for x in gt_data]

    model_id = "Qwen/Qwen2.5-3B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")
    model.eval()

    sys_prompt = (
        "Bạn là chuyên gia hiệu đính văn bản OCR tiếng Việt cho sách thực vật học 'Cây cỏ Việt Nam' của GS. Phạm Hoàng Hộ. "
        "Hãy sửa lỗi chính tả OCR và tách khoảng trắng cho các thuật ngữ tiếng Việt viết dính (ví dụ: 'bàotử' -> 'bào tử', 'láđài' -> 'lá đài'). "
        "TUYỆT ĐỐI GIỮ NGUYÊN các con số, kích thước, đơn vị (cm, mm, μ), số La Mã, tên khoa học/hóa chất và KHÔNG thêm bớt hay diễn giải lại từ vựng gốc. "
        "Chỉ xuất ra đúng đoạn văn đã sửa, không giải thích."
    )
    few_shot_msgs = [{"role": "system", "content": sys_prompt}]
    for ex_i in train_example_indices:
        few_shot_msgs.append({"role": "user", "content": raws_orig[ex_i]})
        few_shot_msgs.append({"role": "assistant", "content": truths_spaced[ex_i]})

    preds_map = {}
    batch_size = 4
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(test_indices), batch_size):
            batch_idx = test_indices[start:start + batch_size]
            prompts = []
            for idx in batch_idx:
                msgs = list(few_shot_msgs) + [{"role": "user", "content": raws_orig[idx]}]
                prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

            inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(device)
            input_len = inputs["input_ids"].shape[1]
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=360,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.pad_token_id,
            )
            decoded = tokenizer.batch_decode(gen_ids[:, input_len:], skip_special_tokens=True)
            for idx, out_txt in zip(batch_idx, decoded):
                lines = [ln.strip() for ln in out_txt.strip().splitlines() if ln.strip()]
                clean_out = " ".join(lines) if lines else raws_orig[idx]
                preds_map[idx] = clean_out
            if (start // batch_size) % 5 == 0:
                print(f"3-Shot fixed progress: {min(start + batch_size, len(test_indices))}/{len(test_indices)} (prompt_toks={input_len}, {time.time()-t0:.1f}s)", flush=True)

    elapsed = time.time() - t0
    t_sub = [truths_spaced[i] for i in test_indices]
    p_sub = [preds_map[i] for i in test_indices]
    wers = [wer(clean_for_metric(t), clean_for_metric(p)) for t, p in zip(t_sub, p_sub)]
    cers = [cer(clean_for_metric(t), clean_for_metric(p)) for t, p in zip(t_sub, p_sub)]

    tot_e, pres_e = 0, 0
    for t_txt, p_txt in zip(t_sub, p_sub):
        te = TECH_ENTITY_RE.findall(clean_for_metric(t_txt))
        pe = list(TECH_ENTITY_RE.findall(clean_for_metric(p_txt)))
        tot_e += len(te)
        for e in te:
            if e in pe:
                pres_e += 1
                pe.remove(e)

    ms_blk = (elapsed / len(test_indices)) * 1000.0
    res = {
        "model": "B3_Qwen/Qwen2.5-3B-Instruct_3Shot_Domain",
        "num_evaluated": len(test_indices),
        "wer_spaced_pct": round(float(np.mean(wers)) * 100, 2),
        "cer_spaced_pct": round(float(np.mean(cers)) * 100, 2),
        "tech_entity_preservation_pct": round(pres_e / max(tot_e, 1) * 100, 2),
        "latency_total_sec": round(elapsed, 2),
        "ms_per_block": round(ms_blk, 2),
        "projected_minutes_full_book_11506": round((ms_blk * 11506) / 60000.0, 2),
        "sample_preds": {str(i): preds_map[i] for i in test_indices[:8]},
    }
    with open("/content/exp2b_3shot_fixed.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("FIXED B3 RESULT:", json.dumps({k: v for k, v in res.items() if k != "sample_preds"}))


if __name__ == "__main__":
    main()
