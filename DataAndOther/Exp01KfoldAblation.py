#!/usr/bin/env python3
"""
Experiment 1 (Colab CPU):
- Leak-Free 5-Fold Cross-Validation & Nested Hyperparameter Tuning
- 10-Configuration Ablation Study for Post-OCR Correction on "Cây Cỏ Việt Nam"
- Corpus-Bootstrapped Bigram LM (using 10,993 strictly disjoint unlabeled blocks)
- Dual Evaluation: Internal Compound Mode vs. Final Spaced Vietnamese Mode
- Fine-grained Error Category Analysis & Statistical Significance (Wilcoxon signed-rank)
"""
import subprocess
import sys

# Ensure dependencies on Colab VM
subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "symspellpy", "pyahocorasick", "jiwer", "scipy", "numpy"]
)

import os
import re
import json
import math
import time
import random
from collections import Counter
from functools import lru_cache
import numpy as np
from scipy.stats import wilcoxon
import ahocorasick
from symspellpy import SymSpell, Verbosity
from jiwer import wer, cer


def setup_colab_data():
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


def remove_diacritics(text):
    s1 = "àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    s0 = "aaaaaaaaaaaaaaaaaeeeeeeeeeeeiiiiiooooooooooooooooouuuuuuuuuuuyyyyyd"
    return text.translate(str.maketrans(s1, s0))


class ModularCorrector:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        unigram_path = os.path.join(data_dir, "unigram.txt")
        whitelist_path = os.path.join(data_dir, "whitelist.txt")
        compounds_path = os.path.join(data_dir, "compounds.json")
        leaky_bigram_path = os.path.join(data_dir, "bigram.txt")

        self.sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=12)
        self.sym_spell.load_dictionary(unigram_path, term_index=0, count_index=1, encoding="utf-8")

        self.unigram_counts = {}
        with open(unigram_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    self.unigram_counts[parts[0].lower()] = int(parts[1])

        self.leaky_bigram = {}
        with open(leaky_bigram_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 3:
                    self.leaky_bigram[(parts[0].lower(), parts[1].lower())] = int(parts[2])

        with open(whitelist_path, "r", encoding="utf-8") as f:
            self.whitelist = sorted([line.strip().lower() for line in f if line.strip()], key=len, reverse=True)

        with open(compounds_path, "r", encoding="utf-8") as f:
            self.compounds_map = json.load(f)

        self.automaton = ahocorasick.Automaton()
        for joined, spaced in self.compounds_map.items():
            self.automaton.add_word(spaced, joined)
        self.automaton.make_automaton()

        self.regex_sci = r"(\d*n|[nx])\s*[=≈]\s*\d+[.,]?\d*"
        self.regex_unit = r"(\b\d+[.,]?\d*\s*-\s*\d+[.,]?\d*|\b\d+[.,]?\d*)\s*((?:cm|mm|m\b|km|kg|g\b|ml|l\b|μm|µm|dm|µ\b|μ\b|°C)\s*)+"
        self.regex_roman = r"\b(I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII)\b"
        self.regex_num = r"\b\d+[.,]?\d*(?:-\d+[.,]?\d*)?\b"
        self.units_whitelist = ['cm', 'mm', 'm', 'km', 'kg', 'g', 'ml', 'l', 'µm', 'dm', '°C', 'μm', 'μ']
        combined_wl = sorted(set(self.whitelist + [u.lower() for u in self.units_whitelist]), key=len, reverse=True)
        self.wl_automaton = ahocorasick.Automaton()
        for w in combined_wl:
            if w:
                self.wl_automaton.add_word(w, w)
        self.wl_automaton.make_automaton()

        @lru_cache(maxsize=65536)
        def cached_lookup_all(term):
            return tuple((s.term, s.distance) for s in self.sym_spell.lookup(term, Verbosity.ALL, max_edit_distance=2))

        @lru_cache(maxsize=65536)
        def cached_lookup_top(term, max_d):
            res = self.sym_spell.lookup(term, Verbosity.TOP, max_edit_distance=max_d)
            return (res[0].term, res[0].distance) if res else None

        self._lookup_all = cached_lookup_all
        self._lookup_top = cached_lookup_top

        self.vowel_map = {
            "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
            "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
        }
        self.bigram_model = {}
        self.temp_map = {}

    def set_bigram_model(self, bg_dict):
        self.bigram_model = bg_dict

    def _normalize_vowels(self, text):
        result = text
        vowels = "aàáảãạeèéẻẽẹiìíỉĩịoòóỏõọuùúủũụyỳýỷỹỵ"
        for old, new in self.vowel_map.items():
            result = re.sub(f"(?<![qQgG]){old}(?![{vowels}])", new, result)
        return result

    def _get_case_style(self, word):
        if word.isupper():
            return "upper"
        if word[0].isupper():
            return "title"
        return "lower"

    def _apply_case_style(self, word, style):
        if style == "upper":
            return word.upper()
        if style == "title":
            return (word[0].upper() + word[1:]) if len(word) > 1 else word.upper()
        return word.lower()

    def _normalize_tag(self, tag):
        tag = tag.strip(" []")
        m = re.search(r"([A-Z]+)", tag)
        if m:
            prefix = m.group(1)
            if prefix == "MATH":
                return "[num]"
            if prefix in ["NUM", "UNIT", "WL", "SCI", "ROMAN", "PUNC"]:
                return f"[{prefix.lower()}]"
        return tag.lower()

    def prejoin_compounds(self, current_text):
        matches = list(self.automaton.iter(current_text.lower()))
        if not matches:
            return current_text
        valid_matches, last_end = [], -1
        for end_idx, joined_value in sorted(matches, key=lambda x: (x[0], -len(x[1]))):
            original_spaced = self.compounds_map.get(joined_value, "")
            if not original_spaced:
                continue
            start_idx = end_idx - len(original_spaced) + 1
            if start_idx > last_end:
                valid_matches.append((start_idx, end_idx, joined_value))
                last_end = end_idx
        if not valid_matches:
            return current_text
        new_text, idx = [], 0
        for start, end, joined_val in valid_matches:
            new_text.append(current_text[idx:start])
            original_val = current_text[start:end + 1]
            new_text.append(self._apply_case_style(joined_val, self._get_case_style(original_val)))
            idx = end + 1
        new_text.append(current_text[idx:])
        return "".join(new_text)

    def mask_text(self, text):
        self.temp_map = {}
        idx = 0

        def store(val, label):
            nonlocal idx
            tag = f"{label}{chr(65 + (idx // 26) % 26)}{chr(65 + idx % 26)}{idx}"
            self.temp_map[tag] = val
            idx += 1
            return f" [{tag}] "

        def apply_wl_automaton(s):
            s_low = s.lower()
            n_len = len(s)
            matches = []
            for end_i, w_val in self.wl_automaton.iter(s_low):
                start_i = end_i - len(w_val) + 1
                # Word boundary check + skip inside already-masked [TAG]
                before_ok = (start_i == 0) or (not s_low[start_i - 1].isalnum())
                after_ok = (end_i + 1 == n_len) or (not s_low[end_i + 1].isalnum())
                if before_ok and after_ok:
                    matches.append((start_i, end_i))
            if not matches:
                return s
            matches.sort(key=lambda x: (x[0], -(x[1] - x[0])))
            out, cur_i, last_e = [], 0, -1
            # Avoid replacing inside [...] tags
            tag_spans = [(m.start(), m.end()) for m in re.finditer(r"\[[A-Z0-9]+\]", s)]
            for st_i, en_i in matches:
                if st_i <= last_e:
                    continue
                if any(ts <= st_i < te or ts < en_i + 1 <= te for ts, te in tag_spans):
                    continue
                out.append(s[cur_i:st_i])
                out.append(store(s[st_i:en_i + 1], "WL"))
                cur_i = en_i + 1
                last_e = en_i
            out.append(s[cur_i:])
            return "".join(out)

        math_pattern = r"(\d+[.,]?\d*(?:[-\s]*\d+[.,]?\d*)?)\s*[xX×]\s*(\d+[.,]?\d*(?:[-\s]*\d+[.,]?\d*)?)\s*(?:cm|mm|m\b|km|kg|g\b|ml|l\b|μm|µm|dm|°C)?"
        text = re.sub(math_pattern, lambda m: store(m.group(0), "MATH"), text)
        text = re.sub(self.regex_unit, lambda m: store(m.group(0), "UNIT"), text)
        text = apply_wl_automaton(text)
        text = re.sub(self.regex_sci, lambda m: store(m.group(0), "SCI"), text)
        text = re.sub(self.regex_roman, lambda m: store(m.group(0), "ROMAN"), text)
        text = re.sub(self.regex_num, lambda m: store(m.group(0), "NUM"), text)
        return text

    def unmask_text(self, masked_text):
        def restore(match):
            tag = re.sub(r"[\[\]\s]", "", match.group(0)).upper()
            return self.temp_map.get(tag, match.group(0))

        result = re.sub(r"\[[A-Za-z0-9\s]+\]", restore, masked_text)
        return re.sub(r"\s+", " ", result).strip()

    def restore_compounds(self, text):
        # Handle punctuation attached to compound words cleanly
        def repl_word(m):
            t = m.group(0)
            style, t_low = self._get_case_style(t), t.lower()
            if t_low in self.compounds_map:
                return self._apply_case_style(self.compounds_map[t_low], style)
            return t

        return re.sub(r"[a-zA-Zà-ỹÀ-Ỹ]+", repl_word, text)

    def build_bigram_from_texts(self, texts, min_count=1):
        counts = Counter()
        for raw_t in texts:
            t = re.sub(r"\s+", " ", raw_t.replace("_", "")).strip()
            t = self.prejoin_compounds(t)
            masked = self.mask_text(t)
            tokens = re.findall(r'\[[A-Z0-9]{3,}\]|[\wà-ỹ]+|[.!?:;]', masked)
            seq = []
            for tok in tokens:
                tok_s = tok.strip()
                if tok_s in ".!?:;":
                    for a, b in zip(seq, seq[1:]):
                        counts[(a, b)] += 1
                    seq = []
                elif tok_s.startswith("[") and tok_s.endswith("]"):
                    seq.append(self._normalize_tag(tok_s))
                elif re.match(r"^[\wà-ỹ]+$", tok_s) and not tok_s.isdigit():
                    seq.append(self._normalize_vowels(tok_s.lower()))
            for a, b in zip(seq, seq[1:]):
                counts[(a, b)] += 1
        return {k: v for k, v in counts.items() if v >= min_count}

    def correct_text(
        self,
        text,
        error_weight=-4.0,
        context_weight=2.5,
        phonetic_weight=2.5,
        use_masking=True,
        use_compound_join=True,
        use_window_merge=True,
        context_mode="bidir_sum_log",  # "none", "left_only", "bidir_sum_log", "bidir_sep_log"
        use_lookahead=True,
        use_phonetic=True,
        passes=2,
        expand_compounds=False,
    ):
        current_text = re.sub(r"\s+", " ", text).strip()
        for p in range(passes):
            if p == 0 and use_compound_join:
                current_text = self.prejoin_compounds(current_text)

            working = self.mask_text(current_text) if use_masking else current_text
            words = re.findall(r'\[[A-Z0-9]{3,}\]|[\wà-ỹ]+|[^\w\s/]', working)
            new_words = list(words)

            if use_window_merge:
                word_indices = [i for i, w in enumerate(words) if re.match(r"^[a-zA-Zà-ỹ]+$", w)]
                i = 0
                while i < len(word_indices):
                    matched = False
                    for sz in [3, 2]:
                        if i + sz <= len(word_indices):
                            indices = word_indices[i:i + sz]
                            if indices[-1] - indices[0] != sz - 1:
                                continue
                            window = [words[idx] for idx in indices]
                            combined = "".join(w.lower() for w in window)
                            is_window_valid = all(
                                self._lookup_top(w.lower(), 0) is not None
                                for w in window
                            )
                            top_sug = self._lookup_top(combined, 1)
                            if top_sug is not None and top_sug[1] <= 1:
                                if is_window_valid and top_sug[1] > 0:
                                    continue
                                best_word = top_sug[0]
                                style = self._get_case_style(window[0])
                                new_words[indices[0]] = self._apply_case_style(best_word, style)
                                for k in range(indices[0] + 1, indices[-1] + 1):
                                    new_words[k] = ""
                                i += sz
                                matched = True
                                break
                    if not matched:
                        i += 1

            tokens = re.findall(r'\[[A-Z0-9]{3,}\]|[\wà-ỹ]+|[^\w\s/]', " ".join([w for w in new_words if w]))
            corrected, n = [], len(tokens)

            for i in range(n):
                t = tokens[i].strip()
                if not t or (t.startswith("[") and t.endswith("]")):
                    if t:
                        corrected.append(t)
                    continue
                if re.match(r"^\d+$", t) or not re.match(r"^[\wà-ỹ]+$", t):
                    corrected.append(t)
                    continue

                next_token = ""
                if context_mode in ("bidir_sum_log", "bidir_sep_log"):
                    for j in range(i + 1, n):
                        nt = tokens[j].strip(" []")
                        if not nt:
                            continue
                        tag_val = self.temp_map.get(nt, nt) if use_masking else nt
                        if tag_val in ".!?:":
                            break
                        if use_masking and nt in self.temp_map:
                            next_token = self._normalize_tag(nt)
                            break
                        if re.match(r"^[\wà-ỹ]+$", nt):
                            if use_lookahead:
                                qs = self._lookup_top(nt.lower(), 2)
                                next_token = qs[0] if qs else nt.lower()
                            else:
                                next_token = nt.lower()
                            break

                actual_prev = ""
                if context_mode != "none":
                    for j in range(i - 1, -1, -1):
                        pt = tokens[j].strip(" []")
                        if not pt:
                            continue
                        tag_val = self.temp_map.get(pt, pt) if use_masking else pt
                        if tag_val in ".!?:":
                            break
                        if use_masking and pt in self.temp_map:
                            actual_prev = self._normalize_tag(pt)
                            break
                        # Use already corrected token at j if available!
                        if j < len(corrected):
                            cpt = corrected[j].strip(" []")
                            if re.match(r"^[\wà-ỹ]+$", cpt):
                                actual_prev = cpt.lower()
                                break

                style, t_low = self._get_case_style(t), t.lower()
                t_norm = self._normalize_vowels(t_low)
                suggestions = self._lookup_all(t_norm)

                if not suggestions:
                    best = t_norm
                elif len(suggestions) == 1:
                    best = suggestions[0][0] if suggestions[0][1] <= 2 else t_norm
                else:
                    best, max_score = t_norm, -1e9
                    orig_no_acc = remove_diacritics(t_norm)
                    bg_boost = 3.0 if (actual_prev in ["[num]", "[unit]"] or next_token in ["[num]", "[unit]"]) else 1.0

                    for term, dist in suggestions:
                        if dist > 2:
                            continue
                        ug_count = self.unigram_counts.get(term, 1)
                        f_err = dist * error_weight
                        f_ug = math.log10(ug_count + 1)

                        if context_mode == "none":
                            f_ctx = 0.0
                        elif context_mode == "left_only":
                            bg_prev = self.bigram_model.get((actual_prev, term), 0) * bg_boost
                            f_ctx = context_weight * math.log10(bg_prev + 1)
                        elif context_mode == "bidir_sum_log":
                            bg_prev = self.bigram_model.get((actual_prev, term), 0) * bg_boost
                            bg_next = self.bigram_model.get((term, next_token), 0) * bg_boost
                            f_ctx = context_weight * math.log10(bg_prev + bg_next + 1)
                        elif context_mode == "bidir_sep_log":
                            bg_prev = self.bigram_model.get((actual_prev, term), 0) * bg_boost
                            bg_next = self.bigram_model.get((term, next_token), 0) * bg_boost
                            f_ctx = (context_weight * 0.65) * (math.log10(bg_prev + 1) + math.log10(bg_next + 1))
                        else:
                            f_ctx = 0.0

                        is_phon = use_phonetic and (dist > 0 and remove_diacritics(term.lower()) == orig_no_acc)
                        f_phon = phonetic_weight if is_phon else 0.0
                        score = f_err + f_ug + f_ctx + f_phon
                        if score > max_score:
                            max_score, best = score, term

                corrected.append(self._apply_case_style(best, style))

            joined_sent = " ".join(corrected)
            joined_sent = re.sub(r'\s+([,.!?:;])', r'\1', joined_sent)
            joined_sent = re.sub(r'([([{])\s+', r'\1', joined_sent)
            joined_sent = re.sub(r'\s+([)\]}])', r'\1', joined_sent).strip()
            current_text = self.unmask_text(joined_sent) if use_masking else joined_sent

            if p < passes - 1 and expand_compounds:
                current_text = re.sub(r"\s+", " ", self.restore_compounds(current_text)).strip()

        current_text = re.sub(r'\s+([,.!?:;])', r'\1', current_text)
        current_text = re.sub(r'([([{])\s+', r'\1', current_text)
        current_text = re.sub(r'\s+([)\]}])', r'\1', current_text)
        current_text = re.sub(r'(\d+)\s*(cm|mm|m|km|kg|g|ml|l|µm|dm|°C)\b', r'\1 \2', current_text)
        current_text = re.sub(r'(\d+),\s+(\d+)', r'\1,\2', current_text)
        current_text = re.sub(r'([a-zA-Z0-9à-ỹ])\s*-\s*([a-zA-Z0-9à-ỹ])', r'\1-\2', current_text)

        if expand_compounds:
            current_text = self.restore_compounds(current_text)
        return current_text.strip()


def analyze_word_errors(samples_raw, samples_pred, samples_truth):
    """Categorize token-level errors before and after correction."""
    stats = {
        "total_truth_tokens": 0,
        "raw_diacritic_only_err": 0,
        "pred_diacritic_only_err": 0,
        "raw_char_or_seg_err": 0,
        "pred_char_or_seg_err": 0,
        "overcorrections": 0,
        "fixed_errors": 0,
    }
    overcorr_examples = []
    fixed_examples = []

    for idx, (r_txt, p_txt, t_txt) in enumerate(zip(samples_raw, samples_pred, samples_truth)):
        r_toks = clean_for_metric(r_txt).split()
        p_toks = clean_for_metric(p_txt).split()
        t_toks = clean_for_metric(t_txt).split()
        stats["total_truth_tokens"] += len(t_toks)

        t_set = Counter(t_toks)
        t_noacc_set = Counter(remove_diacritics(w) for w in t_toks)

        # Token multiset difference approximation for error categories
        for w in r_toks:
            if t_set[w] > 0:
                t_set[w] -= 1
                t_noacc_set[remove_diacritics(w)] -= 1
            else:
                if t_noacc_set[remove_diacritics(w)] > 0:
                    stats["raw_diacritic_only_err"] += 1
                    t_noacc_set[remove_diacritics(w)] -= 1
                else:
                    stats["raw_char_or_seg_err"] += 1

        t_set2 = Counter(t_toks)
        t_noacc_set2 = Counter(remove_diacritics(w) for w in t_toks)
        for w in p_toks:
            if t_set2[w] > 0:
                t_set2[w] -= 1
                t_noacc_set2[remove_diacritics(w)] -= 1
            else:
                if t_noacc_set2[remove_diacritics(w)] > 0:
                    stats["pred_diacritic_only_err"] += 1
                    t_noacc_set2[remove_diacritics(w)] -= 1
                else:
                    stats["pred_char_or_seg_err"] += 1

        # Exact aligned position check when token count matches
        if len(r_toks) == len(t_toks) and len(p_toks) == len(t_toks):
            for rw, pw, tw in zip(r_toks, p_toks, t_toks):
                if rw == tw and pw != tw:
                    stats["overcorrections"] += 1
                    if len(overcorr_examples) < 12:
                        overcorr_examples.append({"sample": idx, "raw_truth": tw, "pred": pw})
                elif rw != tw and pw == tw:
                    stats["fixed_errors"] += 1
                    if len(fixed_examples) < 12:
                        fixed_examples.append({"sample": idx, "raw": rw, "fixed": pw})

    stats["overcorrection_examples"] = overcorr_examples
    stats["fixed_examples"] = fixed_examples
    return stats


def main():
    t0 = time.time()
    print("[1/5] Setting up repository & pipeline data on Colab VM...")
    setup_colab_data()

    data_dir = "/content/pipeline_goc/SỬA LỖI/data"
    gt_path = os.path.join(data_dir, "grouth_truth_prepared.json")
    blocks03_path = "/content/data-preparation/main_data_files/03_species_blocks.json"

    with open(gt_path, "r", encoding="utf-8") as f:
        gt_data = json.load(f)
    with open(blocks03_path, "r", encoding="utf-8") as f:
        blocks03 = json.load(f)

    mc = ModularCorrector(data_dir)

    # Audit disjoint unlabeled corpus
    gt_indices = {str(x.get("index", "")).strip() for x in gt_data}
    gt_raw_prefixes = {x.get("original", "")[:60].strip() for x in gt_data}
    unlabeled_texts = []
    for b in blocks03:
        b_idx = str(b.get("index", "")).strip()
        desc = b.get("description_vi", "").strip()
        if desc and b_idx not in gt_indices and desc[:60] not in gt_raw_prefixes:
            unlabeled_texts.append(desc)

    print(f"    Loaded {len(gt_data)} ground-truth samples and {len(unlabeled_texts)} strictly disjoint unlabeled blocks.")

    # Step 2: Build Unsupervised Bootstrapped Bigram from the 10,993 disjoint unlabeled blocks
    print("[2/5] Bootstrapping unsupervised domain Bigram LM from disjoint unlabeled blocks...")
    tb0 = time.time()
    pseudo_clean_unlabeled = []
    for txt in unlabeled_texts:
        # Clean with context_mode="none" (pure Unigram + Masking + Compound + Phonetic, zero Bigram needed!)
        cleaned = mc.correct_text(
            txt,
            use_masking=True,
            use_compound_join=True,
            use_window_merge=True,
            context_mode="none",
            use_phonetic=True,
            passes=1,
            expand_compounds=False,
        )
        pseudo_clean_unlabeled.append(cleaned)
    unlabeled_bigram = mc.build_bigram_from_texts(pseudo_clean_unlabeled, min_count=2)
    print(f"    Built unlabeled corpus Bigram with {len(unlabeled_bigram)} pairs (count>=2) in {time.time()-tb0:.1f}s.")

    # Step 3: 5-Fold Cross-Validation Split (seed=42)
    rng = random.Random(42)
    indices = list(range(len(gt_data)))
    rng.shuffle(indices)
    K = 5
    folds = [indices[i::K] for i in range(K)]

    # Nested hyperparameter tuning on Fold 0's training split (80% train_sub, 20% val_sub) to verify optimal weights without test leakage
    print("[3/5] Running Nested Validation GridSearch (zero test leakage)...")
    fold_optimal_weights = []
    grid = [
        (err, ctx, ph)
        for err in [-3.5, -4.0, -4.5]
        for ctx in [2.0, 2.5, 3.0]
        for ph in [2.0, 2.5, 3.0]
    ]
    for f_idx in range(K):
        test_set_idx = set(folds[f_idx])
        dev_indices = [i for i in indices if i not in test_set_idx]
        split_pt = int(0.8 * len(dev_indices))
        sub_train_idx = dev_indices[:split_pt]
        sub_val_idx = dev_indices[split_pt:]

        sub_train_texts = [gt_data[i]["truth"] for i in sub_train_idx]
        sub_bg = mc.build_bigram_from_texts(sub_train_texts, min_count=1)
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
                best_val_wer = avg_w
                best_w = (ew, cw, pw)
        fold_optimal_weights.append(best_w)
        print(f"    Fold {f_idx+1}/5 Nested Val Best Weights: err={best_w[0]}, ctx={best_w[1]}, phon={best_w[2]} (Val WER={best_val_wer*100:.2f}%)")

    # Step 4: Full 11-Configuration Evaluation across all 494 samples (via strict 5-Fold out-of-fold predictions)
    print("[4/5] Running 11-Configuration Ablation & Leakage Audit across 5 Folds...")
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
        ("M9_Bootstrapped_Corpus_2Pass", "+ Bootstrapped Bigram (10.993 khối không nhãn + Fold-CV)", {"bigram": "hybrid", "use_masking": True, "use_compound_join": True, "use_window_merge": True, "context_mode": "bidir_sum_log", "use_lookahead": True, "use_phonetic": True, "passes": 2}),
    ]

    # Precompute fold bigrams and hybrid bigrams
    fold_bigrams = []
    hybrid_bigrams = []
    for f_idx in range(K):
        test_set_idx = set(folds[f_idx])
        train_texts = [gt_data[i]["truth"] for i in indices if i not in test_set_idx]
        f_bg = mc.build_bigram_from_texts(train_texts, min_count=1)
        fold_bigrams.append(f_bg)

        # Merge: labeled train fold bigrams weighted x3 + unlabeled corpus bigrams x1
        h_bg = dict(unlabeled_bigram)
        for pair, cnt in f_bg.items():
            h_bg[pair] = h_bg.get(pair, 0) + cnt * 3
        hybrid_bigrams.append(h_bg)

    results_table = []
    per_sample_wers = {}
    saved_preds_compound = {}

    truths_compound = [gt_data[i]["truth"].replace("_", "") for i in range(len(gt_data))]
    truths_spaced = [mc.restore_compounds(t) for t in truths_compound]
    raws = [gt_data[i]["original"] for i in range(len(gt_data))]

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
                        expand_compounds=False,
                        **run_kwargs
                    )
                    preds_comp[sample_i] = p_c
                    preds_spac[sample_i] = mc.restore_compounds(p_c)

        elapsed = time.time() - tc0
        saved_preds_compound[code] = preds_comp

        # Compute sample-wise & fold-wise metrics
        w_comp_list, c_comp_list = [], []
        w_spac_list, c_spac_list = [], []
        for i in range(len(gt_data)):
            tc = clean_for_metric(truths_compound[i])
            pc = clean_for_metric(preds_comp[i])
            ts = clean_for_metric(truths_spaced[i])
            ps = clean_for_metric(preds_spac[i])

            w_comp_list.append(wer(tc, pc))
            c_comp_list.append(cer(tc, pc))
            w_spac_list.append(wer(ts, ps))
            c_spac_list.append(cer(ts, ps))

        per_sample_wers[code] = w_comp_list

        fold_wers_comp = [float(np.mean([w_comp_list[i] for i in folds[f]])) for f in range(K)]
        fold_wers_spac = [float(np.mean([w_spac_list[i] for i in folds[f]])) for f in range(K)]

        tech_re = re.compile(r"\b\d+[.,]?\d*(?:-\d+[.,]?\d*)?\b|\b(?:cm|mm|km|kg|µm|μm|II|III|IV|VI|VII|VIII|IX|XI|XII)\b|2n\s*=\s*\d+", re.I)
        tot_ent, pres_ent = 0, 0
        for i in range(len(gt_data)):
            te = tech_re.findall(clean_for_metric(truths_spaced[i]))
            pe = list(tech_re.findall(clean_for_metric(preds_spac[i])))
            tot_ent += len(te)
            for e in te:
                if e in pe:
                    pres_ent += 1
                    pe.remove(e)
        ent_pres_pct = round(pres_ent / max(tot_ent, 1) * 100, 2)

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
            "wer_compound_mean": float(np.mean(w_comp_list)) * 100,
            "wer_compound_std_fold": float(np.std(fold_wers_comp)) * 100,
            "cer_compound_mean": float(np.mean(c_comp_list)) * 100,
            "wer_spaced_mean": float(np.mean(w_spac_list)) * 100,
            "wer_spaced_std_fold": float(np.std(fold_wers_spac)) * 100,
            "cer_spaced_mean": float(np.mean(c_spac_list)) * 100,
            "tech_entity_preservation_pct": ent_pres_pct,
            "fold0_wer_spaced_pct": round(float(np.mean([w_spac_list[i] for i in f0])) * 100, 2),
            "fold0_cer_spaced_pct": round(float(np.mean([c_spac_list[i] for i in f0])) * 100, 2),
            "fold0_entity_preservation_pct": round(f0_pres / max(f0_tot, 1) * 100, 2),
            "latency_total_sec": round(elapsed, 2),
            "ms_per_block": round((elapsed / len(gt_data)) * 1000, 2),
            "projected_minutes_full_book_11506": round(((elapsed / len(gt_data)) * 11506) / 60.0, 2),
        }
        results_table.append(row)
        print(
            f"    {code:30s} | Compound WER: {row['wer_compound_mean']:5.2f}±{row['wer_compound_std_fold']:.2f}% "
            f"(CER {row['cer_compound_mean']:4.2f}%) | Spaced WER: {row['wer_spaced_mean']:5.2f}% "
            f"(CER {row['cer_spaced_mean']:4.2f}%) | {row['ms_per_block']:6.1f} ms/blk"
        )

    # Step 5: Statistical Significance & Error Category Breakdown
    print("[5/5] Computing Wilcoxon p-values & Error Category Breakdown...")
    stat_tests = {}
    pairs_to_test = [
        ("M0_Raw_OCR", "M8_Full_LeakFree_2Pass"),
        ("M1_SymSpell_Vanilla", "M8_Full_LeakFree_2Pass"),
        ("M3_Plus_Compound_Merge", "M8_Full_LeakFree_2Pass"),
        ("M8_Full_LeakFree_2Pass", "M9_Bootstrapped_Corpus_2Pass"),
        ("M8_Full_LeakFree_2Pass", "M8b_SepLog_2Pass"),
    ]
    for a, b in pairs_to_test:
        diffs = np.array(per_sample_wers[a]) - np.array(per_sample_wers[b])
        if np.all(diffs == 0):
            pval = 1.0
        else:
            _, pval = wilcoxon(per_sample_wers[a], per_sample_wers[b])
        stat_tests[f"{a}_vs_{b}"] = {
            "mean_wer_diff_pct": float(np.mean(diffs)) * 100,
            "wilcoxon_p_value": float(pval),
        }

    err_analysis_m8 = analyze_word_errors(raws, saved_preds_compound["M8_Full_LeakFree_2Pass"], truths_compound)
    err_analysis_m9 = analyze_word_errors(raws, saved_preds_compound["M9_Bootstrapped_Corpus_2Pass"], truths_compound)

    raw_wer_comp = results_table[0]["wer_compound_mean"]
    raw_cer_comp = results_table[0]["cer_compound_mean"]
    raw_wer_spac = results_table[0]["wer_spaced_mean"]
    for r in results_table:
        r["wer_compound_rel_improv_pct"] = round((raw_wer_comp - r["wer_compound_mean"]) / raw_wer_comp * 100, 2)
        r["cer_compound_rel_improv_pct"] = round((raw_cer_comp - r["cer_compound_mean"]) / raw_cer_comp * 100, 2)
        r["wer_spaced_rel_improv_pct"] = round((raw_wer_spac - r["wer_spaced_mean"]) / raw_wer_spac * 100, 2)

    output = {
        "experiment": "Exp1_5Fold_Ablation_PostOCR",
        "num_gt_samples": len(gt_data),
        "num_disjoint_unlabeled_blocks": len(unlabeled_texts),
        "unlabeled_bootstrapped_bigrams": len(unlabeled_bigram),
        "avg_fold_bigram_size": float(np.mean([len(x) for x in fold_bigrams])),
        "leaky_bigram_size": len(mc.leaky_bigram),
        "nested_cv_optimal_weights": fold_optimal_weights,
        "ablation_results": results_table,
        "statistical_tests": stat_tests,
        "error_analysis_M8": err_analysis_m8,
        "error_analysis_M9": err_analysis_m9,
        "total_runtime_sec": round(time.time() - t0, 2),
    }

    with open("/content/exp1_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    # Also save 5-fold indices + predictions so Exp2 (GPU) can compare on exact same 494 samples & folds
    with open("/content/exp1_folds_and_preds.json", "w", encoding="utf-8") as f:
        json.dump({
            "folds": folds,
            "M8_preds_spaced": [mc.restore_compounds(p) for p in saved_preds_compound["M8_Full_LeakFree_2Pass"]],
            "M9_preds_spaced": [mc.restore_compounds(p) for p in saved_preds_compound["M9_Bootstrapped_Corpus_2Pass"]],
            "M9_preds_compound": saved_preds_compound["M9_Bootstrapped_Corpus_2Pass"],
            "truths_spaced": truths_spaced,
            "truths_compound": truths_compound,
            "raws": raws,
        }, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE] Saved /content/exp1_results.json in {output['total_runtime_sec']}s.")


if __name__ == "__main__":
    main()
