#!/usr/bin/env python3
"""
Experiment 3 (Colab CPU):
- Quantitative Analysis of Block Extraction (02 -> 03), Structured 8-Field IE & Term Mapping (04 -> 05)
- Comprehensive Taxonomic Harmonization & GBIF Gap Analysis (03 -> 06 & enrich_data/*.jsonl)
  -> Quantifying synonymy, merged taxa, open nomenclature (cf./aff./sp.), and the 2,396 Vietnam-unrecorded GBIF gap
- Fixing the Book Page Matching Algorithm (reducing 911 missing pages via Monotonic Original-Name + Index Window Matching)
"""
import subprocess
import sys

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "regex", "numpy"])

import os
import re
import json
import time
import regex
from collections import Counter, defaultdict


def setup_colab_data():
    if not os.path.exists("/content/data-preparation"):
        subprocess.check_call([
            "git", "clone", "--filter=blob:none",
            "https://github.com/nhtdanh/data-preparation.git",
            "/content/data-preparation"
        ])
    if not os.path.exists("/content/pipeline_goc/TÁCH BLOCK"):
        os.makedirs("/content/pipeline_goc", exist_ok=True)
        cmd = 'cd /content/data-preparation && git archive 2b5f813 "SỬA LỖI" "TÁCH BLOCK" | tar -x -C /content/pipeline_goc'
        subprocess.check_call(["bash", "-c", cmd])


def parse_page_code(p_str):
    """Convert 'vol1_p0022' -> (1, 22) and global ordinal."""
    if not p_str:
        return None
    m = re.match(r"vol(\d+)_p(\d+)", p_str, re.I)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)))


def parse_book_index(idx_str):
    """Extract numeric book index (1..11600) from string like '5603', '10633a'."""
    if not idx_str:
        return None
    m = re.match(r"^(\d+)", str(idx_str).strip())
    return int(m.group(1)) if m else None


def extract_binomial(sci_str):
    """Extract clean 2-word Genus + epithet from raw scientific name."""
    if not sci_str:
        return ""
    s = re.sub(r"^\d+[a-zA-Z*]?\s*[-.]?\s*", "", sci_str.strip())
    tokens = s.split()
    if len(tokens) >= 2:
        g = re.sub(r"[^a-zA-Z-]", "", tokens[0])
        sp = re.sub(r"[^a-zA-Z-]", "", tokens[1])
        if len(g) >= 2 and len(sp) >= 2:
            return f"{g} {sp}"
    return s[:30].strip()


def analyze_block_and_ie(base_dir, pipe_dir):
    print("[1/3] Analyzing Block Extraction (01..03) & Structured IE (04..05)...")
    f03 = json.load(open(f"{base_dir}/main_data_files/03_species_blocks.json", encoding="utf-8"))
    f04 = json.load(open(f"{base_dir}/main_data_files/04_species_blocks_corrected.json", encoding="utf-8"))
    f05 = json.load(open(f"{base_dir}/main_data_files/05_species_parsed_and_mapped.json", encoding="utf-8"))

    # Run block_extractor.py on extracted_blocks.json to measure extraction confidence & separator distribution
    sys.path.insert(0, f"{pipe_dir}/TÁCH BLOCK")
    import block_extractor as be
    raw_blocks = json.load(open(f"{pipe_dir}/TÁCH BLOCK/extracted_blocks.json", encoding="utf-8"))
    sep_counts = Counter()
    conf_counts = Counter()
    has_vn_name = 0
    has_en_desc = 0
    parsed_ok = 0
    for rb in raw_blocks:
        res = be.parse_species_block(rb)
        if res:
            parsed_ok += 1
            sep_counts[res["_sep"]] += 1
            conf_counts[res["_confidence"]] += 1
            if res["vietnamese_name"].strip():
                has_vn_name += 1
            if res["description_en"].strip():
                has_en_desc += 1

    # Analyze 05_species_parsed_and_mapped.json 8 structured fields
    fields_8 = [
        "habit_stem_root", "leaves", "reproduction", "phenology",
        "distribution", "value", "notes", "distribution_city"
    ]
    field_nonempty = Counter()
    city_counter = Counter()
    conf_05 = Counter()
    non_empty_field_counts_per_rec = []

    for rec in f05:
        conf_05[rec.get("confidence", "unknown")] += 1
        p = rec.get("parsed", {}) or {}
        cnt = 0
        for fld in fields_8:
            val = p.get(fld)
            if isinstance(val, list) and len(val) > 0:
                field_nonempty[fld] += 1
                cnt += 1
                for c in val:
                    city_counter[c] += 1
            elif isinstance(val, str) and val.strip():
                field_nonempty[fld] += 1
                cnt += 1
        non_empty_field_counts_per_rec.append(cnt)

    return {
        "raw_extracted_blocks_total": len(raw_blocks),
        "raw_blocks_parsed_ok": parsed_ok,
        "separator_distribution": dict(sep_counts),
        "header_split_confidence": dict(conf_counts),
        "blocks_03_total": len(f03),
        "blocks_03_with_viet_name": sum(1 for x in f03 if x.get("vietnamese_name", "").strip()),
        "blocks_03_with_en_summary": sum(1 for x in f03 if x.get("description_en", "").strip()),
        "blocks_04_corrected_total": len(f04),
        "blocks_05_structured_total": len(f05),
        "blocks_05_confidence": dict(conf_05),
        "structured_field_coverage": {
            k: {"count": field_nonempty[k], "pct": round(field_nonempty[k] / len(f05) * 100, 2)}
            for k in fields_8
        },
        "avg_populated_fields_per_species": round(sum(non_empty_field_counts_per_rec) / len(f05), 2),
        "unique_mapped_provinces_count": len(city_counter),
        "top_15_provinces_by_species_richness": city_counter.most_common(15),
    }


def analyze_taxonomy_and_gbif(base_dir):
    print("[2/3] Analyzing Taxonomic Harmonization & GBIF Vietnam Biodiversity Gap...")
    f03 = json.load(open(f"{base_dir}/main_data_files/03_species_blocks.json", encoding="utf-8"))
    f04 = json.load(open(f"{base_dir}/main_data_files/04_species_blocks_corrected.json", encoding="utf-8"))

    # Inspect open nomenclature in original book (03)
    open_nom = Counter()
    for x in f03:
        sn = x.get("scientific_name", "")
        if re.search(r"\bcf\.?\b", sn, re.I):
            open_nom["cf."] += 1
        elif re.search(r"\baff\.?\b", sn, re.I):
            open_nom["aff."] += 1
        elif re.search(r"\bspp?\.?\b", sn, re.I):
            open_nom["sp./spp."] += 1
        if re.search(r"\bvar\.?\b", sn, re.I):
            open_nom["var._in_book"] += 1
        if re.search(r"\bsubsp\.?\b|\bssp\.?\b", sn, re.I):
            open_nom["subsp._in_book"] += 1

    # Load higher hierarchy from enrich_data to trace Family/Order/Class for every species!
    higher_parent = {}
    higher_rank = {}
    for fn in ["phylum_data.jsonl", "class_data.jsonl", "order_data.jsonl", "family_data.jsonl", "genus_data.jsonl"]:
        p = os.path.join(base_dir, "enrich_data", fn)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    o = json.loads(line)
                    cname = o.get("canonicalName") or o.get("scientificName")
                    higher_rank[cname] = o.get("rank")
                    par = o.get("parent") or {}
                    if par.get("canonicalName"):
                        higher_parent[cname] = par.get("canonicalName")

    def trace_ancestor(start_name, target_rank):
        cur = start_name
        visited = set()
        while cur and cur not in visited:
            visited.add(cur)
            if higher_rank.get(cur) == target_rank:
                return cur
            cur = higher_parent.get(cur)
        return "Unknown"

    # Map index -> original clean binomial in book (04)
    orig_binom_by_idx = {}
    for x in f04:
        orig_binom_by_idx[str(x.get("index", "")).strip()] = x.get("clean_scientific_name", "").strip()

    records_06 = []
    with open(f"{base_dir}/main_data_files/06_species_final.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records_06.append(json.loads(line))

    status_cnt = Counter()
    rank_cnt = Counter()
    dist_vi_cnt = Counter()
    desc_lang_cnt = Counter()
    img_source_cnt = Counter()
    total_images = 0
    species_with_images = 0
    total_synonyms = 0
    total_common_names = 0

    canonical_occurrences = Counter()
    nomenclatural_shift = Counter()  # exact_retained vs synonym_remapped vs unmatched
    unrecorded_by_class = Counter()
    unrecorded_by_family = Counter()
    recorded_by_class = Counter()
    conf_scores = []

    for r in records_06:
        st = r.get("status") or "unmatched"
        rk = r.get("rank") or "unmatched"
        dv = r.get("distribution_vi") or "unknown"
        status_cnt[st] += 1
        rank_cnt[rk] += 1
        dist_vi_cnt[dv] += 1
        desc_lang_cnt[r.get("description_lang") or "none"] += 1
        if r.get("confidence") is not None:
            conf_scores.append(r["confidence"])

        cname = (r.get("canonicalName") or "").strip()
        if cname:
            canonical_occurrences[cname] += 1

        idx_s = str(r.get("index", "")).strip()
        orig_b = orig_binom_by_idx.get(idx_s, "")
        if not cname or st == "unmatched":
            nomenclatural_shift["unmatched_in_gbif"] += 1
        elif orig_b and orig_b.lower() == cname.lower():
            nomenclatural_shift["retained_original_binomial"] += 1
        elif orig_b and orig_b.split()[0].lower() == cname.split()[0].lower():
            nomenclatural_shift["changed_epithet_or_infraspecific_same_genus"] += 1
        else:
            nomenclatural_shift["transferred_to_different_genus_synonym"] += 1

        imgs = r.get("images") or []
        if imgs:
            species_with_images += 1
            total_images += len(imgs)
            for im in imgs:
                img_source_cnt[im.get("source", "unknown")] += 1

        total_synonyms += len(r.get("names") or [])
        total_common_names += len(r.get("common_names") or [])

        par_name = (r.get("parent") or {}).get("canonicalName")
        cls_name = trace_ancestor(par_name, "class")
        fam_name = trace_ancestor(par_name, "family")
        if dv == "unrecorded" and cname:
            unrecorded_by_class[cls_name] += 1
            unrecorded_by_family[fam_name] += 1
        elif dv == "recorded" and cname:
            recorded_by_class[cls_name] += 1

    merged_groups = {k: v for k, v in canonical_occurrences.items() if v > 1}
    total_records_in_merged = sum(merged_groups.values())
    distinct_accepted_taxa = len(canonical_occurrences)

    # Count enrich_data hierarchy totals
    hierarchy_counts = {}
    for rk_file in ["phylum", "class", "order", "family", "genus", "species"]:
        p = os.path.join(base_dir, "enrich_data", f"{rk_file}_data.jsonl")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                hierarchy_counts[rk_file] = sum(1 for l in f if l.strip())

    return {
        "original_book_open_nomenclature": dict(open_nom),
        "final_06_total_records": len(records_06),
        "distinct_canonical_taxa": distinct_accepted_taxa,
        "merged_duplicate_groups_count": len(merged_groups),
        "total_book_entries_involved_in_merges": total_records_in_merged,
        "net_reduction_from_merges": total_records_in_merged - len(merged_groups),
        "nomenclatural_shift_breakdown": dict(nomenclatural_shift),
        "gbif_status_distribution": dict(status_cnt),
        "gbif_rank_distribution": dict(rank_cnt),
        "gbif_confidence_mean": round(sum(conf_scores) / max(len(conf_scores), 1), 2),
        "vietnam_gbif_distribution": dict(dist_vi_cnt),
        "vietnam_unrecorded_by_class": dict(unrecorded_by_class.most_common()),
        "vietnam_recorded_by_class": dict(recorded_by_class.most_common()),
        "vietnam_unrecorded_top15_families": unrecorded_by_family.most_common(15),
        "wikipedia_description_lang": dict(desc_lang_cnt),
        "media_enrichment": {
            "total_images": total_images,
            "records_with_at_least_1_image": species_with_images,
            "image_coverage_pct": round(species_with_images / len(records_06) * 100, 2),
            "by_source": dict(img_source_cnt),
        },
        "total_synonyms_collected": total_synonyms,
        "total_common_names_collected": total_common_names,
        "enrich_data_hierarchy_files": hierarchy_counts,
    }


def fix_missing_pages(base_dir):
    print("[3/3] Improving Book-Page Alignment Algorithm (resolving 911 missing pages)...")
    t0 = time.time()
    pages_data = json.load(open(f"{base_dir}/pages.json", encoding="utf-8"))
    species_data = json.load(open(f"{base_dir}/species.json", encoding="utf-8"))
    old_matched = json.load(open(f"{base_dir}/species_with_pages.json", encoding="utf-8"))
    f03 = json.load(open(f"{base_dir}/main_data_files/03_species_blocks.json", encoding="utf-8"))
    f04 = json.load(open(f"{base_dir}/main_data_files/04_species_blocks_corrected.json", encoding="utf-8"))

    # Sort pages strictly in book reading order: (vol, page_num)
    pages_sorted = sorted(pages_data, key=lambda x: parse_page_code(x["page"]) or (99, 99999))
    page_id_to_pos = {p["page"]: idx for idx, p in enumerate(pages_sorted)}

    # Build lookup by book index -> original book scientific name, vietnamese name, raw description snippet
    orig03_by_idx = {str(x.get("index", "")).strip(): x for x in f03}
    orig04_by_idx = {str(x.get("index", "")).strip(): x for x in f04}

    baseline_found = sum(1 for r in old_matched if r.get("page") is not None)

    # First pass: take existing matches OR match using original book index + original scientific name
    n = len(species_data)
    new_records = [dict(r) for r in old_matched]
    match_method = ["baseline_canonical" if r.get("page") else "unmatched" for r in new_records]

    # Map numeric book index -> position in new_records to check monotonic consistency & windowing
    indexed_positions = []
    for pos, rec in enumerate(new_records):
        b_idx_str = str(rec.get("index", "")).strip()
        b_num = parse_book_index(b_idx_str)
        indexed_positions.append((pos, b_idx_str, b_num))

    # Build order sorted by book numeric index
    order_by_book = sorted(
        [x for x in indexed_positions if x[2] is not None],
        key=lambda x: x[2]
    )

    # Validate baseline matches against monotonic book order (remove false-positive jumps > 25 pages away from neighbors!)
    known_pts = []
    for ord_i, (pos, b_str, b_num) in enumerate(order_by_book):
        pg = new_records[pos].get("page")
        if pg in page_id_to_pos:
            known_pts.append((ord_i, b_num, page_id_to_pos[pg]))

    outliers_cleaned = 0
    for k_i in range(1, len(known_pts) - 1):
        _, _, prev_p = known_pts[k_i - 1]
        ord_i, _, cur_p = known_pts[k_i]
        _, _, next_p = known_pts[k_i + 1]
        if abs(next_p - prev_p) <= 5 and (cur_p < prev_p - 5 or cur_p > next_p + 5):
            pos = order_by_book[ord_i][0]
            new_records[pos]["page"] = None
            match_method[pos] = "unmatched"
            outliers_cleaned += 1

    # Stage 2: Window-constrained search using ORIGINAL book name + index + description snippet!
    for ord_i, (pos, b_str, b_num) in enumerate(order_by_book):
        if new_records[pos].get("page") is not None:
            continue

        # Find nearest left and right anchored page positions in book order
        left_p = 0
        for l_i in range(ord_i - 1, -1, -1):
            l_pg = new_records[order_by_book[l_i][0]].get("page")
            if l_pg in page_id_to_pos:
                left_p = max(0, page_id_to_pos[l_pg] - 1)
                break

        right_p = len(pages_sorted) - 1
        for r_i in range(ord_i + 1, len(order_by_book)):
            r_pg = new_records[order_by_book[r_i][0]].get("page")
            if r_pg in page_id_to_pos:
                right_p = min(len(pages_sorted) - 1, page_id_to_pos[r_pg] + 1)
                break

        if left_p > right_p:
            left_p, right_p = max(0, right_p - 3), min(len(pages_sorted) - 1, left_p + 3)

        window_pages = pages_sorted[left_p:right_p + 1]

        o03 = orig03_by_idx.get(b_str, {})
        o04 = orig04_by_idx.get(b_str, {})
        orig_binom = o04.get("clean_scientific_name") or extract_binomial(o03.get("scientific_name", ""))
        orig_vn = (o03.get("vietnamese_name") or "").split(",")[0].split(";")[0].strip()
        desc_snip = (o03.get("description_vi") or "")[:35].strip()

        found_pg = None
        found_how = None

        # 2A: Exact index number + genus initial in narrow window
        idx_pat = re.compile(rf"(?:^|\n)\s*{b_num // 1000}[.,]?{b_num % 1000:03d}\b|(?:^|\n)\s*{b_num}\b") if b_num >= 1000 else re.compile(rf"(?:^|\n)\s*{b_num}\s*[-.]?\s*[A-Z]")
        for pd in window_pages:
            if idx_pat.search(pd["content"]):
                found_pg = pd["page"]
                found_how = "window_book_index"
                break

        # 2B: Fuzzy original binomial in narrow window
        if not found_pg and orig_binom and len(orig_binom) >= 6:
            max_err = 3 if len(orig_binom) > 14 else 2
            f_pat = regex.compile(rf"({regex.escape(orig_binom)}){{e<={max_err}}}", regex.IGNORECASE)
            for pd in window_pages:
                if f_pat.search(pd["content"]):
                    found_pg = pd["page"]
                    found_how = "window_original_synonym_fuzzy"
                    break

        # 2C: Fuzzy description snippet or Vietnamese name in narrow window
        if not found_pg and desc_snip and len(desc_snip) >= 15:
            d_pat = regex.compile(rf"({regex.escape(desc_snip[:24])}){{e<=4}}", regex.IGNORECASE)
            for pd in window_pages:
                if d_pat.search(pd["content"]):
                    found_pg = pd["page"]
                    found_how = "window_description_fuzzy"
                    break

        # 2D: Exact bounded interpolation when left neighbor and right neighbor are on the exact same page (or adjacent page)!
        if not found_pg:
            exact_left_pg, exact_right_pg = None, None
            for l_i in range(ord_i - 1, -1, -1):
                l_pg = new_records[order_by_book[l_i][0]].get("page")
                if l_pg in page_id_to_pos:
                    exact_left_pg = page_id_to_pos[l_pg]
                    break
            for r_i in range(ord_i + 1, len(order_by_book)):
                r_pg = new_records[order_by_book[r_i][0]].get("page")
                if r_pg in page_id_to_pos:
                    exact_right_pg = page_id_to_pos[r_pg]
                    break
            if exact_left_pg is not None and exact_right_pg is not None and (exact_right_pg - exact_left_pg) <= 1:
                found_pg = pages_sorted[exact_left_pg]["page"]
                found_how = "bounded_neighbor_interpolation"

        if found_pg:
            new_records[pos]["page"] = found_pg
            match_method[pos] = found_how

    final_found = sum(1 for r in new_records if r.get("page") is not None)
    method_breakdown = Counter(match_method)

    with open("/content/species_with_pages_v2.json", "w", encoding="utf-8") as f:
        json.dump(new_records, f, ensure_ascii=False, indent=2)

    return {
        "total_species_to_match": n,
        "total_ocr_pages": len(pages_sorted),
        "baseline_matched_count": baseline_found,
        "baseline_missing_count": n - baseline_found,
        "baseline_match_rate_pct": round(baseline_found / n * 100, 2),
        "false_positive_outliers_fixed": outliers_cleaned,
        "improved_matched_count": final_found,
        "improved_missing_count": n - final_found,
        "improved_match_rate_pct": round(final_found / n * 100, 2),
        "method_breakdown": dict(method_breakdown),
        "runtime_sec": round(time.time() - t0, 2),
    }


def main():
    t0 = time.time()
    setup_colab_data()
    base_dir = "/content/data-preparation"
    pipe_dir = "/content/pipeline_goc"

    ie_res = analyze_block_and_ie(base_dir, pipe_dir)
    tax_res = analyze_taxonomy_and_gbif(base_dir)
    page_res = fix_missing_pages(base_dir)

    out = {
        "experiment": "Exp3_Biodiversity_IE_and_PageAlignment",
        "block_and_structured_ie": ie_res,
        "taxonomic_harmonization_and_gbif_gap": tax_res,
        "book_page_alignment_improvement": page_res,
        "total_runtime_sec": round(time.time() - t0, 2),
    }

    with open("/content/exp3_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("\n=== SUMMARY EXP 3 ===")
    print(f"- Structured IE (11,431 species): avg {ie_res['avg_populated_fields_per_species']}/8 fields populated, {ie_res['unique_mapped_provinces_count']} provinces.")
    print(f"- Taxonomy (11,293 records -> {tax_res['distinct_canonical_taxa']} distinct taxa): {tax_res['vietnam_gbif_distribution']}.")
    print(f"- Page Matching: {page_res['baseline_matched_count']}/{page_res['total_species_to_match']} ({page_res['baseline_match_rate_pct']}%) -> {page_res['improved_matched_count']}/{page_res['total_species_to_match']} ({page_res['improved_match_rate_pct']}%).")


if __name__ == "__main__":
    main()
