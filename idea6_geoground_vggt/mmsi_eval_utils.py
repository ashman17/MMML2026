"""MMSI-Bench strict test-only preparation, answer parsing, and paired statistical scoring.

Strict anti-leakage boundary:
- `build_answer_free_bundle()` reads ONLY (`id`, `question_type`, `question`, `images`) from
  `data/MMSI_Bench.parquet`. Gold `answer` is NEVER written into the inference bundle.
- `score_predictions()` is the ONLY function that reads the `answer` column, strictly post-hoc.
"""

from __future__ import annotations

import collections
import io
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

TARGET_CATEGORIES = (
    "Motion (Cam.)",
    "Positional Relationship (Cam.–Cam.)",
    "Motion (Obj.)",
    "Positional Relationship (Cam.–Obj.)",
)

# Exact team-standard MMSI-Bench post-prompt & answer extraction regexes (idea3/idea4 parity)
POST_PROMPT = (
    "\nAnswer with the option's letter from the given choices directly. "
    "Enclose the option's letter within ``."
)
ANSWER_PATTERNS = (
    r"``([A-D])``",
    r"`([A-D])`",
    r"\{([A-D])\}",
    r"\b([A-D])\b(?!\s[a-zA-Z])",
)


def extract_question_stem(question: str) -> str:
    """Strip 'Options: ...' so grounding models NEVER see answer choices."""
    m = re.search(r"\n?\s*Options\s*:\s*", question)
    if not m:
        raise ValueError(f"Could not find 'Options:' in question: {question[:120]}")
    return question[: m.start()].strip()


def parse_answer_letter(text: str | None) -> tuple[str | None, int | None]:
    haystack = text or ""
    for idx, pat in enumerate(ANSWER_PATTERNS):
        m = re.search(pat, haystack)
        if m:
            return m.group(1), idx
    return None, None


def build_answer_free_bundle(
    mmsi_parquet: Path,
    out_parquet: Path,
    categories: tuple[str, ...] = TARGET_CATEGORIES,
    max_side: int = 768,
) -> dict[str, Any]:
    """Export target 2-image MMSI-Bench items WITHOUT gold answers for Modal inference."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image, ImageOps

    tbl = pq.read_table(mmsi_parquet, columns=["id", "question_type", "question", "images"])
    rows: list[dict[str, Any]] = []
    cat_counts = collections.Counter()

    for i in range(tbl.num_rows):
        cat = str(tbl["question_type"][i].as_py())
        if cat not in categories:
            continue
        raw_imgs = tbl["images"][i].as_py()
        if not isinstance(raw_imgs, list) or len(raw_imgs) != 2:
            continue

        item_id = int(tbl["id"][i].as_py())
        question = str(tbl["question"][i].as_py())
        stem = extract_question_stem(question)

        # Normalize images client-side (EXIF RGB, long side <= 768px PNG) matching idea4_world_state
        norm_bytes: list[bytes] = []
        for raw in raw_imgs:
            if isinstance(raw, dict) and "bytes" in raw:
                raw = raw["bytes"]
            im = ImageOps.exif_transpose(Image.open(io.BytesIO(bytes(raw)))).convert("RGB")
            w, h = im.size
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            norm_bytes.append(buf.getvalue())

        rows.append(
            {
                "id": item_id,
                "question_type": cat,
                "question": question,
                "stem": stem,
                "image_1_png": norm_bytes[0],
                "image_2_png": norm_bytes[1],
            }
        )
        cat_counts[cat] += 1

    rows.sort(key=lambda r: r["id"])
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_tbl = pa.Table.from_pylist(rows)
    pq.write_table(out_tbl, out_parquet)
    return {
        "n_items": len(rows),
        "by_category": dict(sorted(cat_counts.items())),
        "out_path": str(out_parquet),
        "size_mb": round(out_parquet.stat().st_size / 1e6, 2),
    }


def exact_mcnemar_p(n01: int, n10: int) -> float:
    """Two-sided exact binomial McNemar p-value (n01=corrected, n10=introduced)."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    # Exact two-sided binomial sum for p=0.5
    p_tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * p_tail)


def paired_stratified_bootstrap(
    correct_a: dict[int, int],
    correct_b: dict[int, int],
    cat_by_id: dict[int, str],
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Stratified within-category paired bootstrap CI for mean(A - B), matching idea4_world_state."""
    ids = sorted(set(correct_a.keys()) & set(correct_b.keys()))
    by_cat: dict[str, list[int]] = collections.defaultdict(list)
    for item_id in ids:
        by_cat[cat_by_id[item_id]].append(item_id)

    diffs_all = np.array([correct_a[i] - correct_b[i] for i in ids], dtype=np.float64)
    corrected = int(np.sum(diffs_all == 1))
    introduced = int(np.sum(diffs_all == -1))
    mean_diff = float(np.mean(diffs_all))

    rng = np.random.default_rng(seed)
    cat_arrays = [
        np.array([correct_a[i] - correct_b[i] for i in by_cat[c]], dtype=np.float64)
        for c in sorted(by_cat)
    ]
    boot_means = np.empty(n_resamples, dtype=np.float64)
    total_n = len(ids)
    for r in range(n_resamples):
        acc_sum = 0.0
        for arr in cat_arrays:
            idx = rng.integers(0, len(arr), size=len(arr))
            acc_sum += float(np.sum(arr[idx]))
        boot_means[r] = acc_sum / total_n

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": total_n,
        "mean_diff": round(mean_diff, 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "corrected": corrected,
        "introduced": introduced,
        "mcnemar_p": round(exact_mcnemar_p(corrected, introduced), 5),
    }


def score_predictions(
    mmsi_parquet: Path,
    predictions_jsonl: Path,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Post-hoc scoring of Modal VLM predictions against held-out MMSI-Bench gold answers."""
    import pyarrow.parquet as pq

    tbl = pq.read_table(mmsi_parquet, columns=["id", "question_type", "answer"])
    gold_by_id: dict[int, str] = {}
    cat_by_id: dict[int, str] = {}
    for i in range(tbl.num_rows):
        iid = int(tbl["id"][i].as_py())
        gold_by_id[iid] = str(tbl["answer"][i].as_py()).strip().upper()
        cat_by_id[iid] = str(tbl["question_type"][i].as_py())

    records_by_cond: dict[str, dict[int, dict[str, Any]]] = collections.defaultdict(dict)
    with predictions_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            cond = str(rec["condition"])
            iid = int(rec["id"])
            pred, pat_idx = parse_answer_letter(rec.get("response_text", ""))
            gold = gold_by_id[iid]
            correct = int(pred == gold)
            records_by_cond[cond][iid] = {
                "id": iid,
                "category": cat_by_id[iid],
                "gold": gold,
                "pred": pred,
                "pattern_idx": pat_idx,
                "correct": correct,
                "prompt_tokens": rec.get("prompt_tokens"),
                "completion_tokens": rec.get("completion_tokens"),
            }

    summary: dict[str, Any] = {"conditions": {}, "paired_comparisons": {}}
    correct_maps: dict[str, dict[int, int]] = {}

    for cond, items in sorted(records_by_cond.items()):
        c_map = {iid: d["correct"] for iid, d in items.items()}
        correct_maps[cond] = c_map
        n = len(items)
        n_ok = sum(c_map.values())
        n_parsed = sum(1 for d in items.values() if d["pred"] is not None)

        by_cat: dict[str, Any] = {}
        for cat in sorted({d["category"] for d in items.values()}):
            sub = [d for d in items.values() if d["category"] == cat]
            by_cat[cat] = {
                "correct": sum(d["correct"] for d in sub),
                "n": len(sub),
                "acc": round(sum(d["correct"] for d in sub) / max(1, len(sub)), 4),
            }

        # Combined camera-pos + obj-pos subset (the midterm failure categories!)
        fail_cats = {
            "Positional Relationship (Cam.–Cam.)",
            "Positional Relationship (Cam.–Obj.)",
            "Motion (Obj.)",
        }
        sub_fail = [d for d in items.values() if d["category"] in fail_cats]
        sub_cam_pos = [
            d
            for d in items.values()
            if d["category"] in {"Positional Relationship (Cam.–Cam.)", "Positional Relationship (Cam.–Obj.)"}
        ]
        sub_supervised = [
            d
            for d in items.values()
            if d["category"] in {"Motion (Cam.)", "Positional Relationship (Cam.–Cam.)", "Motion (Obj.)"}
        ]

        summary["conditions"][cond] = {
            "overall_correct": n_ok,
            "n": n,
            "overall_acc": round(n_ok / max(1, n), 4),
            "parsed_rate": round(n_parsed / max(1, n), 4),
            "supervised_3cat_acc": round(
                sum(d["correct"] for d in sub_supervised) / max(1, len(sub_supervised)), 4
            ) if sub_supervised else None,
            "cam_pos_2cat_acc": round(
                sum(d["correct"] for d in sub_cam_pos) / max(1, len(sub_cam_pos)), 4
            ) if sub_cam_pos else None,
            "midterm_hurt_3cat_acc": round(
                sum(d["correct"] for d in sub_fail) / max(1, len(sub_fail)), 4
            ) if sub_fail else None,
            "by_category": by_cat,
        }

    # Key paired comparisons
    pairs_to_test = [
        ("geoground_vggt", "raw"),
        ("geoground_vggt", "vggt_heuristic"),
        ("geoground_vggt", "no_vggt"),
        ("geoground_vggt", "shuffled"),
        ("vggt_heuristic", "raw"),
        ("no_vggt", "raw"),
        ("shuffled", "raw"),
    ]
    for a, b in pairs_to_test:
        if a in correct_maps and b in correct_maps:
            key = f"{a}_minus_{b}"
            summary["paired_comparisons"][key] = {
                "overall": paired_stratified_bootstrap(correct_maps[a], correct_maps[b], cat_by_id),
                "by_category": {},
            }
            for cat in sorted({cat_by_id[i] for i in correct_maps[a]}):
                sub_a = {i: v for i, v in correct_maps[a].items() if cat_by_id[i] == cat}
                sub_b = {i: v for i, v in correct_maps[b].items() if cat_by_id[i] == cat}
                summary["paired_comparisons"][key]["by_category"][cat] = paired_stratified_bootstrap(
                    sub_a, sub_b, cat_by_id
                )

    if out_json is not None:
        out_json.write_text(json.dumps(summary, indent=2))
    return summary
