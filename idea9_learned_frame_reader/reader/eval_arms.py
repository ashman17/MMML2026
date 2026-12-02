"""Run every arm on the frozen held-out rows (Modal), save raw outputs. Scoring is separate (score.py).

  python -B idea9_learned_frame_reader/reader/eval_arms.py --phase frozen            # router + (a) + (b) [+ c after router]
  python -B idea9_learned_frame_reader/reader/eval_arms.py --phase lora --run RUN    # (d) real / noimg / swap images
  python -B idea9_learned_frame_reader/reader/eval_arms.py --phase text --run RUN    # (e) text-only LoRA (evidence, no images)

Held-out sets: eval_movi (864 rows = 432 answers x {blind, template}), heldout_cohort_v3 (25), heldout_cohort_b (16),
heldout_sat_test (46, retention, no evidence). Outputs: reader/results/<phase>[_<run>].json (key -> raw text).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prompts as P  # noqa: E402

ROUTER = ("Classify which coordinate frame the following question asks about. "
          "Answer with exactly one word: image or scene.\nQuestion: {q}")  # idea7 eval_24 router prompt, verbatim
HS_SETS = ("heldout_cohort_v3", "heldout_cohort_b")


def load(ds, name="items.jsonl"):
    return [json.loads(l) for l in (HERE / "data" / ds / name).read_text().splitlines() if l]


def strip_evidence(text):
    """Hypersim prompt without the evidence block (arm a)."""
    lines = text.split("\n")
    if not lines[0].startswith("Automatic 3D grounder output"):
        return text
    k = 1
    while k < len(lines) and lines[k].startswith("- "):
        k += 1
    return "\n".join(lines[k:])


def movi_jobs(arm, rows, routed=None):
    out = []
    for r in rows:
        base = dict(ds="eval_movi")
        if arm == "a":
            out.append(dict(base, key=f"a|{r['id']}", images=r["images"], text=r["text_images_only"]))
        elif arm == "b":
            out.append(dict(base, key=f"b|{r['id']}", images=r["images"], text=r["text_evidence"]))
        elif arm == "c":
            fr = routed[r["id"]]
            out.append(dict(base, key=f"c|{r['id']}", images=r["images"],
                            text=P.build("clamped", r["target"], r["question"], r["obj"], r["cam"], routed_frame=fr)))
        elif arm == "d":
            out.append(dict(base, key=f"d|{r['id']}", images=r["images"], text=r["text_evidence"]))
        elif arm in ("dnoimg", "e"):
            out.append(dict(base, key=f"{arm}|{r['id']}", images=[], text=r["text_evidence"]))
        elif arm == "dswap":
            out.append(dict(base, key=f"dswap|{r['id']}", images=r["swap_images"], text=r["text_evidence"]))
    return out


def hs_jobs(arm):
    out = []
    for ds in HS_SETS:
        rows = load(ds)
        rng = random.Random(f"swap-{ds}")
        for r in rows:
            j = dict(ds=ds, img_max=r["img_max"])
            if arm == "a":
                out.append(dict(j, key=f"a|{ds}:{r['id']}", images=r["images"], text=strip_evidence(r["text"])))
            elif arm in ("b", "d"):
                out.append(dict(j, key=f"{arm}|{ds}:{r['id']}", images=r["images"], text=r["text"]))
            elif arm in ("dnoimg", "e"):
                out.append(dict(j, key=f"{arm}|{ds}:{r['id']}", images=[], text=r["text"]))
            elif arm == "dswap":
                other = rng.choice([o for o in rows if o["id"] != r["id"]])
                out.append(dict(j, key=f"dswap|{ds}:{r['id']}", images=other["images"], text=r["text"]))
    return out


def sat_jobs(arm):
    return [dict(ds="heldout_sat_test", img_max=r["img_max"], key=f"{arm}|sat:{r['id']}", images=r["images"], text=r["text"])
            for r in load("heldout_sat_test")]


def main():
    import modal
    from modal_reader import app, infer
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["frozen", "lora", "text"], required=True)
    ap.add_argument("--run", default="")
    a = ap.parse_args()
    rows = load("eval_movi", "rows.jsonl")
    res_dir = HERE / "results"
    res_dir.mkdir(exist_ok=True)
    out_path = res_dir / (f"{a.phase}_{a.run}.json" if a.run else f"{a.phase}.json")
    raw = json.loads(out_path.read_text()) if out_path.exists() else {}
    t0 = time.monotonic()
    with modal.enable_output(), app.run():
        if a.phase == "frozen":
            qs = sorted({r["question"] for r in rows})
            jobs = [dict(ds="eval_movi", key=f"router|{q}", images=[], text=ROUTER.format(q=q)) for q in qs]
            jobs += movi_jobs("a", rows) + movi_jobs("b", rows) + hs_jobs("a") + hs_jobs("b") + sat_jobs("a")
            jobs = [j for j in jobs if j["key"] not in raw]
            if jobs:
                raw.update({o["key"]: o["raw"] for o in infer.remote(jobs)})
                out_path.write_text(json.dumps(raw, indent=0))
            routed = {}
            for r in rows:
                w = str(raw[f"router|{r['question']}"]).strip().lower()
                routed[r["id"]] = "scene" if w.startswith("scene") else "image"
            jobs = [j for j in movi_jobs("c", rows, routed) if j["key"] not in raw]
            if jobs:
                raw.update({o["key"]: o["raw"] for o in infer.remote(jobs)})
        elif a.phase == "lora":
            assert a.run
            jobs = movi_jobs("d", rows) + movi_jobs("dnoimg", rows) + movi_jobs("dswap", rows)
            jobs += hs_jobs("d") + hs_jobs("dnoimg") + hs_jobs("dswap") + sat_jobs("d")
            jobs = [j for j in jobs if j["key"] not in raw]
            raw.update({o["key"]: o["raw"] for o in infer.remote(jobs, adapter_run=a.run)})
        else:
            assert a.run
            jobs = [j for j in movi_jobs("e", rows) + hs_jobs("e") if j["key"] not in raw]
            raw.update({o["key"]: o["raw"] for o in infer.remote(jobs, adapter_run=a.run)})
    out_path.write_text(json.dumps(raw, indent=0))
    print(f"saved {len(raw)} outputs -> {out_path} in {time.monotonic() - t0:.0f}s")


if __name__ == "__main__":
    main()
