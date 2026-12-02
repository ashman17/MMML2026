"""Post-test diagnostics (written after the single test run; not part of the lock): option-normalizer agreement,
gate breakdown, categories where FULL/FULL_STAB fall below RAW/ORIG/C, test scene ids. Writes results/test_diagnostics.json."""
import json, sys, collections
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import common as C
import frames_v3 as F
from stats import wilson  # noqa
out = {}
for split in ("dev", "test"):
    items = C.load_items(split)
    n_dir = agree = unparse = 0; dis = []
    for it in items:
        d = C.directional_options(it["options"])
        if d is None or it["n_images"] != 2: continue
        n_dir += 1
        can = [it["options_canonical"][L] for L in "ABCD"]
        try:
            ca = [F.option_angle(c) for c in can]
        except Exception:
            unparse += 1; continue
        da = [F.option_angle(x) for x in d]
        if ca == da: agree += 1
        else: dis.append((it["id"], it["subtype"]))
    out[f"normalizer_{split}"] = {"two_image_directional": n_dir, "canonical_parses": n_dir - unparse, "agree": agree, "disagree": dis}
r = json.load(open(C.HERE / "results/test_report.json"))
rows = r["rows"]
# gate breakdown for v3 on eligible items
g = collections.Counter(); wrong = []; rej_correct = collections.Counter()
for w in rows:
    e = w["explicit"].get("v3")
    if not e: continue
    if e.get("letter") is None: g["abstain/no letter"] += 1; continue
    ok = e["letter"] == w["gold_letter"]
    if not e["stab"]: g["stability reject"] += 1; rej_correct["stability", ok] += 1; continue
    if not e["fit"]:
        why = "audit" if not e["audit"] else "verifier"
        g[f"frame-fit reject ({why})"] += 1; rej_correct[why, ok] += 1; continue
    g["accepted"] += 1
    if not ok: wrong.append((w["id"], w["subtype"], e["render"], e["letter"], w["gold_letter"], round(e.get("p_yes") or 0, 3)))
out["v3_gate_breakdown"] = dict(g)
out["v3_rejected_letter_correct"] = {f"{k[0]}|{'correct' if k[1] else 'wrong'}": v for k, v in rej_correct.items()}
out["v3_accepted_wrong"] = wrong
# frame-fit rejections by subtype, correct or not
ff = collections.Counter()
for w in rows:
    e = w["explicit"].get("v3")
    if e and e.get("letter") and e["stab"] and not e["fit"]:
        ff[(w["subtype"], "audit" if not e["audit"] else "verifier", e["letter"] == w["gold_letter"])] += 1
out["frame_fit_rejects_by_subtype"] = [list(k) + [v] for k, v in sorted(ff.items())]
# categories where FULL (and FULL_STAB) below ORIG/RAW/C
worse = []
for s, v in r["accuracy"].items():
    for arm in ("FULL", "FULL_STAB"):
        for ref in ("RAW", "ORIG", "C"):
            if v[arm]["k"] < v[ref]["k"]:
                worse.append((s, arm, ref, v[arm]["str"], v[ref]["str"]))
out["worse_categories"] = worse
# scenes
sc = sorted({w["scene"] for w in rows}); out["test_scenes"] = sc; out["n_test_scenes"] = len(sc)
out["test_sources"] = dict(collections.Counter(w["source"] for w in rows))
# FULL_STAB wrong explicit items
out["full_stab_extra_items"] = [(w["id"], w["subtype"], w["FULL_STAB_ok"], w["FULL_ok"]) for w in rows if w["FULL_STAB_src"] != w["FULL_src"]]
json.dump(out, open(C.HERE / "results/test_diagnostics.json", "w"), indent=1)
for k, v in out.items():
    if k != "test_scenes": print(k, json.dumps(v)[:1500])
