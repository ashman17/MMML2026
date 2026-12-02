"""Score the P4 downstream run (PLAN.md §7 + Amendment 1). Gold is read only here, from local disk.
  python -I idea10_vggt_input_hygiene/src/score_downstream.py smoke|full
"""
import json
import math
import re
import sys
from pathlib import Path

P4 = Path(__file__).resolve().parent.parent
tag = sys.argv[1]
gold = json.loads((P4 / "data/downstream/gold.json").read_text())
meta = {m["id"]: m for m in json.loads((P4 / "data/downstream/items.json").read_text())}
res = json.loads((P4 / "results" / f"downstream_preds_{tag}.json").read_text())
ARMS = ("R0", "R-old", "R-new", "A-old", "A-new")


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


correct = {a: {p["id"]: int(p["pred"] == gold[p["id"]]) for p in res[a]["preds"]} for a in ARMS}
ids = sorted(correct["R0"])
strata = {"cam_motion": [i for i in ids if meta[i]["cam_motion"]],
          "cam_motion|sat": [i for i in ids if meta[i]["cam_motion"] and meta[i]["source"] == "sat"],
          "cam_motion|blink": [i for i in ids if meta[i]["source"] == "blink"],
          "obj_movement|sat": [i for i in ids if meta[i]["qtype"] == "obj_movement"]}
out = dict(tag=tag, acc={}, tests={}, hint_changed={})
for s, I in strata.items():
    out["acc"][s] = {a: dict(k=sum(correct[a][i] for i in I), n=len(I),
                             wilson=wilson(sum(correct[a][i] for i in I), len(I))) for a in ARMS}
    for name, (x, y) in {"D1 A-new vs A-old": ("A-new", "A-old"), "D2 R-new vs R-old": ("R-new", "R-old"),
                         "A-old vs R-old": ("A-old", "R-old"), "R-old vs R0": ("R-old", "R0")}.items():
        b = sum(correct[x][i] and not correct[y][i] for i in I)
        c = sum(correct[y][i] and not correct[x][i] for i in I)
        out["tests"][f"{s} | {name}"] = dict(first_only=b, second_only=c, diff_pp=100 * (b - c) / max(1, len(I)),
                                             p_mcnemar=mcnemar_exact(b, c), n=len(I))
# how often the regenerated hint flips a stated direction (the numbers in the text almost always differ, so the
# whole-text comparison is not informative; the five direction words are what the reader can act on)
HINT_RE = re.compile(r"moved [\d.]+ (right|left), [\d.]+ (forward|backward), [\d.]+ (up|down); "
                     r"turned (\d+)° (right|left), tilted (\d+)° (up|down)")
FIELDS = ("lateral", "forward", "vertical", "yaw", "pitch")


def hint_dirs(txt):
    m = HINT_RE.search(txt)
    assert m, txt
    g = m.groups()
    return dict(lateral=g[0], forward=g[1], vertical=g[2], yaw=g[4], pitch=g[6], yaw_deg=int(g[3]))


pt = {a: {p["id"]: p["pose_text"] for p in res[a]["preds"]} for a in ("R-old", "R-new")}
hd = {a: {i: hint_dirs(pt[a][i]) for i in ids} for a in pt}
hc = dict(n=len(ids))
for s, I in strata.items():
    hc[s] = dict(n=len(I), **{f: sum(hd["R-old"][i][f] != hd["R-new"][i][f] for i in I) for f in FIELDS},
                 any_flip=sum(any(hd["R-old"][i][f] != hd["R-new"][i][f] for f in FIELDS) for i in I),
                 lateral_or_yaw_flip=sum(any(hd["R-old"][i][f] != hd["R-new"][i][f] for f in ("lateral", "yaw"))
                                         for i in I))
out["hint_changed"] = hc
# for camera left/right items: does each hint's stated yaw/lateral direction agree with the gold answer's direction?
# (descriptive only; maps the gold option text to left/right where it names exactly one of them)
def gold_lr(i):
    q = meta[i]["question"]
    opts = dict(re.findall(r"([A-D]): ([^,\n]+)", q.split("Options:")[-1]))
    t = opts.get(gold[i], "").lower()
    has_l, has_r = "left" in t, "right" in t
    return "left" if has_l and not has_r else "right" if has_r and not has_l else None


agree = {}
# per source: SAT ego_movement asks about rotation (yaw is the relevant field); BLINK asks about sideways motion
# (lateral is the relevant field; its pairs orbit the subject, so yaw points the opposite way)
for st in ("cam_motion|sat", "cam_motion|blink"):
    for a in ("R-old", "R-new"):
        for f in ("yaw", "lateral"):
            I = [i for i in strata[st] if gold_lr(i)]
            k = sum(hd[a][i][f] == gold_lr(i) for i in I)
            agree[f"{st}|{a}|{f}"] = dict(k=k, n=len(I), wilson=wilson(k, len(I)))
out["hint_agrees_with_gold_lr"] = agree
(P4 / "results" / f"downstream_summary_{tag}.json").write_text(json.dumps(out, indent=1))
for s in strata:
    print(s, {a: f"{v['k']}/{v['n']}" for a, v in out["acc"][s].items()})
print("hint flips", json.dumps(out["hint_changed"]["cam_motion"]))
print("hint agrees with gold L/R", {k: f"{v['k']}/{v['n']}" for k, v in agree.items()})
for k, v in out["tests"].items():
    if k.startswith("cam_motion |"):
        print(k, v)
