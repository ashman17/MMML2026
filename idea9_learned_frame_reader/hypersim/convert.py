"""Locked idea8 evidence -> per-item reader evidence (+ the locked symbolic answer for arm c).

  python -B idea9_learned_frame_reader/hypersim/convert.py ITEMS_JSONL CONFIG OUT_JSON RUN_DIR_OR_PKL [...]
CONFIG: pilot  (all candidates, idea8 pilot fusion selector)
        recall (idea8 lock.json["recall"] sources/masks + identity selector) -- the locked round-4 config.
The symbolic answer is idea8 analyze.item_readout(..., "pred") unchanged (same seeded RNG per item).
Per role we also record the selected candidate(s): view, normalized box, log-odds, 3D position (camera-1 frame).
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
assert ROOT.name == "MMML2026"
I8 = ROOT / "idea8_two_obj_routing"
sys.path[:0] = [str(I8), str(I8 / "cohort"), str(I8 / "recall")]
import analyze as A  # noqa: E402
import identity as ID  # noqa: E402
import analyze_recall as R  # noqa: E402

LOCK = json.loads((I8 / "lock.json").read_text())["recall"]


def load_evidence(paths):
    ev = {"router": {}, "f1": {}, "f1p": {}, "f2": {}, "ground": {}}
    for p in paths:
        p = Path(p)
        files = sorted(p.glob("chunk-*.pkl")) or ([p / "evidence.pkl"] if p.is_dir() else [p])
        for f in files:
            e = pickle.loads(f.read_bytes())
            for k in ev:
                ev[k].update(e.get(k, {}))
    return ev


def pick(cands, pos, views, variant="dp"):
    """Selected candidate per view: the one whose lift lies closest to the selector's position."""
    out = []
    for v in views:
        cv = [c for c in cands if c["view"] == v and c["lift"] is not None]
        if cv:
            c = min(cv, key=lambda c: np.linalg.norm(np.asarray(c["lift"][f"rep_{variant}"], float) - pos))
            out.append({"view": int(v), "box": [round(float(x), 4) for x in c["box"]], "logodds": round(float(c["logodds"]), 2),
                        "xyz": np.round(np.asarray(c["lift"][f"rep_{variant}"], float), 4).tolist(), "src": c["src"]})
    return out


def alternatives(cands, pos, variant="dp", k=2, d_rel=0.15):
    """Up to k other real candidates of the same role lying > d_rel*|pos| from the selection (look-alikes)."""
    far = [c for c in cands if c["lift"] is not None
           and np.linalg.norm(np.asarray(c["lift"][f"rep_{variant}"], float) - pos) > d_rel * max(np.linalg.norm(pos), 1e-6)]
    far.sort(key=lambda c: -c["logodds"])
    return [{"view": int(c["view"]), "box": [round(float(x), 4) for x in c["box"]], "logodds": round(float(c["logodds"]), 2),
             "xyz": np.round(np.asarray(c["lift"][f"rep_{variant}"], float), 4).tolist(), "src": c["src"]} for c in far[:k]]


def convert(items, ev, config, variant="dp"):
    if config == "recall":
        A.SELECTOR = ID.make_selector(LOCK["d_rel"], LOCK["occ_tol"])
        keep = lambda c: R.keep(c, set(LOCK["sources"]), LOCK["sam_masks"] == "all3")  # noqa: E731
    else:
        A.SELECTOR = A.select_object
        keep = lambda c: True  # noqa: E731
    out = {}
    for it in items:
        iid = it["id"]
        if iid not in ev["ground"]:
            continue
        g = dict(ev["ground"][iid])
        g["cands"] = {r: [c for c in cl if keep(c)] for r, cl in g["cands"].items()}
        parsed = ev["router"][f"{iid}#1"]["parsed"]
        seed = int(hashlib.sha256(iid.encode()).hexdigest()[:8], 16)
        sym = A.item_readout(it, g, parsed, variant, "pred", np.random.default_rng(seed))
        up, _ = A.fit_up(np.concatenate([g["clouds"][1][variant], g["clouds"][2][variant]], 0).astype(float),
                         np.random.default_rng(seed))  # same first RNG draw as item_readout
        roles = {}
        if A.route_ok(parsed):
            names = {"A": parsed.get("anchor"), "B": parsed.get("target"), "C": parsed.get("premise")}
            for r in ["A", "B"] + (["C"] if parsed["frame_type"] in ("cardinal", "observer") else []):
                pos, info = A.SELECTOR(g["cands"].get(r, []), variant, g)
                cl = g["cands"].get(r, [])
                roles[r] = {"phrase": names[r], "found": pos is not None,
                            "xyz": None if pos is None else np.round(pos, 4).tolist(),
                            "picks": [] if pos is None else pick(cl, pos, info["views"], variant),
                            "alts": [] if pos is None else alternatives(cl, pos, variant)}
        R21, t21 = np.asarray(g["pose"]["R21"], float), np.asarray(g["pose"]["t21"], float)
        out[iid] = {"parsed": parsed, "roles": roles, "up": np.round(up, 4).tolist(),
                    "R21": np.round(R21, 6).tolist(), "t21": np.round(t21, 4).tolist(),
                    "cam2_center": np.round(-R21.T @ t21, 4).tolist(), "cam2_forward": np.round(R21.T @ [0, 0, 1.0], 4).tolist(),
                    "static_camera": bool(g["pose"]["pose_diag"].get("static_camera_snapped")),
                    "symbolic": {k: sym.get(k) for k in ("abstain", "letter", "answer", "s1", "s4")},
                    "f1": ev["f1"].get(iid, {}).get("pred"), "f2": ev["f2"].get(iid, {}).get("pred")}
    return out


if __name__ == "__main__":
    items = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if l]
    res = convert(items, load_evidence(sys.argv[4:]), sys.argv[2])
    Path(sys.argv[3]).write_text(json.dumps(res, indent=1) + "\n")
    n = len(res)
    ok = sum(res[i["id"]]["symbolic"]["letter"] == i["gold_letter"] for i in items if i["id"] in res)
    ab = sum(res[k]["symbolic"]["abstain"] is not None for k in res)
    print(f"converted {n}/{len(items)}; symbolic correct {ok}/{n}; abstain {ab}")
