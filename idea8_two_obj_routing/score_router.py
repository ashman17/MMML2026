"""Score a router run against specs + surface phrases (same G1 criteria and slots_match as the pilot).

  python score_router.py results/<router_run>/router.json router_eval      # dev (v1 question set)
  python score_router.py results/<router_run>/router.json router_eval_v2   # fresh test set
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from router import rule_route, slots_match  # noqa: E402


def wilson(k, n):
    p, z = k / n, 1.959964
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 3), round(c + h, 3)]


def main(run: Path, qdir: Path, verbose: bool):
    R = json.loads(run.read_text())["router"]
    qd = HERE / qdir
    paras = [json.loads(l) for l in (qd / "paraphrases.jsonl").read_text().splitlines() if l.strip()]
    spec_file = qd / "specs.jsonl" if (qd / "specs.jsonl").exists() else HERE / "router_eval/specs.jsonl"
    specs = {json.loads(l)["item"]: json.loads(l) for l in spec_file.read_text().splitlines()}
    excl = set(json.loads((qd / "scoring_notes.json").read_text()).get("excluded_from_scoring", {}))
    c = {"llm": Counter(), "rule": Counter()}
    fails = []
    for p in paras:
        if p["item"] in excl:
            continue
        key = f"{p['item']}#{p['k']}"
        if p["item"].startswith("under-"):
            gold, grp = {"frame_type": "unknown", "ego_view": None, "target": None, "anchor": None, "premise": None}, "under"
        else:
            s = specs[p["item"]]
            gold, grp = {"frame_type": s["frame_type"], "ego_view": s["ego_view"], **p["surface"]}, "spec"
        for name, pred in (("llm", R[key]["parsed"]), ("rule", rule_route(p["question"]))):
            m = slots_match(pred, gold)
            c[name][f"{grp}_n"] += 1
            c[name][f"{grp}_tuple"] += int(m["tuple"])
            c[name][f"{grp}_frame"] += int(m["frame_type"])
            if name == "llm" and not m["tuple"]:
                fails.append((key, [k for k, v in m.items() if not v and k != "tuple"], p["question"], {k: R[key]["parsed"].get(k) for k in ("frame_type", "ego_view", "target", "anchor", "premise", "guard")}))
    out = {}
    for name, x in c.items():
        out[name] = {"tuple": f"{x['spec_tuple']}/{x['spec_n']}", "tuple_wilson": wilson(x["spec_tuple"], x["spec_n"]),
                     "frame": f"{x['spec_frame']}/{x['spec_n']}", "under_flagged": f"{x['under_tuple']}/{x['under_n']}",
                     "tuple_rate": round(x["spec_tuple"] / x["spec_n"], 3), "frame_rate": round(x["spec_frame"] / x["spec_n"], 3),
                     "under_rate": round(x["under_tuple"] / x["under_n"], 3)}
    L = out["llm"]
    out["G1_pass"] = bool(L["tuple_rate"] >= 0.90 and L["tuple_wilson"][0] >= 0.80 and L["frame_rate"] >= 0.95 and L["under_rate"] >= 0.75)
    out["failure_slots"] = dict(Counter("+".join(f[1]) for f in fails))
    print(json.dumps(out, indent=1))
    if verbose:
        for f in fails:
            print(f)
    (run.parent / f"score_{qdir}.json").write_text(json.dumps({**out, "failures": fails}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), "-v" in sys.argv)
