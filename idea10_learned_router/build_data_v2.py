"""Round 2 data assembly (round-1 build_data.py stays locked and unchanged).

  python build_data_v2.py train <gencf_dir>          -> data/train_cf.jsonl, data/train_v2.jsonl (= train + train_cf)
  python build_data_v2.py eval v2_dev|v2_test <wordings.jsonl> -> data/<split>.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import build_data as BD
import prompts as P

HERE = Path(__file__).resolve().parent


def build_train_cf(gen_dir: str):
    specs = {s["id"]: s for s in BD.jl(HERE / "specs/train_cf_specs.jsonl")}
    rows, rejects, seen = [], [], set()
    for f in sorted(Path(gen_dir).glob("out_cf??.jsonl")):
        for w in BD.jl(f):
            s = specs.get(w.get("id"))
            key = (w.get("id"), w.get("k"))
            if s is None or key in seen or not w.get("question"):
                rejects.append(dict(w, why="unknown id / duplicate / empty")); continue
            seen.add(key)
            g = dict(s["gold"]); ph = {k.lower(): v for k, v in (w.get("phrases") or {}).items()}; bad = None
            for slot in BD.ROLE_SLOTS:
                if g[slot]:
                    used = ph.get(g[slot].lower(), g[slot])
                    if s["style"] != "lowercase-with-small-typos" and not BD.mentions(w["question"], used):
                        bad = f"{slot} phrase '{used}' not in question"
                    g[slot] = used
            if bad:
                rejects.append(dict(w, why=bad)); continue
            rows.append(dict(id=f"{w['id']}#{w['k']}", text=P.build("L", w["question"]), answer=P.target_json(g),
                             question=w["question"], gold=g, style=s["style"], abstain_kind=s["abstain"], cue_free=True))
    (HERE / "data/train_cf.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (HERE / "data/train_cf_rejects.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rejects))
    base = (HERE / "data/train.jsonl").read_text()
    (HERE / "data/train_v2.jsonl").write_text(base + "".join(json.dumps(r) + "\n" for r in rows))
    print("train_cf rows", len(rows), "rejects", len(rejects), "train_v2 total", len(base.splitlines()) + len(rows))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        build_train_cf(sys.argv[2])
    else:
        BD.build_eval(sys.argv[2], sys.argv[3])
