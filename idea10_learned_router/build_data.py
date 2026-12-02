"""Assemble model-ready rows from specs + wordings.

  python build_data.py train   <gen_dir>    -> data/train.jsonl  (+ data/train_rejects.jsonl)
  python build_data.py eval    dev|test <wordings.jsonl>  -> data/<split>.jsonl
  python build_data.py legacy                -> data/legacy_r.jsonl (idea8 router_eval_r, canonical wording)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import prompts as P
import schema as S
from build_specs import load_items

HERE = Path(__file__).resolve().parent
CONTESTED = {"n_object_facing", "n_intrinsic", "n_compound"}  # P1 parses these; P2 calls them unsupported
ROLE_SLOTS = ("target", "anchor", "pivot", "pivot_ref")


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def mentions(q: str, phrase: str) -> bool:
    q, phrase = q.lower(), phrase.lower()
    return phrase in q or all(w in q for w in re.findall(r"[a-z']+", phrase) if len(w) > 3)


def build_train(gen_dir: str, pattern: str = "out_b??.jsonl"):
    specs = {s["id"]: s for s in jl(HERE / "specs/train_specs.jsonl")}
    rows, rejects = [], []
    seen = set()
    for f in sorted(Path(gen_dir).glob(pattern)):
        for w in jl(f):
            key = (w.get("id"), w.get("k"))
            s = specs.get(w.get("id"))
            if s is None or key in seen or not w.get("question"):
                rejects.append(dict(w, why="unknown id / duplicate / empty"))
                continue
            seen.add(key)
            g = dict(s["gold"])
            ph = {k.lower(): v for k, v in (w.get("phrases") or {}).items()}
            bad = None
            for slot in ROLE_SLOTS:
                if g[slot]:
                    used = ph.get(g[slot].lower(), g[slot])
                    if s["style"] != "lowercase-with-small-typos" and not mentions(w["question"], used):
                        bad = f"{slot} phrase '{used}' not in question"
                    g[slot] = used
            if bad:
                rejects.append(dict(w, why=bad))
                continue
            rows.append(dict(id=f"{w['id']}#{w['k']}", text=P.build("L", w["question"]), answer=P.target_json(g),
                             question=w["question"], gold=g, style=s["style"], abstain_kind=s["abstain"]))
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data/train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (HERE / "data/train_rejects.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rejects))
    print("train rows", len(rows), "rejects", len(rejects))


def build_eval(split: str, wpath: str):
    specs = {s["id"]: s for s in jl(HERE / f"specs/{split}_specs.jsonl")}
    geo = {i["uid"]: i for i in load_items()}
    words = {w["id"]: w for w in jl(wpath)}
    assert set(words) == set(specs), (len(words), len(specs), sorted(set(specs) ^ set(words))[:10])
    rows = []
    for sid, s in specs.items():
        w = words[sid]
        ph_by_name = {k.lower(): v for k, v in (w.get("phrases") or {}).items()}
        names = s["names"]  # object key -> canonical name
        obj_phrases = {k: sorted({n, ph_by_name.get(n, n).lower()}) for k, n in names.items()}
        role_phrases = {}
        if s["obj_keys"]:
            for slot in ROLE_SLOTS:
                k = s["obj_keys"].get(slot)
                if k:
                    role_phrases[slot] = obj_phrases[k]
        it = geo[s["item"]]
        rows.append(dict(id=sid, split=split, stratum=s["stratum"], kind=s["kind"], form=s["form"], style=s["style"],
                         scene=s["scene"], dataset=s["dataset"], item=s["item"], question=w["question"],
                         gold_parse=s["gold_parse"], role_phrases=role_phrases, obj_phrases=obj_phrases,
                         gold_answer=s["gold_answer"], margin=s["margin"], contested=s["kind"] in CONTESTED,
                         X=it["X"], up=it["up"], cam_fwd=it["cam_fwd"]))
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / f"data/{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(split, len(rows))


def build_legacy():
    d = HERE.parent / "idea8_two_obj_routing/router_eval_r"
    specs = {s["item"]: s for s in jl(d / "specs.jsonl")}
    rows = []
    for p in jl(d / "paraphrases.jsonl"):
        s = specs.get(p["item"])
        if s is None:  # underspecified item
            gold = S.empty()
            rp = {}
        else:
            ft = s["frame_type"]
            gold = {k: None for k in S.KEYS} | {"frame": ft, "target": s["target"], "anchor": s["anchor"], "ego_view": s["ego_view"]}
            if ft == "cardinal":
                gold |= {"pivot": s["premise"], "pivot_ref": s["anchor"], "pivot_dir": "north"}
            elif ft == "observer":
                gold |= {"pivot": s["premise"], "pivot_dir": "front"}
            sf = p.get("surface") or {}
            rp = {"target": [s["target"], sf.get("target") or s["target"]], "anchor": [s["anchor"], sf.get("anchor") or s["anchor"]]}
            if s.get("premise"):
                rp["pivot"] = [s["premise"], sf.get("premise") or s["premise"]]
                rp["pivot_ref"] = rp["anchor"]
        rows.append(dict(id=f"{p['item']}#{p['k']}", split="legacy_r", stratum="legacy", kind=gold["frame"], question=p["question"],
                         gold_parse=gold, role_phrases=rp, contested=False, gold_answer=None, scene=None))
    (HERE / "data/legacy_r.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("legacy_r", len(rows))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "train":
        build_train(sys.argv[2], *sys.argv[3:4])
    elif cmd == "eval":
        build_eval(sys.argv[2], sys.argv[3])
    elif cmd == "legacy":
        build_legacy()
