"""Assemble final items after audits (PLAN.md): pick in queue order, balance gold letters, copy images, write split.

  python -I src/assemble.py dev
  python -I src/assemble.py test      # writes test/ once (refuses to overwrite a sealed test/)

Drops come from: audit/recompute_<split>.json (pass == False), audit/answerer_<split>_review.json ("drop" list), audit/ego_dist_<split>.json ("drop", Addendum A3),
audit/recog_<split>/review.json ("drop_objects" [[scene, oid], ...]), wording/edits_<split>.json ("drop" list).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
P0 = HERE.parent
sys.path.insert(0, str(HERE))
from images import fpath  # noqa: E402
from select_items import TARGET, TYPE_TARGET  # noqa: E402

LET = "ABCD"


def load_json(p, default):
    return json.loads(p.read_text()) if p.exists() else default


def main(split):
    out = P0 / split
    if split == "test" and (out / "items.jsonl").exists():
        raise SystemExit("test/ is sealed; refusing to overwrite")
    def jl(p):
        return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []

    D, W, A = P0 / "data", P0 / "wording", P0 / "audit"
    # Addendum A4: the append-only extension queue follows the original queue
    queue = jl(D / f"queue_{split}.jsonl") + jl(D / f"queue_{split}_ext.jsonl")
    specs = {x["wid"]: x for x in jl(W / f"specs_{split}.full.jsonl") + jl(W / f"specs_{split}_ext.full.jsonl")}
    words = {x["wid"]: x for x in jl(W / f"wordings_{split}_final.jsonl")}
    rec = {r["qid"]: r for f in ("", "_ext") for r in load_json(A / f"recompute_{split}{f}.json", {"rows": []})["rows"]}
    ans_drop = set(load_json(A / f"answerer_{split}_review.json", {"drop": []})["drop"])
    recog = {tuple(x) for f in ("", "_ext") for x in load_json(A / f"recog_{split}{f}" / "review.json", {"drop_objects": []})["drop_objects"]}
    ego_drop = {q for f in ("", "_ext") for q in load_json(A / f"ego_dist_{split}{f}.json", {"drop": []})["drop"]}  # Addendum A3
    word_drop = set(load_json(W / f"edits_{split}.json", {"drop": []})["drop"])
    reasons, picked, got = Counter(), [], Counter()

    def fails(it):
        q = it["qid"]
        if q not in rec or not rec[q]["pass"]:
            return "recompute"
        if q in ego_drop:
            return "ego_distance_reading"
        if q in ans_drop:
            return "blind_answerer"
        if any((it["scene"], o) in recog for o in it["roles"].values()):
            return "recognizability"
        if q in word_drop or q not in words:
            return "wording"
        return None

    for it in queue:
        if got[it["subtype"]] >= TARGET[split][it["subtype"]]:
            continue
        r = fails(it)
        if r:
            reasons[r] += 1
            continue
        got[it["subtype"]] += 1
        picked.append(it)
    # Addendum A2: fill a type's total from same-type reserve items (queue order) when a scarce subtype ran out
    type_got = Counter(it["type"] for it in picked)
    filled = Counter()
    ids = {it["qid"] for it in picked}
    # Addendum A5: cross-view reserve items first (queue order within each stratum)
    for it in sorted(queue, key=lambda it: (it["stratum"] == "covis", queue.index(it))):
        t = it["type"]
        if type_got[t] >= TYPE_TARGET[split][t] or it["qid"] in ids or fails(it):
            continue
        type_got[t] += 1
        filled[it["subtype"]] += 1
        picked.append(it)
        ids.add(it["qid"])
    # Addendum A5: enforce the pre-registered >= 50% cross-view share within obj-obj by dropping the
    # latest-queued co-visible obj-obj items (never by relaxing a rule or adding unaudited items)
    qpos = {it["qid"]: n for n, it in enumerate(queue)}
    oo = [it for it in picked if it["type"] == "obj_obj"]
    n_cross = sum(it["stratum"] == "cross" for it in oo)
    covis = sorted([it for it in oo if it["stratum"] == "covis"], key=lambda it: qpos[it["qid"]])
    trimmed = covis[n_cross:] if len(covis) > n_cross else []
    tset = {it["qid"] for it in trimmed}
    picked = [it for it in picked if it["qid"] not in tset]
    # balanced gold letters per (type): cyclic over a hashed permutation
    by_type = defaultdict(list)
    for it in picked:
        by_type[it["type"]].append(it)
    pos = {}
    for t, L in by_type.items():
        L = sorted(L, key=lambda it: hashlib.sha256(f"idea10-letter|{it['qid']}".encode()).hexdigest())
        for n, it in enumerate(L):
            pos[it["qid"]] = n % 4
    if out.exists() and split == "dev":
        shutil.rmtree(out / "images", ignore_errors=True)
    (out / "images").mkdir(parents=True, exist_ok=True)
    items = []
    for n, it in enumerate(sorted(picked, key=lambda it: (it["type"], it["subtype"], it["qid"]))):
        iid = f"p0{split[0]}-{n:04d}"
        sp, w = specs[it["qid"]], words[it["qid"]]
        text_of = dict(zip(sp["display_order_canonical"], w["options"]))
        others = sorted([o for o in it["options"] if o != it["gold"]],
                        key=lambda o: hashlib.sha256(f"idea10-opt|{it['qid']}|{o}".encode()).hexdigest())
        canon = others[:pos[it["qid"]]] + [it["gold"]] + others[pos[it["qid"]]:]
        opts = {LET[i]: text_of[c] for i, c in enumerate(canon)}
        d = out / "images" / iid
        d.mkdir(parents=True, exist_ok=True)
        imgs = []
        for k, key in enumerate(it["frame_keys"], 1):
            dst = d / f"img{k}.jpg"
            shutil.copy(fpath(it["scene"], key), dst)
            imgs.append(f"images/{iid}/img{k}.jpg")
        items.append({
            "id": iid, "split": split, "type": it["type"], "subtype": it["subtype"], "source": it["source"], "scene": it["scene"],
            "stratum": it["stratum"], "n_images": len(imgs), "images": imgs,
            "image_sha256": [hashlib.sha256((out / p).read_bytes()).hexdigest() for p in imgs],
            "question": w["stem"], "options": opts,
            "prompt_question": w["stem"] + "\nOptions: " + ", ".join(f"{k}: {v}" for k, v in opts.items()),
            "gold_letter": LET[canon.index(it["gold"])], "gold": it["gold"], "options_canonical": dict(zip(LET, canon)),
            "gold_computation": {"rule": it["comp"].get("rule"), "margin": it["margin"], **{k: v for k, v in it["comp"].items() if k != "rule"}},
            "spec": {k: v for k, v in sp.items() if k not in ("display_order_canonical",)},
            "objects": {r: {"name": it["names"][r], "dataset_label": it["labels"][r], "object_id": o, "seen_in_image": it["role_image"][r],
                            "px_per_image": it["px"][r]} for r, o in it["roles"].items()},
            "params": it["params"], "frame_keys": it["frame_keys"], "queue_qid": it["qid"],
            "audit": {"recompute": rec[it["qid"]]},
        })
    (out / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    rep = {"split": split, "n": len(items), "dropped_before_target": dict(reasons), "a2_type_fill": dict(filled), "a5_trimmed_covis_objobj": sorted(tset),
           "by_type": dict(Counter(x["type"] for x in items)), "by_subtype": dict(Counter(x["subtype"] for x in items)),
           "shortfall": {st: f"{got[st]}/{TARGET[split][st]}" for st in TARGET[split] if got[st] < TARGET[split][st]},
           "by_source": dict(Counter(x["source"] for x in items)),
           "gold_letters_by_type": {t: dict(Counter(x["gold_letter"] for x in items if x["type"] == t)) for t in sorted(by_type)},
           "object_items_cross": sum(1 for x in items if x["stratum"] == "cross"),
           "object_items": sum(1 for x in items if x["stratum"] in ("cross", "covis")),
           "scenes": sorted({x["scene"] for x in items})}
    (out / "build_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "scenes"}, indent=1), "scenes:", len(rep["scenes"]))


if __name__ == "__main__":
    main(sys.argv[1])
