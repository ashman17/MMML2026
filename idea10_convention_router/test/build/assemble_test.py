"""Join test specs with the blind wordings -> test/questions.jsonl (router input) and test/gold.jsonl (labels, gold spec
in surface phrases, MC options); build deliberately mismatched (question, parse) pairs for G3 -> test/verify_pairs.jsonl
and test/verify_meta.jsonl (gold parse + one perturbed parse per executable question; seeded)."""
import json, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
T = HERE.parent
P1 = T.parent
sys.path[:0] = [str(P1), str(P1 / "dev")]
import router_v3 as R, framefit as FF, mismatch as MM  # noqa: E401
from assemble import to_surface  # dev helper (role -> surface phrase)

items = {json.loads(l)["id"]: json.loads(l) for l in (T / "items.jsonl").read_text().splitlines()}
abst = {json.loads(l)["id"]: json.loads(l) for l in (T / "abstain_specs.jsonl").read_text().splitlines()}
words = {json.loads(l)["id"]: json.loads(l) for l in (T / "wordings.jsonl").read_text().splitlines() if l.strip()}
review = json.loads((T / "wording_review.json").read_text()) if (T / "wording_review.json").exists() else {"excluded": []}
assert set(words) == set(items) | set(abst), (len(words), len(items), len(abst))
q, gold = [], []
for k, w in words.items():
    if k in review["excluded"]:
        continue
    assert not re.search(r"\b(premise|frame)\b", w["question"], re.I), k
    if k in items:
        it = items[k]
        names = {r: ("nightstand" if v == "night stand" else v) for r, v in it["names"].items()}
        spec, m = to_surface(it["spec_roles"], names, w["surface"])
        gold.append({"key": k, "label": it["spec_roles"]["frame"], "convention": it["convention"], "spec_surface": spec,
                     "role_surface": m, "item": k, "scene": it["source"]["scene"], "stratum": it["stratum"],
                     "options": it["options"], "gold": it["gold"], "gold_letter": it["gold_letter"], "spec_roles": it["spec_roles"]})
    else:
        a = abst[k]
        gold.append({"key": k, "label": a["label"], "convention": a["convention"], "spec_surface": None, "role_surface": {},
                     "item": a["item"], "scene": items[a["item"]]["source"]["scene"], "stratum": None, "options": None,
                     "gold": None, "gold_letter": None, "spec_roles": None})
    q.append({"key": k, "question": w["question"]})
(T / "questions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in q))
(T / "gold.jsonl").write_text("".join(json.dumps(x) + "\n" for x in gold))
rng = np.random.default_rng(1)
pairs, meta = [], []
for g in gold:
    if g["spec_surface"] is None:
        continue
    qt = next(x["question"] for x in q if x["key"] == g["key"])
    cands = [("gold", g["spec_surface"], True)]
    pt = MM.perturb(g["spec_surface"], rng, sorted(set(g["role_surface"].values())))
    if pt:
        cands.append((f"perturb:{pt[0]}", pt[1], False))
    for kind, s, ok in cands:
        key = f"{g['key']}|{kind}"
        pairs.append({"key": key, "prompt": FF.verify_prompt(qt, {"spec": s})})
        meta.append({"key": key, "item": g["key"], "kind": kind, "correct": ok, "spec": s, "convention": g["convention"]})
(T / "verify_pairs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
(T / "verify_meta.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta))
print(len(q), "questions;", len(pairs), "gate pairs")
