"""Join dev specs with the writer wordings -> dev/questions.jsonl (router input: key, question) and dev/gold.jsonl
(key, label, gold spec in SURFACE phrases, role->surface map, convention, options, gold answer). Checks every row."""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def to_surface(spec, names, surface):
    s = json.loads(json.dumps(spec))
    m = {r: surface.get(names[r], names[r]) for r in ("A", "B", "C") if names.get(r)}
    def sub(x):
        return m.get(x, x) if isinstance(x, str) else x
    for k in ("target", "anchor"):
        s[k] = sub(s.get(k))
    for blk in ("north",):
        if s.get(blk):
            for k in ("subject", "reference"):
                if k in s[blk]:
                    s[blk][k] = sub(s[blk][k])
    if s.get("observer"):
        s["observer"]["at"] = sub(s["observer"]["at"])
        if "object" in s["observer"]["facing"]:
            s["observer"]["facing"]["object"] = sub(s["observer"]["facing"]["object"])
    return s, m


def main():
    sel = {json.loads(l)["id"]: json.loads(l) for l in (HERE / "selected.jsonl").read_text().splitlines()}
    words = {}
    for b in (1, 2):
        for l in (HERE / f"wordings_batch_{b}.jsonl").read_text().splitlines():
            if l.strip():
                w = json.loads(l)
                assert w["id"] not in words
                words[w["id"]] = w
    assert set(words) == set(sel), (len(words), len(sel))
    q, gold = [], []
    for vid, r in sel.items():
        w = words[vid]
        assert not re.search(r"\b(premise|frame)\b", w["question"], re.I), vid
        spec, m = (to_surface(r["spec"], r["names"], w["surface"]) if r["spec"] else (None, {}))
        q.append({"key": vid, "question": w["question"]})
        gold.append({"key": vid, "label": r["label"], "convention": r["convention"], "spec_surface": spec, "role_surface": m,
                     "names": r["names"], "item": r["item"], "cohort": r["cohort"], "scene": r["scene"], "stratum": r["stratum"],
                     "options": r["options"], "gold": r["gold"], "has_gold": r["has_gold"], "spec_roles": r["spec"]})
    (HERE / "questions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in q))
    (HERE / "gold.jsonl").write_text("".join(json.dumps(x) + "\n" for x in gold))
    print(len(q), "questions")


if __name__ == "__main__":
    main()
