"""Compare blind-answerer letters with gold (letters are in wording display order)."""
import json, sys
from collections import Counter
q, full, ans = sys.argv[1:4]
gold = {json.loads(l)["qid"]: json.loads(l) for l in open(q)}
disp = {}
for f in full.split(","):
    disp.update({json.loads(l)["wid"]: json.loads(l)["display_order_canonical"] for l in open(f)})
rows, c = [], Counter()
for l in open(ans):
    a = json.loads(l); it = gold[a["aid"]]
    lab = disp[a["aid"]]["ABCD".index(a["answer"])] if a["answer"] in "ABCD" else None
    ok = lab == it["gold"]
    c[(it["subtype"], ok)] += 1
    rows.append({"qid": a["aid"], "subtype": it["subtype"], "gold": it["gold"], "answerer": lab, "agree": ok, "ambiguous": a.get("ambiguous"), "note": a.get("note", "")})
print("agree", sum(r["agree"] for r in rows), "/", len(rows))
for r in rows:
    if not r["agree"] or r["ambiguous"]:
        print(r)
json.dump(rows, open(ans.replace("_out.jsonl", "_scored.json"), "w"), indent=1)
