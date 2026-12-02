"""(cohort_v3) Render GT-mask crops for objects in items.jsonl that have not been audited yet (pre-inference QA)."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
I8 = HERE.parents[1] / "idea8_two_obj_routing"
PILOT = I8 / "cohort"
round_no = int(sys.argv[1])
items = [json.loads(l) for l in (HERE / "items.jsonl").read_text().splitlines()]
qa = json.loads((PILOT / "qa_exclusions.json").read_text())
qa2p = I8 / "cohort_v2" / "qa_exclusions_v2.json"
qa3p = HERE / "qa_exclusions_v3.json"
qa3 = json.loads(qa3p.read_text()) if qa3p.exists() else {}
qa2 = json.loads(qa2p.read_text()) if qa2p.exists() else {}
done = {tuple(x) for x in qa.get("audited_objects", [])} | {tuple(x) for x in qa2.get("audited_objects", [])} | {tuple(x) for x in qa3.get("audited_objects", [])}
objs = {}
for it in items:
    for role, v in it["gt_evidence"]["object_view"].items():
        key = (it["source"]["scene"], it["source"]["instance_ids"][role])
        if key in done or key in objs:
            continue
        name = {"A": it["spec"]["anchor"], "B": it["spec"]["target"], "C": it["spec"]["premise"]}[role]
        objs[key] = (it["id"], role, v, name)
keys = sorted(objs)
T, per = 256, 20
for s in range(0, len(keys), per):
    sheet = Image.new("RGB", (T * 5, (T + 18) * 4), "white")
    d = ImageDraw.Draw(sheet)
    for j, k in enumerate(keys[s:s + per]):
        iid, role, v, name = objs[k]
        im = np.array(Image.open(HERE / f"images/{iid}/view{v}.jpg").convert("RGB"))
        m = np.array(Image.open(HERE / f"images/{iid}/mask_{role}.png")) > 0
        ys, xs = np.nonzero(m)
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        h = int(min(max(ys.max() - ys.min(), xs.max() - xs.min()) * 1.6 + 60, 760))
        edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        for dd in range(-2, 3):
            im[np.roll(edge, dd, 0)] = (255, 0, 255)
            im[np.roll(edge, dd, 1)] = (255, 0, 255)
        y0, x0 = max(0, cy - h // 2), max(0, cx - h // 2)
        crop = Image.fromarray(im[y0:y0 + h, x0:x0 + h]).resize((T, T))
        r, c = divmod(j, 5)
        sheet.paste(crop, (c * T, r * (T + 18) + 18))
        d.text((c * T + 3, r * (T + 18) + 3), f"{s + j}: {name} [{k[0]}#{k[1]}]", fill="black")
    sheet.save(HERE / f"audit/round{round_no}_objects_{s // per:02d}.png")
json.dump([{"n": n, "scene": k[0], "instance_id": int(k[1]), "name": objs[k][3], "item": objs[k][0]} for n, k in enumerate(keys)],
          open(HERE / f"audit/round{round_no}_index.json", "w"), indent=0)
print("new objects to audit:", len(keys))
