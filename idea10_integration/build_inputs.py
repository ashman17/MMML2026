"""Answer-free payloads for the Modal jobs (idea10 P6). Nothing written here contains gold, options_canonical or
gold_computation.

  python build_inputs.py vlm     SPLIT                  -> payloads/SPLIT_vlm/{rows.jsonl, <id>/<k>.png}
  python build_inputs.py route   SPLIT                  -> payloads/SPLIT_route.jsonl            (question text only)
  python build_inputs.py extract SPLIT ROUTE_RUN        -> payloads/SPLIT_extract.pkl
  python build_inputs.py verify  SPLIT ROUTE_RUN        -> payloads/SPLIT_verify.jsonl
  python build_inputs.py orient  SPLIT ROUTE_RUN EXTRACT_RUN -> payloads/SPLIT_orient.jsonl
"""
from __future__ import annotations

import base64
import io
import json
import pickle
import sys
from pathlib import Path

import common as C

PAY = C.HERE / "payloads"
ROUTERS = ("v3", "l8")


def vlm(split):
    d = PAY / f"{split}_vlm"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for iid, b in C.vlm_bundle(split).items():
        paths = []
        for k, png in enumerate(b["images"]):
            rel = f"{iid}/{k}.png"
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            (d / rel).write_bytes(png)
            paths.append(rel)
        rows.append({"item_id": iid, "images": paths, "q": b["q"], "n_images": len(paths)})
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "rows ->", d)


def route(split):
    rows = C.route_rows(split)
    (PAY / f"{split}_route.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "questions")


def parsed_specs(route_run: str) -> dict:
    """{item: {router: {"spec": spec|None, "frame": ..., "why": ...}}} from the raw router replies."""
    import router_v3 as R3
    sys.path.insert(0, str(C.P2))
    import schema as S2
    rt = json.loads((C.HERE / route_run / "route.json").read_text())["router"]
    out = {}
    for r in ROUTERS:
        for k, v in rt.get(r, {}).items():
            if r == "v3":
                p = R3.parse_reply(v["raw"])
                ent = {"spec": p.get("spec"), "frame": p.get("frame"), "why": p.get("guard"), "parse_ok": p.get("parse_ok")}
            else:
                p, ok = S2.parse_json_reply(v["raw"])
                spec = R3.from_p2(p) if p["frame"] not in S2.ABSTAIN else None
                ent = {"spec": spec, "frame": p["frame"], "why": None if spec else "abstain_or_guard", "parse_ok": ok,
                       "p2_parse": p}
            out.setdefault(k, {})[r] = ent
    return out


def eligible(split: str, route_run: str) -> dict:
    """Items the explicit route can answer: 2 images, all four options directional, >= 1 router gives a spec."""
    import frames_v3 as F
    specs = parsed_specs(route_run)
    out = {}
    for it in C.load_items(split):
        if it["n_images"] != 2 or C.directional_options(it["options"]) is None:
            continue
        s = {r: e["spec"] for r, e in specs.get(it["id"], {}).items() if e["spec"] is not None}
        if s:
            out[it["id"]] = s
    return out


def extract(split, route_run):
    import frames_v3 as F
    d = C.split_dir(split)
    items = {it["id"]: it for it in C.load_items(split)}
    el = eligible(split, route_run)
    out = []
    for iid, specs in el.items():
        phrases = set()
        for s in specs.values():
            phrases |= set(F.required_objects(s) + F.required_facings(s))
        it = items[iid]
        out.append({"id": iid, "img1": (d / it["images"][0]).read_bytes(), "img2": (d / it["images"][1]).read_bytes(),
                    "phrases": {p: p for p in sorted(phrases)}, "oracle_masks": {}})
    (PAY / f"{split}_extract.pkl").write_bytes(pickle.dumps({"items": out}))
    print(len(out), "items;", sum(len(o["phrases"]) for o in out), "phrases")


def verify(split, route_run):
    import framefit as FF
    import router_v3 as R3
    items = {it["id"]: it for it in C.load_items(split)}
    el = eligible(split, route_run)
    pairs, seen = [], set()
    for iid, specs in el.items():
        for r, s in specs.items():
            key = f"{iid}|{R3.render(s)}"
            if key in seen:
                continue
            seen.add(key)
            pairs.append({"key": key, "prompt": FF.verify_prompt(items[iid]["question"], {"spec": s})})
    (PAY / f"{split}_verify.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    print(len(pairs), "pairs")


def orient(split, route_run, ext_run):
    """Crops of the selected candidate for every facing phrase (= P1 test/run_test.orient_payload)."""
    import numpy as np
    from PIL import Image
    import frames_v3 as F
    import pipeline_v3 as PL
    from orientation_payload import crop
    d = C.split_dir(split)
    items = {it["id"]: it for it in C.load_items(split)}
    ev = pickle.loads((C.HERE / ext_run / "evidence.pkl").read_bytes())["ground"]
    rows, seen = [], set()
    for iid, specs in eligible(split, route_run).items():
        if iid not in ev:
            continue
        for s in specs.values():
            for ph in F.required_facings(s):
                if (iid, ph) in seen:
                    continue
                seen.add((iid, ph))
                cl = PL.locked_cands(ev[iid]["cands"].get(ph, []))
                pos, info = PL.SELECT(cl, "dp", ev[iid])
                if pos is None:
                    continue
                v = info["views"][0]
                c = min((c for c in cl if c["view"] == v and c["lift"] is not None),
                        key=lambda c: float(np.linalg.norm(np.asarray(c["lift"]["rep_dp"]) - pos)))
                img = Image.open(d / items[iid]["images"][v - 1]).convert("RGB")
                buf = io.BytesIO()
                crop(img, c["box"]).save(buf, "PNG")
                rows.append({"key": f"{iid}|{ph}", "png_b64": base64.b64encode(buf.getvalue()).decode(), "obj": ph, "view": v})
    (PAY / f"{split}_orient.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "crops")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"vlm": vlm, "route": route, "extract": extract, "verify": verify, "orient": orient}[cmd](*args)
