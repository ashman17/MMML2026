"""Freeze the held-out MOVi evaluation rows (432 answers x 2 wordings) for every arm.

  python -B idea9_learned_frame_reader/reader/build_movi_eval.py      (run from MMML2026/)

Sets (all MOVi test split, grounder v2 baseline predictions, verified to reproduce each run's reported v2 score):
eval_24 (17/24 pairs), fresh 48 (29/48), holdout 48 (23/48), Phase B 96 @128 (52/96).
Per record x frame two wordings: 'blind' (one seeded pick from eval_wordings/blind_v1.json; primary)
and 'template' (idea7 eval_24 question line). Stated thresholds are canonical (0.02 / 0.05).
d-swap images: another record of the same set whose gold label in that frame is the same (seeded).
Arm (c) needs the routed frame, so its text is built after the router run (reader/eval_arms.py).
"""
import glob
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path.cwd()
assert ROOT.name == "MMML2026"
HERE = ROOT / "idea9_learned_frame_reader/reader"
sys.path.insert(0, str(HERE))
import prompts as P  # noqa: E402

SEED = 20261201
SETS = {
    "eval_24": ("idea7_ref_frame_pilot/eval_24/pairs.jsonl", "idea7_ref_frame_pilot/eval_24",
                lambda: {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "idea7_ref_frame_reader/eval_24/results/eval24_v2_full_sam2vid_raft_ransac.jsonl")}),
    "fresh_48": ("idea7_displacement_audit/fresh/pairs.jsonl", "idea7_displacement_audit/fresh",
                 lambda: {p["id"]: p for b in sorted(glob.glob(str(ROOT / "idea7_displacement_audit/predictions/batch-*.json")))
                          for p in json.load(open(b))["variants"]["v2"]}),
    "holdout_48": ("idea8_vggt_motion_bias/holdout/pairs.jsonl", "idea8_vggt_motion_bias/holdout",
                   lambda: {k: v for b in sorted(glob.glob(str(ROOT / "idea8_vggt_motion_bias/runs/holdout/batch-*.json")))
                            for k, v in json.load(open(b))["predictions"].items()}),
    "phaseB_96": ("idea9_vggt_geometry_generalization/phaseB/cohort/pairs_128.jsonl", "idea9_vggt_geometry_generalization/phaseB/cohort",
                  lambda: {k: v for b in sorted(glob.glob(str(ROOT / "idea9_vggt_geometry_generalization/phaseB/runs/r128/batch-*.json")))
                           for k, v in json.load(open(b))["predictions"].items()}),
}
TEMPLATE = {"image": "From view 1 to view 2, which way did its center shift across the two images? "
                     "Answer with exactly one word: left, right, or still.",
            "scene": "From view 1 to view 2, which way did its center shift in the fixed scene? "
                     "Answer with exactly one word: left, right, or still."}


def main():
    blind = json.loads((ROOT / "idea9_learned_frame_reader/eval_wordings/blind_v1.json").read_text())
    out = HERE / "data" / "eval_movi"
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    rng = random.Random(SEED)
    rows = []
    for set_name, (pairs, img_root, loader) in SETS.items():
        recs = [json.loads(l) for l in open(ROOT / pairs)]
        preds = loader()
        assert {r["id"] for r in recs} <= set(preds), set_name
        imgs = {}
        for r in recs:
            imgs[r["id"]] = []
            for j, v in enumerate(r["views"], 1):
                srcp = ROOT / img_root / v["image"]
                assert hashlib.sha256(srcp.read_bytes()).hexdigest() == v["sha256"]
                dst = out / "images" / f"{set_name}-{r['id']}-{j}.png"
                shutil.copyfile(srcp, dst)
                imgs[r["id"]].append(f"images/{dst.name}")
        for r in recs:
            p = preds[r["id"]]
            du, dx = P.deltas(p["object"], p["camera"])
            for frame in ("image", "scene"):
                same = [o["id"] for o in recs if o["id"] != r["id"] and o["gold"][frame] == r["gold"][frame]]
                swap_id = rng.choice(same)
                bq = rng.choice(blind[frame]).format(t=r["target"]) + " " + rng.choice(blind["suffix"])
                for wording, q in (("blind", bq), ("template", TEMPLATE[frame])):
                    rows.append(dict(
                        id=f"{set_name}:{r['id']}:{frame}:{wording}", set=set_name, record=r["id"], frame=frame, wording=wording,
                        gold=r["gold"][frame], target=r["target"], question=q,
                        images=imgs[r["id"]], swap_images=imgs[swap_id], swap_record=swap_id,
                        text_images_only=P.build("images_only", r["target"], q, None, None),
                        text_evidence=P.build("evidence", r["target"], q, p["object"], p["camera"]),
                        obj=p["object"], cam=p["camera"],
                        meta=dict(record=r["id"], frame=frame, tau=[P.IMAGE_EPS, P.SCENE_EPS], modality="full",
                                  ev=dict(du=du, dx=dx, **P.camera_numbers(p["camera"]))),
                        symbolic_true_route=P.symbolic(p["object"], p["camera"], frame),
                        camera_moving=r.get("verification", {}).get("camera_moving"),
                        gold_pair=r["gold"]))
    (out / "rows.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    h = hashlib.sha256((out / "rows.jsonl").read_bytes()).hexdigest()
    blind_rows = [x for x in rows if x["wording"] == "blind"]
    ok = sum(x["symbolic_true_route"] == x["gold"] for x in blind_rows)
    print(f"{len(rows)} rows ({len(blind_rows)} per wording); symbolic (true route) {ok}/{len(blind_rows)}; sha256 {h}")


if __name__ == "__main__":
    main()
