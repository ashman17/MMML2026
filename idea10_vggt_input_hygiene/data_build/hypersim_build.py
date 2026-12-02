"""P4 secondary domain: the 79 Hypersim pairs already on disk (idea8 cohort + cohort_v2; also used by Idea 9 Phase A).

Only the two images, the GT relative pose (gt_evidence R_21, t_21: X2 = R_21 X1 + t_21, OpenCV) and the scene's
projection matrix are read; question text is ignored. Hypersim is descriptive only (synthetic, 4:3, 2 views, and
already seen in Phase A): it never enters rule selection or a gate.
  python -I idea10_vggt_input_hygiene/data_build/hypersim_build.py
"""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
P4 = HERE.parent
ROOT = P4.parent
TR = ROOT / "idea8_two_obj_routing"
cam = {r["scene_name"]: r for r in csv.DictReader(open(TR / "data" / "hypersim_meta" / "metadata_camera_parameters.csv"))}
pairs = []
for c in ("cohort", "cohort_v2"):
    for l in (TR / c / "items.jsonl").read_text().splitlines():
        it = json.loads(l)
        sc = it["source"]["scene"]
        W, H = it["views"][0]["size"]
        m = cam[sc]
        fx, fy = float(m["M_proj_00"]) * W / 2, float(m["M_proj_11"]) * H / 2
        imgs = [f"idea8_two_obj_routing/{c}/{v['image']}" for v in it["views"]]
        for p, v in zip(imgs, it["views"]):
            assert hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == v["sha256"]
        pairs.append(dict(id=f"hs-{it['id']}", domain="hypersim", scene=sc, root=".", images=imgs, size=[W, H],
                          K=[[fx, 0, (W - 1) / 2], [0, fy, (H - 1) / 2], [0, 0, 1]],
                          R_21=it["gt_evidence"]["R_21"], t_21=it["gt_evidence"]["t_21"],
                          split="dev" if int(hashlib.sha256(f"idea10-p4-split|hs-{sc}".encode()).hexdigest(), 16) % 3 == 0 else "test"))
(P4 / "data" / "hypersim").mkdir(parents=True, exist_ok=True)
(P4 / "data" / "hypersim" / "pairs.json").write_text(json.dumps(dict(note=__doc__, pairs=pairs), indent=1))
print(len(pairs), "pairs", len({p["scene"] for p in pairs}), "scenes",
      {s: sum(p["split"] == s for p in pairs) for s in ("dev", "test")})
