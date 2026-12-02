"""Fresh test scenes for idea10 P1 (PLAN Addendum D1). Hypersim scenes that are
  - in the public release, 1024x768, centred pinhole (M_cam_from_uv has no lens-shift terms: |M02|,|M12| < 1e-6),
  - absent from every earlier idea folder (idea10_proxy_bench/data/exclusions.json, greedy scan),
  - NOT in idea10_proxy_bench's 150-scene Hypersim pool (so P0 never uses them, dev or test),
  - on the P0-dev side of P0's split: sha256("idea10-split|"+scene) mod 100 < 25.
Order: sha256("idea10-p1-test|"+scene). Writes test/build/scenes.json. Reads only P0's exclusion list and pool ids."""
import hashlib, json
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
META = ROOT / "idea8_two_obj_routing/data/hypersim_meta"
m = pd.read_csv(META / "metadata_camera_parameters.csv")
s = pd.read_csv(META / "metadata_images_split_scene_v1.csv")
pub = set(s[s.included_in_public_release].scene_name)
excl = set(json.loads((ROOT / "idea10_proxy_bench/data/exclusions.json").read_text())["hypersim"])
pool = set(json.loads((ROOT / "idea10_proxy_bench/data/hypersim_pool.json").read_text())["scenes"])
ok = m[(m.settings_output_img_width == 1024) & (m.settings_output_img_height == 768)
       & (m.M_cam_from_uv_02.abs() < 1e-6) & (m.M_cam_from_uv_12.abs() < 1e-6)]
elig = sorted(set(ok.scene_name) & pub - excl)
dev_side = lambda sc: int(hashlib.sha256(("idea10-split|" + sc).encode()).hexdigest(), 16) % 100 < 25
key = lambda sc: hashlib.sha256(("idea10-p1-test|" + sc).encode()).hexdigest()
tier1 = sorted([sc for sc in elig if sc not in pool and dev_side(sc)], key=key)
tier2 = sorted([sc for sc in elig if sc in pool and dev_side(sc)], key=key)   # Addendum T2: P0-pool, P0-dev side
fresh = tier1 + tier2
M = {r.scene_name: [[r[f"M_cam_from_uv_{i}{j}"] for j in range(3)] for i in range(3)] for _, r in ok.iterrows() if r.scene_name in fresh}
out = {"rule": __doc__, "n_eligible": len(elig), "n_eligible_in_P0_pool": len(set(elig) & pool),
       "n_eligible_dev_side_not_in_pool": len(tier1), "n_tier2_pool_dev_side": len(tier2),
       "tier1": tier1, "tier2": tier2, "scenes": fresh, "M_cam_from_uv": M}
(HERE / "scenes.json").write_text(json.dumps(out, indent=1))
print(out["n_eligible"], out["n_eligible_in_P0_pool"], len(fresh), fresh[:5])
