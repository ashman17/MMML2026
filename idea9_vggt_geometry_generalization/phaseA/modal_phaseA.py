"""Phase A: where does VGGT's focal overestimate come from?  VGGT-only, one L40S container.

A1  Hypersim (79 spent dev pairs, 1024x768 JPG): orig | crop_sq | down:128 | crop_sq+down:128 | crop_sq+down:256 | crop_sq+down:64
A2  MOVi 256x256 test shards 0-2 (24 scenes, frames 8/16; disjoint from every Idea 7/8 cohort): orig(256) | down:128 | down:64
A3  RealEstate10K test chunk 000000 (cached on the Idea 6 volume), up to 50 scenes x 2 pairs:
    orig (640x360 padded) | crop_sq | crop_sq+down:128

Every condition is preprocessed exactly like Idea 7/8 (pad to square with black, bicubic resize to 518) and VGGT's
predicted fx, fy on the 518 grid are returned.  Ground truth is computed offline in analyze_phaseA.py.
Usage: conda run -n 11777-project python -B phaseA/modal_phaseA.py [--smoke]
"""
import io
import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
IDEA9 = HERE.parent
ROOT = IDEA9.parent
sys.path.insert(0, str(ROOT))
from idea7_ref_frame_grounder.modal_movi_grounder import cache_vol, image  # read-only import

app = modal.App("mmml-idea9-phaseA-focal")
RE10K = "/cache/hf_cache/hub/datasets--Hualingchu--RealEstate10K_test/snapshots/fc860a2364f266a72e8313c84c80da282c31fbfd/test/000000.torch"


def transform(im, cond):
    """Apply 'a+b+...' ops; return image and pixel scale relative to the source pixels."""
    from PIL import Image
    scale = 1.0
    for op in cond.split("+"):
        w, h = im.size
        if op == "orig":
            continue
        if op == "crop_sq":
            s = min(w, h)
            l, t = (w - s) // 2, (h - s) // 2
            im = im.crop((l, t, l + s, t + s))
        elif op.startswith("down:"):
            n = int(op.split(":")[1])
            f = n / max(w, h)
            nw, nh = max(1, round(w * f)), max(1, round(h * f))
            im = im.resize((nw, nh), Image.Resampling.BOX)
            scale *= nw / w
        else:
            raise ValueError(op)
    return im, scale


@app.function(image=image, gpu="L40S", cpu=2, memory=16384, timeout=1800, retries=0, max_containers=1,
              scaledown_window=15, volumes={"/cache": cache_vol})
def run(jobs, re10k_cfg):
    import numpy as np
    import torch
    from PIL import Image
    from safetensors.torch import load_file
    from idea7_ref_frame_grounder.modal_movi_grounder import VGGT_REV, VGGT_SIZE

    sys.path.insert(0, "/opt/vggt")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    t0 = time.monotonic()
    model = VGGT().eval()
    model.load_state_dict(load_file(f"/cache/hf_cache/hub/models--facebook--VGGT-1B/snapshots/{VGGT_REV}/model.safetensors"))
    model.to("cuda")
    t_load = time.monotonic() - t0

    def pad518(im):
        w, h = im.size
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), (0, 0, 0))
        canvas.paste(im, ((side - w) // 2, (side - h) // 2))
        return np.asarray(canvas.resize((VGGT_SIZE, VGGT_SIZE), Image.Resampling.BICUBIC))

    def predict(ims):
        arr = np.stack([pad518(im) for im in ims])
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to("cuda").float() / 255
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
        _, K = pose_encoding_to_extri_intri(out["pose_enc"].float(), (VGGT_SIZE, VGGT_SIZE))
        K = K[0].float().cpu().numpy()
        return K[:, 0, 0].tolist(), K[:, 1, 1].tolist()

    results = []
    for job in jobs:
        srcs = [Image.open(io.BytesIO(b)).convert("RGB") for b in job["imgs"]]
        for cond in job["conds"]:
            ims, scales = zip(*[transform(s, cond) for s in srcs])
            fx, fy = predict(list(ims))
            results.append(dict(id=job["id"], domain=job["domain"], cond=cond, fx=fx, fy=fy,
                                size=[list(im.size) for im in ims], scale=list(scales),
                                src_size=[list(s.size) for s in srcs]))

    # A3 RealEstate10K, decoded inside the container from the cached test chunk
    re_meta = []
    if re10k_cfg["n_scenes"]:
        chunk = torch.load(RE10K, map_location="cpu", weights_only=False)
        used = 0
        for sc in chunk:
            cams = sc["cameras"].float().numpy()
            if len(cams) < 60:
                continue
            w2c = cams[:, 6:18].reshape(-1, 3, 4)
            fwd = w2c[:, 2, :3]
            pairs = []
            for start in (0, len(cams) // 2):
                for j in range(start + 5, len(cams)):
                    ang = float(np.degrees(np.arccos(np.clip(fwd[start] @ fwd[j], -1, 1))))
                    if 5.0 <= ang <= 40.0 and j - start >= 10:
                        pairs.append((start, j, ang))
                        break
            if len(pairs) < 2:
                continue
            for p_i, (a, b, ang) in enumerate(pairs):
                srcs = [Image.open(io.BytesIO(sc["images"][k].numpy().tobytes())).convert("RGB") for k in (a, b)]
                gt = [cams[k, :4].tolist() for k in (a, b)]
                pid = f"re10k-{sc['key']}-{p_i}"
                for cond in re10k_cfg["conds"]:
                    ims, scales = zip(*[transform(s, cond) for s in srcs])
                    fx, fy = predict(list(ims))
                    results.append(dict(id=pid, domain="re10k", cond=cond, fx=fx, fy=fy,
                                        size=[list(im.size) for im in ims], scale=list(scales),
                                        src_size=[list(s.size) for s in srcs]))
                re_meta.append(dict(id=pid, key=sc["key"], frames=[int(a), int(b)], rot_deg=ang, intr_norm=gt))
            used += 1
            if used >= re10k_cfg["n_scenes"]:
                break
    return dict(results=results, re10k=re_meta, load_seconds=t_load, worker_seconds=time.monotonic() - t0)


def build_jobs(smoke):
    import csv
    import hashlib
    jobs = []
    tr = ROOT / "idea8_two_obj_routing"
    items = []
    for c in ("cohort", "cohort_v2"):
        items += [(c, json.loads(l)) for l in (tr / c / "items.jsonl").read_text().splitlines()]
    h_conds = ["orig", "crop_sq", "down:128", "crop_sq+down:128", "crop_sq+down:256", "crop_sq+down:64"]
    for c, it in items:
        imgs = [(tr / c / v["image"]).read_bytes() for v in it["views"]]
        assert [hashlib.sha256(b).hexdigest() for b in imgs] == [v["sha256"] for v in it["views"]]
        jobs.append(dict(id=it["id"], domain="hypersim", scene=it["source"]["scene"], imgs=imgs, conds=h_conds))
    m_conds = ["orig", "down:128", "down:64"]
    for d in sorted((HERE / "movi256").glob("[de]-*")):
        imgs = [(d / f"video-{k}.png").read_bytes() for k in (8, 16)]
        jobs.append(dict(id=d.name, domain="movi256", imgs=imgs, conds=m_conds))
    re_cfg = dict(n_scenes=50, conds=["orig", "crop_sq", "crop_sq+down:128"])
    if smoke:
        jobs = [j for j in jobs if j["domain"] == "hypersim"][:2] + [j for j in jobs if j["domain"] == "movi256"][:2]
        re_cfg["n_scenes"] = 1
    return jobs, re_cfg


def main():
    smoke = "--smoke" in sys.argv
    jobs, re_cfg = build_jobs(smoke)
    print(f"{len(jobs)} jobs, {sum(len(j['conds']) for j in jobs)} pair-runs + re10k {re_cfg}", flush=True)
    with modal.enable_output(), app.run():
        t = time.monotonic()
        out = run.remote([{k: v for k, v in j.items() if k != "scene"} for j in jobs], re_cfg)
        out["request_seconds"] = time.monotonic() - t
        out["app_id"] = app.app_id
    out["hypersim_scene"] = {j["id"]: j["scene"] for j in jobs if j["domain"] == "hypersim"}
    tag = "smoke" if smoke else "full"
    (HERE / f"phaseA_{tag}.json").write_text(json.dumps(out))
    print(json.dumps({k: out[k] for k in ("load_seconds", "worker_seconds", "request_seconds", "app_id")}, indent=1))
    print("results", len(out["results"]), "re10k pairs", len(out["re10k"]))


if __name__ == "__main__":
    main()
