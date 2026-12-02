"""P4 VGGT preprocessing sweep on Modal (one L40S container), plus the CPU RE10K view-set selector.

  conda run -n 11777-project python -B idea10_vggt_input_hygiene/src/modal_sweep.py select_re10k
  conda run -n 11777-project python -B idea10_vggt_input_hygiene/src/modal_sweep.py sweep --split dev [--smoke]

`select_re10k` (CPU) reads RealEstate10K test chunks 000018+ from the Idea 6 volume (chunks 0-17 were used by
Idea 9 Phase A/C), picks one 5-view set per scene with the same rule as the ARKit builder, and returns frames + GT.
`sweep` runs every arm (3 geometries x 3 sizes x {2-view, N-view}) on frozen view sets shipped from local disk and
returns VGGT K / extrinsics plus per-patch samples for the static false-motion metric. All metrics are computed
offline in score_sweep.py.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
P4 = HERE.parent
ROOT = P4.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from idea7_ref_frame_grounder.modal_movi_grounder import cache_vol, image as base_image  # read-only import
import p4common as C  # noqa: E402

image = base_image.add_local_file(str(HERE / "p4common.py"), "/root/p4common.py")
app = modal.App("mmml-idea10-p4-vggt-hygiene")
RE10K_DIR = "/cache/hf_cache/hub/datasets--Hualingchu--RealEstate10K_test/snapshots/fc860a2364f266a72e8313c84c80da282c31fbfd/test"
VGGT_REV = "860abec7937da0a4c03c41d3c269c366e82abdf9"
N_VIEWS = 5
GAPS = (30, 25, 20, 15, 12, 10, 8, 6, 5, 4, 3)          # frame spacing, largest first
MAX_STEP_ROT, MAX_SPAN_ROT, MIN_SPAN_ROT, MIN_STEP_ROT = 30.0, 60.0, 10.0, 3.0


def re10k_split(key: str) -> str:
    return "dev" if int(hashlib.sha256(f"idea10-p4-split|re10k-{key}".encode()).hexdigest(), 16) % 3 == 0 else "test"


@app.function(image=image, cpu=4, memory=16384, timeout=3600, retries=0, max_containers=1, volumes={"/cache": cache_vol})
def select_re10k(n_scenes: int, first_chunk: int = 18):
    import numpy as np
    import torch

    def rot(Ra, Rb):
        return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))

    out, chunk_i, t0 = [], first_chunk, time.monotonic()
    while len(out) < n_scenes:
        try:
            chunk = torch.load(f"{RE10K_DIR}/{chunk_i:06d}.torch", map_location="cpu", weights_only=False)
        except FileNotFoundError:
            break
        for sc in sorted(chunk, key=lambda s: hashlib.sha256(f"p4|{s['key']}".encode()).hexdigest()):
            if len(out) >= n_scenes:
                break
            cams = sc["cameras"].float().numpy()
            n = len(cams)
            w2c = cams[:, 6:18].reshape(-1, 3, 4)
            Rc2w = [w[:, :3].T for w in w2c]
            pick = None
            for g in GAPS:
                if 4 * g >= n:
                    continue
                idx = [k * g for k in range(N_VIEWS)]
                steps = [rot(Rc2w[idx[k]], Rc2w[idx[k + 1]]) for k in range(N_VIEWS - 1)]
                span = rot(Rc2w[idx[0]], Rc2w[idx[-1]])
                if max(steps) > MAX_STEP_ROT or span > MAX_SPAN_ROT:
                    continue
                if span < MIN_SPAN_ROT and g < 10:
                    continue
                if min(steps) < MIN_STEP_ROT and g < 10:
                    continue
                pick = idx
                break
            if pick is None:
                continue
            imgs = [bytes(sc["images"][k].numpy().tobytes()) for k in pick]
            out.append(dict(id=f"re-{chunk_i:06d}-{sc['key']}", domain="re10k", key=sc["key"], chunk=chunk_i,
                            split=re10k_split(sc["key"]), orient="landscape", frames=pick,
                            cams=[cams[k].tolist() for k in pick], imgs=imgs))
        print(f"chunk {chunk_i}: {len(out)} sets ({time.monotonic() - t0:.0f}s)", flush=True)
        chunk_i += 1
    return dict(sets=out, chunks_read=list(range(first_chunk, chunk_i)), seconds=time.monotonic() - t0)


@app.function(image=image, gpu="L40S", cpu=4, memory=32768, timeout=5400, retries=0, max_containers=1,
              scaledown_window=15, volumes={"/cache": cache_vol})
def sweep(jobs):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from safetensors.torch import load_file
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    sys.path.insert(0, "/root")
    import p4common as P
    sys.path.insert(0, "/opt/vggt")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    t0 = time.monotonic()
    dev = "cuda"
    vggt = VGGT().eval()
    vggt.load_state_dict(load_file(f"/cache/hf_cache/hub/models--facebook--VGGT-1B/snapshots/{VGGT_REV}/model.safetensors"))
    vggt.point_head = None   # unused heads off (forward() skips heads that are None)
    vggt.track_head = None
    vggt.to(dev)
    raft_w = Raft_Large_Weights.DEFAULT
    raft_tf = raft_w.transforms()
    raft = raft_large(weights=raft_w, progress=False).eval().to(dev)
    t_load = time.monotonic() - t0
    n_fwd = 0

    def infer(ims):
        nonlocal n_fwd
        arr = np.stack([np.asarray(i) for i in ims])
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to(dev).float() / 255
        H, W = x.shape[-2:]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = vggt(x)
        ext, intr = pose_encoding_to_extri_intri(out["pose_enc"].float(), (H, W))
        n_fwd += 1
        return (ext[0].float().cpu().numpy(), intr[0].float().cpu().numpy(),
                out["depth"][0, ..., 0].float().cpu().numpy())

    def flow_pair(a, b):
        """RAFT-Large fwd/bwd at the native size (dims padded to a multiple of 8). Returns f12 (2,h,w), fb error."""
        w, h = a.size
        pw, ph = (-w) % 8, (-h) % 8
        ta = torch.from_numpy(np.asarray(a)).permute(2, 0, 1).unsqueeze(0)
        tb = torch.from_numpy(np.asarray(b)).permute(2, 0, 1).unsqueeze(0)
        if pw or ph:
            ta, tb = F.pad(ta, (0, pw, 0, ph), mode="replicate"), F.pad(tb, (0, pw, 0, ph), mode="replicate")
        i1, i2 = raft_tf(ta, tb)
        i1, i2 = i1.to(dev), i2.to(dev)
        with torch.inference_mode():
            f12 = raft(i1, i2)[-1][0, :, :h, :w].float()
            f21 = raft(i2, i1)[-1][0, :, :h, :w].float()
        yy, xx = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32),
                                torch.arange(w, device=dev, dtype=torch.float32), indexing="ij")
        x2, y2 = xx + f12[0], yy + f12[1]
        grid = torch.stack([x2 / (w - 1) * 2 - 1, y2 / (h - 1) * 2 - 1], -1).unsqueeze(0)
        f21w = F.grid_sample(f21.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True)[0]
        fb = torch.hypot(f12[0] + f21w[0], f12[1] + f21w[1])
        return f12.cpu().numpy(), fb.cpu().numpy()

    def choose_patches(job_id, k, a, b):
        """Static patches in view 1, inside the central square every arm sees, whose flow lands in view k's square."""
        w, h = a.size
        left, top, s = P.central_square(w, h)
        f12, fb = flow_pair(a, b)
        yy, xx = np.mgrid[0:h, 0:w]
        tx, ty = xx + f12[0], yy + f12[1]
        ok = (fb <= 1.0) & (tx >= left + 1) & (tx <= left + s - 2) & (ty >= top + 1) & (ty <= top + s - 2)
        gray = np.asarray(a.convert("L"), dtype=float)
        cand = [(y, x) for y in range(top + P.PATCH, top + s - 2 * P.PATCH + 1, P.STRIDE)
                for x in range(left + P.PATCH, left + s - 2 * P.PATCH + 1, P.STRIDE)]
        std = np.array([gray[y:y + P.PATCH, x:x + P.PATCH].std() for y, x in cand])
        elig = [c for c, sd in zip(cand, std) if sd >= np.median(std) and ok[c[0]:c[0] + P.PATCH, c[1]:c[1] + P.PATCH].mean() >= 0.75]
        rng = np.random.default_rng(int(hashlib.sha256(f"{job_id}|{k}".encode()).hexdigest(), 16) % 2**32)
        chosen = [elig[i] for i in sorted(rng.choice(len(elig), min(P.PER_PAIR, len(elig)), replace=False))] if elig else []
        patches = []
        for (y, x) in chosen:
            m = ok[y:y + P.PATCH, x:x + P.PATCH]
            yx1 = np.argwhere(m) + np.array([y, x])
            x2 = tx[yx1[:, 0], yx1[:, 1]]
            y2 = ty[yx1[:, 0], yx1[:, 1]]
            patches.append(dict(origin=[int(y), int(x)], x1=yx1[:, 1].astype(float), y1=yx1[:, 0].astype(float), x2=x2, y2=y2))
        return patches, len(elig)

    results = []
    for jn, job in enumerate(jobs):
        tj = time.monotonic()
        srcs = [Image.open(io.BytesIO(b)).convert("RGB") for b in job["imgs"]]
        w, h = srcs[0].size
        assert all(s.size == (w, h) for s in srcs)
        N = len(srcs)
        pairs = list(range(1, N))
        pinfo = {}
        for k in pairs:
            pinfo[k] = choose_patches(job["id"], k, srcs[0], srcs[k])
        rec = dict(id=job["id"], src_size=[w, h], N=N, n_eligible={k: pinfo[k][1] for k in pairs},
                   patch_origins={k: [p["origin"] for p in pinfo[k][0]] for k in pairs}, arms={})
        view_modes = ["2"] + (["N"] if N > 2 else [])
        for g in P.GEOMS:
            for L in P.SIZES:
                tf = P.transform(g, L, w, h)
                ims = [P.apply_image(s, tf) for s in srcs]
                for vm in view_modes:
                    runs = [[0, k] for k in pairs] if vm == "2" else [list(range(N))]
                    arm = dict(W=tf["W"], H=tf["H"], runs=[])
                    for idx in runs:
                        ext, K, depth = infer([ims[i] for i in idx])
                        run = dict(views=idx, ext=ext.tolist(), K=K.tolist(), pairs={})
                        med_z = float(np.median(depth[0][depth[0] > 1e-4]))
                        for jj, k in enumerate(idx[1:], start=1):
                            pts = []
                            for p in pinfo[k][0]:
                                mx1, my1 = P.map_xy(p["x1"], p["y1"], tf)
                                mx2, my2 = P.map_xy(p["x2"], p["y2"], tf)
                                i1x = np.clip(np.rint(mx1).astype(int), 0, tf["W"] - 1)
                                i1y = np.clip(np.rint(my1).astype(int), 0, tf["H"] - 1)
                                i2x = np.clip(np.rint(mx2).astype(int), 0, tf["W"] - 1)
                                i2y = np.clip(np.rint(my2).astype(int), 0, tf["H"] - 1)
                                pts.append([float(np.median(mx1)), float(np.median(my1)), float(np.median(depth[0][i1y, i1x])),
                                            float(np.median(mx2)), float(np.median(my2)), float(np.median(depth[jj][i2y, i2x]))])
                            run["pairs"][str(k)] = dict(med_z=med_z, patches=pts)
                        arm["runs"].append(run)
                    rec["arms"][C_ARM(g, L, vm)] = arm
        rec["seconds"] = time.monotonic() - tj
        results.append(rec)
        print(f"[{jn + 1}/{len(jobs)}] {job['id']} {rec['seconds']:.1f}s fwd={n_fwd}", flush=True)
    return dict(results=results, worker_seconds=time.monotonic() - t0, load_seconds=t_load, n_forward=n_fwd)


def C_ARM(g, L, vm):
    return f"{g}@{L}|{vm}"


# ------------------------------------------------------------------ local side
def load_jobs(split, smoke):
    jobs = []
    ak = json.loads((P4 / "data" / "arkit" / "sets_used.json").read_text())
    for q in ak:
        if q["split"] != split:
            continue
        rec = json.loads((P4 / "data" / "arkit" / "sets" / q["video_id"] / "set.json").read_text())
        jobs.append(dict(id=rec["id"], domain="arkit", orient=rec["orient"],
                         imgs=[(P4 / "data" / "arkit" / "sets" / q["video_id"] / v["image"]).read_bytes() for v in rec["views"]]))
    re = json.loads((P4 / "data" / "re10k" / "sets.json").read_text())
    for s in re["sets"]:
        if s["split"] != split:
            continue
        jobs.append(dict(id=s["id"], domain="re10k", orient="landscape",
                         imgs=[(P4 / "data" / "re10k" / "frames" / f"{s['id']}_{k}.jpg").read_bytes() for k in range(len(s["frames"]))]))
    hs = json.loads((P4 / "data" / "hypersim" / "pairs.json").read_text())
    for s in hs["pairs"]:
        if s["split"] != split:
            continue
        jobs.append(dict(id=s["id"], domain="hypersim", orient="landscape",
                         imgs=[(ROOT / s["root"] / v).read_bytes() for v in s["images"]]))
    if smoke:
        pick = []
        for dom, ori in (("arkit", "portrait"), ("arkit", "landscape"), ("re10k", "landscape"), ("hypersim", "landscape")):
            pick += [j for j in jobs if j["domain"] == dom and j["orient"] == ori][:1]
        pick += [j for j in jobs if j["domain"] == "re10k"][1:2]
        jobs = pick[:5]
    return jobs


def main():
    cmd = sys.argv[1]
    if cmd == "select_re10k":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 120
        with modal.enable_output(), app.run():
            out = select_re10k.remote(n)
            out["app_id"] = app.app_id
        d = P4 / "data" / "re10k"
        (d / "frames").mkdir(parents=True, exist_ok=True)
        for s in out["sets"]:
            for k, b in enumerate(s.pop("imgs")):
                (d / "frames" / f"{s['id']}_{k}.jpg").write_bytes(b)
        (d / "sets.json").write_text(json.dumps(out, indent=1))
        print("sets", len(out["sets"]), {sp: sum(s["split"] == sp for s in out["sets"]) for sp in ("dev", "test")},
              "chunks", out["chunks_read"][0], "-", out["chunks_read"][-1], f"{out['seconds']:.0f}s", out["app_id"])
        return
    split = sys.argv[sys.argv.index("--split") + 1]
    smoke = "--smoke" in sys.argv
    if split == "test" and not smoke:
        lock = json.loads((P4 / "lock.json").read_text())
        assert "locked_rule" in lock, "test sweep needs the locked rule in lock.json first"
    jobs = load_jobs(split, smoke)
    tag = f"{split}_{'smoke' if smoke else 'full'}"
    print(tag, len(jobs), "jobs", {d: sum(j["domain"] == d for j in jobs) for d in ("arkit", "re10k", "hypersim")})
    with modal.enable_output(), app.run():
        t = time.monotonic()
        out = sweep.remote(jobs)
        out["request_seconds"] = time.monotonic() - t
        out["app_id"] = app.app_id
    out["plan_sha256"] = hashlib.sha256((P4 / "PLAN.md").read_bytes()).hexdigest()
    out["p4common_sha256"] = hashlib.sha256((HERE / "p4common.py").read_bytes()).hexdigest()
    out["worker_sha256"] = hashlib.sha256((HERE / "modal_sweep.py").read_bytes()).hexdigest()
    (P4 / "results" / f"sweep_{tag}.json").write_text(json.dumps(out))
    print(json.dumps({k: out[k] for k in ("worker_seconds", "request_seconds", "load_seconds", "n_forward", "app_id")}))


if __name__ == "__main__":
    main()
