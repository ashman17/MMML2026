"""Phase C: false horizontal motion of static RealEstate10K patches (PLAN.md Amendment 2). One L40S container.

Returns, per pair and condition, VGGT K / raw relative pose / gauge and per-patch samples (pixels, flow targets, depths).
All arms are computed offline in score_phaseC.py.
Usage: conda run -n 11777-project python -B phaseC/modal_phaseC.py [--smoke]
"""
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from idea7_ref_frame_grounder.modal_movi_grounder import cache_vol, image  # read-only import

app = modal.App("mmml-idea9-phaseC-re10k")
RE10K_DIR = "/cache/hf_cache/hub/datasets--Hualingchu--RealEstate10K_test/snapshots/fc860a2364f266a72e8313c84c80da282c31fbfd/test"
PATCH, STRIDE, PER_PAIR = 24, 24, 8


@app.function(image=image, gpu="L40S", cpu=4, memory=32768, timeout=3000, retries=0, max_containers=1,
              scaledown_window=15, volumes={"/cache": cache_vol})
def run(n_scenes):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from safetensors.torch import load_file
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    from idea7_ref_frame_grounder.modal_movi_grounder import VGGT_REV, VGGT_SIZE
    from idea7_ref_frame_grounder.geometry_utils import relative_pose_from_vggt

    sys.path.insert(0, "/opt/vggt")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    t0 = time.monotonic()
    dev = "cuda"
    vggt = VGGT().eval()
    vggt.load_state_dict(load_file(f"/cache/hf_cache/hub/models--facebook--VGGT-1B/snapshots/{VGGT_REV}/model.safetensors"))
    vggt.to(dev)
    raft_w = Raft_Large_Weights.DEFAULT
    raft_tf = raft_w.transforms()
    raft = raft_large(weights=raft_w, progress=False).eval().to(dev)
    S = VGGT_SIZE

    def prep(im, cond):
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
        if cond == "crop128":
            im = im.resize((128, 128), Image.Resampling.BOX)
        return im.resize((S, S), Image.Resampling.BICUBIC)

    def infer(ims):
        arr = np.stack([np.asarray(i) for i in ims])
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to(dev).float() / 255
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = vggt(x)
        ext, intr = pose_encoding_to_extri_intri(out["pose_enc"].float(), (S, S))
        ext = ext[0].float().cpu().numpy()
        K = intr[0].float().cpu().numpy()
        depth = out["depth"][0, ..., 0].float().cpu().numpy()
        conf = out["depth_conf"][0].float().cpu().numpy()
        R, t = relative_pose_from_vggt(ext)
        # RAFT exactly as the Idea 8 worker: 512 inference, bilinear to 518, fwd-bwd error
        a512 = [torch.from_numpy(np.asarray(i.resize((512, 512), Image.Resampling.BICUBIC))).permute(2, 0, 1).unsqueeze(0) for i in ims]
        in1, in2 = raft_tf(a512[0], a512[1])
        in1, in2 = in1.to(dev), in2.to(dev)
        with torch.inference_mode():
            f12 = raft(in1, in2)[-1]
            f21 = raft(in2, in1)[-1]
        sc = S / 512.0
        f12 = F.interpolate(f12.float(), size=(S, S), mode="bilinear", align_corners=False)[0] * sc
        f21 = F.interpolate(f21.float(), size=(S, S), mode="bilinear", align_corners=False)[0] * sc
        yy, xx = torch.meshgrid(torch.arange(S, device=dev, dtype=torch.float32), torch.arange(S, device=dev, dtype=torch.float32), indexing="ij")
        x2, y2 = xx + f12[0], yy + f12[1]
        grid = torch.stack([x2 / (S - 1) * 2 - 1, y2 / (S - 1) * 2 - 1], -1).unsqueeze(0)
        f21w = F.grid_sample(f21.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True)[0]
        fb = torch.hypot(f12[0] + f21w[0], f12[1] + f21w[1]).cpu().numpy()
        inb = ((x2 >= 1) & (x2 <= S - 2) & (y2 >= 1) & (y2 <= S - 2)).cpu().numpy()
        return dict(K=K, R=R, t=t, depth=depth, conf=conf, f12=f12.cpu().numpy(), ok=(fb <= 1.0) & inb)

    def candidates():
        return [(y, x) for y in range(PATCH, S - 2 * PATCH + 1, STRIDE) for x in range(PATCH, S - 2 * PATCH + 1, STRIDE)]

    def patch_out(r, y, x):
        sl = (slice(y, y + PATCH), slice(x, x + PATCH))
        ok = r["ok"][sl]
        if ok.mean() < 0.75:
            return None
        yx1 = np.argwhere(ok) + np.array([y, x])
        tx = r["f12"][0][yx1[:, 0], yx1[:, 1]] + yx1[:, 1]
        ty = r["f12"][1][yx1[:, 0], yx1[:, 1]] + yx1[:, 0]
        yx2 = np.column_stack([ty, tx])
        n2 = np.clip(np.rint(yx2).astype(int), 0, S - 1)
        return dict(yx1=yx1.astype(int).tolist(), yx2=yx2.astype(float).tolist(),
                    z1=r["depth"][0][yx1[:, 0], yx1[:, 1]].astype(float).tolist(),
                    z2=r["depth"][1][n2[:, 0], n2[:, 1]].astype(float).tolist())

    results = []
    chunk_i = 1
    while len(results) < n_scenes:
        path = f"{RE10K_DIR}/{chunk_i:06d}.torch"
        try:
            chunk = torch.load(path, map_location="cpu", weights_only=False)
        except FileNotFoundError:
            break
        for sc in chunk:
            if len(results) >= n_scenes:
                break
            cams = sc["cameras"].float().numpy()
            if len(cams) < 30:
                continue
            w2c = cams[:, 6:18].reshape(-1, 3, 4)
            fwd = w2c[:, 2, :3]
            j = next((j for j in range(5, len(cams))
                      if 5.0 <= np.degrees(np.arccos(np.clip(fwd[0] @ fwd[j], -1, 1))) <= 40.0), None)
            if j is None:
                continue
            pid = f"re10k-{chunk_i:06d}-{sc['key']}"
            srcs = [Image.open(io.BytesIO(sc["images"][k].numpy().tobytes())).convert("RGB") for k in (0, j)]
            rec = dict(id=pid, chunk=chunk_i, key=sc["key"], frames=[0, int(j)], src_size=list(srcs[0].size),
                       rot_deg=float(np.degrees(np.arccos(np.clip(fwd[0] @ fwd[j], -1, 1)))),
                       cams=[cams[0].tolist(), cams[j].tolist()], conds={})
            # patch choice on the primary 'crop' condition
            ims = [prep(s, "crop") for s in srcs]
            r = infer(ims)
            gray = np.asarray(ims[0].convert("L"), dtype=float)
            cand = candidates()
            std = np.array([gray[y:y + PATCH, x:x + PATCH].std() for y, x in cand])
            cmed = np.array([np.median(r["conf"][0][y:y + PATCH, x:x + PATCH]) for y, x in cand])
            img_conf = float(np.median(r["conf"][0]))
            elig = [c for c, s_, cm in zip(cand, std, cmed) if s_ >= np.median(std) and cm >= img_conf
                    and r["ok"][c[0]:c[0] + PATCH, c[1]:c[1] + PATCH].mean() >= 0.75]
            rng = np.random.default_rng(int(hashlib.sha256(pid.encode()).hexdigest(), 16) % 2**32)
            chosen = [elig[i] for i in rng.choice(len(elig), min(PER_PAIR, len(elig)), replace=False)] if elig else []
            for cond in ("crop", "crop128"):
                if cond != "crop":
                    r = infer([prep(s, cond) for s in srcs])
                patches = []
                for (y, x) in chosen:
                    p = patch_out(r, y, x)
                    if p is not None:
                        patches.append(dict(p, origin=[y, x]))
                med_z = float(np.median(r["depth"][0][r["depth"][0] > 1e-4]))
                rec["conds"][cond] = dict(K=r["K"].tolist(), R_21=r["R"].tolist(), t_21=r["t"].tolist(), med_z=med_z,
                                          n_eligible=len(elig), patches=patches)
            results.append(rec)
        print(f"chunk {chunk_i}: {len(results)} pairs so far ({time.monotonic() - t0:.0f}s)", flush=True)
        chunk_i += 1
    return dict(results=results, worker_seconds=time.monotonic() - t0, chunks_read=chunk_i - 1)


def main():
    smoke = "--smoke" in sys.argv
    n = 2 if smoke else 150
    with modal.enable_output(), app.run():
        t = time.monotonic()
        out = run.remote(n)
        out["request_seconds"] = time.monotonic() - t
        out["app_id"] = app.app_id
    out["plan_sha256"] = hashlib.sha256((HERE.parent / "PLAN.md").read_bytes()).hexdigest()
    (HERE / f"phaseC_{'smoke' if smoke else 'full'}.json").write_text(json.dumps(out))
    print(json.dumps({k: out[k] for k in ("worker_seconds", "request_seconds", "app_id", "chunks_read")}),
          "pairs", len(out["results"]))


if __name__ == "__main__":
    main()
