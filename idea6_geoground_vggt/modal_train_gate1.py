"""Phase 2: Train GeoGround-VGGT + controlled ablations (no_vggt, vggt_only) and run Gate 1.

Reads cached multimodal features from `/vol/feature_cache/` (strictly non-MMSI!).
Trains on balanced SAT-train (6,000 pairs + exact SE(3) view-swap augmentation),
selects best checkpoint on SAT-val, and evaluates real-world sim-to-real transfer
on SAT-test (46 real pairs) and BLINK Multi-view_Reasoning val (133 real pairs).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mmml-idea6-phase2-train-gate1"
VOLUME_NAME = "mmml-idea6-geoground-vggt"
VOLUME_MOUNT = "/vol"

LOCAL_PKG_DIR = Path(__file__).resolve().parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "numpy>=1.26.0,<2.3.0",
        "transformers>=4.49.0,<5.0.0",
        "huggingface_hub>=0.26.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "pillow>=10.0.0",
    )
    .env({"HF_HOME": f"{VOLUME_MOUNT}/hf_cache", "PYTHONPATH": "/root"})
    .add_local_dir(str(LOCAL_PKG_DIR), remote_path="/root/idea6_geoground_vggt")
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _swap_batch_se3(
    batch: dict[str, Any], targets: dict[str, Any], mask: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply exact SE(3) view-swap (Image 1 <-> Image 2) to samples where mask == True."""
    import torch
    from idea6_geoground_vggt.labels import IGNORE_INDEX

    if not mask.any():
        return batch, targets

    b = {k: v.clone() for k, v in batch.items()}
    t = {k: v.clone() for k, v in targets.items()}
    idx = mask.nonzero(as_tuple=True)[0]

    # Swap view dimension (dim=1) on image-indexed tensors
    b["vggt_patch"][idx] = b["vggt_patch"][idx][:, [1, 0]]
    b["vggt_cam"][idx] = b["vggt_cam"][idx][:, [1, 0]]
    b["siglip_patch"][idx] = b["siglip_patch"][idx][:, [1, 0]]
    b["pts_conf"][idx] = b["pts_conf"][idx][:, [1, 0]]

    # Swap coordinate frames AND view order for 3D point maps
    old_p1 = batch["pts_cam1"][idx][:, [1, 0]]
    old_p2 = batch["pts_cam2"][idx][:, [1, 0]]
    b["pts_cam1"][idx] = old_p2
    b["pts_cam2"][idx] = old_p1

    # Exact SE(3) inverse for Camera 2 relative pose: R_inv = R^T, t_inv = -R^T t
    R = batch["R2"][idx].float()
    tv = batch["t2"][idx].float()
    R_inv = R.transpose(1, 2)
    t_inv = -torch.bmm(R_inv, tv.unsqueeze(-1)).squeeze(-1)
    b["R2"][idx] = R_inv
    b["t2"][idx] = t_inv

    # Flip directional labels (mask cam_lat on compound rotate+forward trajectories)
    def flip3(x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        out[x == 0] = 2
        out[x == 2] = 0
        return out

    def flip2(x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        out[x == 0] = 1
        out[x == 1] = 0
        return out

    cam_fwd_sub = t["cam_fwd"][idx]
    cam_yaw_sub = t["cam_yaw"][idx]
    is_compound = (cam_fwd_sub != 1) & (cam_fwd_sub != IGNORE_INDEX) & (cam_yaw_sub != 1) & (cam_yaw_sub != IGNORE_INDEX)

    new_lat = flip3(t["cam_lat"][idx])
    new_lat[is_compound] = IGNORE_INDEX
    t["cam_lat"][idx] = new_lat
    t["cam_fwd"][idx] = flip3(cam_fwd_sub)
    t["cam_yaw"][idx] = flip3(cam_yaw_sub)
    t["obj_lat"][idx] = flip2(t["obj_lat"][idx])
    t["obj_depth"][idx] = flip2(t["obj_depth"][idx])
    return b, t


def _evaluate_model(model: Any, data: dict[str, Any], device: str, batch_size: int = 128) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from idea6_geoground_vggt.labels import IGNORE_INDEX

    model.eval()
    N = data["R2"].shape[0]
    feat_keys = [
        "vggt_patch", "vggt_cam", "pts_cam1", "pts_cam2", "pts_conf",
        "R2", "t2", "siglip_patch", "query_emb",
    ]
    head_keys = ["cam_lat", "cam_fwd", "cam_yaw", "cam_static", "obj_moved", "obj_lat", "obj_depth"]
    logits_buf = {k: [] for k in head_keys}

    with torch.no_grad():
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            batch = {k: data[k][start:end].to(device) for k in feat_keys}
            out = model(**batch)
            for k in head_keys:
                logits_buf[k].append(out[k].cpu())

    logits = {k: torch.cat(v, dim=0) for k, v in logits_buf.items()}
    targets = data["targets"]
    metrics: dict[str, Any] = {}

    # Standard per-head accuracies
    for k in head_keys:
        tgt = targets[k]
        valid = tgt != IGNORE_INDEX
        if valid.any():
            pred = logits[k][valid].argmax(dim=-1)
            acc = float((pred == tgt[valid]).float().mean().item())
            metrics[k] = {"acc": round(acc, 4), "n": int(valid.sum().item())}

    # Binary directional comparisons (left vs right on cam_lat where gold in {0, 2}, and cam_yaw in {0, 2})
    for axis, name in [("cam_lat", "cam_lat_lr_binary"), ("cam_yaw", "cam_yaw_lr_binary")]:
        tgt = targets[axis]
        valid = (tgt == 0) | (tgt == 2)
        if valid.any():
            probs = F.softmax(logits[axis][valid], dim=-1)
            p_left = probs[:, 0]
            p_right = probs[:, 2]
            pred_lr = torch.where(p_right >= p_left, torch.full_like(tgt[valid], 2), torch.zeros_like(tgt[valid]))
            acc = float((pred_lr == tgt[valid]).float().mean().item())
            conf = torch.maximum(p_left, p_right) / (p_left + p_right).clamp(min=1e-6)

            # Selective accuracy across confidence thresholds
            calib = {}
            for tau in [0.50, 0.55, 0.60, 0.65, 0.70, 0.80]:
                sel = conf >= tau
                cov = float(sel.float().mean().item())
                sel_acc = float((pred_lr[sel] == tgt[valid][sel]).float().mean().item()) if sel.any() else None
                calib[f"tau_{tau:.2f}"] = {
                    "coverage": round(cov, 4),
                    "acc": round(sel_acc, 4) if sel_acc is not None else None,
                    "n": int(sel.sum().item()),
                }
            metrics[name] = {
                "acc": round(acc, 4),
                "n": int(valid.sum().item()),
                "calibration": calib,
            }

    # Macro summary across active core heads (for model selection on sat_val)
    core = [metrics[k]["acc"] for k in ["cam_lat", "cam_fwd", "cam_yaw", "obj_moved", "obj_lat", "obj_depth"] if k in metrics]
    metrics["macro_core_acc"] = round(sum(core) / max(1, len(core)), 4)
    return metrics


def _eval_vggt_heuristic_baseline(data: dict[str, Any]) -> dict[str, Any]:
    """Direct zero-shot sign check of raw VGGT pose (R2, t2) on cam_lat and cam_yaw."""
    from idea6_geoground_vggt.labels import vggt_pose_to_summary

    R2s = data["R2"].numpy()
    t2s = data["t2"].numpy()
    targets = data["targets"]
    out: dict[str, Any] = {}

    for axis, field, label in [
        ("cam_lat", "right", "cam_lat_lr_binary"),
        ("cam_yaw", "yaw_deg", "cam_yaw_lr_binary"),
    ]:
        tgt = targets[axis].numpy()
        valid_idxs = [i for i, y in enumerate(tgt) if y in (0, 2)]
        if not valid_idxs:
            continue
        correct = 0
        for i in valid_idxs:
            s = vggt_pose_to_summary(R2s[i], t2s[i])
            pred = 2 if s[field] >= 0.0 else 0
            if pred == int(tgt[i]):
                correct += 1
        out[label] = {
            "acc": round(correct / len(valid_idxs), 4),
            "n": len(valid_idxs),
            "flipped_sign_acc": round(1.0 - correct / len(valid_idxs), 4),
        }
    return out


def _train_one_mode(
    mode: str,
    train_data: dict[str, Any],
    val_data: dict[str, Any],
    sat_test_data: dict[str, Any],
    blink_data: dict[str, Any],
    ckpt_dir: Path,
    device: str = "cuda",
    epochs: int = 18,
    batch_size: int = 128,
    lr: float = 3e-4,
    seed: int = 42,
) -> dict[str, Any]:
    import torch
    from idea6_geoground_vggt.model import GeoGroundVGGT, compute_multitask_loss

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = GeoGroundVGGT(
        vggt_dim=int(train_data["vggt_patch"].shape[-1]),
        siglip_dim=int(train_data["siglip_patch"].shape[-1]),
        d_model=256,
        grid_size=8,
        n_layers=2,
        n_heads=8,
        dropout=0.15,
        mode=mode,  # type: ignore[arg-type]
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    feat_keys = [
        "vggt_patch", "vggt_cam", "pts_cam1", "pts_cam2", "pts_conf",
        "R2", "t2", "siglip_patch", "query_emb",
    ]
    tgt_keys = ["cam_lat", "cam_fwd", "cam_yaw", "cam_static", "obj_moved", "obj_lat", "obj_depth"]
    N = train_data["R2"].shape[0]

    best_val_score = -1.0
    best_state = None
    best_epoch = -1
    history = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N)
        ep_loss = 0.0
        steps = 0

        for start in range(0, N, batch_size):
            idxs = perm[start : start + batch_size]
            batch = {k: train_data[k][idxs].to(device) for k in feat_keys}
            targets = {k: train_data["targets"][k][idxs].to(device) for k in tgt_keys}

            # Exact SE(3) view-swap augmentation with p=0.5
            swap_mask = torch.rand(len(idxs), device=device) < 0.5
            batch, targets = _swap_batch_se3(batch, targets, swap_mask)

            optimizer.zero_grad(set_to_none=True)
            out = model(**batch)
            loss, _ = compute_multitask_loss(out, targets, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            ep_loss += float(loss.item())
            steps += 1

        scheduler.step()
        val_m = _evaluate_model(model, val_data, device)
        val_score = val_m["macro_core_acc"]
        history.append({"epoch": ep, "train_loss": round(ep_loss / max(1, steps), 4), "val_macro": val_score})

        if val_score > best_val_score:
            best_val_score = val_score
            best_epoch = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if ep in (1, 5, 10, 15, epochs):
            print(
                f"[{mode}] ep={ep:02d}/{epochs} loss={ep_loss/max(1,steps):.4f} "
                f"sat_val_macro={val_score:.4f} (best={best_val_score:.4f} @ ep {best_epoch})"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    ckpt_path = ckpt_dir / f"geoground_{mode}.pt"
    torch.save(
        {
            "mode": mode,
            "best_epoch": best_epoch,
            "best_val_macro": best_val_score,
            "model_kwargs": {
                "vggt_dim": int(train_data["vggt_patch"].shape[-1]),
                "siglip_dim": int(train_data["siglip_patch"].shape[-1]),
                "d_model": 256,
                "grid_size": 8,
                "n_layers": 2,
                "n_heads": 8,
                "dropout": 0.15,
                "mode": mode,
            },
            "state_dict": best_state,
        },
        ckpt_path,
    )

    res = {
        "mode": mode,
        "trainable_params": n_params,
        "train_seconds": round(time.time() - t0, 2),
        "best_epoch": best_epoch,
        "sat_val": _evaluate_model(model, val_data, device),
        "sat_test_real": _evaluate_model(model, sat_test_data, device),
        "blink_mv_real": _evaluate_model(model, blink_data, device),
        "history": history,
    }
    print(
        f"=== [{mode}] DONE in {res['train_seconds']}s ===\n"
        f"  SAT-val macro : {res['sat_val']['macro_core_acc']}\n"
        f"  SAT-test real : ego_yaw={res['sat_test_real'].get('cam_yaw_lr_binary', {}).get('acc')}, "
        f"obj_lat={res['sat_test_real'].get('obj_lat', {}).get('acc')}, "
        f"obj_depth={res['sat_test_real'].get('obj_depth', {}).get('acc')}\n"
        f"  BLINK-mv real : cam_lat={res['blink_mv_real'].get('cam_lat_lr_binary', {}).get('acc')}"
    )
    return res


def _apply_clean_object_query_embeddings(
    splits: dict[str, dict[str, Any]], cache_dir: Path, device: str = "cuda"
) -> None:
    """Re-encode short SigLIP2 captions ('a photo of a {object_phrase}') for obj_movement rows.

    Takes ~3s on GPU and avoids diluting SigLIP2 patch-text similarity with 25-word questions.
    """
    import torch
    from transformers import AutoModel, AutoProcessor

    SIGLIP_REPO = "google/siglip2-so400m-patch14-384"
    SIGLIP_REV = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"

    cache_file = cache_dir / "short_obj_qembs.pt"
    if cache_file.exists():
        cached = torch.load(cache_file, map_location="cpu", weights_only=False)
        for name, data in splits.items():
            if name in cached:
                data["query_emb"] = cached[name]
        print("Loaded cached short object-phrase SigLIP2 embeddings.")
        return

    print("Encoding short SigLIP2 object-phrase queries ('a photo of a {obj}')...")
    proc = AutoProcessor.from_pretrained(SIGLIP_REPO, revision=SIGLIP_REV)
    siglip = AutoModel.from_pretrained(
        SIGLIP_REPO, revision=SIGLIP_REV, torch_dtype=torch.bfloat16
    ).eval().to(device)

    saved: dict[str, torch.Tensor] = {}
    for name, data in splits.items():
        meta = data["meta"]
        texts = [
            f"a photo of a {m['object_phrase']}" if m.get("object_phrase") else m["query_text"]
            for m in meta
        ]
        embs = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(texts), 256):
                batch_t = texts[start : start + 256]
                inp = proc(
                    text=batch_t, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
                )
                inp = {k: v.to(device) for k, v in inp.items()}
                embs.append(siglip.get_text_features(**inp).float().cpu().to(torch.float16))
        q_new = torch.cat(embs, dim=0)
        data["query_emb"] = q_new
        saved[name] = q_new

    torch.save(saved, cache_file)
    del siglip
    torch.cuda.empty_cache()
    print(f"Saved clean short SigLIP2 query embeddings to {cache_file}")


@app.function(
    image=image,
    gpu="L40S",
    volumes={VOLUME_MOUNT: vol},
    cpu=4,
    memory=32768,
    timeout=1800,
)
def run_train_and_gate1(epochs: int = 20, seed: int = 42) -> dict:
    import torch

    cache_dir = Path(VOLUME_MOUNT) / "feature_cache"
    ckpt_dir = Path(VOLUME_MOUNT) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("Loading cached feature splits into RAM...")
    train_data = torch.load(cache_dir / "sat_train.pt", map_location="cpu", weights_only=False)
    val_data = torch.load(cache_dir / "sat_val.pt", map_location="cpu", weights_only=False)
    sat_test_data = torch.load(cache_dir / "sat_test.pt", map_location="cpu", weights_only=False)
    blink_data = torch.load(cache_dir / "blink_mv.pt", map_location="cpu", weights_only=False)
    print(
        f"Loaded: train={len(train_data['meta'])}, val={len(val_data['meta'])}, "
        f"sat_test={len(sat_test_data['meta'])}, blink_mv={len(blink_data['meta'])}"
    )

    _apply_clean_object_query_embeddings(
        {"sat_train": train_data, "sat_val": val_data, "sat_test": sat_test_data, "blink_mv": blink_data},
        cache_dir=cache_dir,
        device="cuda",
    )
    vol.commit()

    report: dict[str, Any] = {
        "seed": seed,
        "epochs": epochs,
        "n_train": len(train_data["meta"]),
        "vggt_heuristic_zero_shot": {
            "sat_val": _eval_vggt_heuristic_baseline(val_data),
            "sat_test_real": _eval_vggt_heuristic_baseline(sat_test_data),
            "blink_mv_real": _eval_vggt_heuristic_baseline(blink_data),
        },
        "models": {},
    }
    print("\n=== VGGT-Heuristic Zero-Shot Sign Check ===")
    print(json.dumps(report["vggt_heuristic_zero_shot"], indent=2))

    for mode in ("full", "no_vggt", "vggt_only"):
        report["models"][mode] = _train_one_mode(
            mode=mode,
            train_data=train_data,
            val_data=val_data,
            sat_test_data=sat_test_data,
            blink_data=blink_data,
            ckpt_dir=ckpt_dir,
            device="cuda",
            epochs=epochs,
            seed=seed,
        )

    (ckpt_dir / "gate1_report.json").write_text(json.dumps(report, indent=2))
    vol.commit()
    return report


@app.local_entrypoint()
def main(epochs: int = 20, seed: int = 42):
    report = run_train_and_gate1.remote(epochs=epochs, seed=seed)
    out_path = Path(__file__).resolve().parent / "phase2_gate1_v2_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Gate 1 report to {out_path}")
    print("\n=== GATE 1 SUMMARY ===")
    print("VGGT-Heuristic:", json.dumps(report["vggt_heuristic_zero_shot"]))
    for mode, d in report["models"].items():
        print(
            f"  {mode:10s} | sat_val_macro={d['sat_val']['macro_core_acc']:.4f} "
            f"| blink_mv_real={d['blink_mv_real'].get('cam_lat_lr_binary', {}).get('acc')} "
            f"| sat_test_yaw={d['sat_test_real'].get('cam_yaw_lr_binary', {}).get('acc')} "
            f"| sat_test_obj_lat={d['sat_test_real'].get('obj_lat', {}).get('acc')} "
            f"| sat_test_obj_depth={d['sat_test_real'].get('obj_depth', {}).get('acc')}"
        )
