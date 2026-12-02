"""Local unit tests for Idea 6 (labels, SE(3) pose math, model modes, zero-leakage controls)."""

from __future__ import annotations

import math

import numpy as np
import torch

from idea6_geoground_vggt.labels import (
    IGNORE_INDEX,
    extract_sat_object_phrase,
    format_learned_grounding,
    format_vggt_heuristic_hint,
    parse_blink_multiview_row,
    parse_sat_row,
    vggt_pose_to_summary,
)
from idea6_geoground_vggt.model import GeoGroundVGGT, compute_multitask_loss


def test_parse_sat_camera_and_swap():
    t = parse_sat_row(
        "action_sequence",
        "How did the camera move?",
        ["rotated left and moved forward", "rotated right and moved forward"],
        "rotated left and moved forward",
        n_images=2,
    )
    assert t is not None
    assert (t.cam_lat, t.cam_fwd, t.cam_yaw, t.cam_static) == (1, 2, 0, 0)
    ts = t.swapped()
    # Compound swap reverses yaw & fwd, masks lat
    assert (ts.cam_lat, ts.cam_fwd, ts.cam_yaw, ts.cam_static) == (IGNORE_INDEX, 0, 2, 0)

    t_lat = parse_sat_row("other", "Did camera move left or right?", ["moved left", "moved right"], "moved left", 2)
    assert t_lat is not None and t_lat.cam_lat == 0
    assert t_lat.swapped().cam_lat == 2


def test_parse_sat_obj_movement_no_answer_leakage():
    opts = [
        "no objects moved",
        "green houseplant was moved left and towards the camera in the first frame",
    ]
    assert extract_sat_object_phrase(opts) == "green houseplant"

    t_static = parse_sat_row("obj_movement", "Were any moved?", opts, "no objects moved", 2)
    t_moved = parse_sat_row("obj_movement", "Were any moved?", opts, opts[1], 2)
    assert t_static is not None and t_moved is not None
    # Query text must be IDENTICAL regardless of whether gold answer is static or moved!
    assert t_static.query_text == t_moved.query_text
    assert "left" not in t_static.query_text.lower()
    assert "towards" not in t_static.query_text.lower()
    assert (t_static.obj_moved, t_static.obj_lat, t_static.obj_depth) == (0, IGNORE_INDEX, IGNORE_INDEX)
    assert (t_moved.obj_moved, t_moved.obj_lat, t_moved.obj_depth) == (1, 0, 0)
    ts = t_moved.swapped()
    assert (ts.obj_moved, ts.obj_lat, ts.obj_depth) == (1, 1, 1)


def test_parse_blink_multiview():
    t = parse_blink_multiview_row("Is the camera moving left or right?", ["left", "right"], "(B)")
    assert t is not None and t.cam_lat == 2 and t.cam_static == 0


def test_vggt_pose_conventions_and_se3_inverse():
    # Camera 2 moved +1 right, +2 forward in Camera 1 frame, rotated +30 deg right around Y
    theta = math.radians(30.0)
    # World->Cam2 rotation R2 such that Camera 2 forward axis d2 = R2^T [0,0,1] = [+sin(theta), 0, cos(theta)]
    R2 = np.array(
        [
            [math.cos(theta), 0.0, -math.sin(theta)],
            [0.0, 1.0, 0.0],
            [math.sin(theta), 0.0, math.cos(theta)],
        ],
        dtype=np.float64,
    )
    c2_true = np.array([1.0, 0.0, 2.0])
    t2 = -(R2 @ c2_true)

    s = vggt_pose_to_summary(R2, t2)
    assert abs(s["right"] - 1.0) < 1e-5
    assert abs(s["forward"] - 2.0) < 1e-5
    assert abs(s["yaw_deg"] - 30.0) < 1e-4

    # SE(3) inverse (view swap) must give yaw = -30 deg
    R2_inv = R2.T
    t2_inv = -(R2.T @ t2)
    s_inv = vggt_pose_to_summary(R2_inv, t2_inv)
    assert abs(s_inv["yaw_deg"] + 30.0) < 1e-4

    hint = format_vggt_heuristic_hint(R2, t2)
    assert "1.00 right" in hint and "2.00 forward" in hint and "turned 30° right" in hint


def test_model_modes_and_strict_ablation_isolation():
    torch.manual_seed(0)
    B, N_p = 4, 64
    batch = dict(
        vggt_patch=torch.randn(B, 2, N_p, 2048),
        vggt_cam=torch.randn(B, 2, 2048),
        pts_cam1=torch.randn(B, 2, N_p, 3),
        pts_cam2=torch.randn(B, 2, N_p, 3),
        pts_conf=torch.rand(B, 2, N_p, 1) + 0.5,
        R2=torch.eye(3).unsqueeze(0).expand(B, -1, -1).clone(),
        t2=torch.randn(B, 3),
        siglip_patch=torch.randn(B, 2, N_p, 1152),
        query_emb=torch.randn(B, 1152),
    )
    targets = {
        "cam_lat": torch.tensor([0, 2, IGNORE_INDEX, 1]),
        "cam_fwd": torch.tensor([2, 1, IGNORE_INDEX, 1]),
        "cam_yaw": torch.tensor([1, 0, IGNORE_INDEX, 2]),
        "cam_static": torch.tensor([0, 0, IGNORE_INDEX, 1]),
        "obj_moved": torch.tensor([IGNORE_INDEX, IGNORE_INDEX, 1, 0]),
        "obj_lat": torch.tensor([IGNORE_INDEX, IGNORE_INDEX, 0, IGNORE_INDEX]),
        "obj_depth": torch.tensor([IGNORE_INDEX, IGNORE_INDEX, 1, IGNORE_INDEX]),
    }

    # Verify all 3 modes run forward + backward cleanly and strictly isolate disabled streams
    for mode in ("full", "no_vggt", "vggt_only"):
        m = GeoGroundVGGT(mode=mode).eval()
        out1 = m(**batch)
        loss, _ = compute_multitask_loss(out1, targets)
        assert torch.isfinite(loss)
        loss.backward()

        # Perturbation invariance checks
        if mode == "full":
            # Camera branch MUST be invariant to query phrasing (immune to template shortcuts!)
            batch_qpert = dict(batch, query_emb=torch.randn_like(batch["query_emb"]))
            with torch.no_grad():
                out_q = m(**batch_qpert)
            assert torch.allclose(out1["cam_lat"], out_q["cam_lat"], atol=1e-6)
            assert torch.allclose(out1["cam_yaw"], out_q["cam_yaw"], atol=1e-6)
            assert torch.allclose(out1["cam_fwd"], out_q["cam_fwd"], atol=1e-6)
            # Object branch MUST be sensitive to the language query!
            assert not torch.allclose(out1["obj_lat"], out_q["obj_lat"], atol=1e-4)
        elif mode == "no_vggt":
            batch_pert = dict(batch, vggt_patch=torch.randn_like(batch["vggt_patch"]), t2=torch.randn_like(batch["t2"]))
            with torch.no_grad():
                out2 = m(**batch_pert)
            assert torch.allclose(out1["cam_lat"], out2["cam_lat"], atol=1e-6)
            assert torch.allclose(out1["obj_moved"], out2["obj_moved"], atol=1e-6)
            assert torch.all(out1["obj_attn_conf"] == 0.0)
        elif mode == "vggt_only":
            batch_pert = dict(batch, siglip_patch=torch.randn_like(batch["siglip_patch"]), query_emb=torch.randn_like(batch["query_emb"]))
            with torch.no_grad():
                out2 = m(**batch_pert)
            assert torch.allclose(out1["cam_lat"], out2["cam_lat"], atol=1e-6)
            assert torch.allclose(out1["obj_moved"], out2["obj_moved"], atol=1e-6)


def test_format_learned_grounding_abstention():
    uncertain = {
        "p_cam_static": 0.2,
        "p_cam_lat": [0.34, 0.33, 0.33],
        "p_cam_fwd": [0.33, 0.34, 0.33],
        "p_cam_yaw": [0.33, 0.34, 0.33],
        "p_obj_moved": 0.5,
        "p_obj_lat": [0.5, 0.5],
        "p_obj_depth": [0.5, 0.5],
    }
    txt = format_learned_grounding(uncertain, confidence_threshold=0.55)
    assert "abstained" in txt.lower()

    confident = {
        "p_cam_static": 0.05,
        "p_cam_lat": [0.05, 0.10, 0.85],
        "p_cam_fwd": [0.05, 0.15, 0.80],
        "p_cam_yaw": [0.88, 0.08, 0.04],
        "p_obj_moved": 0.90,
        "p_obj_lat": [0.82, 0.18],
        "p_obj_depth": [0.20, 0.80],
        "obj_3d_cam2": [-0.5, 0.0, 1.2],
        "obj_attn_conf": 0.32,
    }
    txt2 = format_learned_grounding(confident, confidence_threshold=0.55)
    assert "translated right" in txt2 and "translated forward" in txt2 and "turned left" in txt2
    assert "moved left" in txt2 and "away from the camera" in txt2
    assert "front-left" in txt2


def test_mmsi_eval_utils():
    from idea6_geoground_vggt.mmsi_eval_utils import (
        exact_mcnemar_p,
        extract_question_stem,
        paired_stratified_bootstrap,
        parse_answer_letter,
    )

    q = "Where is the toilet?\nOptions: A: back right, B: front right, C: front left, D: back left"
    assert extract_question_stem(q) == "Where is the toilet?"
    assert parse_answer_letter("The answer is ``B``.") == ("B", 0)
    assert parse_answer_letter("Final answer: `C`") == ("C", 1)
    assert parse_answer_letter("D") == ("D", 3)
    assert parse_answer_letter("unclear response") == (None, None)

    assert abs(exact_mcnemar_p(10, 0) - 2.0 * (0.5**10)) < 1e-9
    assert exact_mcnemar_p(5, 5) == 1.0

    ca = {1: 1, 2: 1, 3: 1, 4: 0}
    cb = {1: 0, 2: 0, 3: 1, 4: 0}
    cats = {1: "c1", 2: "c1", 3: "c2", 4: "c2"}
    bs = paired_stratified_bootstrap(ca, cb, cats, n_resamples=500, seed=0)
    assert bs["mean_diff"] == 0.5
    assert bs["corrected"] == 2 and bs["introduced"] == 0


def test_continuous_vggt_projector_and_hook():
    from idea6_geoground_vggt.vggt_projector import (
        NUM_GEO_TOKENS,
        ContinuousVGGTProjector,
        inject_geo_tokens_hook,
    )

    torch.manual_seed(0)
    B, H = 2, 128
    feats = dict(
        vggt_patch=torch.randn(B, 2, 64, 2048),
        vggt_cam=torch.randn(B, 2, 2048),
        pts_cam1=torch.randn(B, 2, 64, 3),
        pts_cam2=torch.randn(B, 2, 64, 3),
        pts_conf=torch.rand(B, 2, 64, 1) + 0.5,
        R2=torch.eye(3).unsqueeze(0).expand(B, -1, -1).clone(),
        t2=torch.randn(B, 3),
    )

    # 1. Verify gradient flows cleanly through frozen embed_tokens via hook
    proj = ContinuousVGGTProjector(llm_hidden_dim=H, mode="vggt")
    embed = torch.nn.Embedding(100, H)
    for p in embed.parameters():
        p.requires_grad = False

    placeholder_id = 99
    input_ids = torch.full((B, NUM_GEO_TOKENS + 6), 5, dtype=torch.long)
    input_ids[:, 2 : 2 + NUM_GEO_TOKENS] = placeholder_id

    geo_tokens = proj(**feats)
    assert geo_tokens.shape == (B, NUM_GEO_TOKENS, H)

    with inject_geo_tokens_hook(embed, placeholder_id, geo_tokens):
        out = embed(input_ids)
        # During decode step (no placeholder tokens), hook is an exact no-op
        decode_out = embed(torch.tensor([[7], [8]]))
    assert torch.allclose(out[:, 2 : 2 + NUM_GEO_TOKENS, :], geo_tokens, atol=1e-6)
    assert decode_out.shape == (B, 1, H)

    loss = out.pow(2).mean()
    loss.backward()
    assert proj.cam_proj[1].weight.grad is not None
    assert proj.patch_proj[1].weight.grad is not None
    assert proj.geo_scale.grad is not None

    # 2. Verify no_vggt mode ignores VGGT features completely
    proj_nov = ContinuousVGGTProjector(llm_hidden_dim=H, mode="no_vggt").eval()
    g1 = proj_nov(**feats)
    feats_pert = dict(feats, vggt_patch=torch.randn_like(feats["vggt_patch"]), t2=torch.randn_like(feats["t2"]))
    g2 = proj_nov(**feats_pert)
    assert torch.allclose(g1, g2, atol=1e-6)


