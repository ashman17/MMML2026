"""GeoGround-VGGT (v2): Modality-Scoped Multimodal Cross-Attention Grounding Module.

Key scientific design (motivated by Gate 1a ablation):
1. Modality-Scoped Camera Branch (`[CAM_MOTION_Q]`):
   Intrinsic cross-view camera geometry (Image 1 -> Image 2) must NOT depend on question phrasing;
   naive language conditioning caused catastrophic template shortcutting ("move" vs "rotate":
   0.0% cam_lat / 13.8% cam_yaw under 1-word wording shift). Here `[CAM_MOTION_Q]` attends purely
   to VGGT camera tokens, relative SE(3) pose, and 3D spatial tokens (or SigLIP2 visual patches
   only in `no_vggt` control).
2. Language-Grounded 3D Cross-View Object Branch (`[OBJ_MOTION_Q]`, `[OBJ_REL_Q]`):
   Fuses open-vocabulary SigLIP2 query-patch localization with VGGT 3D point maps in BOTH
   Camera 1 and Camera 2 frames, explicitly computing the camera-motion-compensated 3D object
   displacement vector:
       Delta_X_obj^(1) = X_obj_view2^(1) - X_obj_view1^(1)
   alongside attention-pooled cross-view semantic & geometric feature differences.

Controlled modes (identical parameter shapes & training loop):
  - "full"      : GeoGround-VGGT (Modality-scoped VGGT 3D geometry x SigLIP2 language semantics)
  - "no_vggt"   : Semantic-Only Control (zeroes all VGGT geometric streams; keeps SigLIP2 + 2D pos)
  - "vggt_only" : Vision-Geometry-Only Control (zeroes SigLIP2 semantic & language streams)
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .labels import IGNORE_INDEX

ModelMode = Literal["full", "no_vggt", "vggt_only"]


def build_2d_sincos_pos_embed(grid_size: int, dim: int, device: torch.device | None = None) -> torch.Tensor:
    assert dim % 4 == 0, "dim must be divisible by 4"
    quarter = dim // 4
    ys = torch.arange(grid_size, dtype=torch.float32, device=device)
    xs = torch.arange(grid_size, dtype=torch.float32, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gy = gy.reshape(-1, 1)
    gx = gx.reshape(-1, 1)

    omega = torch.exp(torch.arange(quarter, dtype=torch.float32, device=device) * (-math.log(10000.0) / quarter))
    out_y = torch.cat([torch.sin(gy * omega), torch.cos(gy * omega)], dim=-1)
    out_x = torch.cat([torch.sin(gx * omega), torch.cos(gx * omega)], dim=-1)
    return torch.cat([out_y, out_x], dim=-1)


def build_2d_coords(grid_size: int, device: torch.device | None = None) -> torch.Tensor:
    """Normalized 2D patch center coordinates (u, v) in [-1, 1], shape (G*G, 2)."""
    lin = torch.linspace(-1.0 + 1.0 / grid_size, 1.0 - 1.0 / grid_size, grid_size, device=device)
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # (N_p, 2) -> (u=right, v=down)


def encode_relative_pose(R2: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
    """Convert VGGT Camera 2 extrinsic (R2: [B,3,3], t2: [B,3]) into a 22-d geometric vector."""
    B = R2.shape[0]
    R = R2.float()
    t = t2.float()
    t_norm = t / (t.norm(dim=-1, keepdim=True).clamp(min=1e-6))
    c2 = -torch.bmm(R.transpose(1, 2), t.unsqueeze(-1)).squeeze(-1)
    c2_norm = c2 / (c2.norm(dim=-1, keepdim=True).clamp(min=1e-6))
    d2 = R[:, 2, :]
    yaw = torch.atan2(d2[:, 0], d2[:, 2])
    pitch = torch.atan2(-d2[:, 1], torch.hypot(d2[:, 0], d2[:, 2]).clamp(min=1e-6))
    angles = torch.stack([torch.sin(yaw), torch.cos(yaw), torch.sin(pitch), torch.cos(pitch)], dim=-1)
    return torch.cat([R.reshape(B, 9), t.clamp(-5.0, 5.0), t_norm, c2_norm, angles], dim=-1)


class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.15):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, attn_w = self.cross_attn(
            self.norm_q(queries),
            self.norm_kv(memory),
            self.norm_kv(memory),
            need_weights=True,
            average_attn_weights=True,
        )
        queries = queries + out
        queries = queries + self.ffn(self.norm_ff(queries))
        return queries, attn_w


class GeoGroundVGGT(nn.Module):
    """Modality-scoped language-conditioned multimodal 3D grounding module."""

    def __init__(
        self,
        vggt_dim: int = 2048,
        siglip_dim: int = 1152,
        d_model: int = 256,
        grid_size: int = 8,
        n_layers: int = 2,
        n_heads: int = 8,
        dropout: float = 0.15,
        mode: ModelMode = "full",
    ):
        super().__init__()
        self.mode: ModelMode = mode
        self.grid_size = grid_size
        self.n_patches = grid_size * grid_size
        self.d_model = d_model

        # Shared geometric encoders (zeroed in no_vggt mode)
        self.vggt_patch_proj = nn.Sequential(nn.LayerNorm(vggt_dim), nn.Linear(vggt_dim, d_model))
        self.vggt_cam_proj = nn.Sequential(nn.LayerNorm(vggt_dim), nn.Linear(vggt_dim, d_model))
        self.pts3d_proj = nn.Sequential(nn.Linear(7, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, d_model))
        self.pose_proj = nn.Sequential(nn.Linear(22, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        # Semantic-language encoders (zeroed in vggt_only mode)
        self.siglip_patch_proj = nn.Sequential(nn.LayerNorm(siglip_dim), nn.Linear(siglip_dim, d_model))
        self.sim_proj = nn.Sequential(nn.Linear(4, d_model // 4), nn.GELU(), nn.Linear(d_model // 4, d_model))
        self.query_proj = nn.Sequential(
            nn.LayerNorm(siglip_dim), nn.Linear(siglip_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        # Learned alignment between SigLIP2 patch space (pre-MAP head) and text embedding space
        self.patch_align = nn.Linear(siglip_dim, d_model, bias=False)
        self.query_align = nn.Linear(siglip_dim, d_model, bias=False)

        # Learned per-patch localization scorer (produces crisp View-1 & View-2 object masks)
        self.loc_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        # Learnable temperature blending zero-shot SigLIP similarity with learned localization logits
        self.sim_logit_scale = nn.Parameter(torch.tensor(12.0))

        # Explicit 3D + 2D displacement encoder for queried object:
        # [X1_c1(3), X2_c1(3), dX_c1(3), |dX|(1), uv1(2), uv2(2), duv(2), conf1(1), conf2(1), max_sim1(1), max_sim2(1)] = 20 dims
        self.disp_proj = nn.Sequential(
            nn.Linear(20, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.obj_fuse_proj = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
        )

        # Shared spatial & view embeddings
        self.view_embed = nn.Embedding(2, d_model)
        self.register_buffer("pos_embed_2d", build_2d_sincos_pos_embed(grid_size, d_model), persistent=False)
        self.register_buffer("coords_2d", build_2d_coords(grid_size), persistent=False)

        self.cam_mem_norm = nn.LayerNorm(d_model)
        self.obj_mem_norm = nn.LayerNorm(d_model)

        # Branch A: Language-free camera motion query token (immune to question-wording shortcuts!)
        self.cam_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cam_blocks = nn.ModuleList(
            [CrossAttentionLayer(d_model, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)]
        )

        # Branch B: Language-conditioned object motion & grounding query tokens
        self.obj_queries = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.obj_blocks = nn.ModuleList(
            [CrossAttentionLayer(d_model, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)]
        )

        def _head(out_dim: int) -> nn.Module:
            return nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, out_dim),
            )

        self.head_cam_lat = _head(3)
        self.head_cam_fwd = _head(3)
        self.head_cam_yaw = _head(3)
        self.head_cam_static = _head(2)

        self.head_obj_moved = _head(2)
        self.head_obj_lat = _head(2)
        self.head_obj_depth = _head(2)

    def forward(
        self,
        vggt_patch: torch.Tensor,   # (B, 2, N_p, 2048)
        vggt_cam: torch.Tensor,     # (B, 2, 2048)
        pts_cam1: torch.Tensor,     # (B, 2, N_p, 3)
        pts_cam2: torch.Tensor,     # (B, 2, N_p, 3)
        pts_conf: torch.Tensor,     # (B, 2, N_p, 1)
        R2: torch.Tensor,           # (B, 3, 3)
        t2: torch.Tensor,           # (B, 3)
        siglip_patch: torch.Tensor, # (B, 2, N_p, 1152)
        query_emb: torch.Tensor,    # (B, 1152)
    ) -> dict[str, torch.Tensor]:
        B, V, N_p, _ = vggt_patch.shape
        assert V == 2 and N_p == self.n_patches, f"Expected (B,2,{self.n_patches},D), got {vggt_patch.shape}"

        use_vggt = self.mode in ("full", "vggt_only")
        use_sem = self.mode in ("full", "no_vggt")
        device = vggt_patch.device

        pos2d = self.pos_embed_2d.unsqueeze(0).unsqueeze(0).expand(B, 2, N_p, self.d_model)
        v_ids = torch.tensor([0, 1], device=device)
        v_emb = self.view_embed(v_ids).view(1, 2, 1, self.d_model)

        # Geometric spatial features
        geo_spatial = torch.zeros(B, 2, N_p, self.d_model, device=device, dtype=torch.float32)
        p1_n = torch.zeros(B, 2, N_p, 3, device=device, dtype=torch.float32)
        p2_n = torch.zeros(B, 2, N_p, 3, device=device, dtype=torch.float32)
        pose_emb = torch.zeros(B, self.d_model, device=device, dtype=torch.float32)
        cam_tok = self.view_embed(v_ids).unsqueeze(0).expand(B, 2, self.d_model)

        if use_vggt:
            scale = pts_cam1.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-3)
            p1_n = (pts_cam1.float() / scale).clamp(-5.0, 5.0)
            p2_n = (pts_cam2.float() / scale).clamp(-5.0, 5.0)
            c_log = torch.log1p(pts_conf.float().clamp(min=0.0, max=50.0))
            pts_feat = torch.cat([p1_n, p2_n, c_log], dim=-1)

            geo_spatial = self.vggt_patch_proj(vggt_patch.float()) + self.pts3d_proj(pts_feat)
            pose_vec = encode_relative_pose(R2, t2)
            pose_emb = self.pose_proj(pose_vec)
            cam_tok = cam_tok + self.vggt_cam_proj(vggt_cam.float()) + pose_emb.unsqueeze(1)

        # Semantic-language spatial features
        sem_spatial = torch.zeros(B, 2, N_p, self.d_model, device=device, dtype=torch.float32)
        sim_raw = torch.zeros(B, 2, N_p, 1, device=device, dtype=torch.float32)
        q_cond = torch.zeros(B, self.d_model, device=device, dtype=torch.float32)

        if use_sem:
            s_norm = F.normalize(siglip_patch.float(), dim=-1)
            q_norm = F.normalize(query_emb.float(), dim=-1).view(B, 1, 1, -1)
            sim_raw = (s_norm * q_norm).sum(dim=-1, keepdim=True)  # (B, 2, N_p, 1)
            # Learned patch-to-text alignment (handles SigLIP2 pre-MAP patch rotation)
            pa = F.normalize(self.patch_align(siglip_patch.float()), dim=-1)
            qa = F.normalize(self.query_align(query_emb.float()), dim=-1).view(B, 1, 1, -1)
            sim_learned = (pa * qa).sum(dim=-1, keepdim=True)  # (B, 2, N_p, 1)
            sim_comb = 0.5 * (sim_raw + sim_learned)
            sim_centered = sim_comb - sim_comb.mean(dim=2, keepdim=True)
            sim_soft = F.softmax(sim_comb * 15.0, dim=2) * float(N_p)
            sem_spatial = self.siglip_patch_proj(siglip_patch.float()) + self.sim_proj(
                torch.cat([sim_raw, sim_learned, sim_centered, sim_soft], dim=-1)
            )
            q_cond = self.query_proj(query_emb.float())
            sim_raw = sim_comb

        # =====================================================================
        # BRANCH A: Modality-Scoped Camera Motion / Relative Pose (NO query_emb!)
        # In "full" and "vggt_only", uses pure VGGT 3D geometry so question phrasing
        # ("move" vs "rotate") can NEVER hijack camera geometry predictions.
        # In "no_vggt", uses visual-only SigLIP2 patches (still no query_emb shortcut!).
        # =====================================================================
        if use_vggt:
            cam_spatial = pos2d + v_emb + geo_spatial
        else:
            cam_spatial = pos2d + v_emb + self.siglip_patch_proj(siglip_patch.float())

        cam_memory = self.cam_mem_norm(
            torch.cat([cam_tok, cam_spatial.reshape(B, 2 * N_p, self.d_model)], dim=1)
        )
        q_cam_seq = self.cam_query.expand(B, -1, -1)
        for blk in self.cam_blocks:
            q_cam_seq, _ = blk(q_cam_seq, cam_memory)
        q_cam = q_cam_seq[:, 0, :] + pose_emb

        # =====================================================================
        # BRANCH B: Language-Grounded Cross-View Object Motion & 3D Localization
        # =====================================================================
        obj_spatial = pos2d + v_emb + geo_spatial + sem_spatial  # (B, 2, N_p, d_model)

        # Per-view object localization distribution w_v over the 64 spatial patches
        loc_logits = self.loc_head(obj_spatial).squeeze(-1)  # (B, 2, N_p)
        if use_sem:
            loc_logits = loc_logits + self.sim_logit_scale.clamp(1.0, 30.0) * sim_raw.squeeze(-1)
        w_view = F.softmax(loc_logits, dim=-1)  # (B, 2, N_p)

        # Confidence-weighted 3D localization per view (in Camera 1 frame) -> explicit 3D displacement!
        coords2d = self.coords_2d.unsqueeze(0).expand(B, N_p, 2)  # (B, N_p, 2)
        uv1 = torch.bmm(w_view[:, 0:1, :], coords2d).squeeze(1)  # (B, 2)
        uv2 = torch.bmm(w_view[:, 1:2, :], coords2d).squeeze(1)  # (B, 2)
        duv = uv2 - uv1  # (B, 2)

        if use_vggt:
            c1_w = (w_view[:, 0, :] * pts_conf[:, 0, :, 0].float().clamp(min=1e-4))
            c1_w = c1_w / c1_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            c2_w = (w_view[:, 1, :] * pts_conf[:, 1, :, 0].float().clamp(min=1e-4))
            c2_w = c2_w / c2_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

            X1_c1 = torch.bmm(c1_w.unsqueeze(1), p1_n[:, 0, :, :]).squeeze(1)  # (B, 3)
            X2_c1 = torch.bmm(c2_w.unsqueeze(1), p1_n[:, 1, :, :]).squeeze(1)  # (B, 3)
            dX_c1 = X2_c1 - X1_c1  # Camera-motion-compensated 3D displacement in Camera 1 frame!
            dX_norm = dX_c1.norm(dim=-1, keepdim=True)

            conf1 = (w_view[:, 0, :] * pts_conf[:, 0, :, 0].float()).sum(dim=-1, keepdim=True).clamp(0.0, 20.0)
            conf2 = (w_view[:, 1, :] * pts_conf[:, 1, :, 0].float()).sum(dim=-1, keepdim=True).clamp(0.0, 20.0)

            # Raw unnormalized 3D object position in Camera 1 & Camera 2 frames for downstream Cam.-Obj.
            # Weight views by peak query similarity (so if object is only visible in View 1, View 1 dominates!)
            if use_sem:
                view_scores = sim_raw.squeeze(-1).amax(dim=-1)  # (B, 2)
                view_w = F.softmax(view_scores * 15.0, dim=-1)  # (B, 2)
            else:
                view_w = torch.full((B, 2), 0.5, device=device)

            raw_X1_c1 = torch.bmm(c1_w.unsqueeze(1), pts_cam1[:, 0, :, :].float()).squeeze(1)
            raw_X2_c1 = torch.bmm(c2_w.unsqueeze(1), pts_cam1[:, 1, :, :].float()).squeeze(1)
            raw_X1_c2 = torch.bmm(c1_w.unsqueeze(1), pts_cam2[:, 0, :, :].float()).squeeze(1)
            raw_X2_c2 = torch.bmm(c2_w.unsqueeze(1), pts_cam2[:, 1, :, :].float()).squeeze(1)

            obj_3d_cam1 = view_w[:, 0:1] * raw_X1_c1 + view_w[:, 1:2] * raw_X2_c1
            obj_3d_cam2 = view_w[:, 0:1] * raw_X1_c2 + view_w[:, 1:2] * raw_X2_c2
            obj_attn_conf = (
                sim_raw.reshape(B, 2 * N_p).amax(dim=-1).clamp(min=0.0, max=1.0)
                if use_sem
                else torch.zeros(B, device=device)
            )
        else:
            X1_c1 = torch.zeros(B, 3, device=device)
            X2_c1 = torch.zeros(B, 3, device=device)
            dX_c1 = torch.zeros(B, 3, device=device)
            dX_norm = torch.zeros(B, 1, device=device)
            conf1 = torch.zeros(B, 1, device=device)
            conf2 = torch.zeros(B, 1, device=device)
            obj_3d_cam1 = torch.zeros(B, 3, device=device)
            obj_3d_cam2 = torch.zeros(B, 3, device=device)
            obj_attn_conf = torch.zeros(B, device=device)

        max_sim1 = sim_raw[:, 0, :, 0].amax(dim=-1, keepdim=True)
        max_sim2 = sim_raw[:, 1, :, 0].amax(dim=-1, keepdim=True)
        disp_vec = torch.cat(
            [X1_c1, X2_c1, dX_c1, dX_norm, uv1, uv2, duv, torch.log1p(conf1), torch.log1p(conf2), max_sim1, max_sim2],
            dim=-1,
        )  # (B, 20)
        disp_emb = self.disp_proj(disp_vec)

        # Attention-pooled token difference between View 2 and View 1 for the localized object
        tok_v1 = torch.bmm(w_view[:, 0:1, :], obj_spatial[:, 0, :, :]).squeeze(1)  # (B, d)
        tok_v2 = torch.bmm(w_view[:, 1:2, :], obj_spatial[:, 1, :, :]).squeeze(1)  # (B, d)
        tok_diff = tok_v2 - tok_v1

        # Cross-attention refinement over full multimodal memory
        obj_memory = self.obj_mem_norm(
            torch.cat([cam_tok, obj_spatial.reshape(B, 2 * N_p, self.d_model)], dim=1)
        )
        q_obj_seq = self.obj_queries.expand(B, -1, -1)
        if use_sem:
            q_obj_seq = q_obj_seq + q_cond.unsqueeze(1)
        for blk in self.obj_blocks:
            q_obj_seq, _ = blk(q_obj_seq, obj_memory)

        q_obj_m = self.obj_fuse_proj(torch.cat([q_obj_seq[:, 0, :], disp_emb, tok_diff], dim=-1))

        return {
            "cam_lat": self.head_cam_lat(q_cam),
            "cam_fwd": self.head_cam_fwd(q_cam),
            "cam_yaw": self.head_cam_yaw(q_cam),
            "cam_static": self.head_cam_static(q_cam),
            "obj_moved": self.head_obj_moved(q_obj_m),
            "obj_lat": self.head_obj_lat(q_obj_m),
            "obj_depth": self.head_obj_depth(q_obj_m),
            "obj_3d_cam1": obj_3d_cam1,
            "obj_3d_cam2": obj_3d_cam2,
            "obj_attn_conf": obj_attn_conf,
            "spatial_attn": w_view,
        }


def compute_multitask_loss(
    outputs: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    label_smoothing: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Masked cross-entropy across all supervised canonical spatial axes."""
    head_weights = {
        "cam_lat": 1.0,
        "cam_fwd": 1.0,
        "cam_yaw": 1.0,
        "cam_static": 0.6,
        "obj_moved": 1.2,
        "obj_lat": 1.5,
        "obj_depth": 1.2,
    }
    total_loss = outputs["cam_lat"].new_tensor(0.0)
    active_w = 0.0
    per_head: dict[str, float] = {}

    for name, w in head_weights.items():
        tgt = targets[name]
        valid = tgt != IGNORE_INDEX
        if valid.any():
            loss_h = F.cross_entropy(
                outputs[name][valid],
                tgt[valid],
                label_smoothing=label_smoothing,
            )
            total_loss = total_loss + w * loss_h
            active_w += w
            per_head[name] = float(loss_h.detach().item())

    if active_w > 0:
        total_loss = total_loss / active_w
    return total_loss, per_head
