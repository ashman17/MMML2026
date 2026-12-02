"""Continuous VGGT-to-VLM Geometric Token Projector & MRoPE-safe embedding injection hook.

Pivot C (triggered by Gate 2):
Replaces the lossy discrete SAT text-classifier bottleneck with 34 continuous 3D geometric
tokens injected directly into Qwen3-VL-8B's LLM embedding space via a differentiable hook
on `embed_tokens`:
  - 2 Camera-Geometry tokens: VGGT camera tokens (2048-d) + full 22-d SE(3) relative pose
    (preserving yaw, pitch, roll, arbitrary rotation angles, and translation vector).
  - 32 Dense 3D Scene tokens (4x4 per view x 2 views): spatially pooled VGGT alternating-attention
    patch tokens (2048-d) + scale-normalized 3D point coordinates in BOTH Camera 1 & Camera 2
    frames + log confidence (7-d) + 2D sinusoidal position + view embedding.

Controlled modes (100% matched token count = 34, matched prompt, matched optimizer/steps):
  - mode="vggt"    : Continuous VGGT-1B 3D geometric tokens projected into VLM space.
  - mode="no_vggt" : Learnable constant prefix tokens (exact equal-token / equal-step control,
                     zero VGGT geometric input).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import build_2d_sincos_pos_embed, encode_relative_pose

ProjectorMode = Literal["vggt", "no_vggt"]

NUM_GEO_TOKENS = 34  # 2 camera tokens + 2 * (4x4) spatial 3D tokens


class ContinuousVGGTProjector(nn.Module):
    """Projects pre-extracted VGGT-1B 3D representations into K=34 VLM hidden-dim tokens."""

    def __init__(
        self,
        llm_hidden_dim: int = 4096,
        vggt_dim: int = 2048,
        d_mid: int = 512,
        in_grid: int = 8,
        out_grid: int = 4,
        mode: ProjectorMode = "vggt",
        dropout: float = 0.05,
    ):
        super().__init__()
        self.mode: ProjectorMode = mode
        self.llm_hidden_dim = llm_hidden_dim
        self.in_grid = in_grid
        self.out_grid = out_grid
        self.num_tokens = 2 + 2 * (out_grid * out_grid)
        assert self.num_tokens == NUM_GEO_TOKENS

        # Learnable base prefix tokens (used alone in no_vggt control; residual anchor in vggt mode)
        self.base_prefix = nn.Parameter(torch.randn(1, self.num_tokens, llm_hidden_dim) * 0.02)

        if mode == "vggt":
            self.cam_proj = nn.Sequential(
                nn.LayerNorm(vggt_dim + 22),
                nn.Linear(vggt_dim + 22, d_mid),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_mid, llm_hidden_dim),
            )
            self.patch_proj = nn.Sequential(
                nn.LayerNorm(vggt_dim + 7),
                nn.Linear(vggt_dim + 7, d_mid),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_mid, llm_hidden_dim),
            )
            self.view_embed = nn.Embedding(2, llm_hidden_dim)
            self.register_buffer(
                "pos2d", build_2d_sincos_pos_embed(out_grid, llm_hidden_dim), persistent=False
            )
            self.out_norm = nn.LayerNorm(llm_hidden_dim)
            # Zero-init residual scale so at step 0 the frozen VLM starts near its native behavior!
            self.geo_scale = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        vggt_patch: torch.Tensor,  # (B, 2, 64, 2048)
        vggt_cam: torch.Tensor,    # (B, 2, 2048)
        pts_cam1: torch.Tensor,    # (B, 2, 64, 3)
        pts_cam2: torch.Tensor,    # (B, 2, 64, 3)
        pts_conf: torch.Tensor,    # (B, 2, 64, 1)
        R2: torch.Tensor,          # (B, 3, 3)
        t2: torch.Tensor,          # (B, 3)
    ) -> torch.Tensor:
        B = vggt_cam.shape[0]
        device = vggt_cam.device
        prefix = self.base_prefix.expand(B, -1, -1)

        if self.mode == "no_vggt":
            return prefix

        # 1. Camera tokens: (B, 2, 2048) + 22-d SE(3) relative pose -> (B, 2, llm_hidden_dim)
        pose_vec = encode_relative_pose(R2, t2)  # (B, 22)
        pose_rep = pose_vec.unsqueeze(1).expand(B, 2, 22)
        cam_in = torch.cat([vggt_cam.float(), pose_rep], dim=-1)  # (B, 2, 2070)
        v_ids = torch.tensor([0, 1], device=device)
        v_emb = self.view_embed(v_ids).unsqueeze(0).expand(B, 2, -1)
        cam_tok = self.cam_proj(cam_in) + v_emb  # (B, 2, H)

        # 2. Spatial 3D patch tokens: pool 8x8 -> 4x4 per view (32 tokens total)
        scale = pts_cam1.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-3)
        p1_n = (pts_cam1.float() / scale).clamp(-5.0, 5.0)
        p2_n = (pts_cam2.float() / scale).clamp(-5.0, 5.0)
        c_log = torch.log1p(pts_conf.float().clamp(min=0.0, max=50.0))
        sp_in = torch.cat([vggt_patch.float(), p1_n, p2_n, c_log], dim=-1)  # (B, 2, 64, 2055)

        sp_2d = sp_in.reshape(B * 2, self.in_grid, self.in_grid, -1).permute(0, 3, 1, 2)
        sp_pool = (
            F.adaptive_avg_pool2d(sp_2d, (self.out_grid, self.out_grid))
            .permute(0, 2, 3, 1)
            .reshape(B, 2, self.out_grid * self.out_grid, -1)
        )  # (B, 2, 16, 2055)

        pos2d = self.pos2d.unsqueeze(0).unsqueeze(0).expand(B, 2, self.out_grid * self.out_grid, -1)
        patch_tok = self.patch_proj(sp_pool) + pos2d + v_emb.unsqueeze(2)
        patch_tok = patch_tok.reshape(B, 2 * self.out_grid * self.out_grid, -1)  # (B, 32, H)

        geo_tok = self.out_norm(torch.cat([cam_tok, patch_tok], dim=1))  # (B, 34, H)
        return prefix + self.geo_scale * geo_tok


@contextmanager
def inject_geo_tokens_hook(
    embed_module: nn.Module,
    placeholder_token_id: int,
    geo_tokens: torch.Tensor,
) -> Iterator[None]:
    """Differentiable forward hook on LLM `embed_tokens` replacing placeholder IDs with `geo_tokens`.

    Works cleanly with Qwen3-VL's native MRoPE, vision token merging, PEFT LoRA, and grad checkpointing.
    During autoregressive generation (decode step where input_ids has length 1 with no placeholders),
    the hook is an exact no-op.
    """
    def _hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
        input_ids = inputs[0]
        mask = input_ids == placeholder_token_id
        if not mask.any():
            return output
        out = output.clone()
        B = input_ids.shape[0]
        g = geo_tokens.to(dtype=out.dtype, device=out.device)
        for b in range(B):
            pos = mask[b].nonzero(as_tuple=True)[0]
            if pos.numel() == g.shape[1]:
                out[b, pos, :] = g[b]
            elif pos.numel() > 0:
                raise ValueError(
                    f"Expected {g.shape[1]} placeholder tokens in sample {b}, found {pos.numel()}"
                )
        return out

    handle = embed_module.register_forward_hook(_hook)
    try:
        yield
    finally:
        handle.remove()
