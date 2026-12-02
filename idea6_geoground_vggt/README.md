# Idea 6: Learned Multimodal 3D Grounding (`GeoGround-VGGT`)

Self-contained exploratory research package for 11-777 Multimodal Machine Learning.

## Scope & Protocol
- **Core Hypothesis:** A lightweight language-conditioned geometric grounding module (`GeoGround-VGGT`) that fuses VGGT-1B multi-view 3D geometric tokens with language-aligned visual semantics (`SigLIP`), trained strictly on public non-MMSI spatial QA data (`array/SAT`), can serve as a callable spatial grounding tool that outperforms both raw frozen `Qwen3-VL-8B-Instruct` and hand-crafted VGGT pose-to-text hints on held-out MMSI-Bench camera-anchored spatial categories.
- **Strict Test Isolation:** `data/MMSI_Bench.parquet` is test-only (zero training, zero hyperparameter/threshold tuning, no multiple-choice options passed to the grounding tool).
- **Target Held-Out MMSI-Bench Slice ($N=253$, all 2-image):**
  - `Motion (Cam.)` ($N=74$)
  - `Positional Relationship (Cam.–Cam.)` ($N=93$)
  - `Positional Relationship (Cam.–Obj.)` ($N=86$)
- **Compute:** Modal (`mmml-idea6-geoground-vggt` volume), targeting <$20 total budget.
