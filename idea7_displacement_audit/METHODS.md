# Cohort, units and reproduction

## Selection and blinding

The source pool consists of the complete public MOVi-D 128×128 test shards 1–2 and MOVi-E test shards 4–11 (version 1.0.0). Earlier work cached 156 records from these shards. Selection excluded every numeric scene ID present in either 24-pair manifest, even across D/E, before enumerating pairs. This left 122 source folders. The 48 selected scenes and all 96 RGB hashes are distinct and disjoint from both pilots. These are fresh scenes from a previously used dataset and shard pool. Sampling favors visible, identifiable targets. Population prevalence and transfer to real video remain open.

The sampling unit is one named instance and one frame pair per scene. The asset ID must occur once in the scene. Endpoints must be at least 8 frames apart, show at least 100 target pixels and have center projections inside the central 90% of each image dimension. The projected center must lie within 0.075 normalized Euclidean distance of the mask centroid. Mask motion and projected center motion must give the same image label. We exclude image displacements within 0.005 of the absolute image threshold, and scene displacements within 0.005 of the absolute scene threshold. All scene labels come from world-center motion dotted with the first camera's right axis. Reprojecting all centers from world poses had to agree with the published image positions to within 0.0001 image widths.

A deterministic maximum-weight assignment fills 12 slots per absolute horizontal scene-motion band. Boundaries are 0.05, 0.20 and 0.50 simulator units, inclusive on the lower band. Each moving band has 6 left and 6 right targets. Within band, the assignment prefers coverage of static and moving cameras and endpoint target rotations above and below 15°. The score then favors greater visible area and assets with existing human-readable aliases. A moving camera translates more than 0.15 units or turns more than 3°. Static cameras translate at most 0.00001 units and turn at most 0.001°. Intermediate-motion cameras are excluded. Object rotation is the shortest endpoint quaternion angle, so spins that return to the initial orientation are invisible to this measure. Scene-still refers to the horizontal endpoint displacement. It permits rotation and off-axis translation.

Source asset IDs and view-1 mask outlines were used to write the remaining human-readable target phrases before inference. The first and second views sent to the grounder are unmarked RGBs. An opaque sequence ID is used for transport and restored to the scene ID after inference. The only model inputs are a phrase and two images. The app passes an empty routing list. All four grounder variants share localization, depth and flow. Qwen's original localization and crop-verification calls remain in the grounder. No reader or training job was run. The held-out MMSI-Bench was never opened.

[Selection code](prepare.py) · [Manifest with source and RGB checksums](fresh/pairs.jsonl) · [Development candidate](lock.json) · [Pre-inference hashes](freeze.json)

## Coordinate and scale check

The first camera defines the scene axes, with +x right, +y down and +z forward. Each XYZ endpoint starts in its own camera. For a point fixed in the scene, the inter-camera map is p₂ = R₂₁p₁ + t₂₁. The horizontal center displacement is the first component of R₂₁ᵀ(p₂ − t₂₁) − p₁. Image displacement is u₂ − u₁ in normalized unpadded widths. The deployed reader calls a displacement still when its absolute value is at most 0.02 in image space or 0.05 in the respective scene-coordinate system. Both a transpose-based reader and an independent linear solve reproduce the labels.

The simulator supplies object centers of mass. The grounder estimates mask centroids in 2D and lifts visible surfaces in 3D. Its full arm takes componentwise medians of cycle-consistent RAFT surface matches when sufficient correspondences exist, otherwise it uses independent silhouette depth medians. The background procedure can correct relative depth scale between views. All 3D endpoints and pose translation then receive the same per-pair multiplier, 5 divided by the positive in-content view-1 median VGGT depth. The resulting scene coordinates have an arbitrary canonical length unit.

For **offline oracle scale alignment**, we retrieved the hashed original TFRecord of every audited scene, verified its view-1 RGB hash, decoded its uint16 ray-depth image using the published scene depth range, and converted each ray length to optical-axis depth. For normalized square-image coordinates u,v at pixel centers and focal length f in image widths, axial depth equals ray length divided by √(1 + ((u−0.5)/f)² + ((v−0.5)/f)²). The simulator median over view 1 divided by 5 therefore maps a canonical unit to simulator length. Both endpoints and translation receive this factor. Rotation and image coordinates retain their original definitions. This matches the reference scene depth without fitting to target displacement or camera translation and works with static cameras. The oracle uses privileged test information and cannot serve as a deployable correction. It matches one statistic across 128×128 truth and 518×518 prediction. It cannot correct intrinsic errors, local depth distortion, or a surface patch offset from a rotating center of mass. [Kubric feature definitions](https://github.com/google-research/kubric/blob/main/challenges/movi/movi_d.py) · [Depth extraction](oracle_depth.py) · [Per-scene scales](oracle_depth.jsonl)

The offline swap analysis uses three combinations in simulator units: aligned predicted endpoints and pose, aligned predicted endpoints with true pose, and true centers with aligned predicted pose. Both true components reproduce all verified labels. A single swap can correct a label by compensating another error. The true-center swap also supplies correct target identity and depth. The true-pose swap leaves the grounder's view-2 depth correction in its endpoints. Counts describe label recovery and do not identify a causal module. The raw-pose ablation also changes the inter-view scale correction on moving cameras.

At the archived five-decimal scalar reporting precision, “near zero” means |Δx| < 0.000005. Threshold scoring uses full stored floating-point evidence. For a true moving target, a wrong sign is counted even when it falls inside the still band. The four motion classes are mutually exclusive. A false-still that becomes wrong-direction motion counts as a removed still call and as a continuing error. A paired win or loss requires the two-frame answer to change correctness for the same ID.

## Frozen implementation and compute

The configuration preserves the original two-view transfer function, its image, attached caches, weights and thresholds. It uses VGGT-1B at 518×518, torchvision RAFT-Large default weights, GroundingDINO-base, SAM2.1 Hiera Large and Qwen3-VL-8B-Instruct for grounding. The source pins VGGT and Qwen revisions. Some other dependencies and weights resolve through the existing Modal image or upstream defaults, so rebuilding from a cold cache does not guarantee bitwise identity. Each request reserves one NVIDIA L40S, four CPUs and 32 GiB configured memory, with a maximum of one container. The reported worker timer includes model loads and all grounder stages. Billing, utilization and pure GPU kernel time were not measured. All cohort preparation, depth extraction, scoring and plotting ran on the local CPU in the 11777-project Conda environment.

## Reproduction

Run from the repository root using the project Conda environment. With the delivered predictions and oracle summaries, scoring requires no network or GPU.

```bash
cd /Users/zhengfeili/2026_Fall/11777/11777Project/MMML2026
conda run -n 11777-project python idea7_displacement_audit/score.py
conda run -n 11777-project python idea7_displacement_audit/check.py
```

For a new run preserving the delivered cache, copy the experiment inputs to a separate copy of this repository at the same relative paths, omitting the new experiment's predictions, results and oracle_depth.jsonl. The runner verifies the frozen manifest and the hashes of the grounder sources. With saved RGBs and manifest, inference can start directly. To rebuild selection from public shards as well, run the first three commands below. The fetcher reuses completed shards. Depth extraction verifies every raw TFRecord hash. Both network operations require access to the respective services and GPU inference uses the configured Modal account.

```bash
conda run -n 11777-project python idea7_ref_frame_reader/fetch_movi.py /tmp/idea7-movi-eval24 d 1 3
conda run -n 11777-project python idea7_ref_frame_reader/fetch_movi.py /tmp/idea7-movi-eval24 e 4 12
conda run -n 11777-project python idea7_displacement_audit/prepare.py
conda run -n 11777-project python idea7_displacement_audit/infer.py
conda run -n 11777-project python idea7_displacement_audit/oracle_depth.py
conda run -n 11777-project python idea7_displacement_audit/score.py
conda run -n 11777-project python idea7_displacement_audit/check.py
```
