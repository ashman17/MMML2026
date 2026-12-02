# Research Report: Zero-Label Multi-View Evidence Recovery for Language-Conditioned Reference Frames

**Directory:** `MMML2026/idea7_ref_frame_grounder/` (strictly isolated; zero modifications to `idea5_*`, `idea6_*`, `idea7_ref_frame_pilot/`, or `idea7_ref_frame_reader/`)  
**Evaluation Integrity:** `MMSI_Bench.parquet` was **100% untouched**. All inference pipelines were strictly blinded to `gold`, `object`, `camera`, `verification`, and `source`, receiving only `(views[0], views[1], target_phrase)`.  
**Total Compute Spend:** **\$0.80 USD** (`~21` cumulative GPU-minutes on a single Modal `L40S`).

---

## 1. Executive Summary & Answer to Core Research Question

**Core Question:** *Can we recover reliable object motion (both image-space and scene-space) from two views without supplying verified locations or motion labels at inference?*

**Answer: Yes — provided two multi-view confounds (autoregressive VLM box copying and grazing-surface 3D drift) are explicitly eliminated, while downstream readout is handled deterministically rather than by direct frozen VLM token decoding.**

1. **Shared 24-Pair Pilot (`idea7_ref_frame_pilot/`, MOVi-D/E `128×128`):**
   - Naive two-image `Qwen3-VL-8B` bbox grounding + raw box `VGGT` pooling (`v1`) achieved only **29.2%–37.5%** deterministic paired accuracy (**0%–8.3%** on divergent pairs where `image != scene`), due to two distinct confounds isolated below.
   - Our zero-label **Grounder v2** (`Single-View Multi-Candidate Qwen3-VL + Bidirectional SAM2-Video Tracking + Zoom-Crop Verification + Cycle-Consistent RAFT Surface & Background RANSAC VGGT Lifting`) lifts deterministic **joint pair accuracy** (both image-space and scene-space correct on the same pair) to **75.0% (`18/24`)** overall, **83.3% (`10/12`) on divergent pairs**, and **100.0% (`8/8`) on camera-only pans past stationary objects** (`uv` median L2 error = `0.0275` image widths = `3.5 px`; `VGGT` median rotation error = `1.01°–1.03°`).
2. **Critical Bottleneck Separation (Grounder vs. Reader — Coordinating with Codex):**
   - Across **both verified simulator evidence** (Codex's `idea7_ref_frame_reader/results/`) **and our v2 predicted evidence**, frozen `Qwen3-VL-8B` collapses on the 4 raw arms (`images`: `29.2%` ver / `29.2%` pred; `+object`: `33.3%` / `29.2%`; `+camera`: `20.8%` / `20.8%`; `+both`: `29.2%` / `25.0%`, with **0/12 on divergent pairs in `+both` even with verified evidence!**).
   - Moving the $R_{21}^\top (p_2 - t_{21})$ coordinate transform out of Qwen (`structured` arm: continuous `image u` and `fixed-scene x`) improves frozen `Qwen3-VL-8B` to **62.5% (`15/24`) verified / 50.0% (`12/24`) predicted**, reaching `10/12` (`83.3%`) on agreeing pairs and `2/4` (`50.0%`) on opposite-direction `both/disagreement` with predicted evidence — **yet frozen `Qwen3-VL-8B` still scores `0/8` (`1/8` with Brief-CoT) on `camera_only` stationary scene answers (`still`) even with exact verified numbers**, replicating Idea 5's dead-band failure (`2/40` on `"roughly unchanged"`).
   - **Implication:** Predicted 3D evidence is already accurate enough for **75.0% overall / 83.3% divergent** deterministic readout, whereas passing raw `(R, t, XYZ)` into a frozen VLM fails at the *reader* stage even with ground-truth geometry.
3. **External Real-Photo & Real-Video Generalization (`N = 67` real pairs across 3 cohorts, 100% MMSI-free):**
   - **`SAT_test` Real Smartphone Object+Camera Motion (`N = 23`):** Cures Idea 6's `GeoGround-VGGT` real-world crash, lifting `obj_lat` (left/right in Camera 1's scene frame) from **`43.5%` (`10/23`) $\rightarrow$ `91.3%` (`21/23`, +47.8 pp)** and `obj_depth` (toward/away) from **`65.0%` (`13/20`) $\rightarrow$ `100.0%` (`20/20`, +35.0 pp)** with zero training.
   - **`Ref-DAVIS17` Multi-Object Real 480p Video (`N = 24`, 12 same-image divergent-motion swap pairs):** Doubles target-mask IoU over Idea 5's `CLIPSeg + Prototype` (**`0.305` $\rightarrow$ `0.614`**), lifting displacement accuracy from **`54.2%` $\rightarrow$ `79.2%`** and same-image phrase-swap both-correct accuracy from **`33.3%` (`4/12`) $\rightarrow$ `58.3%` (`7/12`)**.
   - **`RealEstate10K` Wide-Baseline (`12°–35°`) Real Indoor Walkthrough Pans (`N = 20`, `camera_only` disagreement):** Overall deterministic paired accuracy is `30.0%` (`6/20` vs `0/20` frozen Qwen `+both`), **rising to `60.0%` (`6/10`) whenever `RAFT` cycle-consistent surface flow holds and `85.7%` (`6/7`) when VGGT pose error $\le 3.5^\circ$** (`0/10` when wide-baseline occlusion/mirrors force silhouette-median fallback), validating cycle-consistent flow as an inference-time confidence/abstention signal.

---

## 2. Pipeline Exploration & Isolated Confounds (`MOVi` Shared Pilot, `N = 24`)

### Table 1. Zero-Label Grounder Pipeline Exploration (Evaluated via Exact Deterministic Readout `read_geometry`)

| Pipeline Variant (Zero GT at Inference) | All (`24`) | Disagree (`12`) | Agree (`12`) | `cam_only` (`8`) | `obj_only` (`8`) | `both` (`8`) | `both/dis` (`4`) | Med `uv` Err | Med `R_21` Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Verified Simulator Upper Bound* | *24/24 (100%)* | *12/12 (100%)* | *12/12 (100%)* | *8/8 (100%)* | *8/8 (100%)* | *8/8 (100%)* | *4/4 (100%)* | *0.0000* | *0.00°* |
| `v1`: Paired `Qwen3-VL` Box + Inner60 Depth | 7/24 (29.2%) | 0/12 (0.0%) | 7/12 (58.3%) | 0/8 (0.0%) | 6/8 (75.0%) | 1/8 (12.5%) | 0/4 (0.0%) | 0.0485 | 1.01° |
| `v1`: Paired `Qwen3-VL` Raw Box Mean (`world_pts`) | 9/24 (37.5%) | 1/12 (8.3%) | 8/12 (66.7%) | 1/8 (12.5%) | 6/8 (75.0%) | 2/8 (25.0%) | 0/4 (0.0%) | 0.0485 | 1.01° |
| `v1`: `GroundingDINO` + `SAM2` + `VGGT` | 10/24 (41.7%) | 1/12 (8.3%) | 9/12 (75.0%) | 1/8 (12.5%) | 6/8 (75.0%) | 3/8 (37.5%) | 0/4 (0.0%) | 0.0467 | 1.01° |
| `v1`: Paired `Qwen3-VL` + `SAM2` + `VGGT` | 11/24 (45.8%) | 2/12 (16.7%) | 9/12 (75.0%) | 1/8 (12.5%) | 7/8 (87.5%) | 3/8 (37.5%) | 1/4 (25.0%) | 0.0359 | 1.01° |
| `v1`: Indep `Qwen3-VL` + `SAM2` + `VGGT` | 12/24 (50.0%) | 2/12 (16.7%) | 10/12 (83.3%) | 1/8 (12.5%) | 7/8 (87.5%) | 4/8 (50.0%) | 1/4 (25.0%) | 0.0304 | 1.01° |
| `v1`: Idea 5 `CLIPSeg+Proto` + `VGGT` | 13/24 (54.2%) | 5/12 (41.7%) | 8/12 (66.7%) | 3/8 (37.5%) | 5/8 (62.5%) | 5/8 (62.5%) | 2/4 (50.0%) | 0.0854 | 1.01° |
| `v2` Ablation: `SAM2-Vid` + BG-RANSAC (**No Surf Flow**) | 14/24 (58.3%) | 4/12 (33.3%) | 10/12 (83.3%) | 3/8 (37.5%) | 7/8 (87.5%) | 4/8 (50.0%) | 1/4 (25.0%) | **0.0275** | 1.03° |
| `v2b`: `SAM2-Vid` + Flow-Mask Gate + BG-RANSAC | 17/24 (70.8%) | 8/12 (66.7%) | 9/12 (75.0%) | 7/8 (87.5%) | **7/8 (87.5%)** | 3/8 (37.5%) | 1/4 (25.0%) | **0.0275** | 1.03° |
| **`v2` Primary: `SAM2-Vid` + `RAFT` Surf + BG-RANSAC** | **18/24 (75.0%)** | **10/12 (83.3%)** | 8/12 (66.7%) | **8/8 (100%)** | 6/8 (75.0%) | 4/8 (50.0%) | **2/4 (50.0%)** | **0.0275** | **1.03°** |

### Two Key Confounds Isolated & Solved

1. **Confound 1 — Autoregressive 2-View Box Copy-Paste Bias vs. Single-View Instance Swap:**
   - Inspecting `results/localization_raw_replies.json` revealed that asking `Qwen3-VL-8B` for `{"view1_bbox_2d": [...], "view2_bbox_2d": [...]}` in one JSON caused **literal token copy-pasting** (`view2_bbox == view1_bbox`, $\Delta u = 0.000$) on **10/24 pairs**, collapsing divergent accuracy to `0/12`.
   - Querying `Qwen3-VL-8B` *independently* per view eliminated copy-paste bias (`uv` median error dropped to `0.0304`), while bidirectional `Sam2VideoModel` tracking + `Qwen3-VL` zoom-crop `yes/no` log-odds verification resolved multi-instance swaps (`movi-e-587` LEGO box, `movi-d-814` sneaker, `movi-e-711` bowl), lowering median `uv` error to **`0.0275`** (`87.5%` hit rate $\le 0.075$).
2. **Confound 2 — Grazing-Surface / Partial-Clipping 3D Drift Under Camera Motion (`3/8` $\rightarrow$ `8/8` on `camera_only`):**
   - Holding localization and background-aligned VGGT pose fixed, lifting independent mask medians (`v2_no_flow_surface_only_ransac`) scored only **`3/8` (`37.5%`)** on `camera_only` stationary targets, with residual $\Delta \hat{x}_{\text{scene}}$ systematically opposing image motion ($\operatorname{sign}(\Delta \hat{x}) = -\operatorname{sign}(\Delta u)$) because camera translation/pan exposes a different side of a curved 3D object (or unclips a border-truncated object like `movi-e-605`, where visible pixels grew from `1,387` to `2,382`).
   - Restricting 3D lifting to **cycle-consistent `RAFT` surface correspondences $(q_1 \leftrightarrow q_2)$** inside $(M_1, M_2)$ (`v2_full`) ensures both views lift the **exact same physical surface patch**, jumping `camera_only` from **`3/8` $\rightarrow$ `8/8` (`100.0%`)** and divergent pairs from **`4/12` $\rightarrow$ `10/12` (`83.3%`)** (invariant across `1.0%` vs `1.5%` relative-depth deadbands, and with oracle global scale $s^*$ adding only `+1` pair: `18/24 -> 19/24`).
   - *Subtle Cross-Manifold Finding:* Naively mixing Euclidean simulator 3D centers (`ver_obj`) with VGGT's predicted pose (`pred_cam`) *hurts* accuracy (`18/24 -> 15/24`) because simulator centers sit inside the object volume under true pinhole intrinsics $K_{\text{sim}}$, whereas VGGT's $(\hat{K}, \hat{D}, \hat{R}_{21}, \hat{t}_{21})$ forms a **self-consistent visible-surface projective gauge**.

---

## 3. Verified vs. Predicted Comparison Across Downstream Readout Arms

### Table 2. Paired Accuracy (`Both Questions Correct on Same Image Pair`) — Verified (Codex) vs. Predicted (`v2` Grounder)

| Readout Condition | Verified `All (24)` | **Predicted `All (24)`** | Verified `Disagree (12)` | **Predicted `Disagree (12)`** | Verified `Agree (12)` | **Predicted `Agree (12)`** | Verified `cam_only (8)` | **Predicted `cam_only (8)`** | Verified `both/dis (4)` | **Predicted `both/dis (4)`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. `images` (Images Only, Qwen3-VL)** | 7/24 (29.2%) | **7/24 (29.2%)** | 1/12 (8.3%) | **1/12 (8.3%)** | 6/12 (50.0%) | **6/12 (50.0%)** | 0/8 (0.0%) | **0/8 (0.0%)** | 1/4 (25.0%) | **1/4 (25.0%)** |
| **2. `+object` (2D `uv` + local `XYZ`, Qwen3-VL)** | 8/24 (33.3%) | **7/24 (29.2%)** | 0/12 (0.0%) | **0/12 (0.0%)** | 8/12 (66.7%) | **7/12 (58.3%)** | 0/8 (0.0%) | **0/8 (0.0%)** | 0/4 (0.0%) | **0/4 (0.0%)** |
| **3. `+camera` (`R_21, t_21`, Qwen3-VL)** | 5/24 (20.8%) | **5/24 (20.8%)** | 0/12 (0.0%) | **0/12 (0.0%)** | 5/12 (41.7%) | **5/12 (41.7%)** | 0/8 (0.0%) | **0/8 (0.0%)** | 0/4 (0.0%) | **0/4 (0.0%)** |
| **4. `+both` (`object + camera`, Qwen3-VL)** | 7/24 (29.2%) | **6/24 (25.0%)** | 0/12 (0.0%) | **0/12 (0.0%)** | 7/12 (58.3%) | **6/12 (50.0%)** | 0/8 (0.0%) | **0/8 (0.0%)** | 0/4 (0.0%) | **0/4 (0.0%)** |
| *5. `structured` (`u` & aligned `scene x`, Qwen3-VL)* | 15/24 (62.5%) | **12/24 (50.0%)** | 3/12 (25.0%) | **2/12 (16.7%)** | 12/12 (100%) | **10/12 (83.3%)** | 0/8 (0.0%) | **0/8 (0.0%)** | 3/4 (75.0%) | **2/4 (50.0%)** |
| *6. `structured_scoped` (1-frame only, Qwen3-VL)* | 12/24 (50.0%) | **11/24 (45.8%)** | 3/12 (25.0%) | **1/12 (8.3%)** | 9/12 (75.0%) | **10/12 (83.3%)** | 1/8 (12.5%) | **0/8 (0.0%)** | 2/4 (50.0%) | **1/4 (25.0%)** |
| *7. `structured_cot` (Brief-CoT 96 tok, Qwen3-VL)* | 13/24 (54.2%) | **10/24 (41.7%)** | 4/12 (33.3%) | **2/12 (16.7%)** | 9/12 (75.0%) | **8/12 (66.7%)** | 1/8 (12.5%) | **1/8 (12.5%)** | 3/4 (75.0%) | **1/4 (25.0%)** |
| **8. Deterministic Readout (`read_geometry`)** | **24/24 (100%)** | **18/24 (75.0%)** | **12/12 (100%)** | **10/12 (83.3%)** | **12/12 (100%)** | **8/12 (66.7%)** | **8/8 (100%)** | **8/8 (100%)** | **4/4 (100%)** | **2/4 (50.0%)** |

---

## 4. Explicit 3-Axis Failure Mode Taxonomy

### A. Shared MOVi Pilot (`v2_full`: `6/24` failed pairs; `v2b`: `7/24` failed pairs)
1. **Axis 1 — Object Identity / Phrase Localization (`3/24 = 12.5%` of pairs):**
   - `movi-e-131` (*"multicolored wooden ladybug bead toy"*): Severe 90° 3D tumble exposes hidden interior rainbow beads in View 2; both `Qwen3-VL` and `GroundingDINO` latch onto the adjacent green/red figurine (`uv_err = 0.725`).
   - `movi-d-362` (*"white roll of anti-slip tape"*): Distractor white cylindrical tape/roll in background (`uv_err = 0.553`).
   - `movi-e-292` (*"brown Timberland boat shoe"*): Correct object localized (`uv_err = 0.054`), and **scene motion `+0.0685` (`right`) is recovered**, but SAM2 centroid shift `du = -0.014` falls slightly inside the `0.02` image deadband (`still/right` vs `left/right`).
2. **Axis 2 — Depth / Point-Map & Surface Lifting (`2–3/24 = 8.3%–12.5%` of pairs):**
   - Hollow/slotted geometry (`movi-e-667` *white upright file sorter*) and overlapping shadow regions on large displacements (`movi-d-554` *black Reebok sneaker*): static floor visible through wire slots passes `RAFT` cycle-consistency (`f12 ~ 0`), biasing `v2_full` toward `dx ~ 0` (`still`). Adding the flow-vs-mask displacement consistency gate (`v2b`) fixes `movi-d-554` (`6/8 -> 7/8` on `object_only`), while `movi-e-528` (`dx = -0.040` vs `-0.050` threshold) sits right at the `1%` relative-depth deadband boundary.
3. **Axis 3 — Camera-Frame Alignment (`0–1/24 = 0%–4.2%` with raw VGGT pose; `1.01°` median rotation error):**
   - On `MOVi`, `VGGT-1B` pose estimation is remarkably strong (`23/24` pairs have rotation error `< 4.0°`, median `1.01°`; only `movi-e-711` has `8.51°`, which still gets `right/left` **both correct** in `v2`!). On `movi-e-667`, RANSAC had few unoccluded textured floor matches (`15.1°`), whereas raw VGGT pose had `1.66°`.

### B. Real-Photo Wide-Baseline Failure Modes (`RealEstate10K` `12°–35°` Pans, `N = 20`)
- **Axis 1 (Duplicate Room Furniture, `~25%`):** Rooms with matching armchair/nightstand pairs cause single-view grounding to swap instances across `25°–32°` pans (`rel_dx = 0.48–1.61`).
- **Axis 2 (Specular Mirrors & Wide-Object Partial Clipping, `~30%`):** `mirror` (`rel_dx = -0.91`, virtual reflected depth!) and `2m`-wide beds/sofas partially entering the frustum shift silhouette medians when optical flow breaks (`0/10` on `silhouette_fallback` vs **`6/10` (`60%`) when `flow_consistent_surface` holds**).
- **Axis 3 (Wide-Baseline Pose Drift `> 3.5°`, `~15%`):** When `flow_consistent_surface` holds **and** VGGT rotation error $\le 3.5^\circ$ (`N = 7`), deterministic paired accuracy reaches **`85.7%` (`6/7`)**.

---

## 5. Concrete Recommendations for Next Project Phase (Applying Our Decision Criteria)

1. **Keep the Grounder + Deterministic / Symbolic Transform Outside the Frozen VLM:**
   - Per our pre-registered decision criteria, deterministic readout succeeds on predicted evidence (**`75.0%` overall / `83.3%` divergent / `100.0%` camera-only** on MOVi; **`91.3%` `obj_lat` / `100.0%` `obj_depth`** on real `SAT_test`), whereas frozen `Qwen3-VL-8B` collapses on `+both` (`25.0%` pred / `29.2%` ver) and refuses to output `"still"` (`0/8`) even on verified `structured` coordinates.
   - Therefore, for downstream MMSI-Bench `Motion (Obj.)` transfer, **do not feed raw `(R_21, t_21, XYZ)` matrices to frozen Qwen**. Either:
     - Supply **pre-transformed, deadband-calibrated Camera-1 displacements** (or call `read_geometry` as an explicit symbolic tool with `flow_consistent_surface` + `reproj_inlier` abstention gating when confidence is low), OR
     - Pair Codex's `structured` interface with lightweight non-MMSI LoRA calibration specifically teaching dead-band (`still`) adherence.
2. **Ready Extension to Two-Object Cross-View Relations (`Pos. Obj.–Obj.`):**
   - Because `v2` lifts any named object in View $i$ into View 1's unified metric frame ($\hat{X}_A^{(1)}, \hat{X}_B^{(1)}$), extending from one object across two views ($\hat{X}_{A,2}^{(1)} - \hat{X}_{A,1}^{(1)}$) to **two distinct objects across two views** ($\hat{X}_{B,2}^{(1)} - \hat{X}_{A,1}^{(1)}$, which failed at `22.3%–25.5%` in Idea 6 Act 8 because camera-pose-only prompts lacked test-time object coordinates) requires **zero architectural changes** — just invoking `v2` once for target $B$ and once for anchor $A$.

---

## 6. Artifact & File Index (`MMML2026/idea7_ref_frame_grounder/`)

- **Core Modules & Unit Tests (`8/8` passing):**
  - [geometry_utils.py](geometry_utils.py) — OpenCV Camera-1 transforms, SO(3) projection, eroded mask 3D lifting, background RANSAC Kabsch-Umeyama alignment, and 3-axis failure classifier
  - [prompts_and_scoring.py](prompts_and_scoring.py) — Blinded pilot loader, byte-identical reader prompts, Wilson-95% paired scorer, and hybrid oracle swap evaluator
  - [test_grounder.py](test_grounder.py) — 8 synthetic & parity unit tests
- **Modal GPU Pipelines:**
  - [modal_movi_grounder.py](modal_movi_grounder.py) — Run 1 baseline matrix (`12` localizer × lifter × pose × scale variants + reader eval)
  - [modal_grounder_v2.py](modal_grounder_v2.py) — Run 2 (`Sam2VideoModel` + crop verification + `RAFT` surface & BG-RANSAC + `scoped`/`cot` reader suite)
  - [modal_real_validation.py](modal_real_validation.py) & [modal_re10k_and_consistency.py](modal_re10k_and_consistency.py) — Real-world external validation (`SAT_test_real`, `RealEstate10K`, `Ref-DAVIS17`)
- **Predicted Evidence (`predictions/`, schema-aligned JSONL):**
  - [v2_full_sam2vid_raft_ransac.jsonl](predictions/v2_full_sam2vid_raft_ransac.jsonl) (`18/24` overall, `10/12` divergent, `8/8` `camera_only`)
  - [v2b_flow_consistent_sam2vid_ransac.jsonl](predictions/v2b_flow_consistent_sam2vid_ransac.jsonl) (`17/24` overall, `7/8` `object_only`, `7/8` `camera_only`)
- **Quantitative Reports & Visual Diagnostics:**
  - [movi_pilot_report.json](results/movi_pilot_report.json), [movi_pilot_v2_report.json](results/movi_pilot_v2_report.json), [real_external_validation.json](results/real_external_validation.json)
  - [fig1_verified_vs_predicted_arms.png](figures/fig1_verified_vs_predicted_arms.png), [fig2_ablations_and_confound_isolation.png](figures/fig2_ablations_and_confound_isolation.png), [fig3_real_world_external_validation.png](figures/fig3_real_world_external_validation.png)
  - [movi_localization_audit.png](figures/movi_localization_audit.png) (`v1` copy-paste audit) vs. [movi_localization_audit_v2.png](figures/movi_localization_audit_v2.png) (`v2` tracked silhouettes)
