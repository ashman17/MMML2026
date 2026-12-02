# Idea 9: pre-registered plan (written 2026-11-30, before any Modal job or fresh data)

Rules: `idea7_*` and `idea8_*` are read-only and imported only with `python -B`. The Idea 8 MOVi holdout stays unread. `MMSI_Bench.parquet` is untouched, and this plan proposes no MMSI transfer. Budget cap: **$10 Modal (L40S)**; this plan's ceiling is **$4**.

## Frozen arms (defined in `joint_dev.py`, sha256 prefix `ef0bd6407d979f38`; focal factor 0.4586 from Idea 8 `focal_calibration.json` `7de6929ec04b5105`)

| ID | Arm | Role |
|---|---|---|
| P | `cent_fixzbar_cal`: centroid rays + depth anchor zbar + calibrated fx + v2 pose | **primary** |
| S1 | `fixzbar_cal`: sample rays + zbar + calibrated fx | secondary (joint decomposition) |
| S2 | `full_cal`: focal calibration only | secondary |
| S3 | `cent_fixzbar_pred`: angular lift with predicted K (no focal fit) | secondary, the focal-free variant |
| B | `v2` | baseline |
| C | 2D shortcut: image centroid du with the 0.02 deadband, used as the scene answer | control |

No arm, threshold or factor may change after Phase B data is fetched.

## Phase A: where the focal bias comes from (VGGT-only, about $0.6, cap $1)

- **A1 Hypersim degradation ladder.** Use the 79 spent dev pairs already on disk. Conditions: as-is (padded); 768² center crop (true hFoV 46.8°); downsample to 128² then bicubic back up to 518; the same at 256²; Gaussian blur matched to 128-px MTF.
  - *Prediction if blur or resolution causes the bias:* the ratio rises from 1.14 toward about 2 under the 128 condition.
- **A2 MOVi 256×256 vs 128×128 on the same scenes.** `kubric-public` serves `movi_d/256x256` and `movi_e/256x256` (HTTP 200 checked). Match records by metadata and confirm by checking that the 256 version area-downsampled matches the 128 version. Use 60 dev or focal-fit scenes, with range reads only.
- **A3 Real cameras: RealEstate10K test** (`Hualingchu/RealEstate10K_test`, already cached on the Idea 6 Modal volume). Use 200 frames from 50 scenes with known intrinsics. RealEstate10K is not an MMSI source. CO3D is optional and only if budget remains, since its downloads are large.
- **Readout.** Report the fx ratio per condition. Fit one factor per domain on half of the scenes and report the residual on the other half. This decides whether a single focal correction can transfer across domains (it cannot if the factors differ by more than 15%).

## Phase B: fresh MOVi validation of the joint correction (about $0.8, cap $1.5)

- **Cohort.** 96 new pairs from MOVi-D/E 128 test shards that no Idea 7 or Idea 8 cohort has used (shards ≥ 20; checked against every earlier manifest by record hash).
  - Composition: 32 static-camera pairs (D) and 64 moving-camera pairs (E); 24 true horizontal stills; **at least 24 divergent pairs** (gold scene ≠ gold image).
  - Selection uses simulator metadata only, then the cohort is frozen and hashed before inference.
- **Inference.** Run the frozen Idea 8 worker (`motion_worker.py`, hash-checked) once. Then score every arm offline.
- **Gates for P vs B** (paired):
  - G1: scene correct improves by at least 6 out of 96, with exact McNemar two-sided p < 0.05.
  - G2: at most 2 newly wrong signs, and total wrong signs no higher than B's.
  - G3: still recall no lower than B's minus 1.
  - G4 (needed for any claim that 3D helps beyond 2D): on the divergent stratum, P beats C by at least 25 points and P ≥ B.
- **Reporting.** S1–S3 and C are always reported. Strata: static/moving, the |truth| bands, and divergent.

## Phase C: real camera motion with every object still (about $0.5, cap $1)

- **Data.** 150 RealEstate10K pairs (rotation 5–40°), disjoint from A3's calibration half. Every object is static, so the true horizontal motion is 0.
- **Method.** Take 8 random textured patches per pair, with RAFT correspondence and no detector. That isolates geometry from grounding.
- **Measures.** False-motion rate (|dx| > deadband) for B-style full lift, P and S3, with focal set to (i) predicted K, (ii) the A3 real-domain factor, and (iii) the true K as an oracle.
- **Question answered.** How much spurious horizontal motion does each formulation create under real optics and a real moving camera? This is the "true-still recall" half of the research question, and it is the one that transfers across domains.

## Cost basis

| Item | Basis | Estimate |
|---|---|---|
| L40S worker time | Modal L40S ≈ $1.95/h, about $0.00054/s | |
| Full motion pipeline | Idea 8 measured 389 worker-s for 48 pairs | ≈ 8 s/pair |
| VGGT only | Idea 8 measured 24 s for 19 scenes × 3 modes | |
| Startup, model load, idle | assumed 3× worker time | |
| Phase A | | ≈ $0.6 |
| Phase B | | ≈ $0.8 |
| Phase C | | ≈ $0.5 |
| **Total** | | **≈ $1.9 expected, $4 ceiling** |

After each phase, stop and report actual spend before starting the next.

## Amendment 1 (2026-11-30, after Phase A, before any Phase B data was fetched): add a 256-px arm

The user chose to run Phase B at **both 128 and 256 px**. These changes were written before any Phase B scene was downloaded or inspected.

**Data source change (deviation from the text above).**
- The official `movi_{d,e}/128x128` and `256x256` shards hold different scenes in different orders, so the same scene cannot be pulled at both resolutions without scanning whole shards.
- Phase B therefore streams **`256x256` test shards** (D from shard 128 upward, E from shard 128 upward, in order). It excludes every `(variant, video_name)` found in any Idea 7/8 manifest, any local MOVi cache, or Phase A.
- The 128-px inputs are made by PIL `BOX` (area) downsampling of the same 256 PNGs. Phase A supports this: BOX-downsampled 256→128 gave an fx ratio of 1.99, against 1.94 on official 128 renders.
- Gold labels, truth and the selection filters come from simulator metadata and 256-px segmentations. The thresholds equal the Idea 7 `scan()` values at 128 px: at least 100 px at 128 (400 at 256), and centroid within 0.075 of `image_positions`. The labels are identical for both resolutions.
- Target phrase: `aliases.get(asset, asset.replace('_', ' '))`, as in `scan()`.

**Cohort (96 pairs, one per scene).**
- Static camera, MOVi-D (32): still 4 non-divergent + 4 divergent; left 6 + 6; right 6 + 6.
- Moving camera, MOVi-E (64): still 8 + 8; left 12 + 12; right 12 + 12.
- Total: 24 stills and 48 slots aimed at divergent pairs. The registered hard minimum is 24 divergent pairs.
- Assignment is Hungarian, as in Idea 7/8. Camera and scene label are hard constraints, a divergence match earns +1000, and visibility quality is the tie-break.
- If the hard minimums cannot be met, more shards are streamed in order. The cohort is then frozen and hashed (both PNG sets) before any inference.

**Inference.** The frozen Idea 8 worker (`motion_worker.py` and `motion_features.py` byte-identical to the Idea 8 holdout hashes, modes `("solo",)`) runs once on the 128 set and once on the 256 set.

**Pre-registered readouts.**
1. **Primary (unchanged): 128 px, P vs B,** gates G1–G4 exactly as above.
2. **Secondary, 256 px: S3 (`cent_fixzbar_pred`, no focal fit) vs B@256,** with the same G1–G4 thresholds.
   - Prediction: S3@256 lands within ±4 scene answers of P@128, i.e. the focal fit is unnecessary once the input is 256 px.
3. **Negative control, 256 px: P@256** (the 128-specific factor 0.4586 applied at 256).
   - Prediction: it is worse than S3@256 on false stills and still recall, because the factor over-corrects there.
4. **Replication:** VGGT fx/fx_gt on this cohort at 128 vs 256 px, from the saved K.

All other arms are reported but are not gated. No threshold, arm or factor changes after the cohort is fetched.

**Cost.** Idea 8 measured about 6 worker-s per pair in `solo` mode. 192 pair-runs come to about 1,150 worker-s, roughly **$0.8**. The Phase B ceiling rises to **$2.5**. Spend so far is about $0.15.

## Amendment 2 (2026-11-30, after Phase B, before any Phase C data was selected): Phase C specification

The user approved Phase C. These details were fixed before any Phase C pair was chosen.

**Data.**
- RealEstate10K test chunks `000001` onward, read in order from the cached Idea 6 volume. Phase A's chunk `000000` is excluded.
- One pair per scene. The scene must have at least 30 frames. The pair is frame 0 and the first frame j ≥ 5 whose forward-axis rotation from frame 0 lies in [5°, 40°].
- The first 150 qualifying scenes are used. Every object is assumed static, so the true horizontal motion is 0 for every patch.

**Preprocessing.**
- Primary (`crop`): center-crop 640×360 to 360², then bicubic resize to 518. No padding.
- Secondary (`crop128`): the same crop, BOX-downsampled to 128², then bicubic resize to 518.

**Correspondence and depth.**
- VGGT-1B (same revision) runs on both frames together and supplies depth, depth confidence, K and extrinsics. The pose is VGGT's raw relative pose, `relative_pose_from_vggt`.
- RAFT-Large runs forward and backward exactly as in the Idea 8 worker.
- Gauge: depth and translation are scaled by 5 / median(view-1 depth). No v2 grounding, RANSAC or scale-alignment stage is used, so "B-style" means v2's pooled full lift with raw VGGT pose, not v2 itself.

**Patches.**
- Candidates are 24×24 patches on a stride-24 grid, excluding a 24-px border. A candidate is eligible when all three hold:
  - grayscale std is at or above the median over candidates;
  - median depth confidence is at or above the image median;
  - at least 75% of its pixels are forward-backward consistent (error ≤ 1 px) and land in bounds.
- 8 eligible patches per pair are drawn with a seed from sha256(pair id). The same patches are used in both conditions: they are chosen from the `crop` condition's eligibility and reused for `crop128` when still eligible there; otherwise that patch is dropped for `crop128`.
- Each patch's samples are its consistent pixels. The view-2 location is the pixel plus the forward flow.

**Arms (offline; the geometry functions are the frozen `joint_dev.py` ones).**
- Geometry: `full` (B-style), `fixzbar` (S1 geometry), and `cent_fixzbar` (P/S3 geometry; the patch's mean pixel is the centroid).
- Focal: `pred`, `movi_cal` (× 0.4586), `re10k_cal` (× 1/1.310, the Phase A RE10K `crop_sq` median), and `trueK` (from RE10K intrinsics).
- Named arms: B-style = full × pred; P = cent × movi_cal; S3 = cent × pred.

**Readout.** The false-motion rate is the share of patches with |dx| > 0.05. 95% CIs come from a scene-cluster bootstrap (5,000 draws).

**Pre-registered hypotheses** (supported only if the paired CI excludes 0):
- H1: P has a higher false-motion rate than S3. The MOVi@128 factor over-amplifies real images.
- H2: S3 has a lower false-motion rate than B-style. Anchoring depth removes spurious motion.
- H3: B-style has a higher false-motion rate at `crop128` than at `crop`.

**Exploratory.** An oracle-pose variant uses RE10K's true rotation and true translation direction with VGGT's translation norm, together with true K, to separate pose error from depth and focal error.

**Cost.** About 300 VGGT+RAFT pair-runs, roughly $0.3. Ceiling $1.
