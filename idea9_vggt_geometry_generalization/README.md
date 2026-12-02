# Idea 9: Is VGGT's focal bias domain-specific, and does removing depth jitter unlock motion recovery?

Status (2026-11-30): **Step 1 (CPU, $0) and Phases A, B and C are all done.** Total Modal spend is estimated at about $0.9–1.3 of the $10 cap: A ≈ $0.15, B ≈ $0.6–1.0, C ≈ $0.1. These estimates come from worker time, not a billing readout.
`idea7_*`, `idea8_*` and `MMSI_Bench.parquet` were not modified, and no Idea 8 holdout result was analysed. Disclosure: Phase B touched holdout files in three ways. I viewed 2 rows of `holdout/pairs.jsonl` to learn the manifest format. `fetch_select.py` reads that manifest's scene IDs only to exclude them. `modal_phaseB.py` reads the `code` hashes in `runs/holdout/batch-00.json` to confirm the worker is unchanged. No holdout prediction was scored or inspected.
The next steps are pre-registered in [PLAN.md](PLAN.md), including Amendment 1, which added the 256-px arm before any Phase B data was fetched. Phase C is specified in Amendment 2. Results: Phase A in §3, Phase B in §4, Phase C in §5, and the overall answer in §6.

## 1. Focal audit across two domains ([focal_audit.py](focal_audit.py) → [results/focal_audit.json](results/focal_audit.json))

Ratio = VGGT predicted fx / true fx on the same 518 grid. A ratio above 1 means the predicted field of view is too narrow.

| Domain | Views (scenes) | True hFoV | Predicted hFoV (median) | fx ratio median [IQR] | Spread of predicted FoV (CV) |
|---|---:|---:|---:|---:|---:|
| MOVi 128×128 (upscaled to 518) | 120 (60) | 49.1° | **26.5°** | **1.94×** [1.78, 2.10] | 10.7% |
| · MOVi-D static (diagnosis) | 38 | | | 2.05× | |
| · MOVi-E moving (diagnosis) | 58 | | | 1.86× | |
| · MOVi-D focal-fit pairs | 24 | | | 2.18× | |
| Hypersim 1024×768 (padded to 518) | 158 (43 scenes) | 60.0° | **53.7°** | **1.14×** [1.13, 1.16] | 1.2% |

- **The bias depends on the domain, not on a fixed telephoto factor in the camera head.** Both domains overestimate fx in 100% of views. The size of the overestimate, though, is 1.14× on photoreal Hypersim and 1.94× on MOVi.
- **The bias is not regression to a FoV prior.** MOVi's true FoV (49°) is narrower than Hypersim's (60°), yet VGGT predicts an even narrower 26.5° on MOVi.
- On Hypersim the bias is almost constant (CV 1.2%), so one global factor would remove it. On MOVi it varies by about 11% between scenes, so even a perfect global factor leaves roughly ±10% error per scene.
- fx and fy are biased by the same amount in both domains. Within a pair, fx agrees between views to within 0.5–0.7%.
- **The leading hypothesis is resolution or blur.** MOVi frames are 128 px upscaled 4×, which may look like a zoomed-in crop. Testing this needs VGGT inference (PLAN Phase A).
- For Idea 8's two-object Hypersim result, a 1.14× fx bias shrinks angles but rarely flips a left/right sign. That fits the 26/26 oracle-mask result.

## 2. Fixed-depth × focal interaction on the Idea 8 dev cohort ([joint_dev.py](joint_dev.py) → [results/joint_dev_summary.json](results/joint_dev_summary.json))

The data are the 48 MOVi diagnosis scenes (19 static-camera, 29 moving-camera; 36 movers, 12 stills) with the same 0.05 scene deadband and the same v2 pose. Each endpoint is pooled as (median ray, median depth). "fixed/zbar" intersects the view-2 ray with the plane Z = mean object depth. For a static camera that keeps only the **ray term** `zbar·Δ(X/Z)` and drops `mean(X/Z)·ΔZ`. "cent" uses the SAM-centroid ray instead of the pooled lifting-sample ray. "cal" means fx × 0.4586, the frozen Idea 8 fit from 12 disjoint pairs.

| Arm | Scene /48 | False-still /36 | Still OK /12 | Wrong signs | New wrong | Wins/Losses | Static /19 (wrong) | Moving /29 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v2 | 29 | 14 | 9 | 7 | – | – | 12 (4) | 17 |
| focal only (`full_cal`) | 33 | 6 | **6** | 7 | 1 | 7/3 | 12 (4) | 21 |
| fixed-depth only (`fixzbar_pred`) | 31 | 13 | 9 | 4 | 1 | 2/0 | 14 (2) | 17 |
| **fixed-depth × focal** (`fixzbar_cal`) | 35 | 5 | 6 | 4 | 1 | 9/3 | 14 (2) | 21 |
| · same, with true K (oracle control) | 35 | 5 | 6 | 3 | 2 | 9/3 | 14 (**0**) | 21 |
| centroid-ray angular, predicted K (`cent_fixzbar_pred`) | 37 | 10 | 11 | 4 | 3 | 10/2 | 17 (1) | 20 |
| **centroid-ray angular × focal** (`cent_fixzbar_cal`) | **42** | **3** | **10** | **2** | 1 | 15/2 | **17 (1)** | **25** |

Decomposition across the 36 movers: the ray term alone has the right sign on 31/36, against 30/36 for the full lift. Among the 13 static movers the ray term is right on 11 and the full lift on 9. The depth term outweighs the ray term on 6/36 movers, 4 of them static.

What the dev data say:
1. **The interaction is real and adds up.** Focal calibration contributes about +4 scenes and fixed-depth about +2, and together they give +6. Fixed-depth removes the same 3 wrong signs whether or not focal is calibrated, which confirms that focal calibration was amplifying the ΔZ term.
2. **Calibration costs still recall when lifting samples are used.** Multiplying every displacement by about 2.2 pushes three noisy true-stills (d-545, d-899, e-244) past the deadband.
3. **Using the centroid ray instead of the sample ray fixes most of that cost.** Pooled RAFT/silhouette samples shift with the visible surface even when the silhouette centroid does not. Combining centroid rays, the depth anchor and calibrated focal is the only arm that improves movers, stills and signs together on dev.
4. **Caveat: MOVi barely tests 3D.** The 2D shortcut (image centroid shift as the scene answer) already scores 39/48, and gold scene equals gold image on 41/48. On the 7 divergent items, 2D gets 0/7, v2 2/7, `fixzbar_cal` 2/7 and `cent_fixzbar_cal` 2/7. Most of the dev gain comes from motion that is mostly 2D, recovered with a better magnitude scale and camera compensation. The fresh validation therefore has to enrich for divergent pairs and report the 2D shortcut as a control.
5. **Selection risk.** 19 arms were compared on 48 dev scenes. Treat the numbers above as hypothesis generation. The arms are frozen in [PLAN.md](PLAN.md) before any fresh data is touched.

Not done on CPU: a learned or self-supervised confidence gate. VGGT depth confidence was not saved in the Idea 8 npz files. The two label-free gates that were tried (`dgate`: |depth term| > |ray term|, and `ugate`: sample depth MAD) did no better than ungated fixed-depth.

## 3. Phase A: where the focal bias comes from ([phaseA/](phaseA/) → [results/phaseA_summary.json](results/phaseA_summary.json))

Setup:
- One L40S container ran VGGT-1B (the same revision and the same pad-to-square, bicubic-to-518 preprocessing as Idea 7/8).
- The Hypersim `orig` condition reproduces the saved Idea 8 intrinsics exactly (509.43 vs 509.43).
- Modal app `ap-T3OrAeo3IQebXxmOEPpD3X` ran 100 worker-s (224 s request); the smoke run `ap-sRKA5ecbGlICJ0LS9Qy3kn` ran 20 worker-s. **Estimated cost is about $0.15**, based on wall time at L40S rates, not on a billing readout.
- MOVi 256 data: test shards 0–2 of `movi_d` and `movi_e` at 256×256, 24 scenes, frames 8 and 16. None of these scenes appear in any Idea 8 cohort. Only those frames were kept (4.6 MB on disk).
- RealEstate10K: test chunk 000000. Only **8 scenes (16 pairs)** had 60 or more frames and two pairs with 5–40° rotation, so this arm is thin.

| Domain · condition | Input to VGGT (before pad to 518) | True hFoV | Predicted hFoV | fx ratio, median [IQR] |
|---|---:|---:|---:|---:|
| **MOVi 256 native** | 256² | 49.1° | 48.1° | **1.02** [0.97, 1.09] |
| MOVi 256 → area-downsampled 128 | 128² | 49.1° | 25.8° | **1.99** [1.72, 2.10] |
| MOVi 256 → 64 | 64² | 49.1° | 23.9° | 2.16 |
| **Hypersim center crop** | 768² | 46.8° | 46.7° | **1.00** [1.00, 1.01] |
| Hypersim crop → 256 | 256² | 46.8° | 44.5° | 1.06 |
| Hypersim crop → 128 | 128² | 46.8° | 31.8° | 1.52 |
| Hypersim crop → 64 | 64² | 46.8° | 29.1° | 1.67 |
| Hypersim padded 4:3 (the Idea 8 setting) | 1024×768 | 60.0° | 53.7° | 1.14 |
| Hypersim padded 4:3 → 128 | 128×96 | 60.0° | 40.5° | 1.56 |
| RE10K padded 16:9 | 640×360 | 91.8° | 81.1° | 1.22 [1.12, 1.33] |
| RE10K crop | 360² | 60.3° | 47.5° | 1.31 [1.11, 1.45] |
| RE10K crop → 128 | 128² | 60.3° | 54.4° | 1.12 [1.07, 1.44] |

Paired within-image multipliers (bootstrap 95% CI):
- MOVi 256→128: ×1.84 [1.81, 1.90], increase in 100% of views.
- Hypersim crop→128: ×1.51 [1.46, 1.54].
- Hypersim crop→256: ×1.05.
- Hypersim padded→crop: ×0.88.
- RE10K crop→128: ×0.98 [0.91, 1.01].

Conclusions:
1. **Idea 8's 2.05× focal overestimate comes from input resolution, not from MOVi's content or VGGT's camera head.** On the same MOVi frames, VGGT is calibrated at 256 px (1.02) and doubles fx at 128 px (1.99, matching the 1.94 measured on the official 128 renders). Clean renders show a dose-response: about 1.0 at 768 px, 1.06 at 256, 1.5 at 128 and 1.7 at 64.
2. **The Hypersim 1.14× comes from the black padding used in Idea 7/8.** Center-cropping the same images to a square brings the ratio to 1.00, with an across-image spread of only 0.4%. The black bars of a 4:3 image make VGGT underestimate the FoV of the content region. VGGT's own loader avoids padding (it resizes width to 518 and center-crops height), so this is a pipeline choice, not a property of the model.
3. **Real video (RE10K) differs.** Even at native resolution, fx is overestimated about 1.2–1.3× and varies more between scenes (sd(log) 0.13–0.16). Downsampling to 128 did *not* increase the bias (×0.98). Caveats: n = 8 scenes; RE10K intrinsics are SLAM estimates; the frames are already compressed 360p video.
4. **One correction factor does not transfer across conditions.** A factor fit on half of one condition and tested on the held-out half (median |log error|) gives:
   - within the same condition: about 1% for Hypersim, 9–13% for MOVi 256, MOVi@128 and RE10K;
   - MOVi@128's factor (1.96) applied to Hypersim, MOVi 256 or RE10K: 41–62% error;
   - a Hypersim or RE10K factor (about 1.14) applied to MOVi@128: about 58% error.
   The Idea 8 factor 0.4586 is therefore specific to 128-px inputs.

**What this changes for Phases B and C** (needs a decision before running):
- Phase B as pre-registered runs on MOVi 128 with c = 0.4586. That still tests the joint "fixed-depth × focal" decomposition and stays valid.
- A cleaner test of the geometry is now available: run the same fresh scenes at **256×256**, where VGGT's focal is already right (1.02). That removes the need for any focal fit. The prediction is that `cent_fixzbar_pred` at 256 matches `cent_fixzbar_cal` at 128.
- For real data (Phase C), the focal-free variant (S3) should be primary. Images should be center-cropped, not padded.

## 4. Phase B: fresh MOVi validation at 128 and 256 px ([phaseB/](phaseB/) → [results/phaseB_summary.json](results/phaseB_summary.json))

**The pre-registered primary test failed.** The joint correction P (`cent_fixzbar_cal`) did not beat v2 at 128 px: it passed only G4 of the four gates. The largest effect in Phase B was not a pre-registered arm. Feeding VGGT 256-px instead of 128-px frames improved v2 by **+13 scene answers** (55 → 68 of 96, McNemar p = 0.004). That comparison is exploratory.

Setup:
- **Cohort:** 96 fresh pairs, one per scene, from `movi_{d,e}/256x256` test shards 128–147 ([fetch_select.py](phaseB/fetch_select.py)). Composition:
  - 32 static-camera pairs (MOVi-D) and 64 moving-camera pairs (MOVi-E);
  - 24 true stills;
  - 48 divergent pairs: 32 where the object moves but its image does not, 12 where the image moves but the object is still, and 4 with opposite signs.
- **Disjointness:** 272 earlier Idea 7/8 and Phase A scenes were excluded. None of them appeared in the 125-scene pool.
- **Images:** the 128 inputs are BOX-downsampled from the same 256 PNGs. Both sets were frozen and hashed in [cohort/freeze.json](phaseB/cohort/freeze.json) before inference.
- **Inference:** the frozen Idea 8 worker (hashes checked against the holdout reports) ran once per resolution. Modal app `ap-x4Jl0ukYiXnmE1XLFEfBHN` used 1,031 worker-s; the smoke run `ap-PIWsUbzq6AIVnPUaMHoqaj` used 71 worker-s.
- **Scorer check:** before scoring, the scorer reproduced `joint_dev_rows.json` exactly on the dev cohort (max diff 0).
- **Focal replication:** VGGT's fx/fx_gt on this cohort is **1.93 at 128 px and 0.98 at 256 px**.

| Arm | 128 px: scene /96 | false-still /72 | stills kept /24 | wrong signs | divergent /48 | 256 px: scene /96 | false-still | stills kept | wrong signs | divergent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B `v2` | 55 | 35 | 20 | 11 | 18 | **68** | 22 | 20 | 7 | 27 |
| **P** `cent_fixzbar_cal` | **62** | 21 | 14 | 9 | 21 | **72** | 7 | 12 | 9 | **32** |
| S1 `fixzbar_cal` | 57 | 19 | 11 | 10 | 19 | 71 | 5 | 11 | 9 | 30 |
| S2 `full_cal` | 59 | 19 | 10 | 8 | 21 | 69 | 7 | 9 | 7 | 28 |
| S3 `cent_fixzbar_pred` | 54 | 33 | 18 | 10 | 15 | 66 | 15 | 15 | 9 | 25 |
| `full_pred` | 56 | 34 | 20 | 9 | 19 | 66 | 23 | 19 | 7 | 25 |
| `fixzbar_pred` (depth jitter removed) | 56 | 32 | 21 | 11 | 19 | 67 | 21 | 21 | 7 | 26 |
| `cent_fixzbar_trueK` (oracle K) | 65 | 18 | 15 | 7 | 24 | 64 | 15 | 14 | 8 | 23 |
| C 2D shortcut | 43 | 37 | 11 | 10 | 1 | 43 | 36 | 11 | 11 | 1 |

Pre-registered gates:

| Test | G1: ≥ +6 and McNemar p < .05 | G2: ≤ 2 new wrong signs and no more wrong signs than B | G3: stills ≥ B − 1 | G4: divergent ≥ C + 25 pts and ≥ B | Result |
|---|---|---|---|---|---|
| **Primary: P vs B at 128** | +7 (17 wins / 10 losses), p = 0.25 ✗ | 4 new; 9 vs 11 ✗ | 14 vs 20 ✗ | 44% vs C 2%, B 38% ✓ | **fail** |
| Secondary: S3 vs B at 256 | −2, p = 0.83 ✗ | 6 new; 9 vs 7 ✗ | 15 vs 20 ✗ | 52% vs B 56% ✗ | **fail** |
| Prediction: S3@256 within ±4 of P@128 | 66 vs 62 | | | | holds, but only because 256 lifts every arm |
| Negative control: P@256 worse than S3@256 on false stills and stills | false stills 7 vs 15 (prediction wrong); stills 12 vs 15 (prediction right) | | | | mixed |

Exploratory checks, not pre-registered ([explore_phaseB.py](phaseB/explore_phaseB.py) → [results/phaseB_exploratory.json](results/phaseB_exploratory.json)):
- **Resolution is the largest lever.** Paired results on the same 96 scenes, 128 → 256:
  - v2: 55 → 68 (16 wins / 3 losses, p = 0.004).
  - v2 on divergent pairs: 18 → 27 (p = 0.02).
  - v2 on stills: unchanged at 20/24.
  - Every calibrated arm also gains 10–14 scene answers.
- **The calibrated arms win mainly by inflating magnitude.** Median |pred|/|truth| on movers:
  - v2: 0.31 at 128 and 0.60 at 256.
  - P: 0.67 at 128 and 1.25 at 256.
  - At 128 px, multiplying every displacement by about 2.2 rescues 14 false stills but turns 6 of the 24 true stills into false movers, and it adds 4 newly wrong signs. Hence G1 clears +6 in size but not in significance, and G2 and G3 fail.
  - Even with oracle K at 256, displacements remain about 0.6× too small. The leftover shrinkage comes from the depth and scale gauge, not focal length.
- **Removing depth jitter did not replicate.** `fixzbar_pred` vs `full_pred`: 56 vs 56 at 128 and 67 vs 66 at 256. The dev result (fewer wrong signs on static cameras) does not carry over to fresh scenes.
- **What carries over is geometry beyond 2D.** The 2D shortcut scores 1/48 on divergent pairs, against 18–32/48 for every 3D arm. The 3D lift recovers motion the image centroid cannot, and it does so best at 256 px.

Conclusions:
1. The dev-cohort jump for the joint correction (29 → 42/48) was largely selection and magnitude rescaling. On fresh scenes it is +7/96, not significant, and it costs 6 stills.
2. The main contribution of focal calibration is to undo the magnitude shrinkage caused by 128-px input. Running VGGT at 256 px does more, with no fitted factor and no loss of still recall.
3. Phase C should test the B-style lift and S3 with **cropped, native-resolution** real images. A focal factor fit on MOVi@128 should not be transferred to real data.

## 5. Phase C: false motion on static real scenes ([phaseC/](phaseC/) → [results/phaseC_summary.json](results/phaseC_summary.json))

Setup:
- **Data:** 150 RealEstate10K test pairs from chunks 000001–000017, one per scene, with 5–40° camera rotation. Every scene is static, so any |dx| > 0.05 counts as false motion.
- **Patches:** 8 random textured, flow-consistent 24×24 patches per pair, with no detector. That gave 1,036 patches at `crop` and 811 at `crop128`. 10 pairs at `crop` and 19 at `crop128` had no eligible patch.
- **Pose and focal:** VGGT's raw pose throughout. VGGT's fx/fx_gt is 1.25 at `crop` (Phase A: 1.31) and 1.19 at `crop128`.
- **Fallback (implementation detail not in Amendment 2):** when the fixed-depth ray intersection is degenerate, the arm falls back to the full lift.
- **Compute:** Modal app `ap-QTWsPKSxYldCjTiqrPk3h8` ran 102 worker-s. The request took 31 min of wall time, almost all of it before the function started. That looks like GPU queueing, which Modal does not bill, but I could not confirm it.

False-motion rate (share of static patches with |dx| > 0.05), with scene-cluster bootstrap 95% CIs, at `crop` (native 360² → 518):

| Geometry | Predicted K | × 0.4586 (MOVi@128 factor) | × 1/1.31 (RE10K factor) | True K | True K + true pose direction |
|---|---:|---:|---:|---:|---:|
| `full` (B-style) | **0.10** [0.06, 0.14] | 0.98 | 0.87 | 0.61 | 0.28 |
| `fixzbar` | 0.09 [0.05, 0.13] | 0.97 | 0.86 | 0.61 | 0.24 |
| `cent_fixzbar` (P / S3) | **0.08** [0.05, 0.13] | **0.97** | 0.86 | 0.61 | 0.24 |
| 2D image shift > 0.02 | 0.97 | | | | |

At `crop128` the same table reads: 0.15 / 0.98 / 0.89 / 0.63 / 0.30 for `full`, and 0.14 / 0.98 / 0.89 / 0.60 / 0.28 for `cent`.

Pre-registered hypotheses:
- **H1, supported:** P has a far higher false-motion rate than S3: +88 points [+84, +92]. The MOVi@128 focal factor marks 97% of static real patches as moving.
- **H2, not supported:** S3 vs B-style is −1.1 points [−2.5, 0.0]. Anchoring depth makes no difference on static patches.
- **H3, supported:** B-style at 128 px has more false motion than at native resolution: +4.9 points [+0.6, +9.7].

What Phase C shows:
1. **VGGT's own predictions are self-consistent; swapping in a "corrected" part breaks them.** With VGGT's predicted K, pose and depth together, only 8–10% of static patches appear to move. Replacing K alone raises that to:
   - 61% with the true K;
   - 86% with a real-domain factor;
   - 97% with the MOVi factor.

   Using the true pose direction as well still leaves 24–28%. VGGT's pose and depth were inferred together with its own (biased) K, so correcting the focal length after the fact, without re-estimating pose and depth, creates motion that isn't there.
2. **This explains Phase B.** On MOVi the calibrated arms gained movers by scaling everything up by about 2.2. On real static scenes the same scaling turns almost every static patch into a mover. A post-hoc focal correction does not carry over.
3. **Lower resolution hurts real scenes too,** but modestly here: +5 points of false motion at 128 px. That fits Phase A, where RE10K's focal ratio was not sensitive to resolution.
4. **2D image shift is useless under camera motion.** 97% of static patches shift by more than 0.02 in the image.

## 6. Answers to the two research questions

1. **Is the 2.05× focal overestimate specific to MOVi?** No. It is specific to **128-px input**.
   - VGGT's focal ratio is 1.00–1.06 on clean renders at 256 px or more (MOVi and Hypersim).
   - It is about 1.5–2.0 at 128 px.
   - It is 1.14 when 4:3 images are padded with black bars.
   - It is about 1.25–1.3 on real RE10K video at any resolution.
   
   A single correction factor does not carry over between these settings: the error is 41–62% (§3).
2. **Does joint fixed-depth × focal correction recover motion?** Not in a way that generalizes.
   - On fresh MOVi it gave +7/96 (not significant) and cost 6 still objects (§4).
   - On real static scenes the calibrated focal creates false motion in 97% of patches (§5).
   - Fixed-depth or angular lifting neither helped nor hurt beyond v2 on either dataset.
   - The intervention that does carry over is to **give VGGT at least 256 px of input with no padding (crop instead) and keep its predicted K, pose and depth together.** This was exploratory in Phase B: v2 went from 55 to 68/96 on MOVi with no loss of still recall. In Phase C, false motion on static real patches went from 15% at 128 px to 10% at native resolution.
