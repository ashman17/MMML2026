# Methods and reproduction

## Geometry and sample support

The instrumented worker derives from the frozen Idea 7 transfer implementation. It records the exact pixels used after v2's confidence and depth filters, then calculates single-image and two-slot duplicated-image depth on the same 518×518 RGB grid. Checkpoint revisions and the original RAFT, Qwen, SAM2, GroundingDINO, pose and pooling settings carry forward. The output contains arrays and baseline predictions. The runner records source hashes per batch. Offline replay reconstructs the deployed displacement from the recorded samples and requires agreement within floating-point tolerance.

Each endpoint is unprojected as `(u - cx) * z / fx` and its vertical equivalent, with optical-axis depth `z`. V2 takes component-wise endpoint medians and transforms the second estimate with `R_21.T @ (p2 - t_21)`. Its canonical gauge uses a view-1 depth median of five. The original image answer still uses SAM2 mask centroids with the 0.02 image-width deadband. The deployed corrections use the original 0.05 scene deadband on every arm.

The offline diagnostic range-fetches the 48 TFRecord payloads and verifies each record digest and both RGB digests. It decodes the two simulator ray-depth images to axial depth using the known focal length. Native mask IDs and depth map samples only enter the CPU diagnostic. The primary depth comparisons use v2's exact support, restricted to the verified target at both endpoints, and match all depth modes to the same verified background with a median log-depth factor per view. The background mask excludes a two-native-pixel rim near objects. Pose and intrinsics stay fixed between depth mode comparisons. A true-intrinsics repeat supplies a ray calibration control. The original audit's whole-scene oracle alignment appears separately in the archive-replay results.

For the rigid surface control, unproject the original view-1 support with simulator depth and K. Rotate each sample from the object orientation at view 1 to view 2 around the annotated center, then project into view 2 with simulator K and pose. Require the projected point to be on the same instance and within the larger of 0.04 scene units or 1.5% of the measured destination axial depth. Require at least eight distinct native source pixels for material-motion summaries. For RAFT, compare the observed and rigid destination on the same eligible source samples while preserving the original RAFT mask/confidence selection. Ground-truth depth is nearest-sampled from the native 128×128 grid, so near-edge impacts at subpixel precision can remain.

Summaries give equal weight to scenes. The normalized absolute error is the mean of `abs(dx_pred - dx_true) / abs(dx_true)` over movers with both counterfactuals. Wrong signs include estimates inside the still threshold. Report percentile 95% intervals from 5,000 paired scene bootstraps. Interval widths reflect the deliberately selected samples and small subgroup sizes. Data-dependent eligibility limits mechanism claims to the reported support.

## Holdout corrections

Each arm consumes the blinded worker outputs and the two RGBs and phrase that produced them. Simulator geometry and class labels enter only in benchmarking.

- **Single-view depth** fits a per-view multiplicative gauge to the joint estimate on predicted non-target pixels at least 15 grid pixels away from the SAM mask. The original pose, scale, RAFT and K stay fixed. High background scale dispersion returns v2.
- **Extent-aware center** lifts the SAM centroid ray at the interior median depth plus half a robust visible depth range, bounded by the apparent object size. It uses the original inter-view scale and pose.
- **Stricter flow core** uses only cycle-consistent RAFT matches at least 12 pixels inside both predicted masks and with cycle error at most 1 grid pixel. It reverts to v2 if support is sparse or v2 used silhouette fallback.
- **Fixed-depth rescue** attempts a correction for baseline stills only. It intersects frame 2's centroid ray with the same first-camera depth as the first centroid, retaining the original pose. It requires sign agreement with the extent arm and a larger horizontal than vertical residual.
- **Shared focal length** uses the geometric mean of the two predicted horizontal focal lengths when v2 detects an unchanged camera. It leaves the median absolute focal gauge unconstrained.
- **Calibrated focal length** multiplies the shared focal prediction by a scalar fitted on 12 scene-disjoint static MOVi-D pairs using RGB and focal metadata. The gated version also requires the original still call and sign agreement with both the extent estimate and image motion outside the image deadband. Both apply only to v2-detected static cameras.

The frozen diagnosis-to-candidate rule and pass criteria are in [PLAN.md](PLAN.md) and the pre-holdout [validation lock](results/validation_lock.json). Validation uses 48 scenes that differ from every diagnostic scene and both earlier Idea 7 pilot and transfer cohorts. MOVi is synthetic and the validation target selection favors visibility and recognizability. A horizontal still label can coexist with depth motion, vertical motion, or object rotation.

## Reproduce

Run from this directory in the `11777-project` Conda environment. The existing Idea 7 sources and local MOVi cache are read-only dependencies. Heavy downloaded images and per-scene arrays remain local and can be recreated. Once arrays and manifests exist, diagnosis, validation, and plotting run offline.

```bash
export PYTHONDONTWRITEBYTECODE=1
conda run -n 11777-project python -B freeze_worker.py
conda run -n 11777-project python -B ../idea7_ref_frame_reader/fetch_movi.py source_cache d 3 5
conda run -n 11777-project python -B cohort.py freeze
conda run -n 11777-project python -B ../idea7_ref_frame_reader/fetch_movi.py source_cache d 5 8
conda run -n 11777-project python -B cohort.py truth
conda run -n 11777-project python -B modal_run.py diagnosis
conda run -n 11777-project python -B diagnose.py diagnosis
conda run -n 11777-project python -B diagnose.py focal
conda run -n 11777-project python -B modal_focal.py
conda run -n 11777-project python -B validate.py select
conda run -n 11777-project python -B modal_run.py holdout
conda run -n 11777-project python -B validate.py score
conda run -n 11777-project python -B modal_focal.py --compare-modes
conda run -n 11777-project python -B plot_results.py
```

Sources for model behavior, pixel geometry and rates are the [VGGT paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_VGGT_Visual_Geometry_Grounded_Transformer_CVPR_2025_paper.pdf), [VGGT repository](https://github.com/facebookresearch/vggt), [Kubric annotations](https://github.com/google-research/kubric/tree/main/challenges/movi), and [Modal pricing](https://modal.com/pricing).
