# One target, two reference frames

Version 1.0 contains 24 pairs and 48 original RGB frames from the public Kubric MOVi-D and MOVi-E test splits, TFDS 128×128 release 1.0.0. Each line of `pairs.jsonl` validates against `schema.json`. Paths are relative to this directory. Every pair has a unique simulator video number, even across variants. Each pair asks about just one named object among the visible distractors. The dataset is simulated. All selection and annotation inputs come from these two external releases. [Kubric MOVi release](https://github.com/google-research/kubric/blob/main/challenges/movi/README.md)

| Target and camera motion | Agreement | Disagreement |
|---|---:|---:|
| Camera only | 0 | 8 |
| Target only | 8 | 0 |
| Both | 4 | 4 |

For example, in `movi-e-711` the red bowl moves right by 0.0724 image widths, while its simulated center moves left by 0.220 scene units along the fixed horizontal axis. In `movi-e-812` the black Reebok shifts left by 0.0837 image widths while its center stays within 0.00003 units of its initial horizontal scene position.

## Coordinate contract

- `views[0:2]` are chronological. Each contains an RGB asset path, [width,height] in pixels, and its SHA-256. `target` is a natural-language name shared by both questions.
- `object.uv[i]` gives the object's center projected in view i, normalized by image width and height. Origin is top left, +u right, +v down. `object.xyz_camera[i]` gives the same physical point in the local camera of view i, in OpenCV axes (+x right, +y down, +z forward). The physical center can differ from the visible mask centroid.
- `scene_frame` fixes coordinates to camera 1 at its initial pose. `camera.R_21` is a row-major proper rotation and `camera.t_21` is a 3-vector. A **fixed point** transforms as `p2 = R_21 @ p1 + t_21`. Camera 2's center in the scene frame is `-R_21.T @ t_21`. All XYZ and translation values share one simulator length unit.
- The answers are `left`, `right`, or `still`. For image space compare u2−u1. For scene space compare the x component of `R_21.T @ (p2 - t_21) - p1`. “Still” means an absolute horizontal change ≤0.02 image widths or ≤0.05 scene units, respectively. It refers only to the queried axis. The regime describes movement of the **target center** and camera over the sampled interval. Other objects can move.
- Ground truth is observation-independent of evaluated readers and grounders. Image labels come from MOVi's published image track. Scene labels come directly from the world trajectory projected onto the initial camera's right axis. Reader inputs use independently reprojected image points, per-camera XYZ and relative pose. These are alternate calculations from the same simulator. Instance masks provide an additional visible-displacement check.
- `source` locates the record by public shard URL, TFRecord byte offset, serialized Example SHA-256, zero-based instance ID, asset ID and zero-based frame indices. `verification` stores source image/world offsets, visible-mask displacement and areas, and maximum 3D center excursion from the initial frame over the full interval. These fields, `gold`, image paths, hashes, IDs and motion regime are evaluator-only.
- For predicted evidence, join on `id` and replace only `object` and/or `camera` in a separate prediction file. Preserve view order, axes, target definition and length scale. Convert predicted XYZ and translation to a common scene-unit scale before applying the scene deadband. If scale or 3D evidence is unavailable, record abstention separately. A pair of 2D centers and a relative pose alone are generally insufficient to recover a moving target's scene displacement. Keep these verified records immutable.

## Verification and limits

The builder verifies projection against the published image track (maximum coordinate error 0.0001), visibility of at least 75 mask pixels at each endpoint, separation from the image boundary, agreement of mask-centroid and projected-center displacement signs, and uniqueness of the target asset in each scene. Names were checked against the selected RGB views. Every selected |image shift| is ≥0.04 widths. Moving targets have |scene horizontal shift| ≥0.12 units. Stationary targets stay within 0.015 units in 3D over the sampled interval. Moving cameras translate >0.15 units or rotate >3°. The object-only subset requires negligible camera change. Selection maximizes the smaller endpoint mask area's square root plus a bounded image-displacement term within the required cells.

Each image direction occurs equally often within each regime and agreement cell. Eight camera-only disagreements involve stationary targets. Four both-moving disagreements have genuinely opposite nonzero directions (two each way). The pilot contains no image-still answers. Its accuracy describes these selected, visible horizontal shifts and cannot establish three-class or real-photo generalization.
