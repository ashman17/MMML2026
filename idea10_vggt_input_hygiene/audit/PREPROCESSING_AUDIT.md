# Step 1: how existing pipelines feed images to VGGT (read-only audit, 2026-12-01)

Every pipeline uses VGGT-1B, revision `860abec7937da0a4c03c41d3c269c366e82abdf9`. No pipeline uses VGGT's own
`load_and_preprocess_images`. Each one has a hand-written **pad-to-square** routine:

```
im = ImageOps.exif_transpose(img).convert("RGB")
side = max(w, h); canvas = black (side x side); paste im centred
canvas.resize((518, 518), BICUBIC)          # always 518 x 518, whatever the source size
```

So every pipeline, for every source size, does four things:
- **pads with black (0,0,0)** to a square. VGGT's own `pad` mode uses white, and its default `crop` mode does not pad.
- **does not crop.** Content touching the border is never cut.
- **resizes to exactly 518×518 with bicubic**. Sources smaller than 518 (e.g. 128-px MOVi) are upsampled; larger ones are downsampled with no prior anti-alias step beyond PIL's bicubic filter.
- **ignores aspect**: a 4:3 image fills 518×389 of the canvas (25% of the canvas is black), and a 16:9 image fills 518×291 (44% black).

| Pipeline | Where VGGT input is built | Source images | What VGGT sees | Used for |
|---|---|---|---|---|
| Idea 6 feature cache (adapter **training** pose) | `idea6_geoground_vggt/modal_extract_cache.py:78-97` (`pad_to_square_rgb`), `:296-302` (bicubic 518) | SAT train/val/test parquet (4:3; the local SAT-test copies are 448×336 after a 448 thumbnail), BLINK | 4:3 padded → 518² | `R2, t2` in the cache → `format_vggt_heuristic_hint` (`labels.py:334-349`) = the pose text the `boot_lora_pose_text` adapter was trained on (`modal_act6_train.py:553-556, 602`) |
| Idea 6 bootstrap labels (pseudo-labels) | `modal_act6_bootstrap.py:61-71` (`_pad_square_png_b64`, black pad, LANCZOS to 512 for Qwen boxes); VGGT geometry from the same padded cache | SAT train | 4:3 padded | Camera–object / object–object training answers |
| Idea 6 MMSI eval (pose text at **test** time) | `modal_act7a_full1000.py:340-360`: source first shrunk to max side 768 (2-image items; 512 for ≥3), LANCZOS, saved as PNG; then `:91-99, :168-169` pad black → bicubic 518 | Mixed-aspect benchmark images | padded square at 518 | Pose text only for **2-image** items (`:286`); items with ≥3 images get **no** pose text |
| Idea 6 Act 8 RE10K bootstrap | `modal_act8_re10k_bootstrap.py:220-226, 270-271` | RE10K 640×360 (16:9) | 44% black canvas → 518² | RE10K wide-baseline adapter training pairs |
| Idea 7 grounder / reader | `idea7_ref_frame_grounder/modal_movi_grounder.py:155-166` (`_pad_square_pil`), content rect from `geometry_utils.compute_content_rect` | MOVi 128² (square: pad is a no-op), Hypersim/RE10K in real validation | 128 → 518 bicubic (4× upsample) | Explicit single-object pipeline (v2) |
| Idea 8 motion worker | `idea8_vggt_motion_bias/motion_worker.py:73-82` (same pad routine) | MOVi 128² | 4× upsampled | RQ2 MOVi motion; focal 1.99× (Idea 9 Phase A) |
| Idea 8 two-object pilot / recall (also run unchanged, hash-checked, by Idea 9 Stage A/B via `idea9_two_obj_transfer/run_stageA.py:6-7, 30-32`) | `idea8_two_obj_routing/modal_pilot.py:148-154`, `modal_recall.py:115-121`; masks padded the same way (`mask_to_grid`) | Hypersim 1024×768, ARKit vga 640×480 (4:3) | 4:3 padded → 518² (focal 1.14× on Hypersim) | Explicit two-object pipeline (RQ3) |
| Idea 9 Phase A/B/C (diagnostics) | `idea9_vggt_geometry_generalization/phaseA/modal_phaseA.py:64-69` (`pad518`); `crop_sq` op `:30-48` | as listed | padded, or centre-cropped, then padded (no-op) → 518 | Focal-bias diagnosis only |

Things no pipeline does today:
- feed VGGT a **non-square** tensor (e.g. 518×392 for 4:3). VGGT accepts any H, W that are multiples of 14, and its own `crop` mode produces 518×(aspect-scaled height).
- feed VGGT **fewer than 518 px** on the long side. Every source is resampled to 518.
- run VGGT on **more than 2 views** for the pose hint. The ≥3-image items get no pose text at all.
- apply EXIF/rotation handling beyond `exif_transpose`. ARKit portrait videos are only ever used upright-landscape (`sky_direction == Up`) in earlier folders.

Implication for this task: the "current preprocessing" baseline is **black pad → bicubic 518×518, 2 views**. It is
what the adapter saw in training (SAT 4:3) and at test time (mixed aspect). This is arm `pad@518, 2-view` in
the sweep.
