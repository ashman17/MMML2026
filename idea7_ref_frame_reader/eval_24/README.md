# Disambiguating Reference-Frame Selection vs. Zero-Motion (`still`) Readout & Grounder v2 Transfer (`eval_24`)

## 1. Purpose & Isolation Guarantees

This experiment disambiguates **reference-frame routing** from **zero-motion (`still`) deadband readout** on **24 fresh external pairs** (`../../idea7_ref_frame_pilot/eval_24/`), freezes the winning zero-training reader interface (`cond4_routed_clamped`), and measures the exact **verified-to-predicted drop** using unmodified zero-label **Grounder v2** (`../../idea7_ref_frame_grounder/`), strictly keeping:
- `data/MMSI_Bench.parquet` and all MMSI-Bench sources **100% untouched**, and
- The discovery pilot (`../../idea7_ref_frame_pilot/pairs.jsonl`, SHA-256 `9e7e2b30c65fa2fd242f0b9cbd6d5397b192424dcd11e1fc03cbb72fa02f7d54`), original reader (`../reader.py`, `../results/`), and grounder code (`../../idea7_ref_frame_grounder/`) **100% untouched**.

Pre-registered constants (`config.py`, locked prior to Qwen inference):
- **Image `still` threshold:** $|\Delta u| = |u_2 - u_1| \le 0.02$ image widths
- **Scene `still` threshold:** $|\Delta x_{\text{scene}}| = |x_2 - x_1| \le 0.05$ fixed-view-1 OpenCV scene units
- **Deterministic verification (`eval24_reader.py`):** **24/24 (`100.0%`)** paired accuracy verified prior to GPU evaluation (`results/deterministic_verification.json`, `eval_24/pairs.jsonl` SHA-256 `d1724c1e3231127ac5dbac1ba933041df1f70b429c44c348f85d323cbaa3aa11`).
- **Model:** Frozen `Qwen/Qwen3-VL-8B-Instruct` (`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`), `bfloat16`, bicubic `384×384`, greedy decoding (`max_new_tokens=8`), seed `777`.

---

## 2. Phase 1 & Phase 2 Summary: Verified vs. Predicted Paired Accuracy (`N = 24`)

- **Blinded `Qwen3-VL-8B` Language Router (`question -> {'image', 'scene'}`):** **48/48 (`100.0%`)** (`results/router_predictions.json`).

| Evidence & Reader Condition | All (`24`) | T1: Cam Only (`img=L/R, scn=still`, `6`) | T2: Cam Follows (`img=still, scn=L/R`, `6`) | T3: Opposite (`img=L/R, scn=R/L`, `6`) | T4: Agree (`6`) | Image `still` (`8`) | Scene `still` (`8`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Verified — Deterministic (`read_geometry`)** | **24/24 (100.0%)** | **6/6 (100.0%)** | **6/6 (100.0%)** | **6/6 (100.0%)** | **6/6 (100.0%)** | **8/8 (100%)** | **8/8 (100%)** |
| **Verified — Images Only (Qwen3-VL)** | 2/24 (8.3%) | 0/6 (0.0%) | 0/6 (0.0%) | 0/6 (0.0%) | 2/6 (33.3%) | 0/8 (0%) | 1/8 (12.5%) |
| **Verified — Cond 1 (Both Frames Pos)** | 8/24 (33.3%) | 0/6 (0.0%) | 0/6 (0.0%) | 4/6 (66.7%) | 4/6 (66.7%) | 0/8 (0%) | 0/8 (0%) |
| **Verified — Cond 2 (Req Frame Pos)** | 12/24 (50.0%) | 2/6 (33.3%) | 0/6 (0.0%) | **6/6 (100.0%)** | 4/6 (66.7%) | 0/8 (0%) | 2/8 (25%) |
| **Verified — Cond 3 (Signed Delta)** | 11/24 (45.8%) | 1/6 (16.7%) | 0/6 (0.0%) | **6/6 (100.0%)** | 4/6 (66.7%) | 0/8 (0%) | 1/8 (12.5%) |
| **Verified — Cond 3 (No Images Follow-Up)** | 11/24 (45.8%) | 1/6 (16.7%) | 0/6 (0.0%) | **6/6 (100.0%)** | 4/6 (66.7%) | 0/8 (0%) | 1/8 (12.5%) |
| **Verified — Frozen Cond 4 (Routed + Clamped Qwen)** | **24/24 (100.0%)** | **6/6 (100.0%)** | **6/6 (100.0%)** | **6/6 (100.0%)** | **6/6 (100.0%)** | **8/8 (100%)** | **8/8 (100%)** |
| **Predicted `v2` — Cond 1 / Cond 2 / Cond 3 (Unclamped)** | 8/24 (33.3%) | 0/6 (0.0%) | 0/6 (0.0%) | 4/6 (66.7%) | 4/6 (66.7%) | 0/8 (0%) | 0/8 (0%) |
| **Predicted `v2` — Frozen Cond 4 (Routed + Clamped Qwen)** | **17/24 (70.8%)** | **6/6 (100.0%)** | **3/6 (50.0%)** | **3/6 (50.0%)** | **5/6 (83.3%)** | **8/8 (100%)** | **8/8 (100%)** |
| **Predicted `v2` — Deterministic Readout** | **17/24 (70.8%)** | **6/6 (100.0%)** | **3/6 (50.0%)** | **3/6 (50.0%)** | **5/6 (83.3%)** | **8/8 (100%)** | **8/8 (100%)** |
| **Predicted `v2b` (+Flow-Mask Gate) — Frozen Cond 4 Qwen** | **18/24 (75.0%)** | **6/6 (100.0%)** | **4/6 (66.7%)** | **3/6 (50.0%)** | **5/6 (83.3%)** | **8/8 (100%)** | **8/8 (100%)** |
| **Predicted `v2b` (+Flow-Mask Gate) — Deterministic Readout** | **18/24 (75.0%)** | **6/6 (100.0%)** | **4/6 (66.7%)** | **3/6 (50.0%)** | **5/6 (83.3%)** | **8/8 (100%)** | **8/8 (100%)** |
| *Predicted `v2` Ablation (No Surface Flow) — Det Readout* | *13/24 (54.2%)* | *3/6 (50.0%)* | *3/6 (50.0%)* | *3/6 (50.0%)* | *4/6 (66.7%)* | *8/8 (100%)* | *4/8 (50%)* |

---

## 3. Key Takeaways

1. **Zero-Training Reader Ceiling Reached (`24/24 = 100.0%` Verified, `0.0 pp` Reader Drop on Predicted):**
   - Routing questions via Qwen's blinded text router (`48/48 = 100%`) + clamping sub-deadband jitter ($|\Delta| \le \tau \mapsto \texttt{+0.00000}$) inside the geometry module brings frozen multimodal `Qwen3-VL-8B` to **`24/24` (`100.0%`)** on verified evidence and **matches symbolic `read_geometry` `48/48` (`100%`)** on both `v2` (`17/24 = 70.8%`) and `v2b` (`18/24 = 75.0%`) predicted evidence.
   - Without deadband clamping, **all three un-clamped arms (`Cond 1`, `Cond 2`, `Cond 3`) collapse to `8/24` (`33.3%`, `0/8` image-still, `0/8` scene-still)** on predicted geometry because real predicted displacements always carry `~0.001–0.02` floating-point jitter.
2. **Exact Verified-to-Predicted Drop Attribution (`24/24 -> 17/24` [`v2`] / `18/24` [`v2b`]):**
   - **2D Localization & Image-Space Motion (`24/24 = 100%`, `0.0 pp` drop):** `97.9%` (`47/48`) endpoint `uv` hit rate `<= 0.075` (`median uv error = 0.0286`), **zero** wrong-instance swaps across all 24 pairs (`results/eval24_localization_audit_v2.png`), and **`8/8` (`100%`) image-`still` accuracy** on the new camera-tracking pairs.
   - **Stationary-Object Camera Motion (`Type 1`: `6/6 = 100%`, `Type 4 still/still`: `2/2 = 100%`):** `100%` scene-`still` recall (`median R_21 error = 1.09°`), dropping to `3/6` (`50%`) if `RAFT` cycle-consistent surface correspondence is ablated.
   - **Remaining `6` (`v2b`) to `7` (`v2`) Errors:** Concentrated entirely in **modest-displacement (`|dx| = 0.13–0.23`) 3D tumbling/rotating objects under simultaneous camera motion** (`5` [`v2b`] / `6` [`v2`] `depth_point_lifting` surface-vs-volume/scale boundary cases + `1` wide-pan `camera_alignment` case on `movi-e-396` [`rot_err = 5.59°`]).

---

## 4. Reproduce

```bash
conda run -n 11777-project python eval24_reader.py
conda run -n 11777-project python -m modal run modal_eval24.py
conda run -n 11777-project python -m modal run modal_eval24.py --no-images-followup
conda run -n 11777-project python -m modal run modal_eval24_transfer.py
python3 format_transfer_report.py
```
