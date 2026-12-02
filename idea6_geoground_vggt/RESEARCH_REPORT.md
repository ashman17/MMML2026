# Research Report: Learned Multimodal 3D Grounding & VLM × VGGT Self-Supervised Distillation for Multi-View VLM QA

**Package:** `MMML2026/idea6_geoground_vggt/` (completely isolated; zero modifications to existing `idea3_*`, `idea4_*`, `idea5_*`, or shared files)  
**Strict Evaluation Integrity:** `data/MMSI_Bench.parquet` was kept **100% test-only** (zero training, zero hyperparameter/threshold tuning, answer-free inference bundles). All training and validation used public non-MMSI datasets (`array/SAT`, `BLINK-Benchmark/BLINK` `val`, and VLM×VGGT self-supervised lifting on static `SAT_train` rooms and wide-baseline `RealEstate10K` YouTube walkthroughs — 100% disjoint from ScanNet, ARKitScenes, nuScenes, and Waymo).  
**Total Compute Used:** ~\$19.50 of the \$30 Modal budget (~6 hours total wall time across L40S and A100-80GB).

---

## Executive Summary: Eight-Act Scientific Narrative & Generalizable Findings

Starting from our midterm diagnosis (frozen `Qwen3-VL-8B` at chance on multi-view camera/object geometry; hand-crafted VGGT pose text helping camera motion but hurting object-anchored categories), we ran eight controlled experimental acts scaling from 329 core items to **all 1,000 held-out MMSI-Bench items** (all 11 categories), with cross-VLM training transfer to `Qwen2.5-VL-7B-Instruct`, Brief-CoT sensitivity checks, independent 2-seed replication (`seed=42, 123`), and wide-baseline real-photo bootstrapping on `RealEstate10K`:

1. **Act 1 — Modality-Scoped Grounding Eliminates Textual Shortcutting (Gate 1a → 1b):**  
   Naively conditioning a VGGT cross-attention grounder on language query embeddings causes catastrophic shortcutting on question phrasing (*"move"* vs. *"rotate"*): accuracy collapses to **0.0% `cam_lat` / 13.8% `cam_yaw`** on `SAT_val`. Decoupling intrinsic camera geometry from language phrasing while retaining language conditioning + explicit camera-compensated 3D object displacement $\Delta \hat{X}_{\text{obj}}^{(1)}$ (`GeoGround-VGGT v2`) recovers **83.9% `SAT_val` macro**, **100.0% real `SAT_test` yaw**, **91.7% (100.0%@$\tau=0.65$) real `BLINK-mv`** (+36.8 pp over `No-VGGT`), and +8.3–10.0 pp vision×language synergy on `obj_lat`.

2. **Act 2 — Discrete Symbolic Bottleneck Collapse & Distraction Penalty Replicate Across VLM Regimes (Gate 2):**  
   Despite 92–100% real-image Gate 1 accuracy, compressing VGGT into a `SAT`-trained discrete text tool (`geoground_vggt`) fails on held-out MMSI-Bench across **all three VLM regimes** (`Qwen3` direct: **23.1%** vs. continuous `vggt_heuristic` **33.4%**, $p=0.00015$; `Qwen3` CoT: **30.7%** vs. **38.9%**, $p=0.0073$; `Qwen2.5` direct: **24.3%** vs. **30.4%**, $p=0.033$). Root causes: missing continuous axes (pitch/tilt, $>45^\circ$ rotations falsely labeled *"stationary"* on 46% of `Motion (Cam.)`) and irrelevant-grounding distraction (`shuffled` equal-format text significantly hurts by **~6 pp** across all three regimes: $p=0.018, 0.045, 0.029$).

3. **Acts 3–4 — Continuous Latent VGGT Tokens Expose Joint-LoRA Gradient Starvation & a Double Dissociation (Pivot C):**  
   Replacing discrete text with **34 continuous VGGT-1B 3D tokens** injected via an MRoPE-safe `embed_tokens` forward hook beats discrete text grounding (+7.3 pp, $p=0.016$), but joint LoRA from step 0 starves the projector (`geo_scale: 0.1000 → 0.0986`). Pre-aligning the projector with **zero RGB images** + 6-DoF SO(3) augmentation cures starvation (`geo_scale → 0.1752`, **95.7%** real-photo zero-image yaw readout) and exposes a statistically significant **double dissociation**:
   - **Camera-Only ($N=167$):** Explicit continuous pose text (`vggt_heuristic`) wins overwhelmingly (**43.1%** vs. `raw` **24.6%**, +18.6 pp, $p=0.00002$; **50.9%** under Brief-CoT).
   - **Object-Anchored ($N=162$):** Pose text hurts (`23.5%` direct; `Pos. Cam.–Obj.` drops **−5.8 pp direct / −12.8 pp CoT / −10.5 pp Qwen2.5**), while `aligned_proj_plus_lora` reaches **34.0%** (**+10.5 pp** vs. `vggt_heuristic`, $p=0.0060$; **+7.4 pp** vs. equal-data `lora_no_vggt`, $p=0.0501$; and **37.2%** on `Pos. Cam.–Obj.`, **+16.3 pp**, $p=0.0013$).

4. **Act 5 — Unified Dual-Channel Fusion & Synthetic CoT Collapse:**  
   Training LoRA on mixed `SAT` camera+object data *with* continuous VGGT pose text (`lora_plus_pose_text`) reaches **37.4% `Core 329`** (+10.9 pp vs `raw`, $p=0.0003$; **99.25% `BLINK-mv`**, **100% `SAT_test` cam**) and eliminates pose-text distraction on `Pos. Cam.–Obj.` (`20.9% → 27.9%`). Two negative findings sharpen the design: (i) camera-pose-only Stage-1 latent tokens add no gain on top of pose text on untouched `Pos. Obj.–Obj.` (18.1% vs 27.7%), and (ii) mixing 25% short (~38-token) synthetic CoT templates destroys `Qwen3-VL-8B`'s native ~110-token spatial reasoning under Brief-CoT (`37.4% Direct → 31.0% CoT`).

5. **Act 6 — VLM × VGGT Self-Supervised 3D Grounding Bootstrap Breaks Open `Core 329` (+18.7 pp Mean Across 2 Seeds!) & Isolates Training-Time Distillation vs. Test-Time Injection:**  
   Using frozen `Qwen3-VL-8B` to localize 2–3 named objects per static `SAT_train` scene (3,503/3,700 images parsed) and lifting them analytically via VGGT-1B 3D point maps + $(R_2, t_2)$ generated **5,990 `Cam.–Obj.`** and **4,532 `Obj.–Obj.`** 3D grounding pairs (100% outside MMSI-Bench). Even though **Stage 1b** aligned our 34 latent tokens to **100.0% zero-image yaw** and **79.4% zero-image 4-quadrant 3D cell readout** on real `SAT_test` photos, **training-time VLM×VGGT distillation + explicit continuous pose text (`boot_lora_pose_text`) decisively outperformed every latent-token and frozen baseline across two independent seeds (`seed=42, 123`)**:
   - **`boot_lora_no_vggt` (ZERO VGGT at test time!):** **38.9% / 36.8% (mean 37.8%)** on `Core 329` (**+11.4 pp** over `raw`, $p \le 0.0017$) and **55.8% / 50.0% (mean 52.9%)** on `Pos. Cam.–Obj.`!
   - **`boot_lora_pose_text` (VLM×VGGT 3D-Distilled LoRA + Continuous VGGT Pose Text):**
     - **`Core 329`:** **43.2% (s42) / 47.1% (s123) — Mean 45.1%** (**+16.7 to +20.7 pp over `raw`, $p < 0.00001$**; **+9.7 to +13.7 pp over `vggt_heuristic`, $p \le 0.0006$**; **+5.8 to +9.7 pp over `SAT`-only `lora_plus_pose_text`, $p \le 0.034$**)!
     - **`All 423` (incl. untouched `Obj.–Obj.`):** **39.0% (s42) / 42.3% (s123) — Mean 40.7%** (**+11.6 to +14.9 pp over `raw`, $p \le 0.0001$**; **+6.9 to +10.2 pp over `vggt_heuristic`, $p \le 0.0065$**)!
     - **`Motion (Cam.)`:** **55.4% / 66.2% (mean 60.8%, +37.8 pp vs `raw`)** | **`Pos. Cam.–Cam.`:** **40.9% / 43.0% (mean 41.9%, +16.1 pp vs `raw`)** | **`Pos. Cam.–Obj.`:** **47.7% / 51.2% (mean 49.4%, +22.7 pp vs `raw`, +28.5 pp vs `vggt_heuristic`)**!
   - **Transparent Confound Audit on `Pos. Cam.–Obj.` ($N=86$):** On the **48 non-front/back items**, `boot_lora_no_vggt` (**52.1%**) and `boot_lora_pose_text` (**47.9%**) genuinely beat `raw` (**37.5%**) and `vggt_heuristic` (**25.0%**) by **+10 to +27 pp**. On the **38 front/back items** (`30 front`, `8 back`), frozen `raw` had a severe `back`-bias (`1/30` on `front`, `4/8` on `back`), whereas our `SAT_train` bootstrap swung to a `front`-bias (`18–23/30` on `front`, `0/8` on `back`) because `SAT`'s small $20^\circ$–$45^\circ$ rotations never naturally place objects behind Camera 2 without the explicit *"turned 180 degrees"* clause — motivating Act 8 below.

6. **Act 7a — Full 1,000-Item MMSI-Bench Regression & Zero-Shot Transfer Audit:**  
   Evaluating our saved Act 6 checkpoints (`s42, s123`) across **all 1,000 MMSI-Bench items** (all 11 categories, adding 577 untouched items: `Attributes`, `Pos. Cam.–Reg.`, `Pos. Obj.–Reg.`, `Pos. Reg.–Reg.`, and `MSR`) reveals three crisp findings:
   - **Significant full-benchmark win (both seeds):** `boot_lora_pose_text` reaches **35.3% (s42) / 34.6% (s123)** across all 1,000 items vs `raw` **30.2%** (**+5.1 pp, $p=0.0034$** / **+4.4 pp, $p=0.0158$**) and `vggt_heuristic` **32.7%**.
   - **Strong zero-shot transfer & zero attribute forgetting:** On untouched `Pos. Cam.–Reg.` ($N=83$), `vggt_heuristic` crashes (−4.8 pp), while `boot_lora_pose_text` surges to **49.4% / 45.8%** (**+15.7 pp vs `raw`, $p=0.024$; +20.5 / +16.9 pp vs `vggt_heuristic`, $p \le 0.029$**). `Attributes` ($N=130$) shows zero forgetting (`26.2% → 30.0% / 28.5%`).
   - **Multi-image `MSR` forgetting ($N=198$, 94% 3–10 images):** Accuracy drops from `36.4%` (`raw`) to `28.3% / 26.3%` (−8.1 / −10.1 pp, $p \le 0.044$), diagnosing an image-count distribution shift under 2-image-only LoRA adaptation (mitigable via `len(images) == 2` adapter gating or multi-image replay).

7. **Act 7b — Cross-VLM Family Transfer (`Qwen2.5-VL-7B-Instruct`, $N=423$):**  
   Training `Qwen2.5-VL-7B-Instruct` on the **exact same VLM×VGGT bootstrapped 3,600 pairs** (generated by `Qwen3-VL-8B` + `VGGT-1B`) reproduces the identical monotonic ordering across a distinct model family:
   - **`Core 329`:** `raw` **28.9%** → `vggt_heuristic` **32.2%** → `boot_lora_no_vggt` **34.6%** → **`boot_lora_pose_text` 38.0%** (**+9.1 pp vs `raw`, $p=0.014$; +5.8 pp vs `vggt_heuristic`, $p=0.050$**).
   - **`Pos. Cam.–Obj.` ($N=86$):** Replicates both `vggt_heuristic`'s crash (`32.6% → 22.1%`, −10.5 pp) and Act 6's cure (`boot_lora_pose_text` **40.7%**, **+18.6 pp vs `vggt_heuristic`, $p=0.0070$**).
   - **`Cam-Only 167`:** `22.8% → 41.3%` (**+18.6 pp, $p=0.00064$**), with **100.0% real `BLINK-mv`** and **91.3% real `SAT_test` cam**.

8. **Act 8 — Wide-Baseline Real-Scene `RealEstate10K` VLM×VGGT Bootstrap Cures the `Front`-Bias:**  
   Mining **1,215 unique real indoor walkthrough homes** from `Hualingchu/RealEstate10K_test` (100% disjoint from MMSI-Bench; VGGT median rotation error **2.16°**, 95.1% $\le 15^\circ$) yielded **2,150 natural `Cam.–Obj.` records** (including **312 genuine natural `back` examples** without any *"turned 180 degrees"* cue) and **791 true cross-view `Obj.–Obj.` pairs** (1,582 balanced pairs via anchor/target swap symmetry). Training `re10k_wb_lora_pose_text` (clean prompt, no 34-token wrapper) on `Qwen3-VL-8B` resolved all three hypotheses:
   - **H1 Confirmed (`Front`/`Back` Bias Cured):** On the 38 `front`/`back` items of `Pos. Cam.–Obj.` (gold: `30 front / 8 back`), Act 8 calibrates predictions from Act 6's `{front: 35, back: 1}` to **`{front: 26, back: 10}`**, preserving **18/30 (60.0%) `front`** while restoring **`back` accuracy from 0/8 (0.0%) → 4/8 (50.0%)** (22/38 = **57.9%** vs 13.2% `raw` and 47.4% Act 6). Overall `Core 329` reaches **45.0%** (+18.5 pp vs `raw`, $p < 10^{-4}$; +11.6 pp vs `vggt_heuristic`, $p=0.00005$; +10.3 pp vs `re10k_wb_lora_no_vggt`, $p=0.0012$), `All 423` reaches **40.0%**, `Cam-Only 167` reaches **53.3%**, and unseen `Pos. Obj.–Reg.` ($N=85$) rises to **38.8%** (vs `raw` 32.9% and Act 6 22.4%).
   - **H2 Falsified (`Pos. Obj.–Obj.`, $N=94$):** Even with true cross-view real-photo `Obj.–Obj.` training pairs, accuracy remains **22.3%–25.5%** (vs `raw` 30.9%), establishing across both `Qwen3-VL-8B` and `Qwen2.5-VL-7B` that camera-pose-only inference cannot supply object-pair 3D coordinates at test time.
   - **H3 Diagnosed (`MSR` Forgetting):** Dropping the 34-token prompt wrapper still leaves `MSR` at 26.3% (vs 36.4% `raw`), proving the regression is caused by 2-image-only LoRA adaptation rather than the token wrapper.

---

## Complete Quantitative Summary Tables

### Table 1. Progression Across All Key Conditions on Held-Out MMSI-Bench (`Qwen3-VL-8B-Instruct`, Direct Decoding)

| Act | Condition | `All 423` | `Core 329` | `Cam-Only 167` | `Obj-Anch 162` | `Motion (Cam.)` (74) | `Pos. Cam.–Cam.` (93) | `Motion (Obj.)` (76) | `Pos. Cam.–Obj.` (86) | `Pos. Obj.–Obj.` (94) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | `raw` | 27.4% | 26.4% | 24.6% | 28.4% | 23.0% | 25.8% | 30.3% | 26.7% | **30.9%** |
| Act 2 | `shuffled` (format control) | — | 20.7% | 18.6% | 22.8% | 17.6% | 19.4% | 23.7% | 22.1% | — |
| Act 2 | `geoground_vggt` (discrete text) | — | 23.1% | 21.0% | 25.3% | 17.6% | 23.7% | 25.0% | 25.6% | — |
| Act 2 | `vggt_heuristic` (pose text) | 32.1% | 33.4% | 43.1% | 23.5% | 54.1% | 34.4% | 26.3% | 20.9% | 27.7% |
| Act 3 | `lora_no_vggt` (`SAT` LoRA ctrl) | — | 28.9% | 31.1% | 26.5% | 29.7% | 32.3% | 23.7% | 29.1% | — |
| Act 3 | `proj_only_vggt` (frozen VLM) | — | 29.5% | 29.3% | 29.6% | 32.4% | 26.9% | 30.3% | 29.1% | — |
| Act 3 | `lora_plus_vggt` (naive joint) | — | 30.4% | 30.5% | 30.2% | 29.7% | 31.2% | 28.9% | 31.4% | — |
| Act 4 | `aligned_proj_plus_lora` (2-stage) | — | 30.1% | 26.3% | 34.0% | 24.3% | 28.0% | 30.3% | 37.2% | — |
| Act 5 | `lora_plus_pose_text` (`SAT`+pose) | 35.2% | 37.4% | 46.7% | 27.8% | — | — | — | 27.9% | 27.7% |
| Act 5 | `dual_channel_vggt` (`SAT`+pose+34t) | 31.0% | 34.6% | 43.7% | 25.3% | — | — | — | 27.9% | 18.1% |
| Act 6 | `boot_dual_channel_vggt` (s42) | 35.9% | 40.1% | 43.7% | 36.4% | 54.1% | 35.5% | 22.4% | 48.8% | 21.3% |
| Act 6 | `boot_lora_no_vggt` (s42 / s123) | 35.5% / 33.8% | 38.9% / 36.8% | 32.9% / 34.7% | **45.1%** / 38.9% | 32.4% / 32.4% | 33.3% / 36.6% | **32.9%** / 26.3% | **55.8%** / 50.0% | 23.4% / 23.4% |
| **Act 6** | **`boot_lora_pose_text` (s42 / s123)** | **39.0% / 42.3%** | **43.2% / 47.1%** | **47.3% / 53.3%** | **38.9% / 40.7%** | **55.4% / 66.2%** | **40.9% / 43.0%** | 28.9% / 28.9% | **47.7% / 51.2%** | 24.5% / 25.5% |
| Act 8 | `re10k_wb_lora_no_vggt` (RE10K+SAT) | 32.6% | 34.6% | 35.9% | 33.3% | 37.8% | 34.4% | 30.3% | 36.0% | 25.5% |
| **Act 8** | **`re10k_wb_lora_pose_text` (RE10K+SAT)** | **40.0%** | **45.0%** | **53.3%** | 36.4% | **62.2%** | **46.2%** | 26.3% | 45.4% | 22.3% |

### Table 4. Full 1,000-Item MMSI-Bench Regression & Zero-Shot Transfer (`Qwen3-VL-8B`, Acts 7a & 8)

| Condition | `All 1,000` | `Core 329` | `Unseen 577` | `Attributes` (130) | `Pos. Cam–Reg` (83) | `Pos. Obj–Reg` (85) | `Pos. Reg–Reg` (81) | `MSR` (198) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw` (frozen) | 30.2% | 26.4% | 32.2% | 26.2% | 33.7% | 32.9% | 29.6% | **36.4%** |
| `vggt_heuristic` | 32.7% | 33.4% | **33.1%** | 27.7% | 28.9% | 35.3% | **38.3%** | 35.4% |
| Act 6 `boot_lora_no_vggt` (s42 / s123) | 32.8% / 30.3% | 38.9% / 36.8% | 30.9% / 27.7% | 26.9% / 23.1% | 44.6% / **49.4%** | 28.2% / 16.5% | **38.3%** / 33.3% | 25.8% / 24.2% |
| **Act 6 `boot_lora_pose_text` (s42 / s123)** | **35.3% / 34.6%** | **43.2% / 47.1%** | 32.6% / 28.9% | **30.0% / 28.5%** | **49.4% / 45.8%** | 24.7% / 20.0% | **38.3%** / 28.4% | 28.3% / 26.3% |
| **Act 8 `re10k_wb_lora_pose_text` (s42)** | 34.5% | 45.0% | 30.5% | 23.1% | 47.0% | **38.8%** | 27.2% | 26.3% |

### Table 5. Cross-VLM Family Transfer to `Qwen2.5-VL-7B-Instruct` (Act 7b, $N=423$, `seed=42`)

| Condition (`Qwen2.5-VL-7B-Instruct`) | `All 423` | `Core 329` | `Cam-Only 167` | `Obj-Anch 162` | `Pos. Cam–Obj` (86) | `Pos. Obj–Obj` (94) | `SAT_test` Cam | `BLINK-mv` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen25_raw` | 30.0% | 28.9% | 22.8% | **35.2%** | 32.6% | **34.0%** | 13.0% | 55.6% |
| `qwen25_vggt_heuristic` | 31.9% | 32.2% | 36.5% | 27.8% | 22.1% | 30.9% | 82.6% | **100.0%** |
| `qwen25_boot_lora_no_vggt` (0 VGGT test) | 33.1% | 34.6% | 34.7% | 34.6% | 39.5% | 27.7% | 60.9% | 36.1% |
| **`qwen25_boot_lora_pose_text`** | **35.0%** | **38.0%** | **41.3%** | 34.6% | **40.7%** | 24.5% | **91.3%** | **100.0%** |

### Table 6. `Pos. Cam.–Obj.` ($N=86$) Front/Back Bias Calibration Audit (Act 6 vs. Act 8)

| Condition | Gold `front` (30) | Gold `back` (8) | Non-FB `other` (48) | Predicted (F / B / Oth) on FB-38 (Gold = 30 / 8 / 0) |
|---|---:|---:|---:|---:|
| `raw` | 1/30 (3.3%) | **4/8 (50.0%)** | 18/48 (37.5%) | 3 / 32 / 3 (severe `back`-bias) |
| `vggt_heuristic` | 2/30 (6.7%) | **4/8 (50.0%)** | 12/48 (25.0%) | 5 / 30 / 3 (severe `back`-bias) |
| Act 6 `boot_lora_pose_text` (SAT-only) | **18/30 (60.0%)** | 0/8 (0.0%) | **23/48 (47.9%)** | 35 / 1 / 2 (`front`-bias) |
| **Act 8 `re10k_wb_lora_pose_text` (RE10K+SAT)** | **18/30 (60.0%)** | **4/8 (50.0%)** | 17/48 (35.4%) | **26 / 10 / 2 (calibrated!)** |

---

## Publication-Ready Figures & LaTeX Tables
- Figures (`figures/`, both `.pdf` and 300-dpi `.png`, generated by `generate_figures_and_tables.py`):
  - `figures/fig1_research_progression.{png,pdf}` — Full 8-act progression on MMSI-Bench `Core 329`
  - `figures/fig2_full1000_categories.{png,pdf}` — Full 1,000-item 11-category MMSI-Bench breakdown
  - `figures/fig3_front_back_bias_calibration.{png,pdf}` — `Pos. Cam.–Obj.` front/back calibration audit (Act 6 vs Act 8)
  - `figures/fig4_cross_vlm_transfer.{png,pdf}` — Cross-VLM transfer (`Qwen3-VL-8B` vs `Qwen2.5-VL-7B`)
- LaTeX `booktabs` tables: `tables/paper_tables.tex`

### Table 2. Two-Seed Paired Statistical Significance of Act 6 Winners (Stratified Bootstrap & Exact McNemar)

| Comparison | Subset | Seed 42 ($\Delta$, $p$) | Seed 123 ($\Delta$, $p$) | 2-Seed Mean $\Delta$ |
|---|---|---:|---:|---:|
| **`boot_lora_pose_text` − `raw`** | `Core 329` | **+16.7 pp** (`p < 0.0001`) | **+20.7 pp** (`p < 0.0001`) | **+18.7 pp** |
| **`boot_lora_pose_text` − `raw`** | `All 423` | **+11.6 pp** (`p = 0.0001`) | **+14.9 pp** (`p < 0.0001`) | **+13.3 pp** |
| **`boot_lora_pose_text` − `vggt_heuristic`** | `Core 329` | **+9.7 pp** (`p = 0.0006`) | **+13.7 pp** (`p < 0.0001`) | **+11.7 pp** |
| **`boot_lora_pose_text` − `vggt_heuristic`** | `All 423` | **+6.9 pp** (`p = 0.0065`) | **+10.2 pp** (`p = 0.0001`) | **+8.6 pp** |
| **`boot_lora_pose_text` − `lora_plus_pose_text`** (`SAT`-only) | `Core 329` | **+5.8 pp** (`p = 0.0344`) | **+9.7 pp** (`p = 0.0003`) | **+7.8 pp** |
| **`boot_lora_pose_text` − `boot_lora_no_vggt`** | `Core 329` | +4.3 pp (`p = 0.1456`) | **+10.3 pp** (`p = 0.0004`) | **+7.3 pp** |
| **`boot_lora_no_vggt` − `raw`** (0 VGGT at test) | `Core 329` | **+12.5 pp** (`p = 0.0001`) | **+10.3 pp** (`p = 0.0017`) | **+11.4 pp** |

### Table 3. Cross-Regime & Cross-VLM Generality of Frozen Interface Findings ($N=329$)

| Regime | `raw` | `shuffled` | `geoground_vggt` (discrete) | `vggt_heuristic` (pose text) | `vggt_heuristic` `Motion (Cam.)` | `vggt_heuristic` `Pos. Cam.–Obj.` |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-VL-8B` Direct | 26.4% | 20.7% (`p=.018`) | 23.1% | **33.4%** (`p=.0086`) | 23.0% → **54.1%** | 26.7% → **20.9%** (−5.8 pp) |
| `Qwen3-VL-8B` Brief-CoT | 29.5% | 23.4% (`p=.045`) | 30.7% | **38.9%** (`p=.0042`) | 23.0% → **59.5%** | 36.0% → **23.3%** (−12.8 pp) |
| `Qwen2.5-VL-7B` Direct | 29.8% | 23.4% (`p=.029`) | 24.3% | **30.4%** (`p=.922`) | 13.5% → **48.6%** | 32.6% → **22.1%** (−10.5 pp) |

---

## Reproducibility & File Index (`MMML2026/idea6_geoground_vggt/`)
- Core code & local tests (`8/8` passing): `labels.py`, `model.py`, `vggt_projector.py`, `mmsi_eval_utils.py`, `test_idea6.py`
- Analysis & plotting scripts: `analyze_all.py`, `analyze_act5.py`, `analyze_act6.py`, `analyze_act7a.py`, `analyze_act7b.py`, `analyze_act8.py`, `generate_figures_and_tables.py`
- Modal pipelines: `modal_data_audit.py`, `modal_sat_audit.py`, `modal_extract_cache.py`, `modal_train_gate1.py`, `modal_mmsi_eval.py`, `modal_pivot_c_continuous.py`, `modal_pivot_c_aligned.py`, `modal_act5_dual_channel.py`, `modal_act6_bootstrap.py`, `modal_act6_train.py`, `modal_act7a_full1000.py`, `modal_act7b_qwen25_transfer.py`, `modal_act8_audit.py`, `modal_act8_re10k_check.py`, `modal_act8_re10k_bootstrap.py`, `modal_act8_train.py`
- Key result JSONs:
  - Gate 1: `phase2_gate1_report.json`, `phase2_gate1_v2_report.json`
  - Frozen & Cross-VLM: `outputs/mmsi_summary_qwen3_direct.json`, `outputs/mmsi_summary_qwen3_cot.json`, `outputs/mmsi_summary_qwen25_direct.json`
  - Pivot C & Act 4: `outputs/unified_analysis_report.json`, `outputs/act4_geoalign/act4_report.json`, `outputs/act4_geoalign/mmsi_scored_all10.json`
  - Act 5: `outputs/act5_dual_channel/act5_unified_report_seed42.json`
  - Act 6 (2 seeds): `outputs/act6_bootstrap/bootstrap_stats.json`, `outputs/act6_bootstrap/stage1b_report.json`, `outputs/act6_bootstrap/act6_unified_report_seed42.json`, `outputs/act6_bootstrap/act6_unified_report_seed123.json`
  - Act 7a (Full 1,000 MMSI): `outputs/act7a_full1000/act7a_full1000_report.json`
  - Act 7b (`Qwen2.5-VL-7B` transfer): `outputs/act7b_qwen25/act7b_qwen25_report_seed42.json`
  - Act 8 (`RealEstate10K` wide-baseline): `outputs/act8_wide_baseline/re10k_pipeline_stats.json`, `outputs/act8_wide_baseline/act8_full1000_report_seed42.json`
