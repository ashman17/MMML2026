# Idea 7: Language-Conditioned Reference Frames — Zero-Label Evidence Recovery Grounder

Isolated experimental package (`MMML2026/idea7_ref_frame_grounder/`) answering:
> **Can we recover reliable object motion (both image-space and scene-space) from two views without supplying verified locations or motion labels at inference?**

- **Strict Benchmark Isolation:** Zero access to `data/MMSI_Bench.parquet` or MMSI source datasets; zero modifications to `idea5_learned_grounding/`, `idea6_geoground_vggt/`, `idea7_ref_frame_pilot/`, or `idea7_ref_frame_reader/`.
- **Shared Contract Alignment:** Consumes `../idea7_ref_frame_pilot/pairs.jsonl` (`N = 24` paired MOVi-D/E cases = `48` questions) in blinded mode (receiving only `(id, target, img1_bytes, img2_bytes)`), emitting schema-compatible predicted `object` (`uv`, `xyz_camera`) and `camera` (`R_21`, `t_21`) files in `predictions/`.
- **Full Findings & Tables:** See [RESEARCH_REPORT.md](RESEARCH_REPORT.md).

## Reproduce Locally & on Modal (`L40S`)

```bash
# 1. Local CPU unit tests (8/8 passing, including byte-for-byte prompt parity with idea7_ref_frame_reader)
conda run -n 11777-project python -m unittest discover -s . -p "test_*.py" -v

# 2. Run Grounder v1 baseline matrix (CLIPSeg, GroundingDINO, Single vs Paired Qwen3-VL, SAM2, DA2-Metric)
conda run -n 11777-project modal run modal_movi_grounder.py

# 3. Run Grounder v2 (Bidirectional SAM2-Video + Crop Verification + RAFT Surface & BG-RANSAC Alignment)
conda run -n 11777-project modal run modal_grounder_v2.py

# 4. Run External Real-Photo & Real-Video Generalization (SAT_test_real N=23, RealEstate10K N=20, Ref-DAVIS17 N=24)
conda run -n 11777-project modal run modal_real_validation.py
conda run -n 11777-project modal run modal_re10k_and_consistency.py

# 5. Regenerate diagnostic figures
conda run -n 11777-project python analyze_and_plot.py
```
