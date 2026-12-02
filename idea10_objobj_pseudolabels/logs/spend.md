# Modal spend log (cap $50). Estimates from wall-clock × list price (L40S ~$1.95/h, A100-80GB ~$2.50/h, CPU ~$0.05/h·core).

| When | What | Resource | Est. $ |
|---|---|---|---:|
| 2026-12-01 | SAT pair export (2 runs; 1st failed on a CLI arg before starting) | CPU 64 GB, ~4 min | 0.05 |
| 2026-12-01 | Labeler smoke #1 (image build + crash in my matching code; no output) | L40S ~8 min | 0.30 |
| 2026-12-01 | Labeler smoke #2 (5 pairs, 374 s) | L40S ~8 min | 0.30 |
| 2026-12-01 | Stage 1 labeling, 60 pairs, 5 containers (sum 5,756 s + loads/cold starts) | L40S ~1.7 h | 3.30 |
| 2026-12-01 | Volume listings | — | 0.00 |
| 2026-12-01 | VGGT poses: 282 + 44 + 484 pairs (3 runs) | L40S ~15 min | 0.50 |
| 2026-12-01 | Training smoke (arm D, 16 items; image build + 5 GB cache load) | A100-80GB ~10 min | 0.45 |
| 2026-12-01 | Eval smoke (arm A, 5 internal-dev items) | A100-80GB ~5 min | 0.20 |
| 2026-12-01 | Volume uploads (182 pairs' images, item files) | — | 0.00 |
| 2026-12-01 | First training/eval launch: zsh arg bug, failed at CLI parsing (nothing reached Modal) | — | 0.00 |
| 2026-12-01 | Training D s42 / D_shuf s42 / D s123 (1,286 / 2,638 / 1,159 s train + loads) | A100-80GB ~1.9 h | 4.75 |
| 2026-12-01 | Internal-dev eval, 6 arms × 140 items | A100-80GB ~50 min | 2.10 |
| 2026-12-01 | P0-dev eval, 6 arms × 100 items, run once (20–63 s inference + loads) | A100-80GB ~30 min | 1.25 |
| | **Running total** | | **≈ 13.4** |
