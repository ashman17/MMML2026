# Figure index

Each figure has an SVG and a PDF. SVG files preserve the visual structure for editing and the PDFs embed into LaTeX or the print poster. Camera and object trajectories shown in the case visuals come from archived experiment data. The figures do not require GPU inference.

| Stem | What it shows | Input |
|---|---|---|
| cable_pair | Same cable, two views, with verified projected-center rings | MOVi-E 36 from the 24-pair control manifest |
| grounding_pipeline | Object and camera branches, coordinate frame, and readout | Editable SVG drawn from the explicit v2 method |
| mmsi_headlines | All 1,000 items and 198 multi-image reasoning items under Qwen3-VL | Full MMSI-Bench aggregate |
| mmsi_categories | Eleven category differences against raw | Full MMSI-Bench aggregate |
| reader_interface | Verified and v2 evidence on the same 24 MOVi pairs | Reference-frame reader summary |
| motion_bands | False still calls in each fresh motion band | Fresh v2 aggregate |
| displacement_audit | Offline scale-aligned estimates against verified displacement | Fresh v2 per-case data |
| threshold_tradeoff | 0.05 vs 0.02 on the same 48 scenes | Fresh v2 and prespecified candidate scores |
| motion_examples | Correct direction, attenuated motion, and sign reversal with real RGB endpoints | Fresh scenes E-427, E-549 and D-981 |

Matplotlib plots and RGB panels rebuild with [make_figures.py](../scripts/make_figures.py). Key numbers and cohort provenance are documented in the [evidence ledger](../evidence/claims.md). The pipeline SVG is a separate editable source.
