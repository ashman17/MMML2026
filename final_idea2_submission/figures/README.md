# Idea 2 figures

All figures are produced by `../scripts/make_figures.py` from `../evidence/metrics_final.json`. Qualitative panels also read archived frames and per-item records. Each figure exists as a vector `.pdf` (for LaTeX) and a 300-dpi `.png` (for preview). Okabe-Ito colors; every series is direct-labelled or shape-coded.

Paper numbers are the numbers in the compiled preview. LaTeX numbers floats in placement order, so Fig. 2 in the paper is `fig3_findings`.

| File | Where | Paper number | Width | Content |
|---|---|---|---|---|
| `fig1_method` | main | Fig. 1 | `\textwidth` | Midterm v1 vs. pose-adapted VLM vs. explicit four-stage grounding, with what each stage taught us |
| `fig3_findings` | main | Fig. 2 | `\textwidth` | A: VGGT 128→256 px and RE10K false motion under post-hoc K swap; B: two-object cross-view accuracy and where the 94 MMSI items go; C: learned reader vs. evidence-only controls |
| `fig2_mmsi` | main | Fig. 3 | `\columnwidth` | MMSI-Bench accuracy for raw, pose text (Midterm v1 interface), and adapter + pose (2 seeds), overall and by category |
| `figA1_reader_deadband` | appendix | Fig. 4 | `\columnwidth` | Reader ladder on 24 frame-balanced MOVi pairs |
| `figA2_focal_dose` | appendix | Fig. 5 | `\columnwidth` | VGGT focal over-estimate vs. input resolution; padded vs. cropped |
| `figA3_recall_identity` | appendix | Fig. 6 | `\columnwidth` | Candidate recall vs. cross-view accuracy for per-view fusion and 3D identity selection |
| `figA4_qualitative` | appendix | Fig. 7 | `\columnwidth` | MOVi divergent pair, ARKitScenes success, MMSI premise-convention failure |

`qualitative_picks.json` records which items the fixed selection rules in `fig_app_qualitative()` picked.

Regenerate: `python scripts/make_figures.py` from `final_idea2_submission/`. It needs matplotlib 3.8, pandas, pyarrow and Pillow; the Anaconda base env on this machine has them.
