"""Format summary tables, separate `still` accuracy, and the 24-pair fix/regression table."""
from __future__ import annotations

import json
from pathlib import Path

EVAL_READER_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_READER_DIR / "results"


def fmt_frac(k: int, n: int) -> str:
    pct = (100.0 * k / n) if n else 0.0
    return f"{k}/{n} ({pct:.1f}%)"


def main() -> None:
    comb_path = RESULTS_DIR / "combined_summary.json"
    main_path = RESULTS_DIR / "main_summary.json"
    target_path = comb_path if comb_path.exists() else main_path
    data = json.loads(target_path.read_text(encoding="utf-8"))
    res = data["results"]
    by_cond = res["by_condition"]
    conds = list(by_cond.keys())

    print("=== 1. PAIRED ACCURACY (OVERALL & BY PAIR TYPE) ===")
    for c in conds:
        g = by_cond[c]["groups"]
        print(
            f"{c:20s} | All={fmt_frac(g['all']['paired'], g['all']['n']):13s} "
            f"| T1(cam_only)={fmt_frac(g['type1_stationary_obj_moving_cam']['paired'], 6):11s} "
            f"| T2(cam_fol)={fmt_frac(g['type2_cam_follows_moving_obj']['paired'], 6):11s} "
            f"| T3(opp)={fmt_frac(g['type3_opposite_directions']['paired'], 6):11s} "
            f"| T4(agree)={fmt_frac(g['type4_agreement']['paired'], 6):11s} "
            f"| img={fmt_frac(g['all']['image'], 24)} | scn={fmt_frac(g['all']['scene'], 24)} "
            f"| invalid={g['all']['invalid']}"
        )

    print("\n=== 2. SEPARATE STILL ACCURACY (IMAGE-SPACE VS SCENE-SPACE) ===")
    for c in conds:
        st = by_cond[c]["still_breakdown"]
        print(
            f"{c:20s} | Image-still: {fmt_frac(st['image_still_all']['correct'], st['image_still_all']['n']):12s} "
            f"[T2={st['image_still_type2']['correct']}/6, T4={st['image_still_type4_agree']['correct']}/2, "
            f"FP_still={st['image_false_still_on_moving']['pred_still']}/16] | "
            f"Scene-still: {fmt_frac(st['scene_still_all']['correct'], st['scene_still_all']['n']):12s} "
            f"[T1={st['scene_still_type1']['correct']}/6, T4={st['scene_still_type4_agree']['correct']}/2, "
            f"FP_still={st['scene_false_still_on_moving']['pred_still']}/16]"
        )
        print(f"  Image confusion: {by_cond[c]['confusion']['image']}")
        print(f"  Scene confusion: {by_cond[c]['confusion']['scene']}")

    print("\n=== 3. TRANSITION COUNTS ===")
    print(json.dumps(res["transition_summary"], indent=2))

    print("\n=== 4. PER-PAIR FIX / REGRESSION TABLE (24 PAIRS) ===")
    for p in res["per_pair_table"]:
        c1 = p["conditions"]["cond1_both_pos"]
        c2 = p["conditions"]["cond2_frame_pos"]
        c3 = p["conditions"]["cond3_frame_delta"]
        extra = ""
        if "cond3_no_images" in p["conditions"]:
            cf = p["conditions"]["cond3_no_images"]
            extra = (
                f" | C3_NoImg=({cf['pred'][0]:5s},{cf['pred'][1]:5s})[{'OK' if cf['paired_ok'] else 'XX'}] "
                f"({p['transitions']['c3_to_c3_no_images']})"
            )
        print(
            f"{p['id']:11s} | {p['pair_type'][:16]:16s} | gold=({p['gold'][0]:5s},{p['gold'][1]:5s}) "
            f"| du={p['du']:+.5f} dx={p['dx']:+.5f} "
            f"| C1=({c1['pred'][0]:5s},{c1['pred'][1]:5s})[{'OK' if c1['paired_ok'] else 'XX'}] "
            f"| C2=({c2['pred'][0]:5s},{c2['pred'][1]:5s})[{'OK' if c2['paired_ok'] else 'XX'}] ({p['transitions']['c1_to_c2']:10s}) "
            f"| C3=({c3['pred'][0]:5s},{c3['pred'][1]:5s})[{'OK' if c3['paired_ok'] else 'XX'}] ({p['transitions']['c2_to_c3']:10s})"
            + extra
        )


if __name__ == "__main__":
    main()
