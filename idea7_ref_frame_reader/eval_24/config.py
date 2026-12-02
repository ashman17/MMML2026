"""Pre-registered configuration for the 24-pair frame-selection vs. still-readout experiment.

All thresholds, model revision, decoding parameters, and prompt templates are fixed BEFORE
running Qwen3-VL inference. Do NOT tune any threshold post-hoc on model outputs.
"""
from pathlib import Path

EVAL_READER_DIR = Path(__file__).resolve().parent
READER_ROOT = EVAL_READER_DIR.parent
MMML_ROOT = READER_ROOT.parent
DISCOVERY_PILOT_DIR = MMML_ROOT / "idea7_ref_frame_pilot"
EVAL24_DIR = DISCOVERY_PILOT_DIR / "eval_24"
RESULTS_DIR = EVAL_READER_DIR / "results"

# Pre-registered fixed "still" thresholds (matching idea7_ref_frame_pilot & reader.py)
IMAGE_EPS: float = 0.02   # |u2 - u1| <= 0.02 normalized image widths -> "still"
SCENE_EPS: float = 0.05   # |x2 - x1| <= 0.05 fixed-view1 scene units -> "still"

# Pre-registered frozen model & inference hyperparameters
MODEL: str = "Qwen/Qwen3-VL-8B-Instruct"
REV: str = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
RESIZE_HW: tuple[int, int] = (384, 384)
MAX_NEW_TOKENS: int = 8
SHUFFLE_SEED: int = 777

FRAMES: tuple[str, str] = ("image", "scene")
LABELS: tuple[str, str, str] = ("left", "right", "still")

MAIN_CONDITIONS: tuple[str, str, str] = (
    "cond1_both_pos",     # Condition 1: Horizontal positions in both frames
    "cond2_frame_pos",    # Condition 2: Horizontal positions in the requested frame only
    "cond3_frame_delta",  # Condition 3: Signed scalar displacement in the requested frame only
)
FOLLOWUP_NO_IMAGES_COND: str = "cond3_no_images"
FROZEN_ROUTED_CLAMPED_COND: str = "cond4_routed_clamped"
IMAGES_ONLY_COND: str = "images_only"

PAIR_TYPES: tuple[str, str, str, str] = (
    "type1_stationary_obj_moving_cam",
    "type2_cam_follows_moving_obj",
    "type3_opposite_directions",
    "type4_agreement",
)

PAIR_TYPE_TITLES: dict[str, str] = {
    "type1_stationary_obj_moving_cam": "Type 1: Stationary object, moving camera (img=L/R, scene=still)",
    "type2_cam_follows_moving_obj": "Type 2: Camera follows moving object (img=still, scene=L/R)",
    "type3_opposite_directions": "Type 3: Opposite directions (img=L/R, scene=R/L)",
    "type4_agreement": "Type 4: Agreement (img == scene)",
}


def classify_pair_type(gold: dict[str, str]) -> str:
    """Deterministic partition of (gold['image'], gold['scene']) into the 4 experimental pair types."""
    im, sc = gold["image"], gold["scene"]
    if im == sc:
        return "type4_agreement"
    if im in ("left", "right") and sc == "still":
        return "type1_stationary_obj_moving_cam"
    if im == "still" and sc in ("left", "right"):
        return "type2_cam_follows_moving_obj"
    if (im, sc) in (("left", "right"), ("right", "left")):
        return "type3_opposite_directions"
    raise ValueError(f"Unexpected gold pair: {gold}")
