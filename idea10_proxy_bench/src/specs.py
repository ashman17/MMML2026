"""Answer-free wording specs (SHARED RULES §4). No gold, no geometry, no option-to-answer mapping.

  python -I src/specs.py data/queue_dev.jsonl wording/specs_dev.jsonl

Options are listed in a seeded display order unrelated to the gold; the final letter order is assigned at assembly.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

QUAD_M = {"front-left": "in front of and to the left of {ref}", "front-right": "in front of and to the right of {ref}",
          "back-left": "behind and to the left of {ref}", "back-right": "behind and to the right of {ref}"}
CARD4_M = {"forward": "ahead of {ref} (in the direction it faces)", "backward": "behind {ref}",
           "left": "to the left of {ref}", "right": "to the right of {ref}"}
TURN_M = {"about the same direction": "kept roughly the same heading (turned less than about 45 degrees)",
          "turned right": "turned to the right by a large angle (roughly a quarter turn, 45-135 degrees)",
          "turned left": "turned to the left by a large angle (roughly a quarter turn, 45-135 degrees)",
          "turned around": "turned around to face roughly the opposite way (more than 135 degrees)"}
EGO_M = {"left and nearer": "to the left of {A} and nearer to the camera than {A}",
         "left and farther": "to the left of {A} and farther from the camera than {A}",
         "right and nearer": "to the right of {A} and nearer to the camera than {A}",
         "right and farther": "to the right of {A} and farther from the camera than {A}"}
OBS_M = {"front-left": "ahead of you and to your left", "front-right": "ahead of you and to your right",
         "back-left": "behind you and to your left", "back-right": "behind you and to your right"}


def order(it):
    opts = list(it["options"])
    return sorted(opts, key=lambda o: hashlib.sha256(f"idea10-disp|{it['qid']}|{o}".encode()).hexdigest())


def spec(it):
    st, pr, nm, ri = it["subtype"], it["params"], it["names"], it["role_image"]
    N = len(it["frame_keys"])
    camref = lambda k: f"the camera that took image {k}"  # noqa: E731
    objs = {r: {"name": nm[r], "seen_in_image": ri[r]} for r in nm}
    disp = order(it)
    s = {"wid": it["qid"], "n_images": N, "objects": objs, "facts_to_state": [], "category": None}
    if st in ("cam_pos_quad", "cam_pos_card"):
        ref = camref(pr["i"]) + f" (its position, and the direction it was facing)"
        s["category"] = "camera position"
        s["ask"] = f"Where was {camref(pr['j'])} positioned relative to {ref}?"
        M = QUAD_M if st == "cam_pos_quad" else CARD4_M
        if st == "cam_pos_card":
            s["ask"] += " Ask for the main (dominant) direction only."
        s["option_meanings"] = [M[o].format(ref=f"camera {pr['i']}") for o in disp]
    elif st == "cam_turn":
        s["category"] = "camera rotation"
        s["ask"] = "How did the camera's horizontal facing direction (heading) change from image 1 to image 2?"
        s["option_meanings"] = [TURN_M[o] for o in disp]
    elif st == "mv_traj":
        s["category"] = "camera trajectory over several images"
        s["facts_to_state"] = [f"the {N} images were taken one after another, in the order shown, by a single moving camera"]
        s["ask"] = (f"Relative to where the camera was when it took image 1, and the direction it was facing then, "
                    f"where was the camera when it took image {N}?")
        s["option_meanings"] = [QUAD_M[o].format(ref="the image-1 camera") for o in disp]
    elif st in ("obj_in_cam_quad", "mv_objcam"):
        s["category"] = "object relative to a camera"
        s["ask"] = f"Relative to {camref(pr['k'])} (its position and the direction it was facing), where is the {nm['X']}?"
        s["option_meanings"] = [QUAD_M[o].format(ref=f"camera {pr['k']}") for o in disp]
    elif st == "closest_obj":
        s["category"] = "camera-object distance"
        s["ask"] = f"At the moment image {pr['k']} was taken, which of the four objects was closest to the camera?"
        s["option_meanings"] = [f"the {o}" for o in disp]
    elif st == "mv_closest_cam":
        s["category"] = "which camera is closest to an object"
        s["ask"] = f"Which of the listed images was taken from the camera position closest to the {nm['X']}?"
        s["option_meanings"] = [o.replace("image", "Image") for o in disp]
    elif st.endswith("ego"):
        s["category"] = "object-object, camera viewpoint"
        s["ask"] = f"Seen from the viewpoint of {camref(pr['k'])}, where is the {nm['B']} relative to the {nm['A']}?"
        s["option_meanings"] = [EGO_M[o].format(A=f"the {nm['A']}") for o in disp]
    elif st.endswith("observer"):
        s["category"] = "object-object, imagined observer"
        if pr["back_to"]:
            s["facts_to_state"] = [f"imagine standing at the {nm['A']} with your back to the {nm['C']} (facing directly away from it)"]
        else:
            s["facts_to_state"] = [f"imagine standing at the {nm['A']}, facing toward the {nm['C']}"]
        s["ask"] = f"Where is the {nm['B']} relative to you?"
        s["option_meanings"] = [OBS_M[o] for o in disp]
    elif st.endswith("premise_dir"):
        s["category"] = "object-object, compass frame from a stated premise"
        s["facts_to_state"] = [f"the {nm['C']} is {pr['premise_dir']} of the {nm['A']}"]
        anc = nm["C"] if pr["anchor"] == "C" else nm["A"]
        s["ask"] = f"In which compass direction is the {nm['B']} from the {anc}?"
        s["option_meanings"] = list(disp)
    elif st.endswith("facing"):
        s["category"] = "object-object, compass frame from an object's facing direction"
        s["facts_to_state"] = [f"the {nm['F']} faces {pr['facing_dir']} (its front/display side points {pr['facing_dir']})"]
        s["ask"] = f"In which compass direction is the {nm['B']} from the {nm['A']}?"
        s["option_meanings"] = list(disp)
    else:
        raise ValueError(st)
    s["display_order_canonical"] = disp  # kept by me for assembly; NOT given to the wording agent
    return s


def main(qpath, outpath):
    items = [json.loads(l) for l in Path(qpath).read_text().splitlines()]
    out = Path(outpath)
    out.parent.mkdir(parents=True, exist_ok=True)
    full = [spec(it) for it in items]
    out.with_suffix(".full.jsonl").write_text("".join(json.dumps(s) + "\n" for s in full))
    out.write_text("".join(json.dumps({k: v for k, v in s.items() if k != "display_order_canonical"}) + "\n" for s in full))
    print(len(full), "specs ->", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
