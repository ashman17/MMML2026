"""Build MOVi reader items (train/validation) from grounder-v2 predictions + simulator labels.

Usage (run from MMML2026/):
  python3 -I idea9_learned_frame_reader/reader/build_movi.py train_smoke

Per record and per frame question (image, scene) one item. Labels always come from simulator truth
under the thresholds stated in that item's prompt. Evidence is the REAL v2 prediction, except for
injected visually-checkable corruptions (wrong-instance swap; image-point flip). Modality dropout:
15% no images, 10% no evidence. Output: reader/data/<set>/items.jsonl + images/.
"""
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LFR = HERE.parent
sys.path.insert(0, str(HERE))
import prompts as P  # noqa: E402

SEED = 20261130
VARIANT = "v2"
P_CORRUPT, P_WRONG_INSTANCE = 0.25, 0.7
P_NO_IMAGE, P_NO_EVIDENCE = 0.15, 0.10
P_ALT_TAU = 0.30
TRAIN_TAU_ALT = [(0.01, 0.03), (0.03, 0.08), (0.04, 0.10)]
OOD_TAU = [(0.015, 0.065), (0.035, 0.12)]  # never used in training; secondary probe only


def gt_label(r, frame, tau):
    v = r["verification"]["source_du"] if frame == "image" else r["verification"]["world_dx"]
    eps = tau[0] if frame == "image" else tau[1]
    if abs(abs(v) - eps) < 0.005:
        return None
    return P.direction(v, eps)


def wrong_instance(r, pred, rng):
    """Grounder locked onto another visible instance: its GT track, mapped into the prediction's gauge."""
    d = rng.choice(r["distractors"])
    gz = np.array([p[2] for p in r["object"]["xyz_camera"]])
    pz = np.array([p[2] for p in pred["object"]["xyz_camera"]])
    s = float(np.median(pz / np.maximum(gz, 1e-6)))
    xyz = [(np.asarray(p) * s * (1 + rng.gauss(0, 0.05))).tolist() for p in d["xyz_camera"]]
    uv = [[min(max(c + rng.gauss(0, 0.01), 0.0), 1.0) for c in p] for p in d["uv"]]
    return dict(uv=uv, xyz_camera=xyz), dict(kind="wrong_instance", asset=d["asset"])


def image_flip(pred):
    (u1, v1), (u2, v2) = pred["object"]["uv"]
    u2f = min(max(u1 - (u2 - u1), 0.0), 1.0)
    return dict(uv=[[u1, v1], [u2f, v2]], xyz_camera=pred["object"]["xyz_camera"]), dict(kind="image_flip")


def main():
    name = sys.argv[1]
    src = LFR / "movi/items" / name
    recs = {json.loads(l)["id"]: json.loads(l) for l in (src / "pairs.jsonl").read_text().splitlines() if l}
    preds = {}
    for b in sorted((src / "predictions").glob("batch-*.json")):
        for p in json.loads(b.read_text())["variants"][VARIANT]:
            preds[p["id"]] = p
    missing = set(recs) - set(preds)
    assert not missing, f"{len(missing)} records lack predictions"
    out = HERE / "data" / name
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    rng = random.Random(SEED)
    items = []
    for rid in sorted(recs):
        r, pred = recs[rid], preds[rid]
        imgs = []
        for v in r["views"]:
            dst = out / "images" / Path(v["image"]).name
            shutil.copyfile(src / v["image"], dst)
            imgs.append(f"images/{dst.name}")
        phrase = pred["target_phrase"]
        for frame in ("image", "scene"):
            tau = (P.IMAGE_EPS, P.SCENE_EPS)
            if rng.random() < P_ALT_TAU:
                tau = rng.choice(TRAIN_TAU_ALT)
            label = gt_label(r, frame, tau)
            if label is None:
                tau, label = (P.IMAGE_EPS, P.SCENE_EPS), r["gold"][frame]
            obj, corr = pred["object"], dict(kind="none")
            if rng.random() < P_CORRUPT:
                if r["distractors"] and rng.random() < P_WRONG_INSTANCE:
                    obj, corr = wrong_instance(r, pred, rng)
                else:
                    obj, corr = image_flip(pred)
            u = rng.random()
            mod = "no_image" if u < P_NO_IMAGE else ("no_evidence" if u < P_NO_IMAGE + P_NO_EVIDENCE else "full")
            q = P.question(frame, phrase, rng)
            arm = "images_only" if mod == "no_evidence" else "evidence"
            text = P.build(arm, phrase, q, obj, pred["camera"], *tau)
            sym = P.symbolic(obj, pred["camera"], frame, *tau)
            du, dx = P.deltas(obj, pred["camera"])
            ev = dict(du=du, dx=dx, **P.camera_numbers(pred["camera"]))
            items.append(dict(id=f"{rid}:{frame}", images=[] if mod == "no_image" else imgs, text=text, answer=label,
                              meta=dict(record=rid, frame=frame, tau=tau, ev=ev, corruption=corr, modality=mod,
                                        symbolic=sym, gold=r["gold"][frame],
                                        camera_moving=r["verification"]["camera_moving"])))
    (out / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    h = hashlib.sha256((out / "items.jsonl").read_bytes()).hexdigest()
    from collections import Counter
    print(len(items), "items", h)
    print("labels", Counter(i["answer"] for i in items))
    print("corruption", Counter(i["meta"]["corruption"]["kind"] for i in items),
          "modality", Counter(i["meta"]["modality"] for i in items))
    full = [i for i in items if i["meta"]["modality"] != "no_evidence"]
    print("symbolic==label on evidence items:", sum(i["meta"]["symbolic"] == i["answer"] for i in full), "/", len(full))


if __name__ == "__main__":
    main()
