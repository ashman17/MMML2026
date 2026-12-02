"""Validate the shared pilot, construct blinded prompts, and score complete pairs."""
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

import jsonschema
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / "idea7_ref_frame_pilot"
RESULTS = ROOT / "results"
ARMS = ("images", "object", "camera", "both")
FRAMES = ("image", "scene")
LABELS = ("left", "right", "still")


def direction(delta, eps):
    if abs(delta) <= eps:
        return "still"
    return "right" if delta > 0 else "left"


def fixed_x(obj, camera):
    p1, p2 = np.array(obj["xyz_camera"])
    rot = np.array(camera["R_21"])
    return [p1[0], (rot.T @ (p2 - camera["t_21"]))[0]]


def read_geometry(obj, camera):
    x1, x2 = fixed_x(obj, camera)
    u1, u2 = obj["uv"]
    return {"image": direction(u2[0] - u1[0], .02), "scene": direction(x2 - x1, .05)}


def load_verified():
    records = [json.loads(s) for s in (PILOT / "pairs.jsonl").read_text().splitlines()]
    validator = jsonschema.Draft202012Validator(json.loads((PILOT / "schema.json").read_text()))
    scenes, seen_images = set(), set()
    for r in records:
        validator.validate(r)
        src = r["source"]
        assert src["dataset"] in {"MOVi-D", "MOVi-E"} and src["split"] == "test"
        assert src["scene"] not in scenes and src["frames"][0] < src["frames"][1]
        scenes.add(src["scene"])
        for view in r["views"]:
            path = PILOT / view["image"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with Image.open(path) as im:
                assert im.size == tuple(view["size"]) and im.format == "PNG"
            assert digest == view["sha256"] and digest not in seen_images
            seen_images.add(digest)
        rot = np.array(r["camera"]["R_21"])
        assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-6) and abs(np.linalg.det(rot)-1) < 1e-6
        assert all(p[2] > 0 for p in r["object"]["xyz_camera"])
        audit = r["verification"]
        assert direction(audit["source_du"], .02) == direction(audit["mask_du"], .02) == r["gold"]["image"]
        assert direction(audit["world_dx"], .05) == r["gold"]["scene"]
    assert len(records) == 24 and len({r["id"] for r in records}) == 24
    return records


def prompt(r, arm, frame):
    intro = (f"The images are in time order. Track the center of the {r['target']}. "
             "Consider horizontal displacement only. In image coordinates u increases to the right. "
             "The fixed scene axes coincide with camera 1 at view 1 (+x right, +y down, +z forward) "
             "and stay fixed. Count absolute shifts up to 0.02 of image width or 0.05 scene units "
             "as still in the corresponding frame.")
    evidence = []
    if arm in ("object", "both"):
        evidence.append("Object in views 1,2: normalized image (u,v) = "
                        + str(np.round(r["object"]["uv"], 5).tolist())
                        + "; XYZ in each view's own camera axes = "
                        + str(np.round(r["object"]["xyz_camera"], 5).tolist()) + ".")
    if arm in ("camera", "both"):
        evidence.append("Relative pose for any fixed point: XYZ2 = R @ XYZ1 + t. R rows = "
                        + str(np.round(r["camera"]["R_21"], 5).tolist()) + ", t = "
                        + str(np.round(r["camera"]["t_21"], 5).tolist()) + ".")
    if arm == "structured":
        ux = [p[0] for p in r["object"]["uv"]]
        sx = fixed_x(r["object"], r["camera"])
        evidence.append("Horizontal positions at views 1,2: image u = "
                        + str(np.round(ux, 5).tolist()) + "; fixed-scene x = "
                        + str(np.round(sx, 5).tolist()) + ".")
    reference = {"image": "across the two images", "scene": "in the fixed scene"}[frame]
    return "\n".join([intro, *evidence, f"From view 1 to view 2, which way did its center shift {reference}? "
                      "Answer with exactly one word: left, right, or still."])


def make_jobs(records, arms):
    jobs = [(r["id"], arm, frame, prompt(r, arm, frame)) for r in records
            for arm in arms for frame in FRAMES]
    random.Random(777).shuffle(jobs)
    return jobs


def score(records, rows, arms):
    lookup = {}
    for row in rows:
        key = (row["id"], row["arm"], row["frame"])
        if key in lookup:
            raise ValueError(f"Duplicate prediction {key}")
        lookup[key] = row["answer"].strip().lower().rstrip(".")
    expected = {(r["id"], arm, f) for r in records for arm in arms for f in FRAMES}
    if set(lookup) != expected:
        raise ValueError("Incomplete or unexpected predictions")
    result = {}
    for arm in arms:
        groups = {}
        for r in records:
            g = r["gold"]
            agreement = "agreement" if g["image"] == g["scene"] else "disagreement"
            answers = [lookup[r["id"], arm, f] for f in FRAMES]
            correct = [ans == g[f] for ans, f in zip(answers, FRAMES)]
            for group in ("all", agreement, g["regime"], g["regime"] + "/" + agreement):
                c = groups.setdefault(group, Counter())
                c.update(n=1, paired=int(all(correct)), image=int(correct[0]), scene=int(correct[1]),
                         same_answer=int(answers[0] == answers[1]),
                         invalid=sum(ans not in LABELS for ans in answers))
        for c in groups.values():
            n, p, z = c["n"], c["paired"]/c["n"], 1.959964
            center = (p + z*z/(2*n))/(1+z*z/n)
            radius = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
            c["paired_accuracy"] = p
            c["wilson95"] = [round(max(0, center-radius), 4), round(min(1, center+radius), 4)]
        result[arm] = groups
    return result


def passes(groups):
    return (groups["disagreement"]["paired"] >= 10 and groups["agreement"]["paired"] >= 10
            and groups["both/disagreement"]["paired"] >= 3)


def save(name, data):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(data, indent=2) + "\n")
    stage.replace(path)


if __name__ == "__main__":
    records = load_verified()
    rows = []
    for r in records:
        for f, ans in read_geometry(r["object"], r["camera"]).items():
            rows.append(dict(id=r["id"], arm="geometry", frame=f, answer=ans))
    report = score(records, rows, ["geometry"])
    save("geometry.json", report)
    print(json.dumps(report, indent=2))
    if report["geometry"]["all"]["paired"] != len(records):
        raise SystemExit("Repair the evidence before testing a learned reader.")
