"""Independent geometry recompute (PLAN.md ambiguity audit, check 1).

Written separately from src/geom.py and src/generate.py; shares no label code with them. It reads only
the item's identity fields (source, scene, frame keys, object ids, subtype, params, option family) and
recomputes every answer from RAW files:
  Hypersim  : _detail camera keyframes (OpenGL, asset units * metres_per_asset_unit), mesh OBB centres,
              full-resolution position + instance maps of the item frames (fetched on demand).
  ARKitScenes: lowres_wide.traj (axis-angle world->camera), 3DOD obbAligned centroids, low-res depth.
Two object-centre definitions: (a) OBB centre, (b) visible-surface centroid = median of the object's
world points pooled over every item image where it is visible.
Pass = (a) reproduces the gold with margin >= 15 deg (distance rule for closest_*) AND (b) gives the same answer.

  python -I tools/recompute.py data/queue_dev.jsonl audit/recompute_dev.json
"""
from __future__ import annotations

import io
import json
import math
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

P0 = Path(__file__).resolve().parents[1]
ROOT = P0.parent
HS_RAW = P0 / "data" / "hypersim" / "raw"
AK_RAW = P0 / "data" / "arkit" / "raw"
AK_CACHE = P0 / "data" / "arkit" / "cache"
sys.path.insert(0, str(ROOT / "idea8_two_obj_routing" / "cohort"))

QUADS = {"front-left": (1, -1), "front-right": (1, 1), "back-left": (-1, -1), "back-right": (-1, 1)}


# ------------------------------------------------------------------ 2-D helpers (x east-ish world x, y world y; z up dropped)
def v2(p):
    return np.array([float(p[0]), float(p[1])])


def nrm(v):
    return v / np.linalg.norm(v)


def right_of(f):
    return np.array([f[1], -f[0]])  # clockwise 90 deg seen from +z


def rot_ccw(v, deg):
    t = math.radians(deg)
    return np.array([v[0] * math.cos(t) - v[1] * math.sin(t), v[0] * math.sin(t) + v[1] * math.cos(t)])


def clock_angle(v, f):
    """clockwise angle from f to v, degrees in (-180, 180]"""
    f = nrm(f)
    return math.degrees(math.atan2(v @ right_of(f), v @ f))


def adist(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def quadrant(v, f):
    ang = clock_angle(v, f)
    lab = ("front" if abs(ang) < 90 else "back") + "-" + ("right" if ang > 0 else "left")
    return lab, min(adist(ang, b) for b in (0, 90, -90, 180)), ang


def nearest_center(ang, centers):
    """centers: {label: angle}. returns (label, 45 - angular distance)"""
    lab = min(centers, key=lambda k: adist(ang, centers[k]))
    return lab, 45.0 - adist(ang, centers[lab])


COMPASS = {"north": 0, "northeast": 45, "east": 90, "southeast": 135, "south": 180, "southwest": 225, "west": 270, "northwest": 315}


# ------------------------------------------------------------------ raw loaders
def h5(p):
    with h5py.File(p) as f:
        return f["dataset"][()]


class HS:
    def __init__(self, scene):
        self.s = scene
        d = HS_RAW / scene / "_detail"
        self.mpu = float((d / "metadata_scene.csv").read_text().splitlines()[1].split(",")[1])
        self.obb = h5(d / "mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_positions.hdf5") * self.mpu
        self.ext = h5(d / "mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_extents.hdf5") * self.mpu
        self.ori = h5(d / "mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_orientations.hdf5")
        self.cams = {}
        self.remote = None

    def cam(self, key):
        c, f = key.split(":")
        if c not in self.cams:
            d = HS_RAW / self.s / "_detail" / c
            idx = h5(d / "camera_keyframe_frame_indices.hdf5")
            R = h5(d / "camera_keyframe_orientations.hdf5")
            T = h5(d / "camera_keyframe_positions.hdf5") * self.mpu
            self.cams[c] = {int(i): (R[k], T[k]) for k, i in enumerate(idx)}
        R, T = self.cams[c][int(f)]
        return T, v2(-R[:, 2])  # OpenGL camera looks down -z

    def maps(self, key):
        c, f = key.split(":")
        rel = f"{self.s}/images/scene_{c}_geometry_hdf5/frame.{int(f):04d}"
        pos = HS_RAW / f"{rel}.position.hdf5"
        if not pos.exists():
            if self.remote is None:
                from hypersim_remote import RemoteScene
                self.remote = RemoteScene(self.s)
            self.remote.fetch([f"{rel}.position.hdf5"], HS_RAW)
        return h5(pos) * self.mpu, h5(HS_RAW / f"{rel}.semantic_instance.hdf5")

    def center(self, o):
        return self.obb[o]

    def vis_points(self, o, keys):
        pts = []
        for k in keys:
            P, I = self.maps(k)
            m = (I == o) & np.isfinite(P).all(-1)
            if m.sum() >= 50:
                pts.append(P[m])
        return np.concatenate(pts) if pts else None

    def thin_normal(self, o):
        e = self.ext[o]
        order = np.argsort(e)
        return self.ori[o][:, order[0]], e[order[0]] / e[order[1]]


def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


class AKs:
    def __init__(self, vid):
        self.vid = vid
        self.traj = {}
        for line in (AK_RAW / vid / "lowres_wide.traj").read_text().splitlines():
            t = line.split()
            R = rodrigues(np.array([float(x) for x in t[1:4]]))  # world -> camera
            tt = np.array([float(x) for x in t[4:7]])
            self.traj[round(float(t[0]), 3)] = (R, tt)
        ann = json.loads((AK_RAW / vid / f"{vid}_3dod_annotation.json").read_text())["data"]
        self.box = [(np.array(a["segments"]["obbAligned"]["centroid"]), np.array(a["segments"]["obbAligned"]["normalizedAxes"]).reshape(3, 3),
                     np.array(a["segments"]["obbAligned"]["axesLengths"])) for a in ann]
        z = np.load(AK_CACHE / f"{vid}.npz")
        self.kidx = {round(float(t), 3): i for i, t in enumerate(z["ts"])}
        self.D, self.K = z["depth"].astype(np.float32), z["K"]

    def cam(self, key):
        R, t = self.traj[round(float(key), 3)]
        Rc2w = R.T
        return -Rc2w @ t, v2(Rc2w[:, 2])  # OpenCV camera looks down +z

    def center(self, o):
        return self.box[o][0]

    def vis_points(self, o, keys):
        c, A, L = self.box[o]
        pts = []
        for k in keys:
            i = self.kidx[round(float(k), 3)]
            D = self.D[i]
            K = self.K[i] / np.array([[2.5], [2.5], [1.0]])  # 640x480 intrinsics -> 256x192 depth grid
            R, t = self.traj[round(float(k), 3)]
            vv, uu = np.mgrid[0:D.shape[0], 0:D.shape[1]]
            X = np.stack([(uu + .5 - K[0, 2]) / K[0, 0] * D, (vv + .5 - K[1, 2]) / K[1, 1] * D, D], -1).reshape(-1, 3)
            W = (X - t) @ R  # camera -> world: R^T (x - t)
            loc = (W - c) @ A.T
            m = np.all(np.abs(loc) <= L / 2 + 0.02, -1) & (D.reshape(-1) > 0.05)
            zmin = c[2] - 0.5 * np.abs(A[:, 2]) @ L
            m &= W[:, 2] > zmin + 0.03
            if m.sum() >= 5:
                pts.append(W[m])
        return np.concatenate(pts) if pts else None

    def thin_normal(self, o):
        _, A, L = self.box[o]
        order = np.argsort(L)
        return A[order[0]], L[order[0]] / L[order[1]]


# ------------------------------------------------------------------ answers
def answer(it, S, P):
    """P: role -> 3-D point. Returns (label, margin, detail)."""
    st, pr, keys = it["subtype"], it["params"], it["frame_keys"]
    cam = lambda i: S.cam(keys[i - 1])  # noqa: E731
    if st in ("cam_pos_quad", "cam_pos_card"):
        (ci, fi), (cj, _) = cam(pr["i"]), cam(pr["j"])
        v = v2(cj - ci)
        if st == "cam_pos_quad":
            return quadrant(v, fi)[:2]
        ang = clock_angle(v, fi)
        return nearest_center(ang, {"forward": 0, "right": 90, "backward": 180, "left": -90})
    if st == "cam_turn":
        (_, f1), (_, f2) = cam(1), cam(2)
        ang = clock_angle(f2, f1)
        return nearest_center(ang, {"about the same direction": 0, "turned right": 90, "turned around": 180, "turned left": -90})
    if st == "mv_traj":
        (c1, f1), (cn, _) = cam(1), cam(len(keys))
        return quadrant(v2(cn - c1), f1)[:2]
    if st in ("obj_in_cam_quad", "mv_objcam"):
        ck, fk = cam(pr["k"])
        return quadrant(v2(P["X"] - ck), fk)[:2]
    if st == "closest_obj":
        ck, _ = cam(pr["k"])
        d = sorted((float(np.linalg.norm(P[r] - ck)), it["names"][r]) for r in P)
        return d[0][1], (d[1][0] / d[0][0] if d[0][0] > 0 else 99) if (d[1][0] - d[0][0]) >= 0.3 else 1.0
    if st == "mv_closest_cam":
        d = sorted((float(np.linalg.norm(P["X"] - cam(i)[0])), f"image {i}") for i in pr["option_images"])
        return d[0][1], (d[1][0] / d[0][0]) if (d[1][0] - d[0][0]) >= 0.3 else 1.0
    if st.endswith("ego"):
        _, fk = cam(pr["k"])
        ang = clock_angle(v2(P["B"] - P["A"]), fk)
        lab = ("right" if ang > 0 else "left") + " and " + ("farther" if abs(ang) < 90 else "nearer")
        return lab, min(adist(ang, b) for b in (0, 90, -90, 180))
    if st.endswith("observer"):
        f = v2(P["C"] - P["A"]) * (-1 if pr["back_to"] else 1)
        return quadrant(v2(P["B"] - P["A"]), f)[:2]
    if st.endswith("premise_dir") or st.endswith("facing"):
        if st.endswith("premise_dir"):
            u = nrm(v2(P["C"] - P["A"]))
            north = rot_ccw(u, COMPASS[pr["premise_dir"]])
            anchor = P["C"] if pr["anchor"] == "C" else P["A"]
        else:
            north = rot_ccw(nrm(P["F_normal"]), COMPASS[pr["facing_dir"]])
            anchor = P["A"]
        east = right_of(north)
        v = v2(P["B"] - anchor)
        bearing = math.degrees(math.atan2(v @ east, v @ north))
        fam = {o: COMPASS[o] for o in it["options"]}
        return nearest_center(bearing, fam)
    raise ValueError(st)


def facing_normal(S, o, keys, frames_seeing):
    n3, ratio = S.thin_normal(o)
    n = v2(n3)
    if np.linalg.norm(n) < 0.9 or ratio > 0.35:
        return None
    n = nrm(n)
    cams = [S.cam(k)[0] for k in frames_seeing]
    ctr = v2(S.center(o))
    if sum(float(n @ nrm(v2(c) - ctr)) for c in cams) < 0:
        n = -n
    return n


def main(qpath, outpath):
    items = [json.loads(l) for l in Path(qpath).read_text().splitlines()]
    scenes, rows = {}, []
    for it in items:
        sid = it["scene"]
        if sid not in scenes:
            scenes[sid] = HS(sid[3:]) if it["source"] == "hypersim" else AKs(sid[3:])
        S = scenes[sid]
        keys = it["frame_keys"]
        roles = {r: o for r, o in it["roles"].items()}
        row = {"qid": it["qid"], "subtype": it["subtype"], "gold": it["gold"]}
        try:
            Pa = {r: S.center(o) for r, o in roles.items() if r != "F"}
            Pb = {}
            for r, o in roles.items():
                if r == "F":
                    continue
                pts = S.vis_points(o, keys)
                Pb[r] = None if pts is None else np.median(pts, axis=0)
            if "F" in roles:
                seeing = [keys[i] for i, pxs in enumerate(it["px"]["F"]) if pxs >= 4000]
                n = facing_normal(S, roles["F"], keys, seeing)
                if n is None:
                    raise ValueError("facing normal rejected by recompute")
                Pa["F_normal"] = Pb["F_normal"] = np.array([n[0], n[1], 0.0])
            la, ma = answer(it, S, Pa)
            row.update({"box_label": la, "box_margin": round(float(ma), 3)})
            if any(v is None for v in Pb.values()):
                row.update({"vis_label": None, "vis_margin": None})
            elif roles:
                lb, mb = answer(it, S, Pb)
                row.update({"vis_label": lb, "vis_margin": round(float(mb), 3)})
            else:
                row.update({"vis_label": la, "vis_margin": round(float(ma), 3)})  # camera-only item: no object centre
            dist_rule = it["subtype"] in ("closest_obj", "mv_closest_cam")
            ok_a = la == it["gold"] and (ma >= 1 / 0.85 - 1e-9 if dist_rule else ma >= 15.0)
            ok_b = row["vis_label"] == it["gold"]
            row.update({"pass_box": bool(ok_a), "pass_vis": bool(ok_b), "pass": bool(ok_a and ok_b)})
        except Exception as e:  # noqa: BLE001
            row.update({"error": repr(e)[:200], "pass": False})
        rows.append(row)
        print(row["qid"], row.get("pass"), row.get("box_label"), row.get("vis_label"), row.get("error", ""), flush=True)
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    Path(outpath).write_text(json.dumps({"n": len(rows), "n_pass": sum(r["pass"] for r in rows), "rows": rows}, indent=1))
    print("pass", sum(r["pass"] for r in rows), "/", len(rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
