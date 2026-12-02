"""Enumerate candidate items per scene (PLAN.md "Question types" + "Construction rules").

  python -I src/generate.py cands [NPROC]   # -> data/candidates/<sid>.jsonl  (per scene, <= CAP_PER_SUBTYPE per subtype)

Every candidate records the full gold computation (inputs, vectors, angles, margin, label).
Selection is done by src/select_items.py.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geom as G  # noqa: E402
import scene as S  # noqa: E402

P0 = Path(__file__).resolve().parents[1]
OUT = P0 / "data" / "candidates"
SEED = "idea10-gen-v1"
MIN_OV = 0.15
MIN_D = 0.5
MIN_M = 15.0
CAP_PER_SUBTYPE = 40
MAX_ROLL = 30.0
MAX_PITCH = 60.0
N_CHAINS = 80


def hk(*parts) -> int:
    return int(hashlib.sha256((SEED + "|" + "|".join(map(str, parts))).encode()).hexdigest()[:15], 16)


def r3(x):
    return np.round(np.asarray(x, float), 4).tolist()


class Gen:
    def __init__(self, sc):
        self.sc = sc
        self.cands = {}
        self.upright = [j for j, f in enumerate(sc.frames) if f["roll_deg"] <= MAX_ROLL and abs(f["pitch_deg"]) <= MAX_PITCH]
        self._facing = {}

    # ---------------------------------------------------------------- utils
    def add(self, c):
        c.update({"scene": self.sc.sid, "source": self.sc.source, "split": self.sc.split})
        key = json.dumps({k: c[k] for k in ("subtype", "frames", "roles", "params")}, sort_keys=True)
        c["h"] = hk(key)
        self.cands.setdefault(c["subtype"], []).append(c)
        if len(self.cands[c["subtype"]]) > 8 * CAP_PER_SUBTYPE:
            self.trim(c["subtype"])

    def trim(self, st):
        """keep the CAP_PER_SUBTYPE lowest-hash candidates per (subtype, stratum) so rare cross-view ones survive"""
        keep = []
        for s in sorted({str(c["stratum"]) for c in self.cands[st]}):
            keep += sorted([c for c in self.cands[st] if str(c["stratum"]) == s], key=lambda c: c["h"])[:CAP_PER_SUBTYPE]
        self.cands[st] = keep

    def cam(self, j):
        f = self.sc.frames[j]
        return {"frame": f["key"], "center": r3(f["c"]), "forward_ground": r3(f["fwd"])}

    def X(self, o):
        return self.sc.objects[o]["center"]

    def named(self, frames):
        """objects seen in >= 1 of the frames and group-unique across all of them"""
        sc, out = self.sc, []
        for o, ob in sc.objects.items():
            if not any(sc.seen(o, j) for j in frames):
                continue
            if any(sc.group_px(j, ob["group"], o) >= 100 for j in frames):
                continue
            out.append(o)
        return out

    def role_img(self, o, frames):
        return next(i + 1 for i, j in enumerate(frames) if self.sc.seen(o, j))

    def facing_normal(self, o, frames):
        ob = self.sc.objects[o]
        if not ob["facing_ok"]:
            return None
        ext, ax = np.asarray(ob["extents"], float), np.asarray(ob["axes"], float)
        order = np.argsort(ext)
        if ext[order[0]] > 0.35 * ext[order[1]]:
            return None
        n = ax[order[0]]
        if abs(n @ G.UP) > math.sin(math.radians(15)):
            return None
        n = G.ground(n)
        n /= np.linalg.norm(n)
        ws = []
        for j in frames:
            if self.sc.seen(o, j):
                w = G.ground(self.sc.frames[j]["c"] - ob["center"])
                ws.append(w / max(np.linalg.norm(w), 1e-9))
        if not ws:
            return None
        if sum(float(n @ w) for w in ws) < 0:
            n = -n
        if any(math.degrees(math.acos(np.clip(n @ w, -1, 1))) > 75 for w in ws):
            return None
        return n

    def strata(self, A, B, frames):
        """cross: A and B never both visible (>= 20 px) in one shown image, each seen somewhere.
        covis: both seen in one common image. Else None."""
        sc = self.sc
        if any(sc.seen(A, j) and sc.seen(B, j) for j in frames):
            return "covis"
        if all(sc.invisible(A, j) or sc.invisible(B, j) for j in frames):
            return "cross"
        return None

    # ---------------------------------------------------------------- object-object frames (shared by 2-view and multi-view)
    def objobj(self, frames, U, st_prefix, ks):
        sc = self.sc
        for A, B in itertools.permutations(U, 2):
            stratum = self.strata(A, B, frames)
            if stratum is None or G.gdist(self.X(A), self.X(B)) < MIN_D:
                continue
            base = {"frames": frames, "stratum": stratum}
            # ego: camera k
            for k in ks:
                a = G.cw_from(self.X(B) - self.X(A), sc.frames[frames[k - 1]]["fwd"])
                lab, m = G.ego_label(a)
                if m >= MIN_M:
                    self.add({**base, "type": "obj_obj" if st_prefix == "" else "multi", "subtype": st_prefix + "ego",
                              "roles": {"A": A, "B": B}, "params": {"k": k},
                              "gold": lab, "options": G.EGO, "margin": round(m, 2),
                              "comp": {"rule": "ego: angle = clockwise angle of ground(B-A) from camera k forward; right if >0, farther if |angle|<90",
                                       "A": r3(self.X(A)), "B": r3(self.X(B)), "cam_k": self.cam(frames[k - 1]), "angle_deg": round(a, 2)}})
            for C in U:
                if C in (A, B) or G.gdist(self.X(A), self.X(C)) < MIN_D:
                    continue
                # premise direction
                d = G.COMPASS8[hk("dir", sc.sid, frames, A, B, C) % 8]
                anchor = "C" if hk("anc", sc.sid, frames, A, B, C) % 4 == 0 else "A"
                Xa = self.X(C) if anchor == "C" else self.X(A)
                if G.gdist(Xa, self.X(B)) >= MIN_D:
                    st2 = self.strata(C if anchor == "C" else A, B, frames)
                    nphi = G.north_from_premise(self.X(C) - self.X(A), G.DIR_DEG[d])
                    bear = G.bearing_with_north(self.X(B) - Xa, nphi)
                    lab, m, fam = G.compass(bear)
                    if m >= MIN_M and st2 is not None:
                        self.add({"frames": frames, "stratum": st2, "type": "obj_obj" if st_prefix == "" else "multi",
                                  "subtype": st_prefix + "premise_dir", "roles": {"A": A, "B": B, "C": C},
                                  "params": {"premise_dir": d, "anchor": anchor}, "gold": lab, "options": fam, "margin": round(m, 2),
                                  "comp": {"rule": "premise 'C is <d> of A' fixes north: phi(north) = phi(ground(C-A)) + bearing(d); answer = compass bearing of ground(B - anchor), 4-option family with larger margin",
                                           "A": r3(self.X(A)), "B": r3(self.X(B)), "C": r3(self.X(C)), "north_phi_deg": round(nphi % 360, 2),
                                           "bearing_deg": round(bear, 2)}})
                # observer
                back = hk("back", sc.sid, frames, A, B, C) % 4 == 0
                f = (self.X(C) - self.X(A)) * (-1 if back else 1)
                a = G.cw_from(self.X(B) - self.X(A), f)
                lab, m = G.quad_label(a)
                if m >= MIN_M:
                    self.add({**base, "type": "obj_obj" if st_prefix == "" else "multi", "subtype": st_prefix + "observer",
                              "roles": {"A": A, "B": B, "C": C}, "params": {"back_to": back}, "gold": lab, "options": G.QUAD,
                              "margin": round(m, 2),
                              "comp": {"rule": "observer at A facing C (or back to C: facing away from C); angle = clockwise angle of ground(B-A) from facing",
                                       "A": r3(self.X(A)), "B": r3(self.X(B)), "C": r3(self.X(C)), "angle_deg": round(a, 2)}})
            # facing premise
            for F in U:
                if F == B:
                    continue
                n = self.facing_normal(F, frames)
                if n is None:
                    continue
                anchorF = (F == A)
                if not anchorF and hk("fa", sc.sid, frames, A, B, F) % 10 < 3:
                    continue  # thin out A != F combinations so A == F stays common
                d = G.COMPASS8[hk("fdir", sc.sid, frames, A, B, F) % 8]
                nphi = G.north_from_premise(n, G.DIR_DEG[d])
                bear = G.bearing_with_north(self.X(B) - self.X(A), nphi)
                lab, m, fam = G.compass(bear)
                if m >= MIN_M:
                    self.add({**base, "type": "obj_obj" if st_prefix == "" else "multi", "subtype": st_prefix + "facing",
                              "roles": {"A": A, "B": B, "F": F}, "params": {"facing_dir": d}, "gold": lab, "options": fam,
                              "margin": round(m, 2),
                              "comp": {"rule": "premise 'F faces <d>' (n = outward normal of F's thin box axis, toward the cameras that see F) fixes north: phi(north) = phi(n) + bearing(d); answer = compass bearing of ground(B-A)",
                                       "A": r3(self.X(A)), "B": r3(self.X(B)), "F_center": r3(self.X(F)), "F_normal": r3(n),
                                       "north_phi_deg": round(nphi % 360, 2), "bearing_deg": round(bear, 2)}})

    # ---------------------------------------------------------------- two-view items
    def pairs(self):
        sc = self.sc
        for a, b in itertools.combinations(self.upright, 2):
            fa, fb = sc.frames[a], sc.frames[b]
            yaw = abs(G.cw_from(fb["fwd"], fa["fwd"]))
            tr = G.gdist(fa["c"], fb["c"])
            if yaw < 15 and tr < MIN_D:
                continue
            if sc.overlap2(a, b) < MIN_OV:
                continue
            frames = [a, b] if hk("ord", sc.sid, a, b) % 2 == 0 else [b, a]
            self.pair_items(frames)

    def pair_items(self, frames):
        sc = self.sc
        f1, f2 = (sc.frames[j] for j in frames)
        # cam-cam
        for i, j in ((1, 2), (2, 1)):
            ci, cj = sc.frames[frames[i - 1]], sc.frames[frames[j - 1]]
            if G.gdist(ci["c"], cj["c"]) >= MIN_D:
                a = G.cw_from(cj["c"] - ci["c"], ci["fwd"])
                comp = {"rule": "angle = clockwise angle of ground(c_j - c_i) from camera i forward", "cam_i": self.cam(frames[i - 1]),
                        "cam_j": self.cam(frames[j - 1]), "angle_deg": round(a, 2), "dist_m": round(G.gdist(ci["c"], cj["c"]), 3)}
                lab, m = G.quad_label(a)
                if m >= MIN_M:
                    self.add({"frames": frames, "stratum": None, "type": "cam_cam", "subtype": "cam_pos_quad", "roles": {},
                              "params": {"i": i, "j": j}, "gold": lab, "options": G.QUAD, "margin": round(m, 2), "comp": comp})
                lab, m = G.bin4(a, G.CARD4)
                if m >= MIN_M:
                    self.add({"frames": frames, "stratum": None, "type": "cam_cam", "subtype": "cam_pos_card", "roles": {},
                              "params": {"i": i, "j": j}, "gold": lab, "options": G.CARD4, "margin": round(m, 2), "comp": comp})
        yaw = G.cw_from(f2["fwd"], f1["fwd"])
        lab, m = G.bin4(yaw, G.TURN)
        if m >= MIN_M:
            self.add({"frames": frames, "stratum": None, "type": "cam_cam", "subtype": "cam_turn", "roles": {}, "params": {},
                      "gold": lab, "options": G.TURN, "margin": round(m, 2),
                      "comp": {"rule": "yaw = clockwise angle from camera 1 forward to camera 2 forward; bins centred 0/90/180/270",
                               "cam_1": self.cam(frames[0]), "cam_2": self.cam(frames[1]), "yaw_deg": round(yaw, 2)}})
        U = self.named(frames)
        if not U:
            return
        # cam-obj
        for X in U:
            for k in (1, 2):
                jk, jo = frames[k - 1], frames[2 - k]
                if sc.seen(X, jk):
                    stratum = "covis"
                elif sc.invisible(X, jk) and sc.seen(X, jo):
                    stratum = "cross"
                else:
                    continue
                ck = sc.frames[jk]
                if G.gdist(ck["c"], self.X(X)) < MIN_D:
                    continue
                a = G.cw_from(self.X(X) - ck["c"], ck["fwd"])
                lab, m = G.quad_label(a)
                if m >= MIN_M:
                    self.add({"frames": frames, "stratum": stratum, "type": "cam_obj", "subtype": "obj_in_cam_quad", "roles": {"X": X},
                              "params": {"k": k}, "gold": lab, "options": G.QUAD, "margin": round(m, 2),
                              "comp": {"rule": "angle = clockwise angle of ground(X - c_k) from camera k forward", "X": r3(self.X(X)),
                                       "cam_k": self.cam(jk), "angle_deg": round(a, 2)}})
        if len(U) >= 4:
            for k in (1, 2):
                jk = frames[k - 1]
                combos = sorted(itertools.combinations(sorted(U), 4), key=lambda q: hk("cl", sc.sid, frames, k, q))[:3]
                for q in combos:
                    self.closest(frames, list(q), jk, k)
        self.objobj(frames, U, "", (1, 2))

    def closest(self, frames, objs, jk, k):
        sc = self.sc
        c = sc.frames[jk]["c"]
        d = {o: float(np.linalg.norm(self.X(o) - c)) for o in objs}
        s = sorted(objs, key=d.get)
        if not (d[s[0]] <= 0.85 * d[s[1]] and d[s[1]] - d[s[0]] >= 0.3):
            return
        stratum = "covis" if all(sc.seen(o, jk) for o in objs) else "cross"
        if any(sc.invisible(o, jk) for o in objs):
            stratum = "cross"
        names = [sc.objects[o]["name"] for o in objs]
        self.add({"frames": frames, "stratum": stratum, "type": "cam_obj", "subtype": "closest_obj",
                  "roles": {f"O{i + 1}": o for i, o in enumerate(objs)}, "params": {"k": k},
                  "gold": sc.objects[s[0]]["name"], "options": names, "margin": round(d[s[1]] / d[s[0]], 3),
                  "comp": {"rule": "3D distance from camera k centre to each object box centre; nearest <= 0.85 x second and >= 0.3 m closer",
                           "cam_k": self.cam(jk), "dist_m": {sc.objects[o]["name"]: round(d[o], 3) for o in objs}}})

    # ---------------------------------------------------------------- multi-view items
    def chains(self):
        sc = self.sc
        up = self.upright
        if len(up) < 3:
            return
        nbr = {a: [] for a in up}
        for a, b in itertools.combinations(up, 2):
            fa, fb = sc.frames[a], sc.frames[b]
            if abs(G.cw_from(fb["fwd"], fa["fwd"])) < 15 and G.gdist(fa["c"], fb["c"]) < MIN_D:
                continue
            if sc.overlap2(a, b) >= MIN_OV:
                nbr[a].append(b)
                nbr[b].append(a)
        rng = np.random.default_rng(hk("chains", sc.sid) % (2 ** 32))
        seen_sets = set()
        for t in range(N_CHAINS * 3):
            if len(seen_sets) >= N_CHAINS:
                break
            n = int(rng.integers(3, 7))
            ch = [int(rng.choice(up))]
            while len(ch) < n:
                opts = [b for b in nbr[ch[-1]] if b not in ch]
                if not opts:
                    break
                ch.append(int(rng.choice(opts)))
            if len(ch) < 3 or tuple(sorted(ch)) in seen_sets:
                continue
            seen_sets.add(tuple(sorted(ch)))
            self.chain_items(ch)

    def chain_items(self, frames):
        sc = self.sc
        N = len(frames)
        c1, cN = sc.frames[frames[0]], sc.frames[frames[-1]]
        if G.gdist(c1["c"], cN["c"]) >= 0.75 and sc.overlap2(frames[0], frames[-1]) < MIN_OV:
            a = G.cw_from(cN["c"] - c1["c"], c1["fwd"])
            lab, m = G.quad_label(a)
            if m >= MIN_M:
                self.add({"frames": frames, "stratum": None, "type": "multi", "subtype": "mv_traj", "roles": {}, "params": {"n": N},
                          "gold": lab, "options": G.QUAD, "margin": round(m, 2),
                          "comp": {"rule": "angle = clockwise angle of ground(c_N - c_1) from camera 1 forward", "cam_1": self.cam(frames[0]),
                                   "cam_N": self.cam(frames[-1]), "angle_deg": round(a, 2), "dist_m": round(G.gdist(c1["c"], cN["c"]), 3)}})
        U = self.named(frames)
        for X in U:
            iX = self.role_img(X, frames)
            # closest camera
            if N >= 4:
                d = {i + 1: float(np.linalg.norm(self.X(X) - sc.frames[j]["c"])) for i, j in enumerate(frames)}
                imgs = sorted(d, key=lambda i: hk("cc", sc.sid, frames, X, i))[:4] if N > 4 else list(d)
                s = sorted(imgs, key=d.get)
                if d[s[0]] <= 0.85 * d[s[1]] and d[s[1]] - d[s[0]] >= 0.3 and sum(sc.invisible(X, frames[i - 1]) for i in imgs) >= 1:
                    self.add({"frames": frames, "stratum": "cross", "type": "multi", "subtype": "mv_closest_cam", "roles": {"X": X},
                              "params": {"n": N, "option_images": sorted(imgs)}, "gold": f"image {s[0]}",
                              "options": [f"image {i}" for i in sorted(imgs)], "margin": round(d[s[1]] / d[s[0]], 3),
                              "comp": {"rule": "3D distance from each option camera centre to X's box centre", "X": r3(self.X(X)),
                                       "dist_m": {f"image {i}": round(d[i], 3) for i in sorted(imgs)}}})
            # object relative to a camera that does not see it
            for k in range(1, N + 1):
                jk = frames[k - 1]
                if not sc.invisible(X, jk):
                    continue
                ck = sc.frames[jk]
                if G.gdist(ck["c"], self.X(X)) < MIN_D:
                    continue
                a = G.cw_from(self.X(X) - ck["c"], ck["fwd"])
                lab, m = G.quad_label(a)
                if m >= MIN_M:
                    self.add({"frames": frames, "stratum": "cross", "type": "multi", "subtype": "mv_objcam", "roles": {"X": X},
                              "params": {"k": k, "n": N}, "gold": lab, "options": G.QUAD, "margin": round(m, 2),
                              "comp": {"rule": "angle = clockwise angle of ground(X - c_k) from camera k forward", "X": r3(self.X(X)),
                                       "cam_k": self.cam(jk), "angle_deg": round(a, 2)}})
        # object-object across views: only cross-stratum pairs are kept for multi-view
        self.objobj(frames, U, "mv_", range(1, N + 1))
        for st in ("mv_ego", "mv_premise_dir", "mv_observer", "mv_facing"):
            if st in self.cands:
                self.cands[st] = [c for c in self.cands[st] if c["stratum"] == "cross"]

    def run(self):
        self.pairs()
        self.chains()
        out = []
        for st in list(self.cands):
            self.trim(st)
            out += self.cands[st]
        return out


def job(args):
    src, sid, pool = args
    try:
        sc = S.open_scene(src, sid, pool)
        cands = Gen(sc).run()
        meta = {"frames": [f["key"] for f in sc.frames]}
        for c in cands:
            c["frame_keys"] = [meta["frames"][j] for j in c["frames"]]
            c["names"] = {r: sc.objects[o]["name"] for r, o in c["roles"].items()}
            c["labels"] = {r: sc.objects[o]["label"] for r, o in c["roles"].items()}
            c["role_image"] = {r: next((i + 1 for i, j in enumerate(c["frames"]) if sc.seen(o, j)), None) for r, o in c["roles"].items()}
            c["px"] = {r: [int(sc.vis[j].get(o, {"px": 0})["px"]) for j in c["frames"]] for r, o in c["roles"].items()}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{sc.sid}.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cands))
        return sc.sid, len(cands), None
    except Exception as e:  # noqa: BLE001
        import traceback
        return sid, 0, traceback.format_exc()[-600:]


def cands(nproc="6", only=None):
    todo = S.load_all()
    if only:
        todo = [t for t in todo if t[1] == only]
    done = {p.stem for p in OUT.glob("*.jsonl")} if OUT.exists() else set()
    todo = [t for t in todo if ("hs_" if t[0] == "hypersim" else "ak_") + t[1] not in done]
    with Pool(int(nproc)) as p:
        for sid, n, err in p.imap_unordered(job, todo):
            print(sid, n, err or "", flush=True)


if __name__ == "__main__":
    {"cands": cands}[sys.argv[1]](*sys.argv[2:])
