"""Arm (c'): the strongest blind (evidence-only) readout, fit on the SAME training items as the LoRA.

Two candidates, chosen on the dev set (MOVi validation items), never on held-out data:
  thr : per frame, still iff |delta| <= k_frame * stated_tau; k_frame grid-searched on train.
  lr  : per-frame multinomial logistic regression on evidence features
        [delta/tau, |delta|/tau, other-frame delta/other-tau, cam_t, cam_rot, static].
Only items with evidence (modality != no_evidence) are used. Labels are simulator truth.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LABELS = ("left", "right", "still")


def feats(m):
    ev, (ti, ts) = m["ev"], m["tau"]
    own, oth = (ev["du"] / ti, ev["dx"] / ts) if m["frame"] == "image" else (ev["dx"] / ts, ev["du"] / ti)
    return [own, abs(own), oth, ev["cam_t"], ev["cam_rot"], float(ev["static"])]


def thr_predict(m, k):
    ev, (ti, ts) = m["ev"], m["tau"]
    d, t = (ev["du"], ti) if m["frame"] == "image" else (ev["dx"], ts)
    return "still" if abs(d) <= k[m["frame"]] * t else ("right" if d > 0 else "left")


class BlindReadout:
    def fit(self, train_items, dev_items):
        from sklearn.linear_model import LogisticRegression
        tr = [i for i in train_items if i["meta"]["modality"] != "no_evidence"]
        dv = [i for i in dev_items if i["meta"]["modality"] != "no_evidence"]
        grid = np.round(np.arange(0.0, 2.01, 0.05), 2)
        self.k = {}
        for fr in ("image", "scene"):
            sub = [i for i in tr if i["meta"]["frame"] == fr]
            accs = [np.mean([thr_predict(i["meta"], {fr: k}) == i["answer"] for i in sub]) for k in grid]
            self.k[fr] = float(grid[int(np.argmax(accs))])
        self.lr = {}
        for fr in ("image", "scene"):
            sub = [i for i in tr if i["meta"]["frame"] == fr]
            X = np.array([feats(i["meta"]) for i in sub])
            y = [i["answer"] for i in sub]
            self.lr[fr] = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
        acc = lambda kind: float(np.mean([self.predict(i["meta"], kind) == i["answer"] for i in dv])) if dv else float("nan")
        self.dev = {"thr": acc("thr"), "lr": acc("lr")}
        self.kind = max(self.dev, key=self.dev.get)
        return self

    def predict(self, m, kind=None):
        kind = kind or self.kind
        if kind == "thr":
            return thr_predict(m, self.k)
        return str(self.lr[m["frame"]].predict(np.array([feats(m)]))[0])

    def summary(self):
        return dict(kind=self.kind, k=self.k, dev_acc=self.dev)


def load(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l]
