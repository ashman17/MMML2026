#!/usr/bin/env python3
"""Measure how many ICML two-column pages the Idea 2 section occupies in the preview.

Reads zref positions written by paper/compile_preview.tex into paper/idea2_preview.aux.
The section starts at the top of a page (\\clearpage), so its length is
(full pages) + (fraction of the last page used), counting a filled left column as 0.5.
Two end markers are reported: the end of the text, and the point after all of the
section's floats have been placed (\\FloatBarrier).
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUX = ROOT / "paper/idea2_preview.aux"
SP_PER_IN = 72.27 * 65536
PAGE_H, LEFT, TOP, TEXT_H, COL_W, GAP = 11.0, 0.875, 1.0, 9.0, 3.25, 0.25


def read():
    t = AUX.read_text()
    pos, page = {}, {}
    for m in re.finditer(r"\\zref@newlabel\{([^}]+)\}\{([^\n]*)\}\n", t):
        name, body = m.group(1), m.group(2)
        x = re.search(r"\\posx\{(-?\d+)\}", body)
        y = re.search(r"\\posy\{(-?\d+)\}", body)
        p = re.search(r"\\abspage\{(\d+)\}", body)
        if x and y:
            pos[name] = (int(x.group(1)) / SP_PER_IN, int(y.group(1)) / SP_PER_IN)
        if p:
            page[name.replace("-page", "")] = int(p.group(1))
    return pos, page


def layout():
    """Page geometry written by compile_preview.tex (falls back to the emulated ICML values)."""
    m = re.search(r"\\gdef\\idtwolayout\{([^}]*)\}", AUX.read_text())
    if not m:
        return
    v = [float(x.rstrip("pt")) / 72.27 for x in m.group(1).split(",")]
    ph, top, hh, hs, odd, th, tw, cs, vo, ho = v
    global PAGE_H, LEFT, TOP, TEXT_H, COL_W, GAP
    PAGE_H, TEXT_H, GAP = ph, th, cs
    TOP = 1.0 + vo + top + hh + hs
    LEFT = 1.0 + ho + odd
    COL_W = (tw - cs) / 2


def where(name, pos, page):
    x, y = pos[name]
    col = 0 if x < LEFT + COL_W + GAP / 2 else 1
    depth = min(max((PAGE_H - TOP - y) / TEXT_H, 0.0), 1.0)
    return page[name], col, depth


def span(a, b, pos, page):
    pa, ca, da = where(a, pos, page)
    pb, cb, db = where(b, pos, page)
    start = ca * 0.5 + 0.5 * da
    end = (pb - pa) + cb * 0.5 + 0.5 * db
    return end - start, (pa, ca, da), (pb, cb, db)


def main():
    layout()
    pos, page = read()
    out = [f"layout: left {LEFT:.3f}in, top {TOP:.3f}in, text {COL_W * 2 + GAP:.2f}x{TEXT_H:.2f}in"]
    for a, b, label in (("idea2-start", "idea2-end", "Idea 2 main section (text end)"),
                        ("idea2-start", "idea2-floats-end", "Idea 2 main section incl. floats"),
                        ("app-start", "app-end", "Idea 2 appendix slice")):
        if a in pos and b in pos:
            s, A, B = span(a, b, pos, page)
            out.append(f"{label}: {s:.2f} pages  (start p{A[0]} col{A[1] + 1} {A[2]:.2f}; "
                       f"end p{B[0]} col{B[1] + 1} {B[2]:.2f})")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
