#!/usr/bin/env python3
"""Check that every number written in the Idea 2 LaTeX is backed by metrics_final.json.

A number in the prose passes if it equals (after the usual rounding) some value in
metrics_final.json, a cell of a generated table, or an entry of DESIGN_CONSTANTS below
(protocol settings such as thresholds, seeds and image sizes, each with its reason).
Anything else is reported. Exit code 1 if an unexplained number is found.

Usage: python scripts/audit_numbers.py [paper/idea2_main.tex paper/idea2_appendix.tex ...]
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = json.loads((ROOT / "evidence/metrics_final.json").read_text())

DESIGN_CONSTANTS = {
    # protocol / architecture settings (not results)
    "0.02": "image deadband (image widths)", "0.05": "scene deadband", "0.15": "3D identity tolerance",
    "0.8": "stability gate", "0.10": "3D-localization hit radius", "0.3": "mask IoU hit threshold",
    "16": "LoRA rank", "32": "LoRA alpha", "42": "seed", "123": "seed", "777": "seed",
    "128": "image side", "256": "image side", "518": "VGGT input", "64": "image side", "768": "image side",
    "360": "RE10K side", "640": "ARKit width", "480": "ARKit height", "1024": "Hypersim width",
    "2": "count word (two views, 2 epochs, 2 parameters)", "3": "count word", "4": "count word",
    "1": "index", "5": "learning-rate exponent / count", "10": "MMSI view count / +10 pts criterion",
    "11": "MMSI category count", "8": "count", "9": "count", "6": "count", "7": "count",
    "95": "confidence level", "50": "perturbation count", "0": "index", "1.5": "pose jitter (deg)",
    "100": "percent", "45": "degrees", "180": "degrees", "60": "degrees", "20": "tile overlap / count",
    "2026": "year", "13": "count",
}

STRIP = [r"\\(?:cite[pt]?|label|ref|input|includegraphics|eqref|graphicspath)\*?(?:\[[^\]]*\])?\{[^}]*\}",
         r"Qwen3-VL-8B", r"Qwen2\.5-VL-7B", r"Qwen3-VL", r"Qwen2\.5-VL", r"SAM~?\\?\s?2", r"SAM 2",
         r"VGGT-1B", r"ICML 2026", r"11-777", r"RQ\d", r"RQ\d--RQ\d", r"Eq\.~\\ref\{[^}]*\}",
         r"Midterm v1", r"\\hspace\{[^}]*\}", r"\\vspace\{[^}]*\}", r"\$\^\{\(1\)\}\$", r"\^\{\(1\)\}",
         r"I_1", r"I_N", r"I_\{?\d\}?", r"u_[12]", r"\\mathbf\{X\}\^\{\(1\)\}_\{?[12]\}?", r"_\{?[12]\}?",
         r"s_4", r"\\tau_\\phi", r"\[\d+(?:pt|in|em)\]", r"\d+(?:\.\d+)?(?:pt|in|em|cm)\b",
         r"\\textwidth", r"\\columnwidth", r"fig\w*_\w+", r"tab_\w+", r"figA\d_\w+",
         r"\\section\*?", r"3D", r"2D", r"4:3", r"16:9", r"L40S"]


def leaves(o, acc):
    if isinstance(o, dict):
        for v in o.values():
            leaves(v, acc)
    elif isinstance(o, list):
        for v in o:
            leaves(v, acc)
    elif isinstance(o, bool):
        pass
    elif isinstance(o, (int, float)):
        acc.add(("num", float(o)))
    elif isinstance(o, str):
        for m in re.finditer(r"(\d+)/(\d+)", o):
            acc.add(("num", float(m.group(1))))
            acc.add(("num", float(m.group(2))))
        for m in re.finditer(r"\d+(?:\.\d+)?", o):
            acc.add(("num", float(m.group(0))))
    return acc


def renderings(vals):
    out = set()
    for _, v in vals:
        for x in (v, abs(v), 100 * v, abs(100 * v)):
            for d in range(0, 4):
                out.add(f"{x:.{d}f}")
            out.add(str(int(x)) if float(x).is_integer() else str(x))
        # percentages computed from k/n pairs are added below
    return out


def frac_percentages(o, out):
    if isinstance(o, dict):
        if "k" in o and "n" in o and isinstance(o["k"], int):
            p = 100 * o["k"] / o["n"]
            for d in range(0, 2):
                out.add(f"{p:.{d}f}")
        for v in o.values():
            frac_percentages(v, out)
    elif isinstance(o, list):
        for v in o:
            frac_percentages(v, out)
        if len(o) == 2 and all(isinstance(x, int) for x in o) and o[1]:
            out.add(f"{100 * o[0] / o[1]:.0f}")
    elif isinstance(o, str):
        m = re.fullmatch(r"(\d+)/(\d+)", o)
        if m and int(m.group(2)):
            out.add(f"{100 * int(m.group(1)) / int(m.group(2)):.0f}")
            out.add(f"{100 * int(m.group(1)) / int(m.group(2)):.1f}")
    return out


def table_numbers():
    s = set()
    for f in (ROOT / "paper/generated").glob("*.tex"):
        for m in re.finditer(r"\d+(?:\.\d+)?", f.read_text()):
            s.add(m.group(0))
    return s


def main(files):
    ok = renderings(leaves(M, set())) | frac_percentages(M, set()) | table_numbers()
    ok |= set(DESIGN_CONSTANTS)
    bad = []
    total = 0
    for f in files:
        text = Path(f).read_text()
        text = "\n".join(l.split("%")[0] if not l.lstrip().startswith("%") else "" for l in
                         text.replace("\\%", "PCT").splitlines())
        for pat in STRIP:
            text = re.sub(pat, " ", text)
        for ln, line in enumerate(text.splitlines(), 1):
            for m in re.finditer(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", line):
                tok = m.group(0).replace(",", "").rstrip(".")
                total += 1
                cand = {tok, tok.lstrip("0") or "0", "0" + tok if tok.startswith(".") else tok}
                if tok.startswith("."):
                    cand.add("0" + tok)
                if not (cand & ok):
                    bad.append((f, ln, tok, line.strip()[:110]))
    for f, ln, tok, ctx in bad:
        print(f"UNBACKED {Path(f).name}:{ln}: {tok}   | {ctx}")
    print(f"checked {total} numeric tokens in {len(files)} files; unbacked: {len(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    fs = sys.argv[1:] or [str(ROOT / "paper/idea2_main.tex"), str(ROOT / "paper/idea2_appendix.tex"),
                          str(ROOT / "paper/idea2_shared_snippets.tex")]
    sys.exit(main([f for f in fs if Path(f).exists()]))
