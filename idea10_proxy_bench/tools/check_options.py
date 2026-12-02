"""Mechanical option-vs-meaning check for blind wordings (support for the hand check; flags go to manual review)."""
import json, re, sys
COMP = ["northeast", "northwest", "southeast", "southwest", "north", "south", "east", "west"]
def comp_words(t):
    t = t.lower(); found = []
    for c in COMP:
        if re.search(r"\b" + c + r"\b", t):
            found.append(c); t = re.sub(r"\b" + c + r"\b", " ", t)
    return set(found)
def feats(t):
    t = t.lower()
    return {"front": bool(re.search(r"\b(front|ahead|forward)\b", t)), "back": bool(re.search(r"\b(behind|back|backward|rear)\b", t)),
            "left": bool(re.search(r"\bleft\b", t)), "right": bool(re.search(r"\bright\b", t)),
            "near": bool(re.search(r"\b(nearer|closer|near|close)\b", t)), "far": bool(re.search(r"\b(farther|further|far|greater distance)\b", t)),
            "same": bool(re.search(r"\b(same|little|less than|roughly the same|about the same)\b", t)), "around": bool(re.search(r"\b(around|opposite|reversal|reverse)\b", t))}
def check(m, o):
    m_l = m.lower(); cm = comp_words(m_l)
    if cm and not re.search(r"\b(left|right|ahead|behind)\b", m_l):
        return comp_words(o) == cm
    if m_l.startswith("image "):
        return re.search(r"\b" + m_l.split()[1] + r"\b", o) is not None and len(set(re.findall(r"\d+", o))) == 1
    if m_l.startswith("the ") and not any(k in m_l for k in ("left", "right", "behind", "front", "ahead")):
        return m_l[4:] in o.lower()
    fm, fo = feats(m_l), feats(o)
    keys = ["left", "right"]
    if "turned" in m_l or "heading" in m_l:
        keys = ["left", "right", "same", "around"]
    elif "nearer" in m_l or "farther" in m_l:
        keys += ["near", "far"]
        if re.search(r";\s*the \w+.* is (closer|farther|nearer)", o.lower()):
            return "INVERTED"
    else:
        keys += ["front", "back"]
    return all(fm[k] == fo[k] for k in keys)
split = sys.argv[1]
sp = [json.loads(l) for l in open(f"wording/specs_{split}.jsonl")]
w = {json.loads(l)["wid"]: json.loads(l) for l in open(f"wording/wordings_{split}.jsonl")}
flags = []
for x in sp:
    for m, o in zip(x["option_meanings"], w[x["wid"]]["options"]):
        r = check(m, o)
        if r is not True:
            flags.append((x["wid"], r, m, o))
for f in flags: print(*f, sep=" | ")
print(split, "flags", len(flags))
