"""Build video-disjoint manifests from original first-frame Ref-DAVIS annotations."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import random
import re

import numpy as np
from PIL import Image


LABELS = ("left", "roughly unchanged", "right")


def center(mask):
    y, x = np.nonzero(mask)
    if len(x):
        h, w = mask.shape
        return [(float(x.mean()) + .5) / w, (float(y.mean()) + .5) / h]


def displacement(a, b):
    if a is None or b is None:
        return None
    delta = round(b[0] - a[0], 10)
    return LABELS[0 if delta < -.1 else 2 if delta > .1 else 1]


def stable(key):
    return hashlib.sha256(("idea5-v1:" + str(key)).encode()).hexdigest()


def expressions(folder):
    names = {"clasic-car": "classic-car", "dog-scale": "dogs-scale", "motor-bike": "motorbike"}
    result = defaultdict(dict)
    for i, encoding in [(1, "utf8"), (2, "latin1")]:
        path, = folder.rglob(f"Davis17_annot{i}.txt")
        for line in path.read_text(encoding=encoding).splitlines():
            if not line.strip():
                continue
            video, obj, phrase = line.strip().split(maxsplit=2)
            phrase = phrase.strip().strip('"').strip("'")
            if re.search(r"\b(moving|moves|walking|running|going|travelling|traveling|heading)\b.{0,25}\b(left|right|west|east)\b", phrase, re.I):
                continue
            result[names.get(video, video)].setdefault(int(obj), phrase)
    return result


def manifest(folder):
    folder = Path(folder)
    split_path, = folder.rglob("ImageSets/2017/train.txt")
    root = split_path.parents[2]
    train, val = [set((split_path.parent / f"{s}.txt").read_text().split()) for s in ("train", "val")]
    if train & val:
        raise ValueError("overlapping video splits")
    dev = set(sorted(train, key=stable)[:10])
    phrases = expressions(folder)
    rows = []
    for video in sorted(train | val):
        split = "val" if video in val else "dev" if video in dev else "train"
        paths = sorted((root / "Annotations/480p" / video).glob("*.png"))
        if not paths or video not in phrases:
            raise ValueError(f"Missing masks or phrases for {video}")
        indices = sorted(set(np.linspace(1, len(paths)-1, min(8, len(paths)-1)).round().astype(int)))
        observations = {}
        for idx in [0, *indices]:
            mask = paths[idx]
            rgb = root / "JPEGImages/480p" / video / (mask.stem + ".jpg")
            with Image.open(mask) as m, Image.open(rgb) as im:
                if m.size != im.size or m.mode not in ("L", "P"):
                    raise ValueError(f"Bad mask alignment: {mask}")
                ids = np.asarray(m)
                for obj, phrase in phrases[video].items():
                    xy = center(ids == obj)
                    if xy is None:
                        continue
                    if idx == 0:
                        observations[obj] = (rgb, xy)
                    elif obj in observations:
                        src, first = observations[obj]
                        rows.append(dict(video=video, obj=obj, phrase=phrase, frame=mask.stem,
                                         src=str(src.relative_to(folder)), dst=str(rgb.relative_to(folder)),
                                         mask=str(mask.relative_to(folder)), first=first, last=xy,
                                         label=displacement(first, xy), split=split))
    return rows


def audit(rows):
    val = [r for r in rows if r['split'] == 'val']
    videos = {r['video'] for r in val}
    groups = defaultdict(set)
    for r in val:
        groups[r['video'], r['frame']].add(r['obj'])
    multi = {v for (v, _), objects in groups.items() if len(objects) > 1}
    support = {c: len({r['video'] for r in val if r['label'] == c}) for c in LABELS}
    return dict(rows=dict(Counter(r['split'] for r in rows)), validation_videos=len(videos),
                multi_object_videos=len(multi), class_videos=support,
                validation_classes=dict(Counter(r['label'] for r in val)),
                passed=len(videos) >= 20 and len(multi) >= 10 and min(support.values()) >= 5)


def sample(rows, limit):
    """Balance labels first, then distribute each label across clips."""
    pool = sorted(rows, key=lambda r: stable((r['video'], r['frame'], r['obj'])))
    counts, videos, selected = Counter(), Counter(), []
    while pool and len(selected) < limit:
        i = min(range(len(pool)), key=lambda j: (counts[pool[j]['label']], videos[pool[j]['video']]))
        r = pool.pop(i)
        selected.append(r)
        counts[r['label']] += 1
        videos[r['video']] += 1
    return selected


def choices(row):
    options = list(LABELS)
    random.Random(stable((row['video'], row['frame']))).shuffle(options)
    return options
