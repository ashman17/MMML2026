"""Word-answer diagnostic for the frozen 24-item development pilot.

The three prompts share the 10% width threshold and Reader.ask decoding.
None offers option letters. Official validation rows and MMSI-Bench are not read.
A second sample is drawn only from held-out development rows, and only if the
two gold x coordinates improve balanced accuracy by at least 10 points.
"""
import inspect
import json
from pathlib import Path

import numpy as np

from data import LABELS, sample


REPLY = 'Reply with one of these words only: left, roughly unchanged, right.'
BAR = 0.10


def signed_difference(row):
    return round(row['last'][0] - row['first'][0], 10)


def displayed_label(delta):
    shown = float(f'{delta:.4f}')
    return LABELS[0 if shown < -.1 else 2 if shown > .1 else 1]


def prompts(row):
    """Images alone, both gold x values, or the signed difference. Words only."""
    delta = signed_difference(row)
    stem = (f"From image 1 to image 2, how did the horizontal screen position of {row['phrase']} "
            'change? A shift of at most 10% of image width counts as roughly unchanged.')
    x1, x2 = row['first'][0], row['last'][0]
    return {
        'images': f'{stem} {REPLY}',
        'coordinates': (f'{stem} Normalized horizontal centers (x increases to the right): '
                        f'image 1 {x1:.4f}, image 2 {x2:.4f}. {REPLY}'),
        'difference': (f'{stem} Signed change in the normalized horizontal center '
                       f'(x increases to the right): x2-x1={delta:.4f}. {REPLY}'),
    }


def parse(reply):
    text = ' '.join(reply.lower().split()).strip(' .')
    if text in LABELS:
        return text
    found = [label for label in ('roughly unchanged', 'left', 'right') if label in text]
    return found[0] if len(found) == 1 else 'invalid'


def balanced(rows, condition):
    return float(np.mean([np.mean([r[condition]['pred'] == c for r in rows if r['label'] == c]) for c in LABELS]))


def summarize(rows):
    conditions = ('images', 'coordinates', 'difference')
    def paired(source, target):
        gains = sum(r[source]['pred'] != r['label'] and r[target]['pred'] == r['label'] for r in rows)
        harms = sum(r[source]['pred'] == r['label'] and r[target]['pred'] != r['label'] for r in rows)
        return dict(balanced=balanced(rows, target) - balanced(rows, source), gains=gains, harms=harms)
    return dict(
        n=len(rows),
        videos=len({r['video'] for r in rows}),
        balanced_accuracy={c: balanced(rows, c) for c in conditions},
        accuracy={c: float(np.mean([r[c]['pred'] == r['label'] for r in rows])) for c in conditions},
        class_accuracy={c: {label: float(np.mean([r[c]['pred'] == label for r in rows if r['label'] == label]))
                            for label in LABELS} for c in conditions},
        invalid={c: sum(r[c]['pred'] == 'invalid' for r in rows) for c in conditions},
        predictions={c: dict(zip(LABELS + ('invalid',),
                                  [sum(r[c]['pred'] == label for r in rows) for label in LABELS + ('invalid',)]))
                     for c in conditions},
        paired=dict(coordinates_minus_images=paired('images', 'coordinates'),
                    difference_minus_images=paired('images', 'difference'),
                    difference_minus_coordinates=paired('coordinates', 'difference')),
        items=rows)


def held_out_development(out, used):
    """Next balanced 24 development rows, excluding the pilot items and all validation."""
    manifest = json.loads((Path(out) / 'manifest.json').read_text())
    pool = [r for r in manifest if r['split'] == 'dev' and (r['video'], r['frame'], r['obj']) not in used]
    chosen = sample(pool, 24)
    if len(chosen) != 24 or len({r['label'] for r in chosen}) != 3 or any(r['split'] != 'dev' for r in chosen):
        raise ValueError('Held-out development sample is not a balanced 24-item development set')
    return chosen


def evaluate(reader, root, rows):
    records = []
    for row in rows:
        delta = signed_difference(row)
        if displayed_label(delta) != row['label']:
            raise ValueError(f"Four-decimal difference changes the label for {row['video']} {row['frame']}")
        record = {key: row[key] for key in ('video', 'frame', 'obj', 'phrase', 'label', 'split')}
        record.update(x1=row['first'][0], x2=row['last'][0], signed_difference=delta)
        paths = [Path(root) / row['src'], Path(root) / row['dst']]
        for name, prompt in prompts(row).items():
            reply = reader.ask(paths, prompt)
            record[name] = dict(reply=reply, pred=parse(reply))
        records.append(record)
    return records


def run(root, out, device, reader=None):
    out = Path(out)
    target = out / 'reader_diagnostic.json'
    if target.exists():
        return json.loads(target.read_text())
    source = inspect.getsource(inspect.unwrap(__import__('reader').Reader.ask))
    if 'max_new_tokens=8' not in source or 'do_sample=False' not in source:
        raise ValueError('Reader decoding changed')
    pilot = json.loads((out / 'pilot.json').read_text())['items']
    if len(pilot) != 24 or len({r['label'] for r in pilot}) != 3:
        raise ValueError('Expected the frozen 24-item development pilot')
    if reader is None:
        revision = json.loads((out / 'revisions.json').read_text())['Qwen/Qwen3-VL-8B-Instruct']
        from reader import Reader
        reader = Reader(device, revision)
    else:
        revision = 'injected'
    primary = summarize(evaluate(reader, root, pilot))
    gain = primary['paired']['coordinates_minus_images']['balanced']
    result = dict(revision=revision, threshold=0.10, decoding=dict(max_new_tokens=8, do_sample=False),
                  reply=REPLY, usable_bar=BAR, coordinate_gain=gain, fit_authorized=False,
                  validation_used=False, mmsi_used=False, primary=primary)
    if gain >= BAR - 1e-9:
        used = {(r['video'], r['frame'], r['obj']) for r in pilot}
        fresh = held_out_development(out, used)
        confirmation = summarize(evaluate(reader, root, fresh))
        confirmation['videos_also_in_pilot'] = len({r['video'] for r in fresh} & {r['video'] for r in pilot})
        result['confirmation'] = confirmation
        result['coordinate_interface_replicated'] = (
            confirmation['paired']['coordinates_minus_images']['balanced'] >= BAR - 1e-9)
    write(target, result)
    return result


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)
