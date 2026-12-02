"""Amended Ref-DAVIS fit and one official validation.

The historical letter pilot remains the gate for experiment.run. This entry
point reads that failed pilot and the word-only diagnostic, then writes a
sibling directory. It does not open MMSI-Bench.
"""
import hashlib
import inspect
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from data import LABELS, center, displacement, sample
from experiment import balanced, features_for
from word_reader import ask_word, display_changes_class


QWEN_REVISION = '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
CLIPSEG = 'CIDAS/clipseg-rd64-refined'
FIXED = [1.0, 1.0, 0.0]
GPU_HOURS = 4.0
CAP_USD = 15.0
# 2026-11-26 billing report, description mmml-ref-davis-grounding only.
PRIOR_USD = 0.01756324 + 0.11992065 + 0.01001400 + 0.02050523 + 0.00391530 + 0.08070641 + 0.00529765 + 0.00000033
L40S_USD = 1.95
HOST_USD_PER_GPU_HOUR = 2 * 0.0473 + 16 * 0.008


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes(directory=None):
    root = Path(__file__).resolve().parent if directory is None else Path(directory)
    return {path.name: digest(path) for path in sorted(root.glob('*.py')) if not path.name.startswith('test_')}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def key_of(row):
    return (row['video'], row['frame'], row['obj'])


def annotation(root, row, which):
    image = Path(root) / row[which]
    return (Path(root) / row['mask']).with_name(image.stem + '.png')


def correct_count(rows, field):
    return sum(row[field] == row['label'] if isinstance(row[field], str)
               else row[field]['pred'] == row['label'] for row in rows)


def balanced_word(rows, condition):
    return float(np.mean([np.mean([row[condition]['pred'] == label for row in rows if row['label'] == label])
                          for label in LABELS]))


def verify(history):
    """Recompute the stored pilot and diagnostic. Do not rewrite them."""
    history = Path(history)
    before = {name: digest(history / name) for name in
              ('manifest.json', 'audit.json', 'pilot.json', 'reader_diagnostic.json', 'revisions.json')}
    pilot = json.loads((history / 'pilot.json').read_text())
    diagnostic = json.loads((history / 'reader_diagnostic.json').read_text())
    audit = json.loads((history / 'audit.json').read_text())
    manifest = json.loads((history / 'manifest.json').read_text())
    revisions = json.loads((history / 'revisions.json').read_text())
    items = pilot['items']
    if len(items) != 24 or correct_count(items, 'raw') != 11 or correct_count(items, 'oracle') != 11:
        raise ValueError('Letter pilot is not the stored 11/24 and 11/24 result')
    if pilot.get('passed') is not False or diagnostic.get('fit_authorized') is not False:
        raise ValueError('Historical failure flags must stay false')
    if revisions.get('Qwen/Qwen3-VL-8B-Instruct') != QWEN_REVISION or diagnostic.get('revision') != QWEN_REVISION:
        raise ValueError('Qwen revision does not match the diagnostic')
    if audit.get('rows') != {'train': 847, 'dev': 240, 'val': 482} or not audit.get('passed'):
        raise ValueError('Audit counts are not the frozen yield')
    if dict(Counter(row['split'] for row in manifest)) != {'train': 847, 'dev': 240, 'val': 482}:
        raise ValueError('Manifest split counts changed')
    samples, key_sets, video_sets = [], [], []
    for name in ('primary', 'confirmation'):
        rows = diagnostic[name]['items']
        if len(rows) != 24 or any(row.get('split') != 'dev' for row in rows):
            raise ValueError(f'{name} is not 24 development items')
        if Counter(row['label'] for row in rows) != {label: 8 for label in LABELS}:
            raise ValueError(f'{name} is not balanced')
        if correct_count(rows, 'images') != 9 or correct_count(rows, 'coordinates') != 16:
            raise ValueError(f'{name} is not 9/24 images-only and 16/24 with gold x')
        gain = balanced_word(rows, 'coordinates') - balanced_word(rows, 'images')
        stored = diagnostic[name]['paired']['coordinates_minus_images']['balanced']
        if gain < 0.10 - 1e-9 or abs(gain - stored) > 1e-9:
            raise ValueError(f'{name} coordinate gain did not recompute to at least 0.10')
        samples.append(rows)
        key_sets.append({key_of(row) for row in rows})
        video_sets.append({row['video'] for row in rows})
    if key_sets[0] & key_sets[1] or len(video_sets[0] & video_sets[1]) != 10:
        raise ValueError('Diagnostic samples must be disjoint items from the same ten videos')
    after = {name: digest(history / name) for name in before}
    if before != after:
        raise ValueError('Verification rewrote a historical file')
    return dict(parent=before, qwen_revision=QWEN_REVISION, prior_usd=PRIOR_USD)


def freeze(history, out, checked):
    history, out = Path(history), Path(out)
    if history.resolve() == out.resolve():
        raise ValueError('Refusing to write the amended run over the historical directory')
    out.mkdir(parents=True, exist_ok=True)
    manifest = history / 'manifest.json'
    target = out / 'manifest.json'
    payload = manifest.read_bytes()
    if target.exists() and target.read_bytes() != payload:
        raise ValueError('Sibling manifest does not match the audited manifest')
    if not target.exists():
        target.write_bytes(payload)
    protocol_path = out / 'protocol.json'
    hashes = code_hashes()
    if protocol_path.exists():
        protocol = json.loads(protocol_path.read_text())
        if protocol['parent'] != checked['parent'] or protocol['code_hashes'] != hashes:
            raise ValueError('Existing sibling run does not match this code and history')
        if protocol.get('qwen_revision') != QWEN_REVISION:
            raise ValueError('Sibling run pinned a different Qwen revision')
        return protocol
    protocol = dict(
        amendment='word-only reader; evidence arms receive predicted x only; no letters, y, or signed difference',
        parent=checked['parent'], qwen_revision=QWEN_REVISION, clipseg_model=CLIPSEG,
        fit_split='train', validation_split='val', train_rows=847, validation_limit=120,
        sampling='data.sample stable sha256 idea5-v1 key (video, frame, obj)',
        bootstrap_seed=777, bootstrap_draws=2000, fixed_coefficients=FIXED,
        optimizer=dict(name='Adam', lr=0.03, epochs=4, init=[1.0, 1.0, 0.0], loss='binary cross entropy plus dice'),
        historical_fit_authorized=False, mmsi_opened=False, code_hashes=hashes,
        budget=dict(cap_usd=CAP_USD, prior_idea5_usd=PRIOR_USD, gpu_hour_limit=GPU_HOURS, l40s_usd_per_hour=L40S_USD))
    write_json(protocol_path, protocol)
    return protocol


def environment():
    import platform
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return dict(python=platform.python_version(), torch=torch.__version__, platform=platform.platform(), gpu=gpu)


def resolve_clipseg(out):
    protocol = json.loads((Path(out) / 'protocol.json').read_text())
    if protocol.get('clipseg_revision'):
        return protocol['clipseg_revision']
    from huggingface_hub import model_info
    protocol['clipseg_revision'] = model_info(CLIPSEG).sha
    write_json(out / 'protocol.json', protocol)
    return protocol['clipseg_revision']


def receives_gradient(x, y):
    import torch
    from torch.nn import functional as F
    from grounding import score
    weights = torch.tensor([1., 1., 0.], requires_grad=True)
    logits = score(x, weights)
    probability = logits.sigmoid()
    loss = F.binary_cross_entropy_with_logits(logits, y) + 1 - (2 * (probability * y).sum() + 1) / (probability.sum() + y.sum() + 1)
    loss.backward()
    gradient = weights.grad.detach()
    return bool(torch.isfinite(gradient).all() and float(gradient.abs().sum()) > 0)


def cache_examples(root, rows, ground):
    import torch
    grouped = defaultdict(list)
    resize = torch.nn.functional.adaptive_avg_pool2d
    for row in rows:
        _, _, features = features_for(root, row, ground)
        with Image.open(Path(root) / row['mask']) as image:
            target = torch.from_numpy((np.asarray(image) == row['obj']).astype('float32'))
        for arm, value in features.items():
            grouped[arm].append((resize(value, 64), resize(target[None], 64)[0]))
    return grouped


def training_prediction_finite(example, weights):
    from grounding import prediction
    mask, center = prediction(example, weights, (64, 64))
    return mask.shape == (64, 64) and bool(np.isfinite(mask.astype('float32')).all()) and (
        center is None or all(np.isfinite(center)))


def loss_summary(values):
    array = np.asarray(values, dtype='float64')
    return dict(steps=int(array.size), first=float(array[0]), last=float(array[-1]), mean=float(array.mean()))


def fit_heads(root, out, ground, expect_train=847):
    from grounding import fit
    out = Path(out)
    protocol = json.loads((out / 'protocol.json').read_text())
    manifest = json.loads((out / 'manifest.json').read_text())
    rows = [row for row in manifest if row['split'] == 'train']
    if expect_train is not None and len(rows) != expect_train:
        raise ValueError(f'Expected {expect_train} training rows, found {len(rows)}')
    identity = dict(parent=protocol['parent'], code_hashes=code_hashes(), qwen_revision=QWEN_REVISION,
                    clipseg_revision=protocol['clipseg_revision'], train_keys=sorted(map(list, map(key_of, rows))))
    identity_hash = hashlib.sha256(canonical(identity).encode()).hexdigest()
    existing = out / 'weights.json'
    if existing.exists():
        saved = json.loads(existing.read_text())
        if saved.get('identity') == identity_hash and saved.get('finite'):
            return saved
        raise ValueError('Completed fit does not match this code, data, and model revision')
    print(f'fit {len(rows)} training rows', flush=True)
    grouped = cache_examples(root, rows, ground)
    logs = {}
    weights = {}
    for arm, examples in grouped.items():
        logs[arm] = []
        weights[arm] = fit(examples, logs[arm])
        if not training_prediction_finite(examples[0][0], weights[arm]):
            raise ValueError(f'{arm} training prediction is not finite')
    weights['fixed'] = list(FIXED)
    if not all(np.isfinite(weights[arm]).all() for arm in ('learned', 'independent', 'fixed')):
        raise ValueError('Fitted weights are not finite')
    saved = dict(learned=weights['learned'], independent=weights['independent'], fixed=weights['fixed'],
                 loss={arm: loss_summary(value) for arm, value in logs.items()}, finite=True,
                 identity=identity_hash, weight_sha256=hashlib.sha256(canonical(weights).encode()).hexdigest(),
                 code_hashes=code_hashes())
    write_json(existing, saved)
    return saved


def cohort(manifest):
    validation = [row for row in manifest if row['split'] == 'val']
    chosen = sample(validation, 120)
    keys = {key_of(row) for row in chosen}
    frames = {(row['video'], row['frame']) for row in chosen}
    grouped = defaultdict(list)
    for row in validation:
        if (row['video'], row['frame']) in frames:
            grouped[(row['video'], row['frame'])].append(row)
    extras = sum(len(grouped[frame]) for frame in frames) - len(chosen)
    return chosen, keys, grouped, extras


def iou(mask, target):
    return float(np.sum(mask & target) / max(1, np.sum(mask | target)))


def evaluate_object(root, row, ground, reader, weights, primary):
    from grounding import prediction, prototype
    first, last, features_by_arm = features_for(root, row, ground)
    src = center(first[0].numpy() >= 0)
    with Image.open(Path(root) / row['mask']) as image:
        identifiers = np.asarray(image)
    gold = identifiers == row['obj']
    paths = [Path(root) / row['src'], Path(root) / row['dst']]
    record = dict(row)
    record['primary'] = primary
    record['src_center'] = src
    record['missing_source'] = src is None
    learned_mask = None
    arms = ['independent', 'fixed', 'learned'] if primary else ['learned']
    if primary:
        reply, parsed = ask_word(reader, paths, row['phrase'], evidence=False)
        record['raw_reply'] = reply
        record['raw'] = parsed
    for arm in arms:
        values = features_by_arm['learned' if arm == 'fixed' else arm]
        mask, xy = prediction(values, weights[arm], gold.shape)
        reply, parsed = ask_word(reader, paths, row['phrase'], None if src is None else src[0],
                                 None if xy is None else xy[0], evidence=True)
        record[arm] = parsed
        record[f'{arm}_reply'] = reply
        record[f'iou_{arm}'] = iou(mask, gold)
        record[f'arithmetic_{arm}'] = displacement(src, xy)
        record[f'display_changes_{arm}'] = display_changes_class(src, xy)
        record[f'missing_{arm}'] = xy is None
        record[f'predicted_center_{arm}'] = xy
        if arm == 'learned':
            learned_mask = mask
    return record, learned_mask, prototype(first), last, identifiers


def frame_swaps(results, weights):
    import itertools
    from grounding import features, prediction
    swaps = []
    for left, right in itertools.combinations(results, 2):
        if left[0]['phrase'] == right[0]['phrase']:
            continue
        pair = {}
        for target, other in ((left, right), (right, left)):
            record, mask, _, last, identifiers = target
            gold = identifiers == record['obj']
            wrong, _ = prediction(features(last, other[2]), weights['learned'], gold.shape)
            pair[str(record['obj'])] = dict(
                correct_iou=iou(mask, gold), wrong_source_iou=iou(wrong, gold),
                follows_phrase=iou(mask, gold) > iou(mask, identifiers == other[0]['obj']))
        one, two = left[0], right[0]
        swaps.append(dict(video=one['video'], frame=one['frame'], objects=pair,
                          different_labels=one['label'] != two['label'],
                          both_correct=one['learned'] == one['label'] and two['learned'] == two['label']))
    return swaps


def decision(rows, swaps):
    groups = defaultdict(list)
    for row in rows:
        groups[row['video']].append(row)
    ordered = list(groups.values())
    rng = np.random.default_rng(777)
    qa, iou_draws = [], []
    for _ in range(2000):
        draw = [row for index in rng.integers(len(ordered), size=len(ordered)) for row in ordered[index]]
        iou_draws.append(float(np.mean([row['iou_learned'] - row['iou_independent'] for row in draw])))
        if len({row['label'] for row in draw}) == 3:
            qa.append(balanced(draw, 'learned') - balanced(draw, 'independent'))
    intervals = {}
    if iou_draws:
        intervals['iou'] = np.percentile(iou_draws, [2.5, 97.5]).tolist()
    if qa:
        intervals['qa'] = np.percentile(qa, [2.5, 97.5]).tolist()
    arms = ['independent', 'fixed', 'learned']
    qa_scores = {arm: balanced(rows, arm) for arm in ['raw', *arms]}
    iou_scores = {arm: float(np.mean([row[f'iou_{arm}'] for row in rows])) for arm in arms}
    paired = {arm: dict(gains=sum(row[arm] != row['label'] and row['learned'] == row['label'] for row in rows),
                        harms=sum(row[arm] == row['label'] and row['learned'] != row['label'] for row in rows))
              for arm in ('raw', 'fixed', 'independent')}
    complete_gate = bool(rows) and 'qa' in intervals and 'iou' in intervals and (
        all(qa_scores['learned'] - qa_scores[arm] >= .05 for arm in ('raw', 'fixed', 'independent'))
        and all(iou_scores['learned'] - iou_scores[arm] >= .05 for arm in ('fixed', 'independent'))
        and min(intervals['iou'][0], intervals['qa'][0]) > 0)
    entries = [value for pair in swaps for value in pair['objects'].values()]
    informative = [pair for pair in swaps if pair['different_labels']]
    unchanged = [row for row in rows if row['label'] == 'roughly unchanged']
    band = {}
    for arm in arms:
        band[arm] = dict(
            n=len(unchanged),
            qwen_correct=sum(row[arm] == row['label'] for row in unchanged),
            arithmetic_correct=sum(row[f'arithmetic_{arm}'] == row['label'] for row in unchanged),
            qwen_wrong_when_arithmetic_right=sum(row[f'arithmetic_{arm}'] == row['label'] and row[arm] != row['label']
                                                 for row in unchanged))
    confusion = {arm: {label: dict(Counter(row[arm] for row in rows if row['label'] == label)) for label in LABELS}
                 for arm in ('raw', *arms)}
    return dict(
        n=len(rows), videos=len(groups), expected_primary=None, complete=None, passed=complete_gate,
        balanced_accuracy=qa_scores,
        accuracy={arm: float(np.mean([row[arm] == row['label'] for row in rows])) for arm in qa_scores},
        class_counts=dict(Counter(row['label'] for row in rows)),
        mean_iou=iou_scores, paired=paired,
        learned_minus_independent_ci=intervals,
        bootstrap_retained=dict(qa=len(qa), iou=len(iou_draws), draws=2000),
        confusion=confusion, dead_band=band,
        display_changes={arm: sum(row[f'display_changes_{arm}'] for row in rows) for arm in arms},
        invalid={arm: sum(row[arm] == 'invalid' for row in rows) for arm in ('raw', *arms)},
        identity=dict(object_pairs=len(swaps), informative_pairs=len(informative),
                      both_answers_correct=sum(pair['both_correct'] for pair in informative),
                      mean_wrong_source_iou_drop=(float(np.mean([item['correct_iou'] - item['wrong_source_iou']
                                                                for item in entries])) if entries else None),
                      phrase_follows_target=sum(item['follows_phrase'] for item in entries),
                      phrase_trials=len(entries),
                      videos=len({pair['video'] for pair in swaps})),
        phrase_swaps=swaps)


def load_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path, value):
    with Path(path).open('a') as handle:
        handle.write(json.dumps(value, allow_nan=False) + '\n')


def validate(root, out, ground, reader, weights, deadline, commit):
    out = Path(out)
    manifest = json.loads((out / 'manifest.json').read_text())
    chosen, keys, grouped, extras = cohort(manifest)
    config = hashlib.sha256(canonical(dict(
        weights=weights['weight_sha256'], code=code_hashes(), qwen=QWEN_REVISION,
        keys=sorted(map(list, keys)))).encode()).hexdigest()
    cohort_path = out / 'cohort.json'
    if not cohort_path.exists():
        write_json(cohort_path, dict(config=config, primary=sorted(map(list, keys)),
                                     calls=dict(primary=len(keys) * 4, extra_learned=extras)))
    saved = [row for row in load_jsonl(out / 'predictions.jsonl') if row.get('config') == config]
    done = {key_of(row) for row in saved}
    swaps = [row for row in load_jsonl(out / 'swaps.jsonl') if row.get('config') == config]
    done_frames = {(row['video'], row['frame']) for row in swaps}
    started = time.monotonic()
    for frame in sorted(grouped):
        if frame in done_frames:
            continue
        if time.monotonic() > deadline:
            break
        results = []
        for row in sorted(grouped[frame], key=key_of):
            if key_of(row) in done:
                continue
            record, mask, source, last, identifiers = evaluate_object(
                root, row, ground, reader, weights, key_of(row) in keys)
            record['config'] = config
            append_jsonl(out / 'predictions.jsonl', record)
            saved.append(record)
            done.add(key_of(record))
            results.append((record, mask, source, last, identifiers))
        # Swaps need every object in the frame, including ones restored from disk.
        if any(key_of(row) not in done for row in grouped[frame]):
            continue
        by_key = {key_of(row): row for row in saved}
        # Masks are not stored. Recompute the frame once when resuming a partial frame;
        # a freshly evaluated frame already has results. If results is short, recompute all.
        if len(results) != len(grouped[frame]):
            results = []
            for row in sorted(grouped[frame], key=key_of):
                record, mask, source, last, identifiers = evaluate_object(
                    root, row, ground, reader, weights, key_of(row) in keys)
                results.append((by_key[key_of(row)], mask, source, last, identifiers))
        for swap in frame_swaps(results, weights):
            swap['config'] = config
            append_jsonl(out / 'swaps.jsonl', swap)
            swaps.append(swap)
        if len(done) % 5 == 0:
            print(f'validated {len(done)} objects', flush=True)
            commit()
    primary = [row for row in saved if key_of(row) in keys]
    # One record per key. A resumed recompute can append a duplicate; keep the first.
    unique = {}
    for row in primary:
        unique.setdefault(key_of(row), row)
    primary = list(unique.values())
    result = decision(primary, [row for row in swaps if (row['video'], row['frame']) in grouped])
    result['expected_primary'] = len(keys)
    result['complete'] = len(unique) == len(keys) and len({(row['video'], row['frame']) for row in swaps}) == len(grouped)
    result['passed'] = bool(result['passed'] and result['complete'])
    result['elapsed_seconds'] = time.monotonic() - started
    result['config'] = config
    result['mmsi_opened'] = False
    write_json(out / 'predictions.json', primary)
    stored = dict(result)
    write_json(out / 'validation.json', stored)
    commit()
    return result


def smoke(root, out, ground, reader):
    out = Path(out)
    manifest = json.loads((out / 'manifest.json').read_text())
    picked = sample([row for row in manifest if row['split'] == 'train'], 4)
    if len(picked) < 4:
        raise ValueError('Smoke test needs four training rows')
    started = time.perf_counter()
    cached = cache_examples(root, picked, ground)
    encode_seconds = time.perf_counter() - started
    for row in picked:
        with Image.open(Path(root) / row['dst']) as image:
            shape = (image.size[1], image.size[0])
        for which in ('src', 'dst'):
            with Image.open(annotation(root, row, which)) as mask:
                identifiers = np.asarray(mask)
            if shape != identifiers.shape or not np.any(identifiers == row['obj']):
                raise ValueError(f"Instance {row['obj']} is missing or misaligned in {row['video']}")
        _, _, features = features_for(root, row, ground)
        for arm, value in features.items():
            if not bool(np.isfinite(value.numpy()).all()):
                raise ValueError(f'{arm} features are not finite')
            from grounding import prediction
            mask, _ = prediction(value, FIXED, shape)
            if mask.shape != shape:
                raise ValueError('Predicted mask does not match the target image')
    for arm, examples in cached.items():
        if not receives_gradient(*examples[0]):
            raise ValueError(f'{arm} smoke example received no gradient')
    first_row = picked[0]
    paths = [Path(root) / first_row['src'], Path(root) / first_row['dst']]
    qwen_started = time.perf_counter()
    ask_word(reader, paths, first_row['phrase'], evidence=False)
    encoded, _, feature_maps = features_for(root, first_row, ground)
    from grounding import prediction
    src = center(encoded[0].numpy() >= 0)
    with Image.open(Path(root) / first_row['dst']) as image:
        shape = image.size[::-1]
    _, xy = prediction(feature_maps['learned'], FIXED, shape)
    ask_word(reader, paths, first_row['phrase'], None if src is None else src[0],
             None if xy is None else xy[0], evidence=True)
    qwen_seconds = (time.perf_counter() - qwen_started) / 2
    _, keys, _, extras = cohort(manifest)
    calls = len(keys) * 4 + extras
    estimate = dict(smoke_rows=4, encode_seconds=encode_seconds,
                    fit_seconds=encode_seconds / 4 * 847, qwen_seconds=qwen_seconds,
                    qwen_calls=calls, qwen_total_seconds=qwen_seconds * calls)
    estimate['gpu_hours'] = (estimate['fit_seconds'] + estimate['qwen_total_seconds']) / 3600
    estimate['usd'] = estimate['gpu_hours'] * (L40S_USD + HOST_USD_PER_GPU_HOUR)
    print('smoke', {key: round(value, 3) if isinstance(value, float) else value for key, value in estimate.items()}, flush=True)
    if estimate['gpu_hours'] > GPU_HOURS or PRIOR_USD + estimate['usd'] > CAP_USD:
        write_json(out / 'smoke.json', estimate)
        raise RuntimeError(f"Smoke estimate exceeds the remaining cap: {estimate}")
    write_json(out / 'smoke.json', estimate)
    return estimate


def execute(root, history, out, device, commit=lambda: None, gpu_hours=GPU_HOURS):
    source = inspect.getsource(inspect.unwrap(__import__('reader').Reader.ask))
    if 'max_new_tokens=8' not in source or 'do_sample=False' not in source:
        raise ValueError('Reader decoding changed')
    checked = verify(history)
    protocol = freeze(history, out, checked)
    protocol['environment'] = environment()
    write_json(Path(out) / 'protocol.json', protocol)
    commit()
    revision = resolve_clipseg(out)
    from grounding import Grounder
    from reader import Reader
    ground = Grounder(device, revision)
    reader = Reader(device, QWEN_REVISION)
    deadline = time.monotonic() + gpu_hours * 3600
    estimate = smoke(root, out, ground, reader)
    commit()
    if time.monotonic() > deadline:
        raise RuntimeError('Budget expired before fitting')
    weights = fit_heads(root, out, ground)
    commit()
    report = validate(root, out, ground, reader, weights, deadline, commit)
    report['coefficients'] = {arm: weights[arm] for arm in ('learned', 'independent', 'fixed')}
    report['loss'] = weights['loss']
    report['smoke'] = estimate
    report['prior_idea5_usd'] = PRIOR_USD
    report['qwen_revision'] = QWEN_REVISION
    report['clipseg_revision'] = revision
    public = {key: value for key, value in report.items() if key != 'phrase_swaps'}
    write_json(Path(out) / 'report.json', public)
    commit()
    return public
