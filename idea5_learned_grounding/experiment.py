"""Run the predeclared stages on Ref-DAVIS; all paths relative to a run directory."""
import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from data import LABELS, audit, center, displacement, manifest, sample


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def inspection_sheet(root, rows, out):
    """Show the same human referent and its original ID mask in both views."""
    picked = sample([r for r in rows if r['split']=='dev'],10)
    if not picked:
        return
    sheet = Image.new('RGB',(480,150*len(picked)),'white')
    draw = ImageDraw.Draw(sheet)
    for i,r in enumerate(picked):
        for j,k in enumerate(('src','dst')):
            path = root/r[k]
            mask_path = (root/r['mask']).with_name(path.stem+'.png')
            with Image.open(path) as rgb, Image.open(mask_path) as indexed:
                image = rgb.convert('RGB')
                alpha = Image.fromarray(((np.asarray(indexed)==r['obj'])*100).astype('uint8'))
                image.paste((255,0,200),mask=alpha)
                image.thumbnail((235,118))
                sheet.paste(image,(j*240,i*150))
        draw.text((2,i*150+119),f"{r['video']} #{r['obj']}  {r['phrase'][:68]}",fill='black')
    sheet.save(out/'audit_pairs.jpg')


def balanced(rows, arm):
    return float(np.mean([np.mean([r[arm] == c for r in rows if r['label'] == c]) for c in LABELS]))


def summarize(rows, swaps):
    arms = ["independent", "fixed", "learned"]
    groups = defaultdict(list)
    for r in rows:
        groups[r['video']].append(r)
    all_groups = list(groups.values())
    rng = np.random.default_rng(777)
    intervals = defaultdict(list)
    for _ in range(2000):
        draw = [r for i in rng.integers(len(groups), size=len(groups)) for r in all_groups[i]]
        if len({r['label'] for r in draw}) == 3:
            intervals['qa'].append(balanced(draw, 'learned') - balanced(draw, 'independent'))
        intervals['iou'].append(np.mean([r['iou_learned']-r['iou_independent'] for r in draw]))
    ci = {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in intervals.items()}
    qa = {a: balanced(rows, a) for a in ['raw', *arms]}
    iou = {a: float(np.mean([r['iou_'+a] for r in rows])) for a in arms}
    paired = {a: dict(gains=sum(r[a]!=r['label']==r['learned'] for r in rows),
                      harms=sum(r[a]==r['label']!=r['learned'] for r in rows)) for a in ['raw','fixed','independent']}
    advanced = (all(qa['learned']-qa[a] >= .05 for a in ['raw','fixed','independent'])
                and all(iou['learned']-iou[a] >= .05 for a in ['fixed','independent'])
                and min(ci['iou'][0], ci['qa'][0]) > 0)
    return dict(n=len(rows), videos=len(groups), balanced_accuracy=qa, mean_iou=iou, paired=paired,
                accuracy={a:float(np.mean([r[a]==r['label'] for r in rows])) for a in qa},
                class_counts={c:sum(r['label']==c for r in rows) for c in LABELS},
                learned_minus_independent_ci=ci, phrase_swaps=swaps, passed=advanced)


def features_for(root, r, ground):
    from grounding import features, prototype
    first = ground.encode(root/r['src'], r['phrase'])
    last = ground.encode(root/r['dst'], r['phrase'])
    return first, last, {a:features(last, prototype(enc)) for a, enc in
                         [('learned',first), ('independent',last)]}


def train(root, rows, ground):
    import torch
    from grounding import fit
    data = defaultdict(list)
    for r in rows:
        _, _, xs = features_for(root, r, ground)
        with Image.open(root/r['mask']) as im:
            y = torch.from_numpy((np.asarray(im)==r['obj']).astype('float32'))
        # Cache a 64x64 grid per example to bound host memory during fitting.
        for arm, x in xs.items():
            resize = torch.nn.functional.adaptive_avg_pool2d
            data[arm].append((resize(x,64), resize(y[None],64)[0]))
    return {a:fit(items) for a, items in data.items()}


def validate(root, rows, weights, ground, reader):
    from grounding import features, prediction, prototype
    by_frame = defaultdict(list)
    for r in rows:
        by_frame[r['video'],r['frame']].append(r)
    chosen = sample(rows,120)
    keys = {(r['video'],r['frame'],r['obj']) for r in chosen}
    records, swaps = [], []
    for key in sorted({(r['video'],r['frame']) for r in chosen}):
        pair_results = []
        for r in by_frame[key]:
            first, last, xs = features_for(root,r,ground)
            src = center(first[0].numpy() >= 0)
            with Image.open(root/r['mask']) as im:
                ids = np.asarray(im)
            gold = ids == r['obj']
            def iou(mask, target):
                return float(np.sum(mask & target)/max(1,np.sum(mask | target)))
            rec = dict(r)
            selected = (*key,r['obj']) in keys
            if selected:
                rec['raw'] = reader.answer(root,r,None)
            for arm in (['independent','fixed','learned'] if selected else ['learned']):
                x = xs['learned' if arm=='fixed' else arm]
                mask, xy = prediction(x, weights.get(arm,[1,1,0]), gold.shape)
                rec['iou_'+arm] = iou(mask,gold)
                rec['arithmetic_'+arm] = displacement(src,xy)
                rec[arm] = reader.answer(root,r,[src,xy])
            pair_results.append((rec,mask,prototype(first),last))
            if selected:
                records.append(rec)
        for left,right in itertools.combinations(pair_results,2):
            if left[0]['phrase']==right[0]['phrase']:
                continue
            pair = {}
            for target, other in [(left,right),(right,left)]:
                r, mask, _, last = target
                gold = ids == r['obj']
                wrong, _ = prediction(features(last,other[2]), weights['learned'], gold.shape)
                pair[str(r['obj'])] = dict(correct_iou=iou(mask,gold), wrong_source_iou=iou(wrong,gold),
                                          follows_phrase=iou(mask,gold)>iou(mask,ids==other[0]['obj']))
            a,b = left[0],right[0]
            swaps.append(dict(video=key[0], frame=key[1], objects=pair, different_labels=a['label']!=b['label'],
                              both_correct=a['learned']==a['label'] and b['learned']==b['label']))
    return records, swaps


def run(stage, root, out, device):
    from reader import Reader
    from grounding import Grounder
    out.mkdir(parents=True,exist_ok=True)
    if stage=='audit':
        rows = manifest(root)
        existing = out/'manifest.json'
        if existing.exists() and json.loads(existing.read_text()) != rows:
            raise ValueError("Manifest changed; use a separate output directory")
        implementation = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py') if not p.name.startswith('test_')}
        frozen = out/'implementation.json'
        if frozen.exists() and json.loads(frozen.read_text()) != implementation:
            raise ValueError("Implementation changed; use a separate run")
        write(frozen,implementation)
        inspection_sheet(root,rows,out)
        write(existing,rows)
        report = audit(rows)
        write(out/'audit.json',report)
        return report
    rows = json.loads((out/'manifest.json').read_text())
    for filename,digest in json.loads((out/'implementation.json').read_text()).items():
        if hashlib.sha256((Path(__file__).parent/filename).read_bytes()).hexdigest()!=digest:
            raise ValueError("Implementation changed after the audit")
    if not audit(rows)['passed']:
        raise ValueError("Data audit failed")
    read = lambda name: json.loads((out/name).read_text())
    def checkpoint(name):
        target = out/'revisions.json'
        revisions = read('revisions.json') if target.exists() else {}
        if name not in revisions:
            from huggingface_hub import model_info
            revisions[name] = model_info(name).sha
            write(target,revisions)
        return revisions[name]

    def load_reader():
        return Reader(device, checkpoint('Qwen/Qwen3-VL-8B-Instruct'))
    if stage=='pilot':
        if (out/'pilot.json').exists():
            return {k:v for k,v in read('pilot.json').items() if k!='items'}
        subset = sample([r for r in rows if r['split']=='dev'],24)
        if len(subset)!=24 or len({r['label'] for r in subset})!=3:
            raise ValueError("Insufficient development class support")
        reader = load_reader()
        for r in subset:
            r['raw'] = reader.answer(root,r,None)
            r['oracle'] = reader.answer(root,r,[r['first'],r['last']])
        raw, oracle = [balanced(subset,a) for a in ('raw','oracle')]
        result = dict(raw=raw,oracle=oracle,passed=oracle-raw>=.1,items=subset)
        write(out/'pilot.json',result)
        return {k:v for k,v in result.items() if k!='items'}
    if not read('pilot.json')['passed']:
        raise ValueError('Oracle pilot failed')
    if stage=='fit' and (out/'weights.json').exists():
        return read('weights.json')
    ground = Grounder(device, checkpoint('CIDAS/clipseg-rd64-refined'))
    if stage=='fit':
        w = train(root,[r for r in rows if r['split']=='train'],ground)
        write(out/'weights.json',w)
        return w
    if (out/'validation.json').exists():
        raise ValueError('Validation already completed in this run')
    w = read('weights.json')
    records, swaps = validate(root,[r for r in rows if r['split']=='val'],w,ground,load_reader())
    result = summarize(records,swaps)
    entries = [o for pair in swaps for o in pair['objects'].values()]
    informative = [pair for pair in swaps if pair['different_labels']]
    result['identity'] = dict(object_pairs=len(swaps), informative_pairs=len(informative),
        both_answers_correct=sum(p['both_correct'] for p in informative),
        mean_wrong_source_iou_drop=float(np.mean([o['correct_iou']-o['wrong_source_iou'] for o in entries])) if entries else None,
        phrase_follows_target=sum(o['follows_phrase'] for o in entries), phrase_trials=len(entries))
    multi = {s['video'] for s in swaps}
    result['multi_object_clips'] = {a: [sum(r[a]==r['label'] for r in records if r['video'] in multi),
                                        sum(r['video'] in multi for r in records)] for a in ('raw','independent','fixed','learned')}
    write(out/'predictions.json',records)
    write(out/'validation.json',result)
    return {k:v for k,v in result.items() if k!='phrase_swaps'}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['audit','pilot','fit','validate'])
    parser.add_argument('--root',type=Path,default=Path('local/data'))
    parser.add_argument('--out',type=Path,default=Path('local/run'))
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    print(json.dumps(run(args.stage,args.root,args.out,args.device),indent=2))
