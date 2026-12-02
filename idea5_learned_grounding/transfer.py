"""One-shot MMSI test. Use only after an external pass and frozen code/weights."""
import argparse
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from data import center
from experiment import features_for, write
from grounding import Grounder, prediction
from reader import Reader


DATASET_SHA256 = '72a9c94699ca88f3eba79f330ab28965ee537bccd7cbf563265982a6ff8b74b4'


def digest(im):
    pixels = im.convert('RGB')
    return hashlib.sha256(str(pixels.size).encode()+pixels.tobytes()).hexdigest()


def report(rows):
    if not rows:
        return {'n':0}
    # Connected components prevent either view recurring across bootstrap units.
    parent = {}
    def find(x):
        while parent.setdefault(x,x)!=x:
            x = parent[x]
        return x
    for r in rows:
        a,b = r['images']
        parent[find(a)] = find(b)
    groups = {}
    for r in rows:
        groups.setdefault(find(r['images'][0]),[]).append(r)
    groups = list(groups.values())
    out = dict(n=len(rows), groups=len(groups), coverage=sum(r['covered'] for r in rows)/len(rows))
    for arm in ('raw','independent','fixed','learned'):
        out[arm] = sum(r[arm]==r['gold'] for r in rows)/len(rows)
        if arm=='learned':
            continue
        diffs = [[int(r['learned']==r['gold'])-int(r[arm]==r['gold']) for r in g] for g in groups]
        rng = np.random.default_rng(777)
        totals = np.array([sum(d) for d in diffs])
        sizes = np.array([len(d) for d in diffs])
        draws = rng.integers(len(groups),size=(2000,len(groups)))
        out[arm+'_contrast'] = dict(ci=np.percentile(totals[draws].sum(1)/sizes[draws].sum(1),[2.5,97.5]).tolist(),
            gains=sum(d.count(1) for d in diffs),harms=sum(d.count(-1) for d in diffs))
    return out


def evaluate(dataset, root, run, device):
    if not json.loads((run/'validation.json').read_text())['passed']:
        raise ValueError("External validation gate did not pass")
    w = json.loads((run/'weights.json').read_text())
    result = run/'transfer'
    result.mkdir(exist_ok=True)
    lock = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [*Path(__file__).resolve().parent.glob('*.py'),run/'weights.json', run/'validation.json', run/'revisions.json',run/'manifest.json']}
    checksum = hashlib.sha256()
    with dataset.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            checksum.update(chunk)
    if checksum.hexdigest() != DATASET_SHA256:
        raise ValueError('Expected the project-pinned MMSI parquet')
    lock['dataset'] = checksum.hexdigest()
    if (result/'freeze.json').exists() and json.loads((result/'freeze.json').read_text())!=lock:
        raise ValueError("Frozen implementation changed")
    write(result/'freeze.json',lock)
    train_hashes = set()
    rows = json.loads((run/'manifest.json').read_text())
    for path in {r[k] for r in rows if r['split'] in ('train','dev') for k in ('src','dst')}:
        with Image.open(root/path) as im:
            train_hashes.add(digest(im))
    rev = json.loads((run/'revisions.json').read_text())
    ground = Grounder(device,rev['CIDAS/clipseg-rd64-refined'])
    reader = Reader(device,rev['Qwen/Qwen3-VL-8B-Instruct'])
    parquet = pq.ParquetFile(dataset)
    preds = []
    for batch in parquet.iter_batches(columns=['question_type','images','question','id'],batch_size=8):
        for r in batch.to_pylist():
            if r['question_type']!='Motion (Obj.)' or len(r['images'])!=2:
                continue
            saved = result/f"prediction-{int(r['id'])}.json"
            if saved.exists():
                preds.append(json.loads(saved.read_text()))
                continue
            paths, hashes = [], []
            for blob in r['images']:
                with Image.open(io.BytesIO(blob['bytes'] if isinstance(blob,dict) else blob)) as im:
                    h = digest(im)
                    path = result/(h+'.png')
                    if not path.exists():
                        im.convert('RGB').save(path)
                hashes.append(h)
                paths.append(path)
            pieces = re.split(r'Options\s*:',r['question'],maxsplit=1)
            phrase = reader.ask([], "Copy the single moving object's noun phrase from this question. "
                                "If ambiguous reply UNKNOWN. Question: "+pieces[0]) if len(pieces)==2 else "UNKNOWN"
            available = phrase.strip(' .').lower() not in ('','unknown') and phrase.lower() in pieces[0].lower()
            q = dict(id=r['id'],images=hashes,phrase=phrase,overlap=bool(train_hashes.intersection(hashes)),covered=False)
            if available:
                first, _, xs = features_for(Path('.'),dict(src=paths[0],dst=paths[1],phrase=phrase),ground)
                src = center(first[0].numpy()>=0)
            for arm in ('raw','independent','fixed','learned'):
                prompt = r['question']
                if arm!='raw':
                    xy = None
                    if available:
                        x = xs['learned' if arm=='fixed' else arm]
                        _, xy = prediction(x,w.get(arm,[1,1,0]),tuple(x.shape[-2:]))
                    def fmt(p):
                        return 'unknown' if p is None else f'({p[0]:.4f},{p[1]:.4f})'
                    prompt += f" Normalized screen centers for {phrase if available else 'unknown target'}: "
                    prompt += f"image 1 {fmt(src if available else None)}, image 2 {fmt(xy)}. x increases rightward."
                    if arm=='learned':
                        q['covered'] = available and src is not None and xy is not None
                q[arm] = reader.ask(paths,prompt+' Reply with the option letter only.').strip('(). ').upper()
            write(saved,q)
            preds.append(q)
    # Open the answer column only after every blinded prediction has been persisted.
    gold = {r['id']: r['answer'] for r in parquet.read(columns=['id','answer']).to_pylist()}
    for r in preds:
        r['gold'] = gold[r['id']]
    write(result/'summary.json',dict(all=report(preds),overlap_free=report([r for r in preds if not r['overlap']])))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',type=Path)
    p.add_argument('--root',type=Path,default=Path('local/data'))
    p.add_argument('--run',type=Path,default=Path('local/run'))
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    evaluate(a.dataset,a.root,a.run,a.device)
