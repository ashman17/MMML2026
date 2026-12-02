"""Independently audit joins, displacement transforms, inputs and denominators."""
import csv
import json
from pathlib import Path

import numpy as np
from prepare import HERE, ROOT, FRESH, PILOT, READER, VARIANTS, lines, digest

def independent(obj,cam):
    rot,t=np.asarray(cam['R_21']),np.asarray(cam['t_21'])
    assert np.allclose(rot.T@rot,np.eye(3),atol=2e-6) and abs(np.linalg.det(rot)-1)<2e-6
    p,q=np.asarray(obj['xyz_camera'])
    return obj['uv'][1][0]-obj['uv'][0][0], (np.linalg.solve(rot,q-t)-p)[0]

def label(value,epsilon):
    if value>epsilon:
        return 'right'
    if value< -epsilon:
        return 'left'
    return 'still'

def main():
    seal=json.loads((HERE/'freeze.json').read_text())
    for name,sha in seal['code'].items():
        assert digest((ROOT/name).read_bytes())==sha
    for path,sha in [(HERE/'lock.json',seal['protocol']),(FRESH/'pairs.jsonl',seal['manifest']),
                      (PILOT/'pairs.jsonl','9e7e2b30c65fa2fd242f0b9cbd6d5397b192424dcd11e1fc03cbb72fa02f7d54'),
                      (PILOT/'eval_24/pairs.jsonl','d1724c1e3231127ac5dbac1ba933041df1f70b429c44c348f85d323cbaa3aa11')]:
        assert digest(path.read_bytes())==sha
    earlier=lines(PILOT/'pairs.jsonl')+lines(PILOT/'eval_24/pairs.jsonl')
    fresh=lines(FRESH/'pairs.jsonl')
    assert not {r['source']['scene'] for r in fresh}&{r['source']['scene'] for r in earlier}
    hashes=[digest((FRESH/v['image']).read_bytes()) for r in fresh for v in r['views']]
    assert len(set(hashes))==96 and hashes==[v['sha256'] for r in fresh for v in r['views']]
    assert not set(hashes)&{v['sha256'] for r in earlier for v in r['views']}
    table=list(csv.DictReader((HERE/'results/per_pair.csv').open()))
    results=json.loads((HERE/'results/summary.json').read_text())
    batches=[json.loads(p.read_text()) for p in sorted((HERE/'predictions').glob('batch-*.json'))]
    for cohort,records in [('pilot',earlier[24:]),('fresh',fresh)]:
        if cohort=='fresh':
            sources={k:[r for b in batches for r in b['variants'][k]] for k in VARIANTS}
        else:
            sources={k:lines(READER/f'eval_24/results/eval24_{v}.jsonl') for k,v in VARIANTS.items()}
        gt={r['id']:r for r in records}
        for arm,preds in {**sources,'candidate':sources['v2'],'verified':records}.items():
            rows=[r for r in table if (r['cohort'],r['arm'])==(cohort,arm)]
            assert len(rows)==len(records)==len(preds)
            indexed={r['id']:r for r in rows}
            pair_correct=0
            mat=np.zeros((3,3),dtype=int)
            for p in preds:
                r=indexed[p['id']]
                du,dx=independent(p['object'],p['camera'])
                assert np.isclose(dx,float(r['pred_dx']),atol=2e-6)
                image,scene=label(du,.02),label(dx,.02 if arm=='candidate' else .05)
                assert (r['pred_image'],r['pred_scene'])==(image,scene)
                gold=gt[p['id']]['gold']
                pair_correct+=(image,scene)==(gold['image'],gold['scene'])
                order=['left','right','still']
                mat[order.index(gold['scene']),order.index(scene)]+=1
            assert results[cohort][arm]['confusion']==mat.tolist() and results[cohort][arm]['pair']==pair_correct
    print('Verified source seals, disjoint scenes and image hashes, 432 row labels, all paired totals and all confusion matrices.')

if __name__=='__main__':
    main()
