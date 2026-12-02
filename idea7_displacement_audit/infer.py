"""Run only the existing blinded GPU grounder. Each cache batch is resumable."""
import json
import sys
import time
from pathlib import Path

from prepare import HERE, ROOT, FRESH, READER, digest, lines, VARIANTS

sys.path.insert(0, str(READER/'eval_24'))
from modal_eval24_transfer import app, run_eval24_grounder_v2


def main():
    records = lines(FRESH/'pairs.jsonl')
    run = HERE/'predictions'
    run.mkdir(exist_ok=True)
    seal = json.loads((HERE/'freeze.json').read_text())
    assert seal['manifest']==digest((FRESH/'pairs.jsonl').read_bytes())
    assert seal['protocol']==digest((HERE/'lock.json').read_bytes())
    for file, h in seal['code'].items():
        assert digest((ROOT/file).read_bytes())==h
    with app.run():
        for start in range(0,len(records),24):
            path = run/f'batch-{start:02d}.json'
            if path.exists():
                assert json.loads(path.read_text())['manifest']==seal['manifest']
                continue
            items=[]
            for k,r in enumerate(records[start:start+24],start):
                images=[(FRESH/v['image']).read_bytes() for v in r['views']]
                assert [digest(b) for b in images]==[v['sha256'] for v in r['views']]
                items.append(dict(id=f'item-{k:03d}',target=r['target'],img1_bytes=images[0],img2_bytes=images[1]))
            t=time.monotonic()
            print('Launching batch',start,flush=True)
            result=run_eval24_grounder_v2.remote(items,[])
            assert not result['router_raw_replies']
            out={}
            for key,variant in VARIANTS.items():
                pred=result['v2_variants'][variant]
                assert set(pred)=={item['id'] for item in items}
                out[key]=[dict(pred[item['id']],id=r['id']) for item,r in zip(items,records[start:start+24])]
            (run/f'tracks-{start:02d}.png').write_bytes(result['audit_v2_png'])
            payload=dict(manifest=seal['manifest'],app_id=app.app_id,worker_seconds=result['elapsed_seconds'],
                         request_seconds=time.monotonic()-t, variants=out)
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(payload)+'\n')
            tmp.replace(path)
            print('Saved',path,flush=True)


if __name__=='__main__':
    import modal
    with modal.enable_output():
        main()
