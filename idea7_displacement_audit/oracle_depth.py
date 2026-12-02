"""Scoring only. Extract simulator ray depth from hash-verified MOVi TFRecords."""
import io
import json
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from prepare import HERE, PILOT, FRESH, READER, digest, lines, angle
import sys
sys.path.insert(0,str(READER))
from fetch_movi import EXAMPLE


def getrange(url,start,end):
    for attempt in range(4):
        try:
            # Range-keyed URL also works with intermediate caches.
            resp=requests.get(url+f'?range_start={start}&range_end={end}',headers={'Range':f'bytes={start}-{end}'},timeout=(10,90))
            resp.raise_for_status()
            assert resp.status_code==206 and len(resp.content)==end-start+1
            return resp.content
        except (requests.RequestException, AssertionError):
            if attempt==3:
                raise
            time.sleep(2**attempt)


def extract(r):
    src=r['source']
    offset=src['record_offset']
    url=src['shard']
    size=struct.unpack('<Q',getrange(url,offset,offset+7))[0]
    record=getrange(url,offset+12,offset+11+size)
    assert digest(record)==src['record_sha256']
    features={e.key:e.value for e in EXAMPLE.FromString(record).features.entry}
    a,b=src['frames']
    assert digest(features['video'].bytes_list.value[a])==r['views'][0]['sha256']
    depths=np.asarray(Image.open(io.BytesIO(features['depth'].bytes_list.value[a])))
    lo,hi=features['metadata/depth_range'].float_list.value
    ray=lo+(hi-lo)*depths.astype(float)/65535
    focal=features['camera/focal_length'].float_list.value[0]/features['camera/sensor_width'].float_list.value[0]
    y,x=np.indices(ray.shape)
    z=ray/np.sqrt(1+(((x+.5)/ray.shape[1]-.5)/focal)**2+(((y+.5)/ray.shape[0]-.5)/focal)**2)
    assert np.isfinite(z).all() and z.min()>0
    q=np.array(features['instances/quaternions'].float_list.value).reshape(-1,24,4)[src['instance']]
    return dict(id=r['id'],record_sha256=src['record_sha256'],frame=a,median_z=float(np.median(z)),
                scale=float(np.median(z)/5),rotation_deg=angle(q[a],q[b]))


if __name__=='__main__':
    rows=lines(PILOT/'eval_24/pairs.jsonl')+lines(FRESH/'pairs.jsonl')
    path=HERE/'oracle_depth.jsonl'
    known={r['id']:r for r in lines(path)} if path.exists() else {}
    with ThreadPoolExecutor(6) as pool:
        for result in pool.map(extract,[r for r in rows if r['id'] not in known]):
            known[result['id']]=result
            tmp=path.with_suffix('.tmp')
            tmp.write_text(''.join(json.dumps(known[k])+'\n' for k in sorted(known)))
            tmp.replace(path)
            print(len(known),'/',len(rows),flush=True)
