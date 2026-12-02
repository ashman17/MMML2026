"""Freeze a source-only stratified cohort from previously downloaded MOVi test records."""
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PILOT = ROOT / "idea7_ref_frame_pilot"
READER = ROOT / "idea7_ref_frame_reader"
sys.path.insert(0, str(ROOT))
from idea7_ref_frame_grounder.geometry_utils import direction, read_geometry

CACHE = Path("/tmp/idea7-movi-eval24")
BINS = ("still", "small", "moderate", "large")
FRESH = HERE / "fresh"
VARIANTS = {"v2": "v2_full_sam2vid_raft_ransac", "v2b": "v2b_flow_consistent_sam2vid_ransac",
            "no_flow": "v2_no_flow_surface_only_ransac", "raw_pose": "v2_no_ransac_vggt_pose_raw"}


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s]


def digest(b):
    return hashlib.sha256(b).hexdigest()


def magnitude(x):
    return BINS[int(np.searchsorted([.05, .2, .5], abs(x), side="left"))]


def angle(q1, q2):
    return float(np.rad2deg(2 * np.arccos(np.clip(abs(np.dot(q1, q2)) /
                          (np.linalg.norm(q1) * np.linalg.norm(q2)), 0, 1))))


def scan(folder, meta, aliases):
    names = meta['instances/asset_id']
    n = len(names)
    world = np.reshape(meta['instances/positions'], (n,24,3))
    uv = np.reshape(meta['instances/image_positions'], (n,24,2))
    origin = np.reshape(meta['camera/positions'], (24,3))
    quat = np.reshape(meta['camera/quaternions'], (24,4))
    oq = np.reshape(meta['instances/quaternions'], (n,24,4))
    basis = Rotation.from_quat(quat[:,[1,2,3,0]]).as_matrix() @ np.diag([1,-1,-1])
    xyz = np.einsum('fki,ofk->ofi', basis, world-origin)
    focal = meta['camera/focal_length'][0]/meta['camera/sensor_width'][0]
    assert np.max(abs(.5 + focal*xyz[:,:,:2]/xyz[:,:,2:] - uv)) < 1e-4
    masks = [np.asarray(Image.open(p)) for p in [folder/f'segmentations-{f}.png' for f in range(24)]]
    best = {}
    for i,name in enumerate(names):
        if names.count(name) != 1:
            continue
        vis = {}
        for f,m in enumerate(masks):
            y,x = np.where(m.squeeze()==i+1)
            if len(x)<100 or np.min(uv[i,f])<.05 or np.max(uv[i,f])>.95:
                continue
            center = (np.array([x.mean(), y.mean()])+.5)/128
            if np.linalg.norm(center-uv[i,f]) < .075:
                vis[f] = (len(x),center[0])
        for a in vis:
            for b in vis:
                if b-a<8:
                    continue
                dx = float((world[i,b]-world[i,a]) @ basis[a,:,0])
                du = float(uv[i,b,0]-uv[i,a,0])
                im,sc = direction(du,.02),direction(dx,.05)
                mask_du = vis[b][1]-vis[a][1]
                if direction(mask_du,.02)!=im or abs(abs(du)-.02)<.005 or abs(abs(dx)-.05)<.005:
                    continue
                rot = angle(oq[i,a],oq[i,b])
                turn = angle(quat[a],quat[b])
                t = basis[b].T @ (origin[a]-origin[b])
                moving = bool(np.linalg.norm(t)>.15 or turn>3)
                if not moving and (np.linalg.norm(t)>1e-5 or turn>.001):
                    continue
                group = (magnitude(dx),sc,moving,rot>=15)
                quality = np.sqrt(min(vis[a][0],vis[b][0])) + 3*(name in aliases)
                if group in best and best[group][0]>=quality:
                    continue
                R=basis[b].T @ basis[a]
                rec = dict(id=f"movi-{folder.name[0]}-{meta['metadata/video_name'][0]}",
                           target=aliases.get(name,name.replace('_',' ')),scene_frame='fixed_view1_opencv',
                           object=dict(uv=uv[i,[a,b]].tolist(), xyz_camera=xyz[i,[a,b]].tolist()),
                           camera=dict(R_21=R.tolist(),t_21=t.tolist()),gold=dict(image=im,scene=sc),
                           source=dict(scene=meta['metadata/video_name'][0],asset=name,instance=i,frames=[a,b],
                                       shard=meta['url'],record_offset=meta['offset'],record_sha256=meta['record_sha256']),
                           verification=dict(world_dx=dx, source_du=du, mask_du=mask_du,mask_pixels=[vis[a][0],vis[b][0]],
                                             rotation_deg=rot,camera_turn_deg=turn, camera_moving=moving,
                                             focal_widths=focal, source_folder=folder.name))
                best[group]=(quality,rec)
    return best


def build():
    previous = lines(PILOT/'pairs.jsonl') + lines(PILOT/'eval_24/pairs.jsonl')
    excluded = {r['source']['scene'] for r in previous}
    hashes = {v['sha256'] for r in previous for v in r['views']}
    aliases = {**json.loads((READER/'target_names.json').read_text()), **json.loads((READER/'eval_24/target_names.json').read_text())}
    pool = []
    for folder in sorted(CACHE.glob('[de]-???-??')):
        kind,shard,_ = folder.name.split('-')
        if not (1 <= int(shard) <= 2 if kind=='d' else 4 <= int(shard) <= 11):
            continue
        meta = json.loads((folder/'meta.json').read_text())
        if meta['metadata/video_name'][0] in excluded:
            continue
        pool.append((folder,scan(folder,meta,aliases)))
    slots = [(group, 'still' if group=='still' else ('left','right')[j%2], j%4<2, j%8<4)
             for group in BINS for j in range(12)]
    # Global matching: hard magnitude/direction, then camera/rotation coverage, then visibility.
    costs=np.full((48,len(pool)),-1e7)
    choices={}
    for i,slot in enumerate(slots):
        for j,(_,options) in enumerate(pool):
            for key,(quality,rec) in options.items():
                if key[:2]!=slot[:2]:
                    continue
                value=quality+1000*(key[2]==slot[2])+500*(key[3]==slot[3])
                if value>costs[i,j]:
                    costs[i,j]=value
                    choices[i,j]=rec
    rows,cols=linear_sum_assignment(costs,maximize=True)
    assert len(rows)==48 and min(costs[rows,cols])>0
    phrases=json.loads((HERE/'names.json').read_text())
    records=[]
    (FRESH/'images').mkdir(parents=True,exist_ok=True)
    for i,j in zip(rows,cols):
        r=choices[i,j]
        folder=pool[j][0]
        r['target']=phrases.get(r['source']['asset'],r['target'])
        r['views']=[]
        for vi,f in enumerate(r['source']['frames'],1):
            path=FRESH/'images'/f"{r['id']}-{vi}.png"
            data=(folder/f'video-{f}.png').read_bytes()
            h=digest(data)
            assert h not in hashes
            hashes.add(h)
            path.write_bytes(data)
            r['views'].append(dict(image=str(path.relative_to(FRESH)),size=[128,128],sha256=h))
        assert read_geometry(r['object'],r['camera'])==r['gold']
        records.append(r)
    assert len({r['source']['scene'] for r in records})==48
    records.sort(key=lambda r:r['id'])
    content=''.join(json.dumps(r)+'\n' for r in records)
    manifest=FRESH/'pairs.jsonl'
    if (HERE/'freeze.json').exists() and manifest.read_text()!=content:
        raise RuntimeError('Existing freeze differs')
    manifest.write_text(content)
    code=['idea7_ref_frame_reader/eval_24/modal_eval24_transfer.py',
          'idea7_ref_frame_reader/eval_24/eval24_reader.py',
          'idea7_ref_frame_reader/eval_24/config.py',
          *['idea7_ref_frame_grounder/'+n+'.py' for n in ('geometry_utils','modal_movi_grounder','modal_grounder_v2')],
          *['idea7_displacement_audit/'+n for n in ('names.json','prepare.py','infer.py')]]
    seal=dict(manifest=digest(content.encode()),protocol=digest((HERE/'lock.json').read_bytes()),
              code={name:digest((ROOT/name).read_bytes()) for name in code})
    path=HERE/'freeze.json'
    if path.exists():
        assert json.loads(path.read_text())==seal
    else:
        path.write_text(json.dumps(seal,indent=2)+'\n')
    print(len(pool),'eligible scene folders;',len(records),'selected;',digest(content.encode()))


if __name__=='__main__':
    build()
