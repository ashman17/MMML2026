"""Recompute labels, paired comparisons and matched-scale factorials from the frozen evidence."""
import csv
import json
import sys
from collections import Counter
from itertools import combinations

import numpy as np
from prepare import HERE, ROOT, PILOT, READER, FRESH, VARIANTS, lines, magnitude, digest
sys.path.insert(0,str(READER/'eval_24'))
import eval24_reader as reader
from idea7_ref_frame_grounder.geometry_utils import rotation_angle_deg, scale_evidence

OLD=READER/'eval_24/results'
OUT=HERE/'results'
ORDER=['left','right','still']
protocol=json.loads((HERE/'lock.json').read_text())
zero=protocol['recorded_zero_abs_tolerance']


def csvout(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def displacement(obj,cam):
    a,b=reader.fixed_x(obj,cam)
    return b-a


def keyed(records):
    indexed={r['id']:r for r in records}
    assert len(indexed)==len(records)
    return indexed


def audit(cohort,golds,preds,depth):
    rows=[]
    for key in VARIANTS:
        assert set(preds[key])==set(keyed(golds))
    for g in golds:
        rid=g['id']
        D=depth[rid]
        assert D['record_sha256']==g['source']['record_sha256']
        go,gc=g['object'],g['camera']
        gold=reader.read_geometry(go,gc)
        assert gold=={f:g['gold'][f] for f in gold}
        dx=displacement(go,gc)
        assert abs(dx-g['verification']['world_dx'])<1e-6
        for arm in [*VARIANTS,'candidate','verified']:
            base='v2' if arm=='candidate' else arm
            p=g if arm=='verified' else preds[base][rid]
            o,c=p['object'],p['camera']
            pred=reader.read_geometry(o,c)
            px=displacement(o,c)
            pu=o['uv'][1][0]-o['uv'][0][0]
            eps=protocol['candidate']['scene_eps'] if arm=='candidate' else protocol['baseline_scene_eps']
            pred['scene']=reader.direction(px,eps)
            sign='zero' if abs(px)<zero else ('same' if dx*px>0 else 'opposite')
            moving=gold['scene']!='still'
            state=('verified_still' if not moving else 'near_zero' if sign=='zero' else 'wrong_sign' if sign=='opposite'
                   else 'correct_sign_subthreshold' if pred['scene']=='still' else 'correct_sign_moving')
            s=1 if arm=='verified' else D['scale']
            so,sc=scale_evidence(o,c,s)
            ox=displacement(so,sc)
            assert abs(ox-px*s)<1e-8
            oc=displacement(so,gc)
            op=displacement(go,sc)
            turn=rotation_angle_deg(np.array(gc['R_21']))
            trans=float(np.linalg.norm(gc['t_21']))
            lift=p.get('diagnostics',{}).get('lift_source','unrecorded')
            if cohort=='pilot' and arm!='verified':
                if base=='no_flow': lift='silhouette (arm definition)'
                elif o['xyz_camera']!=preds['no_flow'][rid]['object']['xyz_camera'] and base in ('v2','v2b'):
                    lift='flow (differs from no-flow endpoints)'
                elif base=='v2b' and o!=preds['v2'][rid]['object']:
                    lift='silhouette (gate changed endpoints)'
            if arm=='verified': lift='simulator center'
            rows.append(dict(cohort=cohort,arm=arm,id=rid,target=g['target'],band=magnitude(dx),
                             camera='moving' if trans>.15 or turn>3 else 'static',rotation='>=15 deg' if D['rotation_deg']>=15 else '<15 deg',
                             camera_shift=trans,camera_turn_deg=turn,object_rotation_deg=D['rotation_deg'],
                             lift=lift,pose_error_deg=rotation_angle_deg(np.asarray(c['R_21']),np.asarray(gc['R_21'])),
                             max_uv_error=max(np.linalg.norm(np.array(o['uv'])-go['uv'],axis=1)),gold_image=gold['image'],
                             pred_image=pred['image'],gold_scene=gold['scene'],pred_scene=pred['scene'],
                             pair_ok=gold==pred,scene_ok=gold['scene']==pred['scene'],image_ok=gold['image']==pred['image'],
                             false_still=moving and pred['scene']=='still',sign=sign,motion_class=state,
                             gold_du=go['uv'][1][0]-go['uv'][0][0],pred_du=pu,gold_dx=dx,pred_dx=px,
                             pred_margin=abs(px)-eps,gold_margin=abs(dx)-.05,oracle_scale=s,aligned_dx=ox,
                             aligned_scene=reader.direction(ox,.05),true_pose_dx=oc,true_pose_scene=reader.direction(oc,.05),
                             true_center_dx=op,true_center_scene=reader.direction(op,.05)))
    return rows


def counts(rows):
    n=len(rows)
    ct=Counter((r['gold_scene'],r['pred_scene']) for r in rows)
    tp=ct['still','still']
    return dict(n=n,pair=sum(r['pair_ok'] for r in rows),image=sum(r['image_ok'] for r in rows),
                scene=sum(r['scene_ok'] for r in rows),true_still=sum(r['gold_scene']=='still' for r in rows),
                called_still=sum(r['pred_scene']=='still' for r in rows),still_tp=tp,
                moving=sum(r['gold_scene']!='still' for r in rows),false_still=sum(r['false_still'] for r in rows),
                confusion=[[ct[a,b] for b in ORDER] for a in ORDER],motion_counts=dict(Counter(r['motion_class'] for r in rows)))


def compare(a,b):
    assert list(keyed(a))==list(keyed(b))
    def ids(condition):
        return [x['id'] for x,y in zip(a,b) if condition(x,y)]
    return dict(wins=ids(lambda x,y: y['pair_ok'] and not x['pair_ok']),
                losses=ids(lambda x,y: x['pair_ok'] and not y['pair_ok']),
                false_still_to_correct=ids(lambda x,y: x['false_still'] and y['scene_ok']),
                false_still_to_wrong=ids(lambda x,y: x['false_still'] and not y['false_still'] and not y['scene_ok']),
                newly_false_still=ids(lambda x,y: y['false_still'] and not x['false_still']),
                still_to_motion=ids(lambda x,y: x['gold_scene']=='still' and x['scene_ok'] and not y['scene_ok']))


def main():
    OUT.mkdir(exist_ok=True)
    depth=keyed(lines(HERE/'oracle_depth.jsonl'))
    previous=lines(PILOT/'eval_24/pairs.jsonl')
    fresh=lines(FRESH/'pairs.jsonl')
    assert len(depth)==72
    prior={name:keyed(lines(OLD/f'eval24_{long}.jsonl')) for name,long in VARIANTS.items()}
    batches=[json.loads(p.read_text()) for p in sorted((HERE/'predictions').glob('batch-*.json'))]
    assert len(batches)==2 and all(b['manifest']==digest((FRESH/'pairs.jsonl').read_bytes()) for b in batches)
    new={name:keyed([r for b in batches for r in b['variants'][name]]) for name in VARIANTS}
    rows=audit('pilot',previous,prior,depth)+audit('fresh',fresh,new,depth)
    csvout('per_pair.csv',rows)
    csvout('pilot_failures.csv',[r for r in rows if r['cohort']=='pilot' and r['arm'] in ('v2','v2b') and not r['pair_ok']])
    qwen=json.loads((OLD/'transfer_reader_predictions.json').read_text())
    summary={}
    comparisons={}
    strata=[]
    for cohort in ('pilot','fresh'):
        arms={arm:[r for r in rows if r['cohort']==cohort and r['arm']==arm] for arm in [*VARIANTS,'candidate','verified']}
        summary[cohort]={k:counts(rr) for k,rr in arms.items()}
        comparisons[cohort]={f'{a}_to_{b}':compare(arms[a],arms[b]) for a,b in combinations(arms,2)}
        for arm,rr in arms.items():
            if cohort=='pilot' and arm in ('v2','v2b','verified'):
                name='ver' if arm=='verified' else 'pred_'+arm
                qq=[r for r in qwen if r['arm']==name+'__cond4_routed_clamped']
                assert len(qq)==48 and len({(q['id'],q['frame']) for q in qq})==48
                assert all(q['answer'].strip().lower()==keyed(rr)[q['id']]['pred_'+q['frame']] for q in qq)
            for field in ('band','camera','rotation','gold_scene','lift_type'):
                groups={}
                for r in rr:
                    key=(r['lift'].split('(')[0].strip() if field=='lift_type' else r[field])
                    groups.setdefault(key,[]).append(r)
                for key,sub in groups.items():
                    c=counts(sub)
                    strata.append(dict(cohort=cohort,arm=arm,field=field,level=key,**{k:v for k,v in c.items() if k not in ('confusion','motion_counts')},
                                       **{k:c['motion_counts'].get(k,0) for k in ('correct_sign_moving','correct_sign_subthreshold','wrong_sign','near_zero')}))
    for k,n in zip(VARIANTS,[17,18,13,17]):
        assert summary['pilot'][k]['pair']==n
    oracle_stats=[]
    for cohort in ('pilot','fresh'):
        for arm in VARIANTS:
            subset=[r for r in rows if r['cohort']==cohort and r['arm']==arm]
            partitions={'all':subset,'moving':[r for r in subset if r['gold_scene']!='still'],
                        'deployed_false_still':[r for r in subset if r['false_still']]}
            for group,sub in partitions.items():
                moving=[r for r in sub if r['gold_scene']!='still']
                ratios=[abs(r['aligned_dx']/r['gold_dx']) for r in moving]
                oracle_stats.append(dict(cohort=cohort,arm=arm,group=group,n=len(sub),
                    aligned_scene_correct=sum(r['aligned_scene']==r['gold_scene'] for r in sub),
                    true_pose_scene_correct=sum(r['true_pose_scene']==r['gold_scene'] for r in sub),
                    true_center_scene_correct=sum(r['true_center_scene']==r['gold_scene'] for r in sub),
                    verified_both_correct=len(sub),moving=len(moving),
                    smaller_aligned_magnitude=sum(v<1 for v in ratios),
                    median_moving_absolute_ratio=np.median(ratios) if ratios else None))
    csvout('oracle_summary.csv',oracle_stats)
    csvout('strata.csv',strata)
    summary['worker_seconds']=[b['worker_seconds'] for b in batches]
    summary['modal_app']=[b['app_id'] for b in batches]
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (OUT/'paired_changes.json').write_text(json.dumps(comparisons,indent=2)+'\n')
    plot(rows)


def plot(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,8),gridspec_kw={'width_ratios':[1.1,1]},layout='constrained')
    for i,group in enumerate(('pilot','fresh')):
        rr=[r for r in rows if r['cohort']==group and r['arm']=='v2']
        lim=max(max(abs(r['gold_dx']),abs(r['aligned_dx'])) for r in rr)*1.05
        for ax,L,title in zip(axes[i],(lim,.55),('Full range','Near the still threshold')):
            ax.axhspan(-.05,.05,color='#26769b',alpha=.10)
            ax.axvspan(-.05,.05,color='#666666',alpha=.08)
            ax.plot([-L,L],[-L,L],color='#777777',lw=.7,ls='--')
            for v in (-.05,.05):
                ax.axhline(v,color='#26769b',lw=.65)
                ax.axvline(v,color='#666666',lw=.65)
            for fs,color,label in [(False,'#346287','Other pairs'),(True,'#c54d27','Deployed false-still')]:
                sub=[r for r in rr if r['false_still']==fs]
                ax.scatter([r['gold_dx'] for r in sub],[r['aligned_dx'] for r in sub],s=32,color=color,edgecolors='white',linewidths=.4,label=label,zorder=4)
            ax.set(xlim=(-L,L),ylim=(-L,L),aspect='equal',title=title,xlabel='Simulator center Δx (scene units)')
        axes[i,0].set_ylabel(f'{group.capitalize()} (n={len(rr)})\nScale-aligned grounder Δx (scene units)')
    axes[0,0].legend(loc='upper left',fontsize=8)
    fig.suptitle('Horizontal displacement after offline view-1 depth alignment')
    fig.savefig(OUT/'displacement.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    main()
