import sys,pickle,json,numpy as np
H='/Users/zhengfeili/2026_Fall/11777/11777Project/MMML2026/idea8_two_obj_routing'
sys.path.insert(0,H); sys.path.insert(0,H+'/cohort')
import analyze as A, identity as ID, fit_identity as FI
V=pickle.load(open(H+'/'+FI.VGGT_DEV+'/evidence.pkl','rb'))['vggt']
def refuted(c,good,geo,d_rel,occ):
    X=np.asarray(c['lift']['rep_dp']); other=2 if c['view']==1 else 1
    mates=[m for m in good if m['view']==other and np.linalg.norm(np.asarray(m['lift']['rep_dp'])-X)<=d_rel*np.linalg.norm(X)]
    return (not mates) and ID.other_view_status(X,other,geo,occ)=='visible'
def make_veto(d_rel,occ):
    def sel(cands,var,g):
        geo=g['vggt']
        good=[c for c in cands if c['lift'] is not None and c['logodds']>=-2]
        keep=[c for c in cands if c['lift'] is not None and not (c in good and refuted(c,good,geo,d_rel,occ))]
        pos,info=A.select_object(keep if keep else cands,var)
        # consistency of what was selected
        info['consistent']= bool(keep) and all(not refuted(c,good,geo,d_rel,occ) for c in keep if c['view'] in info['views'])
        return pos,info
    return sel
for d in FI.D_GRID:
  for o in FI.OCC_GRID:
    A.SELECTOR=make_veto(d,o); rows=[]
    for run,cohort,splits in FI.DEV_RUNS:
      ev,items,paras=A.load(A.Path(H+'/'+run),cohort)
      for iid,g in ev['ground'].items(): g.setdefault('vggt',V[iid])
      for sp in splits: rows+=A.build_rows(ev,items,paras,sp,'dp')
    cr=[r for r in rows if r['stratum']=='cross']
    ok=lambda r:r['pred']['letter']==r['gold']
    print(f'veto d={d} occ={o}: cross {sum(map(ok,cr))}/{len(cr)} all {sum(map(ok,rows))}/{len(rows)}')
A.SELECTOR=A.select_object
print('--- gate value on dev (fusion selection; consistency flag from veto selector) ---')
import itertools
def sel_flag(d,o):
    base=make_veto(d,o)
    def s(c,v,g):
        pos,info=A.select_object(c,v)  # unchanged pre-registered selection
        good=[x for x in c if x['lift'] is not None and x['logodds']>=-2]
        info['consistent']=all(not refuted(x,good,g['vggt'],d,o) for x in c if x['lift'] is not None and x['view'] in info['views'] and x['logodds']>=0) if pos is not None else False
        return pos,info
    return s
A.SELECTOR=sel_flag(0.15,0.10)
flags=[]
orig_ir=A.item_readout
def ir(it,g,parsed,variant,arm,rng):
    out=orig_ir(it,g,parsed,variant,arm,rng)
    return out
rows=[]
for run,cohort,splits in FI.DEV_RUNS:
    ev,items,paras=A.load(A.Path(H+'/'+run),cohort)
    for iid,g in ev['ground'].items():
        g.setdefault('vggt',V[iid])
        # recompute consistency per item directly
        it=items[iid]; parsed=ev['router'][iid+'#1']['parsed']
        roles=['A','B']+(['C'] if parsed['frame_type'] in ('cardinal','observer') else [])
        cons=True
        for r in roles:
            pos,info=A.SELECTOR(g['cands'].get(r,[]),'dp',g)
            cons &= bool(info.get('consistent',False))
        g['_cons']=cons
    for sp in splits:
        for r in A.build_rows(ev,items,paras,sp,'dp'):
            r['cons']=ev['ground'][r['id']]['_cons']; rows.append(r)
ok=lambda r:r['pred']['letter']==r['gold']
routed=[r for r in rows if r['pred']['abstain'] is None]
for name,f in (('stability gate (locked)',lambda r:A.accept(r,0.8,-2.0)),('consistency only',lambda r:r['pred']['abstain'] is None and r['cons']),('stability AND consistency',lambda r:A.accept(r,0.8,-2.0) and r['cons'])):
    a=[r for r in rows if f(r)]; rj=[r for r in rows if not f(r)]
    print(f'{name:28s} coverage {len(a)}/{len(rows)} accepted acc {sum(map(ok,a))}/{len(a)} = {sum(map(ok,a))/max(1,len(a)):.2f} | rejected grounded acc {sum(map(ok,rj))}/{len(rj)}')
