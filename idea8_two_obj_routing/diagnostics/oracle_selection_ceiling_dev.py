import sys,pickle,json,io,numpy as np,collections
from PIL import Image
H='/Users/zhengfeili/2026_Fall/11777/11777Project/MMML2026/idea8_two_obj_routing'
sys.path.insert(0,H); sys.path.insert(0,H+'/cohort')
import analyze as A, fit_identity as FI
def grid(path):
    m=Image.open(path).convert('L'); w,h=m.size; s=max(w,h); c=Image.new('L',(s,s),0); c.paste(m,((s-w)//2,(s-h)//2))
    return np.asarray(c.resize((518,518),Image.Resampling.NEAREST))>127
stats=collections.Counter(); best_iou={}
def make_oracle(cohort,items):
    def sel(cands,var,g):
        iid=g['_iid']; it=items[iid]; role=g['_role_q'].pop(0)
        v=it['gt_evidence']['object_view'][role]; gm=grid(f'{H}/{cohort}/images/{iid}/mask_{role}.png')
        best=None
        for c in cands:
            if c['lift'] is None or c['view']!=v: continue
            m=np.unpackbits(c['mask_bits'])[:518*518].reshape(518,518).astype(bool)
            iou=(m&gm).sum()/max(1,(m|gm).sum())
            if best is None or iou>best[0]: best=(iou,c)
        if best is None or best[0]<0.3:
            stats['no_good_candidate']+=1; return None,{'s1':-10,'views':[],'pts':[]}
        stats['good_candidate']+=1; c=best[1]
        return np.asarray(c['lift'][f'rep_{var}'],float),{'s1':c['logodds'],'views':[c['view']],'disagree':None,'pts':[np.asarray(c['lift'][f'pts_{var}'],float)],'iqr':c['lift']['iqr_rel']}
    return sel
tot=collections.Counter()
for run,cohort,splits in FI.DEV_RUNS:
    ev,items,paras=A.load(A.Path(H+'/'+run),cohort)
    A.SELECTOR=make_oracle(cohort,items)
    for iid,g in ev['ground'].items():
        it=items[iid]; ft=ev['router'][iid+'#1']['parsed']['frame_type']
        g['_iid']=iid; g['_role_q']=['A','B']+(['C'] if ft in ('cardinal','observer') else [])
    for sp in splits:
        for r in A.build_rows(ev,items,paras,sp,'dp'):
            if r['stratum']=='cross': tot['n']+=1; tot['ok']+=int(r['pred']['letter']==r['gold'])
print('oracle-selection (best-IoU candidate in GT view) dev cross:',tot['ok'],'/',tot['n']); print(dict(stats))
