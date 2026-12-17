"""Evaluate only frozen methods. A file per category allows restart."""
from score import *
from calibration import *
import sys,pandas as pd
sys.path.append(str(OLD))
from metrics import Pixels
from sklearn.metrics import roc_auc_score,average_precision_score

cfg=frozen()
BINS=['normal','<=0.1%','0.1-1%','1-5%','>5%']
def role(cat):
    return 'prior' if cat=='candle' else 'dev' if cat in DEV else 'independent'

def assess(cat):
    print(cat,flush=True)
    g=truth(cat)
    y=g['area']>0
    groups=np.array(BINS)[np.searchsorted([0,.001,.01,.05],g['area'])]
    rows=[]
    sizes=[]
    pixels=[]
    preds=[]
    for seed in SEEDS:
        b=data(cat,seed)
        m=b['m']
        d=b['d']
        scores=aggregate(m,d,b['c'])
        s=scores[cfg['score']]
        cal,s=s[:39],s[39:]
        prob=pvalue(cal,s)
        tpx=np.quantile(m[:39],.995)
        dom=cutoff(d[:39],.025)
        reject=d[39:]>dom
        info=dict(category=cat,role=role(cat),seed=seed)
        detail=pd.DataFrame(dict(path=g['paths'],y=y.astype(int),area=g['area'],size=groups,score=s,p=prob,domain=d[39:],limit=dom,rejected=reject,**info))
        for kind in ['fixed',cfg['mask']]:
            pix=Pixels()
            detail_rows=[]
            for a,path,mask in zip(m[39:],g['paths'],g['mask']):
                field,q=segment(a,tpx,kind,gray(path) if kind=='guide' else None)
                pix.add(mask,field,q)
                detail_rows.append([int((q&mask).sum()),int(q.sum()),int(mask.sum())])
            detail[[kind+'_'+col for col in ['tp','pos','gt']]]=np.array(detail_rows)
            pixels.append(dict(**info,method=kind,threshold=tpx,**pix.result()))
        for name in [*MODES,cfg['control'],'patchcore_like']:
            z=scores['patchcore_like'] if name=='patchcore_like' else scores['v4']
            cut=rules(z[:39])['balanced' if name=='patchcore_like' else name]
            z=z[39:]
            alarm=z>cut
            if name in MODES:assert np.array_equal(alarm,prob<=MODES[name])
            uncertain=(abs(z-cut)<=.05*cut)&~reject
            accepted=~(reject|uncertain)
            detail[name]=alarm.astype(int)
            detail[name+'_accepted']=accepted.astype(int)
            detail[name+'_cut']=cut
            ac=binary_metrics(y[accepted],alarm[accepted])
            selected=y[accepted]
            rows.append(dict(**info,mode=name,cut=cut,auc=roc_auc_score(y,z),ap=average_precision_score(y,z),
                **binary_metrics(y,alarm),coverage=accepted.mean(),uncertain=uncertain.mean(),
                reject_normal=reject[~y].mean(),reject_defect=reject[y].mean(),reject=reject.mean(),
                risk=(alarm[accepted]!=selected).mean() if accepted.any() else np.nan,
                accepted_auc=roc_auc_score(selected,z[accepted]) if len(np.unique(selected))==2 else np.nan,
                accepted_recall=ac['recall'] if selected.any() else np.nan,
                accepted_fpr=ac['fpr'] if (~selected).any() else np.nan,
                auto_recall=(alarm&accepted)[y].mean(),correct_auto=((alarm==y)&accepted).mean()))
            for size in BINS[1:]:
                idx=groups==size
                if not idx.any():continue
                result=dict(**info,mode=name,size=size,n=idx.sum(),recall=alarm[idx].mean(),coverage=accepted[idx].mean())
                for kind in ['fixed',cfg['mask']]:
                    tp,po,gt=[detail.loc[idx,kind+'_'+k].sum() for k in ['tp','pos','gt']]
                    result[kind+'_iou']=tp/max(1,po+gt-tp)
                    result[kind+'_dice']=2*tp/max(1,po+gt)
                sizes.append(result)
        preds.append(detail)
    pd.concat(preds).to_csv(P/f'{cat}.csv',index=False)
    for label,table in [('masks',pixels),('sizes',sizes),('image',rows)]:
        pd.DataFrame(table).to_csv(CACHE/f'{cat}_{label}.csv',index=False)

if __name__=='__main__':
    cats=pd.read_csv(OLD/'data/manifests/1cls.csv').object.unique()
    for cat in cats:
        if (CACHE/f'{cat}.done').exists() and not (CACHE/f'{cat}_image.csv').exists():assess(cat)
    for label in ['image','masks','sizes']:
        files=sorted(CACHE.glob(f'*_{label}.csv'))
        pd.concat(map(pd.read_csv,files)).to_csv(M/f'{label}.csv',index=False)
    print('categories:',len(files))
