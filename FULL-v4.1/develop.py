"""Run once on the two development categories, before any holdout processing."""
from score import *
from calibration import *
from sklearn.metrics import roc_auc_score
import pandas as pd
if LOCK.exists():raise SystemExit('Already frozen')
rows=[]
masks=[]
for cat in DEV:
    gt=truth(cat)
    y=gt['area']>0
    for seed in SEEDS:
        b=data(cat,seed)
        for key,s in aggregate(b['m'],b['d'],b['c']).items():
            auc=roc_auc_score(y,s[39:])
            for name,t in rules(s[:39]).items():
                rows.append(dict(category=cat,seed=seed,score=key,rule=name,cut=t,auc=auc,**binary_metrics(y,s[39:]>t)))
        t=np.quantile(b['m'][:39],.995)
        for kind in ['fixed','relative','guide','hysteresis']:
            tp=union=0
            for z,path,g in zip(b['m'][39:],gt['paths'],gt['mask']):
                _,q=segment(z,t,kind,gray(path) if kind=='guide' else None)
                tp+=np.sum(g&q)
                union+=np.sum(g|q)
            masks.append(dict(category=cat,seed=seed,kind=kind,iou=tp/union))
table=pd.DataFrame(rows)
table.to_csv(M/'development.csv',index=False)
loc=pd.DataFrame(masks)
loc.to_csv(M/'development_masks.csv',index=False)
ranking=table.query("rule=='balanced'").groupby('score').auc.mean()
key=ranking.idxmax()
stats=table[table.score==key].groupby('rule')[['recall','fpr']].mean()
stats=stats.drop(['strict','balanced','sensitive','alpha15'])
ok=stats[stats.fpr<=.05]
control=ok.recall.idxmax() if len(ok) else stats.fpr.idxmin()
kind=loc.groupby('kind').iou.mean().idxmax()
print(ranking.sort_values(),stats,loc.groupby('kind').iou.mean(),key,control,kind)
with LOCK.open('x') as f:
    json.dump(dict(score=key,mask=kind,control=control,dev=DEV,seeds=SEEDS,sha=signatures()),f,indent=2)
