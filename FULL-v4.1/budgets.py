from score import *
from calibration import *
import pandas as pd
from sklearn.metrics import roc_auc_score

rows=[]
parity=[]
rng=np.random.default_rng(117)
y=truth('candle')['area']>0
for seed in SEEDS:
    for k in [1,3,5,10,20]:
        b=data('candle',seed,k)
        s=top(b['m'],20)
        archived=pd.read_csv(OLD/f'results/predictions/C{k}_{seed}.csv')
        delta=abs(archived.score-s[39:])
        parity.append(dict(seed=seed,refs=k,max_gap=delta.max(),mean_gap=delta.mean()))
        assert np.array_equal(archived.pred,s[39:]>cutoff(s[:39],.05))
        if k==5:
            cal_data=pd.read_csv(V/'audit/normals.csv').query("seed==@seed and kind=='cal'")
            assert np.allclose(cal_data.score,s[:39],atol=.0001)
        sizes=[5,10,20,39] if k==5 else [39]
        for n in sizes:
            for i in range(100 if n<39 else 1):
                cal=rng.choice(s[:39],n,replace=False) if n<39 else s[:39]
                for mode,a in MODES.items():
                    t=cutoff(cal,a)
                    rows.append(dict(seed=seed,refs=k,n=n,total=n+k,draw=i,mode=mode,cut=t,feasible=np.isfinite(t),
                        auc=roc_auc_score(y,s[39:]),bank_mb=float(b['mb']),gpu_mb=float(b['gpu']),
                        adapt_est_ms=(n+k)*float(b['encode_ms'])+float(b['adapt'])*1000,
                        **binary_metrics(y,s[39:]>t)))
        if k==5:
            loo=top(b['loo_m'],20)
            t=np.quantile(loo,.95)
            rows.append(dict(seed=seed,refs=k,n=0,total=k,draw=0,mode='loo_q95',cut=t,feasible=True,
                             auc=roc_auc_score(y,s[39:]),bank_mb=float(b['mb']),**binary_metrics(y,s[39:]>t)))
pd.DataFrame(parity).to_csv(M/'parity.csv',index=False)
d=pd.DataFrame(rows)
d.to_csv(M/'budgets_raw.csv',index=False)
d['cut']=d.cut.replace(np.inf,np.nan)
table=d.groupby(['refs','n','total','mode']).agg(auc=('auc','mean'),recall=('recall','mean'),fpr=('fpr','mean'),cut=('cut','mean'),sd=('cut','std'),bank_mb=('bank_mb','mean'),adapt_est_ms=('adapt_est_ms','mean'),gpu_mb=('gpu_mb','mean'))
table.to_csv(M/'budgets.csv')
print(table[['recall','fpr','sd']].round(3))

