"""Thresholds use only the supplied normal calibration vector."""
import numpy as np
MODES={'strict':.025,'balanced':.05,'sensitive':.10}

def pvalue(cal,s):
    x=np.sort(np.asarray(cal,dtype=float))
    if not len(x) or not np.isfinite(x).all() or not np.isfinite(s).all():
        raise ValueError('Invalid calibration or score')
    return (1+len(x)-np.searchsorted(x,s,side='left'))/(len(x)+1)

def cutoff(cal,alpha):
    # s > threshold, equivalent to p(s) <= alpha even with ties.
    k=int(np.floor((len(cal)+1)*alpha+1e-12))
    return float(np.sort(cal)[-k]) if k else np.inf

def rules(cal):
    x=np.asarray(cal,dtype=float)
    median=np.median(x)
    q1,q3=np.quantile(x,[.25,.75])
    out={f'q{q:g}':np.quantile(x,q) for q in [.90,.925,.95,.975,.99]}
    for k in [1.5,2,2.5,3]:
        out[f'mean{k}']=x.mean()+k*x.std(ddof=1)
        out[f'mad{k}']=median+k*1.4826*np.median(abs(x-median))
    for k in [.5,1,1.5]:out[f'iqr{k}']=q3+k*(q3-q1)
    for name,a in {**MODES,'alpha15':.15}.items():out[name]=cutoff(x,a)
    return out

def binary_metrics(y,pred):
    y=np.asarray(y,bool)
    pred=np.asarray(pred,bool)
    tn,fp,fn,tp=np.bincount(y.astype(int)*2+pred,minlength=4)
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,recall=tp/max(1,tp+fn),fpr=fp/max(1,fp+tn),f1=2*tp/max(1,2*tp+fp+fn))
