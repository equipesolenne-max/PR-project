"""Product profiles contain frozen support and ordinary normal calibration scores."""
from compute import e,OLD,V
from score import frozen,segment
from calibration import *
from pathlib import Path
import time
def profile(ref,cal):
    if not ref or not cal:raise ValueError('Références et calibration requises')
    ids=[e.identity(x) for x in ref+cal]
    if len(set(ids))!=len(ids):raise ValueError('Doublon détecté entre images normales')
    mem=e.bank(e.chunks(ref,'448'),'448')
    m,d=e.match(e.chunks(cal,'448'),mem)
    return dict(**mem,cal=e.scores(m),domain=d,pixel=float(np.quantile(m,.995)),ids=ids)

def load_profile(path):
    with np.load(path,allow_pickle=False) as data:
        return {k:data[k].item() if data[k].ndim==0 else data[k] for k in data.files}

def save_profile(p,path):
    with path.open('xb') as f:np.savez(f,**p)

def infer41(p,x,mode):
    cfg=frozen()
    if cfg['score']!='v4':raise ValueError('Profil incompatible')
    if e.identity(x) in p['ids']:raise ValueError('Image déjà utilisée dans le profil')
    m,d=e.match(e.features([x],'448')[0],p)
    d=float(d[0])
    limit=cutoff(p['domain'],.025)
    s=float(e.scores(m)[0])
    t=cutoff(p['cal'],MODES[mode])
    prob=float(pvalue(p['cal'],s))
    if not np.isfinite(t):decision='Calibration insuffisante'
    elif d>limit:decision='Produit inconnu ou défaut étendu'
    elif abs(s-t)<=.05*t:decision='Incertain'
    else:decision='Anomalie' if s>t else 'Normal'
    raw,mask=segment(m[0],p['pixel'],'fixed')
    field,q=segment(m[0],p['pixel'],cfg['mask'],e.cv.cvtColor(e.cv.resize(x,(224,224)),e.cv.COLOR_RGB2GRAY))
    return dict(score=s,cut=t,p=prob,domain=d,limit=limit,decision=decision,
                v4=(s,cutoff(p['cal'],.05),raw,mask),v41=(s,t,field,q))

