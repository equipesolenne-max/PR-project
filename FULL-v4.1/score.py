"""All candidate image scores are per-image functions, independent of calibration."""
import cv2 as cv,numpy as np,json,hashlib,tarfile
from pathlib import Path
from functools import lru_cache
V=Path(__file__).resolve().parent
OLD=V.parent/'FULL-v4'
R=V/'results'
M=R/'metrics'
P=R/'predictions'
CACHE=V/'cache'
DEV=['capsules','pcb1']
SEEDS=[42,73,101]
LOCK=V/'configs/frozen.json'
SOURCES=[V/p for p in ['compute.py','calibration.py','score.py','develop.py','configs/plan.md']]+[OLD/'engine.py',OLD/'data/manifests/1cls.csv']
def signatures():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES}
def frozen():
    cfg=json.loads(LOCK.read_text())
    if cfg['sha']!=signatures():raise ValueError('Frozen source mismatch')
    return cfg

def top(m,k):
    a=m.reshape(len(m),-1)
    return np.partition(a,-k)[:,-k:].mean(1)

def connected(a):
    # Largest integrated excess over a within-image background.
    b=np.maximum(0,a-np.quantile(a,.90))
    n,labels=cv.connectedComponents(np.uint8(b>0))
    return np.bincount(labels.ravel(),weights=b.ravel(),minlength=n).max()

def aggregate(m,d,c):
    local=top(m,20)
    maximum=top(m,1)
    cnn=top(c,20)
    smooth=np.stack([cv.blur(a,(3,3)) for a in m])
    texture=top(np.maximum(0,m-smooth),5)
    result=dict(v4=local,maximum=maximum,mean=m.mean((1,2)),top5=top(m,5),
                q99=np.quantile(m,.99,axis=(1,2)),global_distance=d,structure=cnn,
                texture=texture,component=np.array([connected(a) for a in m]),
                multiscale=(maximum+top(smooth,3)+local)/3,
                fusion=np.median(np.stack([local,cnn,maximum,texture+d]),axis=0),
                patchcore_like=top(c,1))
    hi=np.stack([cv.resize(a,(224,224)) for a in m])
    for percent in [.01,.05,.1,.5,1]:
        result[f'pixel{percent}']=top(hi,round(224*224*percent/100))
    return result

@lru_cache(1)
def archive():
    return tarfile.open(OLD/'data/external/VisA.tar')
@lru_cache(220)
def gray(path):
    buf=archive().extractfile(str(path)).read()
    return cv.resize(cv.imdecode(np.frombuffer(buf,np.uint8),0),(224,224))

def guide(x,z):
    g=x.astype('f')/255
    def mean(a):return cv.blur(a,(13,13))
    mu=mean(g)
    a=(mean(g*z)-mu*mean(z))/(np.maximum(0,mean(g*g)-mu**2)+.0016)
    return .75*(mean(a)*g+mean(mean(z)-a*mu))+.25*z

def segment(z,t,kind,x=None):
    a=cv.resize(z,(224,224))
    if kind=='guide':a=guide(x,a)
    if kind=='relative':t=max(t,.65*a.max())
    mask=a>t
    if kind=='hysteresis':
        _,labels=cv.connectedComponents(np.uint8(a>.75*t))
        mask=np.isin(labels,np.unique(labels[mask])) & (labels>0)
    return a,mask

def data(cat,seed,k=5):
    with np.load(CACHE/f'{cat}_{seed}_{k}.npz') as f:return dict(f)
def truth(cat):
    with np.load(CACHE/f'{cat}_truth.npz') as f:return dict(f)
