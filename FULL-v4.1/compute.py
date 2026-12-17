"""One extraction per selected image. Store distances, not pretrained weights."""
from pathlib import Path
import sys,tarfile,hashlib,json,time
import pandas as pd,numpy as np,cv2 as cv
V=Path(__file__).resolve().parent
OLD=V.parent/'FULL-v4'
sys.path.insert(0,str(OLD))
import engine as e
import torch
from calibration import *
SPLIT=OLD/'data/manifests/1cls.csv'
SEEDS=[42,73,101]
DEV=['capsules','pcb1']
CACHE=V/'cache'
cv.setNumThreads(1)

def distances(z,mem):
    m,d=e.match(z,mem)
    # ResNet only, same sampling and feature geometry, independent of calibration.
    cnn=e.normalize(z[...,:384])
    ref=e.normalize(mem['patches'][:,:384])
    x=torch.as_tensor(cnn,device=e.DEVICE)
    y=torch.as_tensor(ref,device=e.DEVICE)
    b=torch.stack([1-(u.flatten(0,1)@y.T).amax(1).reshape(32,32) for u in x])
    return m,d,b.cpu().numpy()

def extract(archive,frame,cat):
    train=frame.query("split=='train'")
    assert train.label.eq('normal').all()
    test=frame.query("split=='test'")
    order=train.image.tolist()
    cal=order[:39]
    ks=[1,3,5,10,20] if cat=='candle' else [5]
    def read(file,flag=1):
        a=archive.extractfile(file).read()
        if flag==1:hashes[file]=hashlib.sha256(a).hexdigest()
        x=cv.imdecode(np.frombuffer(a,np.uint8),flag)
        assert x is not None,file
        return x
    hashes={}
    refs={s:np.random.default_rng(s).permutation(order[39:])[:max(ks)].tolist() for s in SEEDS}
    files=list(dict.fromkeys(sum(refs.values(),[])+cal+test.image.tolist()))
    assert set(files[:-len(test)]).isdisjoint(test.image)
    t=time.perf_counter()
    parts=[]
    # Use identical batches for the calibration and test sets as in v4.
    torch.cuda.reset_peak_memory_stats()
    for group in [files[:-(len(test)+39)],cal,test.image.tolist()]:
        for i in range(0,len(group),4):
            parts.append(e.features([read(f)[:,:,::-1].copy() for f in group[i:i+4]],'448')[0])
    z=np.concatenate(parts)
    del parts
    encode_ms=(time.perf_counter()-t)*1000/len(files)
    assert len(set(hashes.values()))==len(files),cat
    print(cat,len(files),'encode ms',encode_ms,flush=True)
    gt=[]
    for r in test.itertuples():
        mask=read(r.mask,0)>0 if r.mask else np.zeros((224,224),bool)
        assert bool(mask.any())==(r.label=='anomaly')
        gt.append((mask.mean(),cv.resize(mask.astype('uint8'),(224,224),interpolation=cv.INTER_NEAREST)))
    np.savez(CACHE/f'{cat}_truth.npz',area=[g[0] for g in gt],mask=[g[1] for g in gt],paths=test.image.to_numpy(str))
    (CACHE/f'{cat}.json').write_text(json.dumps(dict(cal=cal,refs=refs,hashes=hashes,encode_ms=encode_ms),indent=1))
    query=z[-(len(test)+39):]
    for seed in SEEDS:
        for k in ks:
            dst=CACHE/f'{cat}_{seed}_{k}.npz'
            if dst.exists():continue
            start=time.perf_counter()
            support=z[[files.index(f) for f in refs[seed][:k]]]
            mem=e.bank(support,'448')
            a=distances(query[:39],mem)
            adapt=time.perf_counter()-start
            b=distances(query[39:],mem)
            maps,domain,cnn=[np.concatenate(pair) for pair in zip(a,b)]
            loo=[]
            if k==5:
                for i in range(k):
                    single=e.bank(np.delete(support,i,0),'448')
                    loo.append(distances(support[i:i+1],single))
            extra={key:np.concatenate(v) for key,v in zip(['loo_m','loo_d','loo_c'],zip(*loo))}
            np.savez(dst,m=maps,d=domain,c=cnn,adapt=adapt,encode_ms=encode_ms,
                     mb=sum(v.nbytes for v in mem.values())/2**20,gpu=torch.cuda.max_memory_allocated()/2**20,**extra)
            print(cat,seed,k,flush=True)
    (CACHE/f'{cat}.done').write_text('complete')

if __name__=='__main__':
    split=pd.read_csv(SPLIT,keep_default_na=False)
    assert len(split)==10821 and split.image.is_unique
    groups={'dev':DEV,'audit':['candle'],'holdout':sorted(set(split.object)-set(DEV+['candle']))}
    phase=sys.argv[1]
    if phase=='holdout':
        from score import frozen
        frozen()
    with tarfile.open(OLD/'data/external/VisA.tar') as archive:
        for cat in groups[phase]:
            if not (CACHE/f'{cat}.done').exists():extract(archive,split[split.object==cat],cat)
