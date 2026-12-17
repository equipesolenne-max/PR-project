"""Frozen visual encoders, normal patch memory and independent calibration."""
from legacy import V,cv,np,torch,DEVICE,visual
from time import perf_counter
import hashlib
from sklearn.cluster import MiniBatchKMeans

def identity(x):
    return hashlib.sha256(x.tobytes()).hexdigest()

def box(x):
    g=cv.cvtColor(x,cv.COLOR_RGB2GRAY)
    border=np.r_[g[0],g[-1],g[:,0],g[:,-1]]
    d=cv.absdiff(g,np.full_like(g,np.median(border)))
    m=cv.threshold(d,0,255,cv.THRESH_OTSU)[1]
    m=cv.morphologyEx(m,cv.MORPH_CLOSE,np.ones((9,9),'uint8'))
    contours=cv.findContours(m,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    h,w=g.shape
    if contours:
        a,b,c,e=cv.boundingRect(max(contours,key=cv.contourArea))
        if c*e>.2*h*w:
            pad=int(.1*max(h,w))
            return max(0,a-pad),max(0,b-pad),min(w,a+c+pad),min(h,b+e+pad)
    return 0,0,w,h

def prepare(x,mode,n):
    h,w=x.shape[:2]
    a,b,c,d=0,0,w,h
    if mode=='roi':
        a,b,c,d=box(x)
        x=x[b:d,a:c]
    if mode=='letter':
        r=n/max(h,w)
        u,v=max(1,round(w*r)),max(1,round(h*r))
        i,j=(n-u)//2,(n-v)//2
        x=cv.copyMakeBorder(cv.resize(x,(u,v)),j,n-v-j,i,n-u-i,cv.BORDER_REPLICATE)
        return x,(i/n,j/n,(i+u)/n,(j+v)/n,0,0,1,1)
    x=cv.resize(x,(n,n))
    if mode=='gamma':
        x=np.uint8(255*(x/255.)**.85)
    if mode=='clahe':
        lab=cv.cvtColor(x,cv.COLOR_RGB2LAB)
        lab[:,:,0]=cv.createCLAHE(2.).apply(lab[:,:,0])
        x=cv.cvtColor(lab,cv.COLOR_LAB2RGB)
    if mode=='balance':
        mu=x.mean((0,1))
        x=np.clip(x*mu.mean()/np.maximum(mu,1),0,255).astype('uint8')
    if mode=='light':
        smooth=cv.GaussianBlur(x,(0,0),15)
        x=cv.addWeighted(x,1,smooth,-.6,76)
    return x,(0,0,1,1,a/w,b/h,c/w,d/h)

def restore(field,geo,n=224):
    i,j,k,l,a,b,c,d=np.rint(np.array(geo)*n).astype(int)
    out=np.zeros((n,n),'f')
    out[b:d,a:c]=cv.resize(cv.resize(field,(n,n))[j:l,i:k],(c-a,d-b))
    return out

def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)

def features(images,mode):
    scales=[224,448] if mode=='multi' else [int(mode) if mode.isdigit() else 224]
    blocks=[]
    grid=max(scales)//14
    for n in scales:
        pairs=[prepare(x,mode,n) for x in images]
        batch=np.stack([p[0] for p in pairs])
        for net,layers in [('resnet18',[2,3]),('dinov2_vits14',[8,11])]:
            z=visual.deep(batch,net,grid,layers)
            blocks.append(normalize(z))
    return normalize(np.concatenate(blocks,-1)),[p[1] for p in pairs]

def augment(x):
    return cv.convertScaleAbs(cv.GaussianBlur(x,(3,3),.7),alpha=.88,beta=7)

def bank(z,mode):
    patches=z.reshape(-1,z.shape[-1])
    if mode in ('random','kmeans','coreset') and len(patches)>512:
        if mode=='random':
            patches=patches[np.random.default_rng(42).choice(len(patches),512,False)]
        elif mode=='kmeans':
            from threadpoolctl import threadpool_limits
            with threadpool_limits(1):
                patches=normalize(MiniBatchKMeans(512,random_state=42,max_iter=10,n_init=1).fit(patches).cluster_centers_)
        else:
            x=torch.tensor(patches,device=DEVICE)
            closest=torch.full((len(x),),-2.,device=DEVICE)
            idx=[0]
            for _ in range(511):
                closest=torch.maximum(closest,x@x[idx[-1]])
                idx.append(int(closest.argmin()))
            patches=patches[idx]
    return dict(patches=patches,centers=normalize(z.mean((1,2))))

def match(z,memory,mode='base'):
    x=torch.as_tensor(z,device=DEVICE)
    y=torch.as_tensor(memory['patches'],device=DEVICE)
    if mode=='spatial':
        maps=1-(x[:,None]*y.reshape(-1,*x.shape[1:])[None]).sum(-1).amax(1)
    else:
        maps=torch.stack([1-(row.flatten(0,1)@y.T).amax(1).reshape(row.shape[:2]) for row in x])
    domain=1-(normalize(z.mean((1,2)))@memory['centers'].T).max(1)
    return maps.cpu().numpy(),domain

def scores(m):
    flat=m.reshape(len(m),-1)
    k=max(1,round(flat.shape[1]*.02))
    return np.partition(flat,-k)[:,-k:].mean(1)

def calibrate(m,d):
    if len(d)<19:
        raise ValueError('Au moins 19 normales indépendantes de calibration')
    def rank(x,q):
        k=int(np.ceil((len(x)+1)*q))
        return np.sort(x)[k-1] if k<=len(x) else np.inf
    return dict(cut=float(rank(scores(m),.95)),limit=float(rank(d,.975)),pixel=float(np.quantile(m,.995)),count=len(d))

def decide(s,d,p):
    if d>p['limit']:return 'Nouveau produit'
    if abs(s-p['cut'])<=.05*p['cut']:return 'Incertain'
    return 'Anomalie' if s>p['cut'] else 'Normal'

def chunks(images,mode):
    return np.concatenate([features(images[i:i+4],mode)[0] for i in range(0,len(images),4)])

def fit(ref,cal,mode):
    hashes=[identity(x) for x in ref+cal]
    if not ref or len(set(hashes))!=len(hashes):raise ValueError('Références absentes ou doublons')
    if mode=='aug':ref=ref+[augment(x) for x in ref]
    mem=bank(chunks(ref,mode),mode)
    p=calibrate(*match(chunks(cal,mode),mem,mode))
    return dict(**mem,**p,mode=mode,hashes=hashes)

def query(images,p):
    z,geo=features(images,p['mode'])
    m,d=match(z,p,p['mode'])
    return scores(m),d,np.stack([restore(a,g) for a,g in zip(m,geo)])

