from pathlib import Path
from functools import lru_cache
import hashlib
from time import perf_counter

TIMING={'total':0.,'misses':0,'hits':0}
import cv2 as cv
import numpy as np
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops
import torch
import torch.nn.functional as F
import torchvision.models as tv

DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

def describe(x,kind='all'):
    g=cv.cvtColor(x,cv.COLOR_RGB2GRAY)
    values=[]
    if kind in ('all','hog'):
        values.extend(hog(g,pixels_per_cell=(max(4,len(g)//4),)*2,cells_per_block=(2,2)))
    if kind in ('all','lbp'):
        for n,r in [(8,1),(16,2),(24,3)]:
            code=local_binary_pattern(g,n,r,'uniform')
            values.extend(np.bincount(code.astype(int).ravel(),minlength=n+2)/g.size)
    if kind in ('all','gabor'):
        for wave in (4,8,12):
            for angle in np.arange(4)*np.pi/4:
                k=cv.getGaborKernel((15,15),3,angle,wave,.6,0)
                a=np.abs(cv.filter2D(g,cv.CV_32F,k-k.mean()))
                values.extend([a.mean(),a.std()])
    if kind in ('all','glcm'):
        m=graycomatrix(g//16,[1,3],np.arange(4)*np.pi/4,16,symmetric=True,normed=True)
        for prop in ('contrast','energy','homogeneity','correlation'):
            values.extend(graycoprops(m,prop).ravel())
    if kind in ('all','stats'):
        grad=cv.magnitude(*(cv.Sobel(g,cv.CV_32F,i,1-i) for i in (0,1)))
        values.extend([g.mean(),g.std(),grad.mean(),grad.std(),(cv.Canny(g,50,150)>0).mean()])
        for ch in cv.split(x):
            values.extend(np.histogram(ch,16,(0,256))[0]/g.size)
        values.extend(np.log1p(abs(cv.dct(g.astype('f'))[:5,:5])).ravel())
        hu=cv.HuMoments(cv.moments(g)).ravel()
        values.extend(np.sign(hu)*np.log10(abs(hu)+1e-30))
    return np.asarray(values,'f')

@lru_cache(1)
def backbone(name):
    if name.startswith('dino'):
        path=Path(torch.hub.get_dir())/'facebookresearch_dinov2_main'
        net=torch.hub.load(str(path),name,source='local') if path.exists() else torch.hub.load('facebookresearch/dinov2',name)
    else:
        net=getattr(tv,name)(weights='DEFAULT')
    return net.eval().requires_grad_(False).to(DEVICE)

def batch_size(size):
    free=torch.cuda.mem_get_info()[0] if DEVICE=='cuda' else 2**30
    return max(1,min(32,int(free/2**28*(224/size)**2)))

@torch.inference_mode()
def deep(images,name,grid,layers):
    net=backbone(name)
    x=torch.as_tensor(images,device=DEVICE).permute(0,3,1,2).float()/255
    x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.autocast(DEVICE,enabled=DEVICE=='cuda'):
        if name.startswith('dino'):
            if x.shape[-1]%14:
                raise ValueError('DINO requires multiples of 14')
            maps=net.get_intermediate_layers(x,n=list(layers),reshape=True)
        else:
            x=net.maxpool(net.relu(net.bn1(net.conv1(x))))
            maps=[]
            for i in range(1,max(layers)+1):
                x=getattr(net,'layer'+str(i))(x)
                if i in layers:
                    maps.append(F.avg_pool2d(x,3,1,1) if grid>1 else x)
        return torch.cat([F.adaptive_avg_pool2d(m,grid) if grid==1 else F.interpolate(m,(grid,grid),mode='bilinear',align_corners=False) for m in maps],1).permute(0,2,3,1).float().cpu().numpy()

def features(images,name,grid=1,layers=(2,3)):
    start=perf_counter()
    folder=Path('data/cache')
    folder.mkdir(parents=True,exist_ok=True)
    tag=str(('v3',name,grid,layers,images.shape[1:],DEVICE)).encode()
    files=[folder/(hashlib.sha256(tag+x.tobytes()).hexdigest()+'.npy') for x in images]
    missing=[i for i,p in enumerate(files) if not p.exists()]
    TIMING['misses']+=len(missing)
    TIMING['hits']+=len(files)-len(missing)
    bs=batch_size(images.shape[1])
    while missing:
        ids=missing[:bs]
        try:
            if name.startswith(('resnet','wide','dino')):
                out=deep(images[ids],name,grid,layers)
            else:
                out=np.array([[[describe(p,name) for p in np.split(row,grid,1)] for row in np.split(x,grid)] for x in images[ids]])
        except torch.cuda.OutOfMemoryError:
            if bs==1:
                raise
            bs//=2
            torch.cuda.empty_cache()
            continue
        for i,a in zip(ids,out):
            tmp=files[i].with_suffix('.tmp.npy')
            np.save(tmp,a.astype('float16') if name.startswith(('resnet','wide','dino')) else a)
            tmp.replace(files[i])
        missing=missing[bs:]
    result=np.empty((len(files),*np.load(files[0]).shape),dtype='f')
    for j,path in enumerate(files):
        result[j]=np.load(path)
    TIMING['total']+=perf_counter()-start
    return result
