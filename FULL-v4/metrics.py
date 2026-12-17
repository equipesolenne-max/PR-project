import numpy as np
import cv2 as cv
from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix

def image_metrics(y,s,p):
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    recall=tp/max(1,tp+fn)
    spec=tn/max(1,tn+fp)
    return dict(auroc=roc_auc_score(y,s),ap=average_precision_score(y,s),precision=tp/max(1,tp+fp),
                recall=recall,specificity=spec,fpr=1-spec,fnr=1-recall,balanced=(spec+recall)/2,
                f1=2*tp/max(1,2*tp+fp+fn))

class Pixels:
    # Signed, monotone compression into fixed bins for bounded-memory ROC and PRO.
    def __init__(self,n=65536):
        self.hist=np.zeros((3,n))
        self.count=np.zeros(3)

    def add(self,m,a,p):
        n=len(self.hist[0])
        idx=np.rint((.5+np.arctan(a.astype(float))/np.pi)*(n-1)).astype(int)
        _,regions=cv.connectedComponents(m.astype('uint8'),connectivity=8)
        sizes=np.bincount(regions.ravel())
        weights=1/np.maximum(1,sizes)
        weights[0]=0
        for i,w in enumerate([m==0,m!=0,weights[regions]]):
            self.hist[i]+=np.bincount(idx.ravel(),weights=w.ravel(),minlength=n)
        self.count+=[(m.astype(bool)&p.astype(bool)).sum(),p.sum(),m.sum()]

    def result(self):
        neg,pos,pro=self.hist[:,::-1].cumsum(1)
        f,t,r=[np.r_[0,x/max(x[-1],1)] for x in (neg,pos,pro)]
        precision=pos/np.maximum(1,neg+pos)
        i=np.searchsorted(f,.3,side='right')
        tp,p,m=self.count
        dice=2*tp/max(1,p+m)
        return dict(pixel_auc=np.trapezoid(t,f),pixel_ap=np.sum(np.diff(t)*precision),
                    aupro=np.trapezoid(np.r_[r[:i],np.interp(.3,f,r)],np.r_[f[:i],.3])/.3,
                    dice=dice,pixel_f1=dice,iou=tp/max(1,p+m-tp))

