from score import *
from calibration import *
from scipy.stats import rankdata
import pandas as pd
import matplotlib.pyplot as plt
img=pd.read_csv(M/'image.csv')
pix=pd.read_csv(M/'masks.csv')
sizes=pd.read_csv(M/'sizes.csv')
assert len(img)==180 and img.category.nunique()==12
for name,group,key in [('image',img,'mode'),('mask',pix,'method')]:
    cols=[k for k in group.select_dtypes('number') if k!='seed']
    group.groupby(['role','category',key])[cols].mean().to_csv(M/f'{name}_categories.csv')
    group.groupby(['role',key,'seed'])[cols].mean().groupby(level=[0,1]).mean().to_csv(M/f'{name}_macro.csv')
    group.groupby(['role',key,'seed'])[cols].mean().groupby(level=[0,1]).std().to_csv(M/f'{name}_seed_sd.csv')
hold=img.query("role=='independent'")
print(hold.groupby('mode')[['auc','recall','fpr','f1','coverage','risk','reject_defect','reject_normal','accepted_recall']].mean().round(4).to_string())
print(pix.query("role=='independent'").groupby('method')[['pixel_auc','pixel_ap','aupro','dice','iou']].mean().round(4))
cats=sorted(hold.category.unique())
rng=np.random.default_rng(41)
boots=[]
detail=[]
for cat in cats:
    df=pd.read_csv(P/f'{cat}.csv')
    runs=[d.sort_values(['y','path']) for _,d in df.groupby('seed')]
    assert all(r.path.tolist()==runs[0].path.tolist() for r in runs)
    n=sum(runs[0].y==0)
    a=len(runs[0])-n
    indices=np.c_[rng.integers(0,n,(2000,n)),rng.integers(n,n+a,(2000,a))]
    per_seed=[]
    for run in runs:
        def draw(key):return run[key].to_numpy()[indices]
        sample={}
        for mode in [*MODES,frozen()['control'],'patchcore_like']:
            pred=draw(mode)
            sample[mode+'_recall']=pred[:,n:].mean(1)
            sample[mode+'_fpr']=pred[:,:n].mean(1)
        sample['auc']=(rankdata(draw('score'),axis=1)[:,n:].sum(1)-a*(a+1)/2)/(n*a)
        for label in ['fixed','guide']:
            tp=draw(label+'_tp').sum(1)
            den=draw(label+'_gt').sum(1)+draw(label+'_pos').sum(1)
            sample[label+'_iou']=tp/np.maximum(den-tp,1)
            sample[label+'_dice']=2*tp/np.maximum(den,1)
        for key in ['recall','fpr']:
            sample['sensitive_minus_balanced_'+key]=sample['sensitive_'+key]-sample['balanced_'+key]
        for key in ['iou','dice']:
            sample['guide_minus_fixed_'+key]=sample['guide_'+key]-sample['fixed_'+key]
        per_seed.append(pd.DataFrame(sample))
    boots.append(sum(per_seed)/len(per_seed))
def intervals(label,d):
    for name,values in d.items():
        lo,hi=np.quantile(values,[.025,.975])
        detail.append(dict(category=label,metric=name,boot_mean=values.mean(),lo=lo,hi=hi))
for cat,d in zip(cats,boots):intervals(cat,d)
intervals('macro',sum(boots)/len(boots))
pd.DataFrame(detail).to_csv(M/'bootstrap.csv',index=False)

# Area strata pool images across categories, with the same three repeats.
allrows=pd.concat(pd.read_csv(P/f'{c}.csv') for c in cats)
output=[]
for size,part in allrows.query('y==1').groupby('size'):
    row=dict(size=size,n=len(part)//3)
    for mode in MODES:row[mode]=part[mode].mean()
    for kind in ['guide','fixed']:
        tp,po,gt=[part[kind+'_'+key].sum() for key in ['tp','pos','gt']]
        row[kind+'_dice']=2*tp/(po+gt)
        row[kind+'_iou']=tp/(po+gt-tp)
    output.append(row)
out=pd.DataFrame(output)
out.to_csv(M/'size_pooled.csv',index=False)
print(out.round(3).to_string(index=False))
fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for col,key in enumerate(['recall','fpr']):
    for j,(mode,color) in enumerate(zip(MODES,['#225583','#008275','#c15b22'])):
        a=hold[hold['mode']==mode].groupby('category')[key].mean()
        ax[col].barh(np.arange(len(a))+(j-1)*.24,a*100,height=.22,color=color,label=mode)
    ax[col].set_yticks(range(len(a)),a.index)
    ax[col].set_xlabel(['Rappel (%)','Fausses alertes (%)'][col])
    ax[col].grid(axis='x',alpha=.2)
ax[0].legend(fontsize=8)
fig.savefig(R/'figures/transfer.png',dpi=150)
