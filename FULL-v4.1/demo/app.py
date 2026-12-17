from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import streamlit as st,cv2 as cv,numpy as np
from calibration import MODES
V = Path(__file__).resolve().parents[1]
import pandas as pd
st.set_page_config(page_title='H-MADL 4.1',layout='wide')
st.title('H-MADL 4.1  /  Inspection visuelle')
st.caption("Étude UMBB • Une distance et une p-valeur conforme ne donnent pas la probabilité que le produit soit défectueux.")
page = st.sidebar.radio('Vue', ['Résultats VisA', 'Profil adapté'])
mode=st.sidebar.selectbox('Mode',['balanced','strict','sensitive'])
st.sidebar.write(f"Niveau nominal {MODES[mode]:.1%} sur des normales échangeables avec la calibration.")
abstain=page == 'Profil adapté' and st.sidebar.checkbox('Activer le rejet et la zone incertaine')
st.sidebar.warning('Un défaut étendu peut ressembler à un autre produit. Examiner chaque rejet.')
types=['png','jpg','jpeg','bmp','tif','webp']

def decode(upload):
    a=cv.imdecode(np.frombuffer(upload.getvalue(),np.uint8),1)
    if a is None:raise ValueError('Image illisible')
    return cv.cvtColor(a,cv.COLOR_BGR2RGB)

def show(title,s,t,a,q,x):
    st.subheader(title)
    if np.isfinite(t):st.write(f"{'Anomalie' if s>t else 'Normal'} · score {s:.5f} · seuil {t:.5f}")
    else:st.write('Seuil indisponible')
    heat=cv.applyColorMap(cv.normalize(a,None,0,255,cv.NORM_MINMAX,cv.CV_8U),cv.COLORMAP_TURBO)[:,:,::-1]
    shape=x.shape[1::-1]
    left,right=st.columns(2)
    left.image(cv.addWeighted(x,.5,cv.resize(heat,shape),.5,0),caption='Réponse relative')
    right.image(cv.resize(q.astype('uint8')*255,shape,interpolation=cv.INTER_NEAREST),caption='Masque')

if page == 'Résultats VisA':
    st.subheader('VisA · neuf catégories indépendantes')
    st.caption('Prédictions archivées avant abstention · moyenne par catégorie sur trois graines.')
    data = pd.read_csv(V/'results/metrics/image_categories.csv')
    rows = data[(data.role=='independent') & (data['mode']==mode)].set_index('category')
    cols = {'auc':'AUROC', 'recall':'Rappel', 'fpr':'Faux positifs'}
    for cell, (key, label) in zip(st.columns(3), cols.items()):
        cell.metric(label, f'{rows[key].mean():.2%}')
    st.bar_chart(rows[list(cols)].rename(columns=cols),stack=False)
    st.dataframe(rows[list(cols)].rename(columns=cols).style.format('{:.2%}'))
    st.stop()

from profiles41 import load_profile, save_profile, profile, infer41
(V/'models').mkdir(exist_ok=True)
with st.expander('Créer un profil'):
    name=st.text_input('Nom du produit')
    refs=st.file_uploader('Références normales',types,accept_multiple_files=True,key='refs')
    cal=st.file_uploader('Calibration normale indépendante',types,accept_multiple_files=True,key='cal')
    st.write('Ne pas réutiliser les pièces ou les vues des références. Minimum de 9, 19 ou 39 normales de calibration selon le mode.')
    if len(refs)<5:st.warning('La diversité des références est limitée.')
    if st.button('Enregistrer'):
        try:
            if not re.fullmatch('[A-Za-z0-9-]{1,48}',name):raise ValueError('Nom invalide')
            if len(cal)<9:raise ValueError('Moins de 9 normales de calibration. Aucun mode possible.')
            save_profile(profile(list(map(decode,refs)),list(map(decode,cal))),V/'models'/(name+'.npz'))
            st.success('Profil local enregistré')
        except Exception as exc:st.error(str(exc))
paths=sorted((V/'models').glob('*.npz'))
if not paths:st.stop()
file=st.selectbox('Profil local',paths,format_func=lambda f:f.stem)
p=load_profile(file)
n=len(p['cal'])
st.caption(f"{len(p['centers'])} références + {n} normales de calibration. Pas de p-valeur inférieur à {1/(n+1):.3f}.")
if n<39:st.warning("Calibration limitée. Rejet de domaine indisponible.")
if 1/(n+1)>MODES[mode]:st.warning('Résolution insuffisante pour le mode choisi.')
uploaded=st.file_uploader('Vue à analyser',types,key='test')
if uploaded and st.button('Analyser',type='primary'):
    try:
        x=decode(uploaded)
        out=infer41(p,x,mode)
        t=out['cut']
        raw=('Anomalie' if out['score']>t else 'Normal') if np.isfinite(t) else 'Calibration insuffisante'
        a,b,c=st.columns(3)
        a.metric('Décision',out['decision'] if abstain else raw)
        b.metric('p-valeur conforme',f"{out['p']:.4f}")
        c.metric('Distance au domaine',f"{out['domain']:.5f}")
        st.write(f"Avis avec rejet — {out['decision']} · limite du domaine {out['limit']:.5f}")
        if np.isfinite(t):
            st.caption(f"Distance image {out['score']:.5f} / seuil {t:.5f} · bande incertaine ±5 %")
            st.progress(min(1.,max(0.,out['score']/max(t,1e-9))))
        show('v4.1 · carte guidée',*out['v41'],x)
        show('v4 · seuil historique',*out['v4'],x)
    except Exception as exc:st.error(str(exc))
