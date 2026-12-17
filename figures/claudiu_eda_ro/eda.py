import sys; sys.path.insert(0,'/tmp/iw')
import os; os.chdir('/tmp/iw')
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from src.pipeline import prepare_all
P=prepare_all(verbose=False); S=P["splits"]
out='/mnt/project-files/claudiu_pilot/eda'; os.makedirs(out,exist_ok=True)
lab={0:'negativ (0)',1:'pozitiv (1)'}
# 1 clase + stele
fig,ax=plt.subplots(1,2,figsize=(11,4))
cl=pd.DataFrame({k:pd.Series(P["y"][k]).value_counts().sort_index() for k in ['train','validation']}); cl.index=[lab[i] for i in cl.index]
cl.plot.bar(ax=ax[0],rot=0); ax[0].set_title('Distribuția claselor (train / validation)'); ax[0].set_xlabel('Clasă'); ax[0].set_ylabel('Număr de recenzii')
st=pd.DataFrame({k:S[k]['starRating'].astype(int).value_counts().sort_index() for k in ['train','validation']})
st.plot.bar(ax=ax[1],rot=0); ax[1].set_title('Distribuția numărului de stele'); ax[1].set_xlabel('Stele (1–2 → negativ, 4–5 → pozitiv)'); ax[1].set_ylabel('Număr de recenzii')
plt.tight_layout(); plt.savefig(f'{out}/1_clase_si_stele.png',dpi=130); plt.close()
# 2 lungime
tr=S['train']; L=tr['content'].str.split().str.len(); y=P["y"]['train']
fig,ax=plt.subplots(figsize=(8,4))
for c in [0,1]: ax.hist(L[y==c].clip(upper=200),bins=50,alpha=.6,label=f"{lab[c]}: mediana {int(L[y==c].median())} cuvinte")
ax.set_title('Lungimea recenziilor pe clasă (train; valorile >200 grupate la 200)'); ax.set_xlabel('Număr de cuvinte'); ax.set_ylabel('Număr de recenzii'); ax.legend()
plt.tight_layout(); plt.savefig(f'{out}/2_lungime_texte.png',dpi=130); plt.close()
# 3 acoperire vocabular
X=P["X"]['train']; nnz=np.asarray((X>0).sum(axis=1)).ravel()
fig,ax=plt.subplots(figsize=(8,4))
for c in [0,1]: ax.hist(nnz[y==c],bins=range(0,int(nnz.max())+2),alpha=.6,label=lab[c])
ax.set_title(f'Câte din cele 100 de cuvinte apar în fiecare recenzie (train)\n{int((nnz==0).sum())} recenzii au 0 cuvinte (vector zero)')
ax.set_xlabel('Cuvinte distincte din vocabular prezente în recenzie'); ax.set_ylabel('Număr de recenzii'); ax.legend()
plt.tight_layout(); plt.savefig(f'{out}/3_acoperire_vocabular.png',dpi=130); plt.close()
# 4 duplicate
trs=set(S['train']['content']); va=S['validation']['content']
d={'în train\n(texte repetate)':int(S['train']['content'].duplicated().sum()),
   'în validation\n(texte repetate)':int(va.duplicated().sum()),
   'texte din validation\ncare apar și în train':int(va.isin(trs).sum())}
fig,ax=plt.subplots(figsize=(8,4)); b=ax.bar(list(d.keys()),list(d.values())); ax.bar_label(b)
ax.set_title('Recenzii duplicate (text identic)'); ax.set_ylabel('Număr de recenzii')
plt.tight_layout(); plt.savefig(f'{out}/4_duplicate.png',dpi=130); plt.close()
print(cl, st, L.groupby(y).median(), (nnz==0).sum(), d, sep='\n')
