"""Final mechanism study. Run alongside original run_experiment.py."""
import csv
import json
import platform
import time
from pathlib import Path
import numpy as np
import scipy
from scipy.ndimage import gaussian_filter, convolve, sobel
from scipy.spatial.distance import cdist
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import f1_score, roc_auc_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_experiment import features_hog

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'final_results'
SEED = 4424
LEVELS = {'blur': (.45,.85,1.25), 'noise': (.10,.20,.35), 'motion': (3,5,7)}
CONDITIONS = [('clean',0)] + [(c,l) for c in LEVELS for l in (1,2,3)]
RBF = {'scaled':'Scaled RBF','raw':'Raw RBF','floor':'Floored RBF'}
BASE = ['HOG+SVM','Scaled RBF','Raw RBF','Tiny CNN']
MODELS = BASE + ['Floored RBF','AvgPool CNN','Augmented CNN']
COLORS = dict(zip(MODELS, ['#007F86','#D45B21','#7955A5','#2459A6','#A98413','#687884','#22864C']))


def corrupt(x,kind,level,rng):
    if kind=='clean': return x.copy()
    v=LEVELS[kind][level-1]
    if kind=='blur': return gaussian_filter(x,sigma=(0,v,v)).clip(0,1).astype(np.float32)
    if kind=='noise': return np.clip(x+rng.normal(0,v,x.shape),0,1).astype(np.float32)
    # Horizontal exposure-motion approximation, not a measured camera artifact.
    return convolve(x,np.ones((1,1,v),dtype=np.float32)/v,mode='reflect').clip(0,1)


class CNN(nn.Module):
    def __init__(self,pooling='max'):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,32,3,padding=1),nn.ReLU())
        self.pool=nn.MaxPool2d(2) if pooling=='max' else nn.AvgPool2d(2)
        self.embed=nn.Sequential(nn.Flatten(),nn.Linear(512,64),nn.ReLU())
        self.head=nn.Linear(64,10)

    def representations(self,x):
        pre=self.conv(x); post=self.pool(pre)
        return pre,post,self.embed(post)

    def forward(self,x): return self.head(self.representations(x)[-1])


def train_cnn(x,y,seed,pool='max',augment=False):
    torch.manual_seed(seed)
    model=CNN(pool); opt=torch.optim.Adam(model.parameters(),lr=.002); loss=nn.CrossEntropyLoss()
    loader=DataLoader(TensorDataset(torch.from_numpy(x[:,None]),torch.from_numpy(y).long()),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
    rng=np.random.default_rng(seed+10000)
    for _ in range(25):
        for bx,by in loader:
            if augment:
                a=bx[:,0].numpy().copy(); choice=rng.integers(0,4,len(a))
                for code,kind in [(1,'blur'),(2,'noise')]:
                    mask=choice==code
                    if mask.any(): a[mask]=corrupt(a[mask],kind,int(rng.integers(1,4)),rng)
                bx=torch.from_numpy(a[:,None])
            opt.zero_grad(); loss(model(bx),by).backward(); opt.step()
    return model.eval()


def cnn_outputs(model,x):
    with torch.inference_mode():
        r=model.representations(torch.from_numpy(x[:,None].astype(np.float32)))
        return model.head(r[-1]).argmax(1).numpy(),[a.numpy() for a in r]


class PixelRBF:
    def __init__(self,mode,factor=1.): self.mode,self.factor=mode,factor
    def transform(self,x): return (x.reshape(len(x),-1).astype(float)-self.mean)/self.scale
    def fit(self,x,y):
        a=x.reshape(len(x),-1).astype(float); self.sd=a.std(0)
        self.mean=a.mean(0) if self.mode!='raw' else np.zeros(64)
        self.scale={'raw':np.ones(64),'scaled':np.where(self.sd<1e-12,1.,self.sd),'floor':np.maximum(self.sd,.1)}[self.mode]
        z=self.transform(x); self.gamma=self.factor/(64*z.var())
        self.model=SVC(C=10,kernel='rbf',gamma=self.gamma,decision_function_shape='ovo').fit(z,y)
        return self
    def predict(self,x): return self.model.predict(self.transform(x))
    def zero_kernel_class(self):
        votes=np.zeros(10,int); k=0
        for i in range(10):
            for j in range(i+1,10):
                votes[i if self.model.intercept_[k]>0 else j]+=1; k+=1
        return int(self.model.classes_[votes.argmax()])
    def diagnostics(self,x,clean):
        z=self.transform(x); d=(z-self.transform(clean))**2
        low=(self.sd>1e-12)&(self.sd<.1)
        share=d[:,low].sum(1)/np.maximum(d.sum(1),1e-30)
        nearest=np.exp(-self.gamma*cdist(z,self.model.support_vectors_,'sqeuclidean').min(1))
        return np.median(nearest),np.median(share),np.median(d.sum(1))


def drift(a,b):
    a=a.reshape(len(a),-1).astype(float); b=b.reshape(len(b),-1).astype(float)
    na=np.linalg.norm(a,axis=1); nb=np.linalg.norm(b,axis=1)
    sim=np.divide((a*b).sum(1),na*nb,out=np.zeros(len(a)),where=na*nb>1e-12)
    sim[(na<1e-12)&(nb<1e-12)]=1
    return 1-np.clip(sim,-1,1)


def edge(x): return np.hypot(sobel(x,axis=1),sobel(x,axis=2)).mean(axis=(1,2))


def feature_row(f,c,l,n,d,clean,p,y):
    ok=clean==y; failed=p[ok]!=y[ok]; d=d[ok]
    return dict(fold=f,corruption=c,severity=l,representation=n,n_eligible=int(ok.sum()),n_new_errors=int(failed.sum()),mean_drift=float(d.mean()),drift_correct=float(d[~failed].mean()) if (~failed).any() else float('nan'),drift_failed=float(d[failed].mean()) if failed.any() else float('nan'),error_auc=float(roc_auc_score(failed,d)) if len(np.unique(failed))==2 else float('nan'))


def save_csv(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def summarize(rows,keys,fields):
    groups={}
    for r in rows: groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    result=[]
    for key,g in groups.items():
        r=dict(zip(keys,key)); r['folds']=len(g)
        for v in fields:
            a=np.asarray([p[v] for p in g],float); a=a[np.isfinite(a)]
            r[v+'_mean']=float(a.mean()) if len(a) else float('nan')
            r[v+'_sd']=float(a.std(ddof=1)) if len(a)>1 else float('nan')
            r[v+'_valid_folds']=len(a)
        result.append(r)
    return result


def get(rows,**keys): return next(r for r in rows if all(r[k]==v for k,v in keys.items()))


def main():
    OUT.mkdir(exist_ok=True); torch.set_num_threads(2)
    data=load_digits(); X=(data.images/16).astype(np.float32); Y=data.target.astype(np.int64)
    pool,pilot=train_test_split(np.arange(len(Y)),test_size=.2,random_state=SEED,stratify=Y)
    x,y=X[pool],Y[pool]
    variants={(c,l):corrupt(x,c,l,np.random.default_rng(SEED+30000+100*l)) for c,l in CONDITIONS}
    print('Extracting HOG features...',flush=True)
    hf={k:features_hog(v) for k,v in variants.items()}
    metrics=[]; kernels=[]; features=[]; edges=[]; sweep=[]; latency=[]; indices=[]; predictions=[]
    for f,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=1207).split(x,y),1):
        print(f'Fold {f}/5: {len(tr)} train, {len(te)} test',flush=True)
        yt=y[te]; xc=x[te]
        for i in te: indices.append(dict(dataset_index=int(pool[i]),fold=f,label=int(y[i])))
        hs=StandardScaler().fit(hf['clean',0][tr]); hm=LinearSVC(C=.1,max_iter=12000,random_state=SEED).fit(hs.transform(hf['clean',0][tr]),y[tr])
        rbfs={n:PixelRBF(m).fit(x[tr],y[tr]) for m,n in RBF.items()}
        cnns={n:train_cnn(x[tr],y[tr],SEED+f,p,a) for n,p,a in [('Tiny CNN','max',False),('AvgPool CNN','avg',False),('Augmented CNN','max',True)]}
        pred={}; reps={}
        for c,l in CONDITIONS:
            xt=variants[c,l][te]; hh=hf[c,l][te]
            pred['HOG+SVM',c,l]=hm.predict(hs.transform(hh))
            for n,m in rbfs.items():
                p=m.predict(xt); pred[n,c,l]=p; sim,share,d2=m.diagnostics(xt,xc); bc=m.zero_kernel_class()
                kernels.append(dict(fold=f,model=n,corruption=c,severity=l,gamma=m.gamma,zero_kernel_class=bc,bias_share=float((p==bc).mean()),max_kernel=float(sim),low_variance_share=float(share),shift_d2=float(d2)))
            for n,m in cnns.items():
                p,r=cnn_outputs(m,xt); pred[n,c,l]=p
                if n=='Tiny CNN': reps[c,l]=r
            for n in MODELS:
                p=pred[n,c,l]
                metrics.append(dict(fold=f,model=n,corruption=c,severity=l,n_test=len(te),correct=int((p==yt).sum()),accuracy=float((p==yt).mean()),macro_f1=float(f1_score(yt,p,average='macro',zero_division=0)),dominant_share=float(np.bincount(p,minlength=10).max()/len(te))))
                for i,pr in zip(te,p): predictions.append(dict(fold=f,dataset_index=int(pool[i]),model=n,corruption=c,severity=l,true=int(y[i]),predicted=int(pr)))
            if c!='clean':
                edges.append(dict(fold=f,corruption=c,severity=l,edge_ratio=float((edge(xt)/np.maximum(edge(xc),1e-12)).mean())))
                features.append(feature_row(f,c,l,'HOG',drift(hf['clean',0][te],hh),pred['HOG+SVM','clean',0],pred['HOG+SVM',c,l],yt))
                for n,a,b in zip(['CNN pre-pool','CNN post-pool','CNN embedding'],reps['clean',0],reps[c,l]):
                    features.append(feature_row(f,c,l,n,drift(a,b),pred['Tiny CNN','clean',0],pred['Tiny CNN',c,l],yt))
        for mode in RBF:
            for factor in (.1,1.,10.):
                m=PixelRBF(mode,factor).fit(x[tr],y[tr])
                for c,l in [('clean',0)]+[(c,3) for c in LEVELS]:
                    p=m.predict(variants[c,l][te]); sweep.append(dict(fold=f,mode=mode,gamma_factor=factor,corruption=c,severity=l,accuracy=float((p==yt).mean())))
        funcs={'HOG+SVM':lambda:hm.predict(hs.transform(features_hog(xc)))}
        for n,m in rbfs.items(): funcs[n]=lambda m=m:m.predict(xc)
        for n,m in cnns.items():
            def infer(m=m):
                with torch.inference_mode(): return m(torch.from_numpy(xc[:,None])).argmax(1).numpy()
            funcs[n]=infer
        for n,fn in funcs.items():
            fn(); ts=[]
            for _ in range(3):
                t=time.perf_counter(); fn(); ts.append((time.perf_counter()-t)*1000/len(te))
            latency.append(dict(fold=f,model=n,ms_per_image=float(np.median(ts)),batch_size=len(te)))
        if f==1: example=({k:v[te[:3]] for k,v in variants.items()},yt[:3],{k:v[:3] for k,v in pred.items()})
        print('  Completed.',flush=True)
    ms=summarize(metrics,['model','corruption','severity'],['accuracy','macro_f1','dominant_share'])
    ks=summarize(kernels,['model','corruption','severity'],['max_kernel','bias_share','low_variance_share','shift_d2'])
    fs=summarize(features,['representation','corruption','severity'],['mean_drift','drift_correct','drift_failed','error_auc'])
    es=summarize(edges,['corruption','severity'],['edge_ratio']); gs=summarize(sweep,['mode','gamma_factor','corruption','severity'],['accuracy']); ls=summarize(latency,['model'],['ms_per_image'])
    for n,r in [('fold_metrics',metrics),('summary',ms),('kernel_fold',kernels),('kernel_summary',ks),('feature_fold',features),('feature_summary',fs),('edge_summary',es),('gamma_fold',sweep),('gamma_summary',gs),('latency_fold',latency),('latency_summary',ls),('evaluation_indices',indices),('predictions',predictions)]: save_csv(n,r)
    meta=dict(dataset='sklearn load_digits',total=len(Y),pilot_test_excluded=len(pilot),followup_pool=len(pool),folds=5,fold_seed=1207,pilot_seed=SEED,cnn_seeds=[SEED+i for i in range(1,6)],corruptions=LEVELS,noise_seed_rule='4424+30000+100*severity',floor=.1,gamma_factors=[.1,1,10],cnn_epochs=25,augmentation='50% clean, 25% blur, 25% noise in expectation; no motion',cnn_parameters=sum(p.numel() for p in CNN().parameters()),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,torch=str(torch.__version__),platform=platform.platform(),threads=2,limitations=['internal cross-validation, not external validation','fold SD descriptive; training sets overlap','synthetic 8x8 digit corruptions','gamma grid not tuned on evaluation folds','hardware-specific CPU batch latency'])
    (OUT/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    plots(ms,ks,fs,es,gs,example)
    print('Mean accuracy +/- fold SD (%) | clean | blur L3 | noise L3 | motion L3')
    for n in MODELS:
        pts=[get(ms,model=n,corruption=c,severity=l) for c,l in [('clean',0)]+[(c,3) for c in LEVELS]]
        print(f'{n:15s}: '+' | '.join(f'{p["accuracy_mean"]*100:.2f} +/- {p["accuracy_sd"]*100:.2f}' for p in pts))
    print('Results saved:',OUT,flush=True)


def plots(ms,ks,fs,es,gs,example):
    d=OUT/'figures'; d.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name): fig.tight_layout(); fig.savefig(d/name,dpi=180,bbox_inches='tight'); plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,c in zip(axs,LEVELS):
        for n in BASE:
            p=[get(ms,model=n,corruption='clean',severity=0)]+[get(ms,model=n,corruption=c,severity=l) for l in (1,2,3)]
            ax.errorbar(range(4),[r['accuracy_mean']*100 for r in p],yerr=[r['accuracy_sd']*100 for r in p],marker='o',capsize=3,label=n,color=COLORS[n])
        ax.set(title=c.capitalize(),xlabel='Severity (0 = clean)',xticks=range(4),ylim=(0,105)); ax.grid(alpha=.2)
    axs[0].set_ylabel('Accuracy (%)'); axs[-1].legend(fontsize=8); fig.suptitle('Five-fold follow-up: mean ± fold SD (1,437 digits)'); save(fig,'01_robustness.png')
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for ax,v,title in zip(axs,['max_kernel','bias_share','low_variance_share'],['Nearest support-vector similarity','Share predicted as zero-kernel class','Shift energy in low-variance pixels']):
        for n in RBF.values():
            p=[get(ks,model=n,corruption='noise',severity=l) for l in (1,2,3)]
            vals=[r[v+'_mean'] for r in p]
            if v=='max_kernel': vals=np.maximum(vals,1e-80)
            ax.plot([1,2,3],vals,marker='o',label=n,color=COLORS[n])
        ax.set(title=title,xlabel='Noise severity',xticks=[1,2,3]); ax.grid(alpha=.2)
    axs[0].set_yscale('log'); axs[0].set_ylim(1e-80,1.2); axs[0].set_ylabel('Mean of fold medians (floor 1e-80)'); axs[1].set_ylim(-.02,1.04); axs[2].set_ylim(-.02,1.04); axs[-1].legend(fontsize=8); fig.suptitle('RBF mechanism: feature geometry and collapse'); save(fig,'02_svm_mechanism.png')
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
    for ax,c in zip(axs,LEVELS):
        for mode,n in RBF.items():
            p=[get(gs,mode=mode,gamma_factor=g,corruption=c,severity=3) for g in (.1,1.,10.)]
            ax.errorbar([.1,1,10],[r['accuracy_mean']*100 for r in p],yerr=[r['accuracy_sd']*100 for r in p],marker='o',capsize=3,label=n,color=COLORS[n])
        ax.set(xscale='log',xticks=[.1,1,10],title=c.capitalize()+' L3',xlabel='Gamma / scale gamma',ylim=(0,105)); ax.grid(alpha=.2)
    axs[0].set_ylabel('Accuracy (%)'); axs[-1].legend(fontsize=8); fig.suptitle('Fixed gamma sensitivity grid'); save(fig,'03_gamma_sensitivity.png')
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for c in LEVELS:
        p=[get(es,corruption=c,severity=l) for l in (1,2,3)]
        axs[0].plot([1,2,3],[r['edge_ratio_mean'] for r in p],marker='o',label=c)
    axs[0].axhline(1,ls='--',color='gray'); axs[0].set(title='Gradient energy',xlabel='Severity',ylabel='Mean corrupted / clean energy',xticks=[1,2,3]); axs[0].legend()
    names=['HOG','CNN pre-pool','CNN post-pool','CNN embedding']; xx=np.arange(4)
    for i,c in enumerate(LEVELS):
        p=[get(fs,representation=n,corruption=c,severity=3) for n in names]
        axs[1].bar(xx+(i-1)*.25,[r['error_auc_mean'] for r in p],width=.24,label=c)
    axs[1].axhline(.5,ls='--',color='gray'); axs[1].set(title='Feature drift vs. new errors',ylabel='Mean ROC AUC',ylim=(0,1.05),xticks=xx,xticklabels=['HOG','CNN pre','CNN post','CNN emb']); axs[1].legend(fontsize=8); fig.suptitle('Feature diagnostics: association, not causal proof'); save(fig,'04_feature_mechanism.png')
    fig,ax=plt.subplots(figsize=(10,4)); cond=[('clean',0)]+[(c,3) for c in LEVELS]; xx=np.arange(4)
    for i,n in enumerate(['Tiny CNN','AvgPool CNN','Augmented CNN']):
        p=[get(ms,model=n,corruption=c,severity=l) for c,l in cond]
        ax.bar(xx+(i-1)*.25,[r['accuracy_mean']*100 for r in p],yerr=[r['accuracy_sd']*100 for r in p],capsize=3,width=.24,label=n,color=COLORS[n])
    ax.set(xticks=xx,xticklabels=['Clean','Blur L3','Noise L3','Motion L3'],ylabel='Accuracy (%)',ylim=(0,108),title='CNN pooling and augmentation comparisons'); ax.legend(); save(fig,'05_cnn_interventions.png')
    ims,y,pred=example; fig,axs=plt.subplots(3,4,figsize=(9,6))
    for i in range(3):
        for j,(c,l) in enumerate(cond):
            a=axs[i,j]; a.imshow(ims[c,l][i],cmap='gray',vmin=0,vmax=1,interpolation='nearest'); a.axis('off')
            a.set_title(f'{c} L{l} | true {y[i]}\nscaled {pred["Scaled RBF",c,l][i]} / CNN {pred["Tiny CNN",c,l][i]}',fontsize=9)
    fig.suptitle('First three evaluation images of fold 1'); save(fig,'06_examples.png')


if __name__=='__main__': main()
