"""Mechanism follow-up. Keep next to run_final_experiment.py; writes deep_results/."""
import csv
import json
import platform
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.ndimage import sobel, zoom
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import roc_auc_score
from skimage.feature import hog
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_final_experiment import CNN, PixelRBF, corrupt, cnn_outputs, features_hog, drift, summarize, SEED

OUT = Path(__file__).resolve().parent / 'deep_results'
NAMES = ['Clean only', 'Blur only', 'Noise only', 'Mixed']
HARD = [('clean',0),('blur',3),('noise',3),('motion',3)]
REGIONS = ['clean','low SD','high SD','all pixels']
LAYERS = ['Conv','Pool','Embedding']


def write(name, rows):
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def matched_noise(x, low, high, seed):
    # Reflect infeasible signs, rather than clipping and losing energy.
    rng=np.random.default_rng(seed); flat=x.reshape(len(x),64).astype(float)
    mag=np.minimum(np.abs(rng.normal(0,.35,(len(x),len(low)))),.45)
    signs=rng.choice([-1.,1.],size=mag.shape)
    energy=(mag**2).sum(1); result={'clean':x.copy()}
    for name,idx in [('low SD',low),('high SD',high),('all pixels',np.arange(64))]:
        if name=='all pixels':
            m=np.sqrt(energy[:,None]/64)*np.ones((len(x),64)); s=rng.choice([-1.,1.],size=m.shape)
        else: m,s=mag,signs
        a=flat.copy(); proposal=a[:,idx]+s*m
        s=np.where((proposal<0)|(proposal>1),-s,s); a[:,idx]+=s*m
        assert a.min()>=-1e-7 and a.max()<=1+1e-7
        result[name]=a.reshape(x.shape).astype(np.float32)
        assert np.allclose(((result[name]-x)**2).sum((1,2)),energy,atol=1e-6)
    return result


def gradients(x):
    up=np.stack([zoom(a,4,order=1) for a in x]); gx,gy=sobel(up,axis=2),sobel(up,axis=1)
    return gx,gy,np.hypot(gx,gy)


def direction_metrics(clean, changed):
    gx,gy,g=clean; hx,hy,h=changed
    # HOG is unsigned: opposite directions on the same axis agree.
    cos=(gx*hx+gy*hy)/np.maximum(g*h,1e-12); align=np.clip(cos,-1,1)**2
    align[h<1e-8]=0
    agree=(g*align).sum((1,2))/np.maximum(g.sum((1,2)),1e-12)
    strong=g>=np.quantile(g,.75,axis=(1,2),keepdims=True)
    retained=(h*strong).sum((1,2))/np.maximum((g*strong).sum((1,2)),1e-12)
    off=(h*~strong).sum((1,2))/np.maximum(h.sum((1,2)),1e-12)
    return agree,retained,off


def error_auc(y, clean, changed, score):
    ok=clean==y; errors=changed[ok]!=y[ok]
    return float(roc_auc_score(errors,score[ok])) if len(np.unique(errors))==2 else float('nan')


def train(x,y,seed,mode):
    torch.manual_seed(seed); m=CNN('max'); opt=torch.optim.Adam(m.parameters(),lr=.002); loss=nn.CrossEntropyLoss()
    ds=TensorDataset(torch.from_numpy(x[:,None]),torch.from_numpy(y).long())
    loader=DataLoader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
    select=np.random.default_rng(seed+10000); noise=np.random.default_rng(seed+20000)
    for _ in range(25):
        for bx,by in loader:
            if mode!='Clean only':
                a=bx[:,0].numpy().copy(); choices=select.integers(0,4,len(a)); level=int(select.integers(1,4))
                # 50% corruption in expectation, same selection and severity draws.
                blur=np.isin(choices,[1,2]) if mode=='Blur only' else choices==1 if mode=='Mixed' else np.zeros(len(a),bool)
                noisy=np.isin(choices,[1,2]) if mode=='Noise only' else choices==2 if mode=='Mixed' else np.zeros(len(a),bool)
                if blur.any(): a[blur]=corrupt(a[blur],'blur',level,noise)
                if noisy.any(): a[noisy]=corrupt(a[noisy],'noise',level,noise)
                bx=torch.from_numpy(a[:,None])
            opt.zero_grad(); loss(m(bx),by).backward(); opt.step()
    return m.eval()


def normalized(a):
    a=a.reshape(len(a),-1).astype(float)
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)


def prototypes(a,y):
    z=normalized(a); return normalized(np.stack([z[y==k].mean(0) for k in range(10)]))


def save(fig,name):
    fig.tight_layout(); fig.savefig(OUT/'figures'/name,dpi=170,bbox_inches='tight'); plt.close(fig)


def find(rows,**keys):
    return next(r for r in rows if all(r[k]==v for k,v in keys.items()))


def examples(xt,yt,te,variants,hf,hs,hm,model):
    fig,axs=plt.subplots(2,4,figsize=(10,5)); displays=[]
    for c,l in HARD:
        im=variants[c,l][te[0]]
        _,vis=hog(zoom(im,4,order=1),orientations=9,pixels_per_cell=(8,8),cells_per_block=(2,2),block_norm='L2-Hys',visualize=True)
        p=hm.predict(hs.transform(hf[c,l][te[:1]]))[0]; displays.append((c,im,vis,p))
    vmax=max(float(v.max()) for _,_,v,_ in displays)
    for j,(c,im,vis,p) in enumerate(displays):
        axs[0,j].imshow(im,cmap='gray',vmin=0,vmax=1); axs[0,j].set_title(f'{c} | true {yt[0]}, pred {p}')
        axs[1,j].imshow(vis,cmap='gray',vmin=0,vmax=max(vmax,1e-8)); axs[1,j].set_title('HOG orientations')
        for ax in axs[:,j]: ax.axis('off')
    fig.suptitle('HOG: first evaluation image, common display scale'); save(fig,'02_hog_example.png')
    fig,axs=plt.subplots(4,5,figsize=(10,8)); _,r0=cnn_outputs(model,xt[:1]); channels=np.argsort(r0[0][0].mean((1,2)))[-4:][::-1]
    ims=[]
    for c,l in HARD:
        im=variants[c,l][te[:1]]; p,r=cnn_outputs(model,im); ims.append((c,im[0],p[0],r[0][0]))
    vmax=max(float(r[channels].max()) for _,_,_,r in ims)
    for i,(c,im,p,r) in enumerate(ims):
        axs[i,0].imshow(im,cmap='gray',vmin=0,vmax=1); axs[i,0].set_title(f'{c}, pred {p}')
        for j,k in enumerate(channels,1):
            axs[i,j].imshow(r[k],cmap='viridis',vmin=0,vmax=max(vmax,1e-8)); axs[i,j].set_title(f'Channel {k}')
        for ax in axs[i]: ax.axis('off')
    fig.suptitle(f'Clean-trained CNN: convolution activations (true {yt[0]})'); save(fig,'03_cnn_maps.png')


def main():
    OUT.mkdir(exist_ok=True); (OUT/'figures').mkdir(exist_ok=True); torch.set_num_threads(2)
    data=load_digits(); X,Y=(data.images/16).astype(np.float32),data.target.astype(np.int64)
    pool,pilot=train_test_split(np.arange(len(Y)),test_size=.2,random_state=SEED,stratify=Y); x,y=X[pool],Y[pool]
    variants={(c,l):corrupt(x,c,l,np.random.default_rng(SEED+30000+100*l)) for c,l in HARD}
    hf={k:features_hog(variants[k]) for k in HARD}
    sv,hg,cn,rp,pair,masks,audit,preds_rows=[],[],[],[],[],[],[],[]
    for f,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=1207).split(x,y),1):
        print(f'Fold {f}/5',flush=True); xt,yt=x[te],y[te]
        for i in te: audit.append(dict(fold=f,dataset_index=int(pool[i])))
        assert not set(pool[te])&set(pilot)
        sd=x[tr].reshape(len(tr),64).astype(float).std(0); ordered=np.argsort(sd); nonconstant=ordered[sd[ordered]>1e-12]
        low,high=nonconstant[:12],nonconstant[-12:]; assert not set(low)&set(high)
        for j in range(64): masks.append(dict(fold=f,pixel=j,sd=sd[j],region='low SD' if j in low else 'high SD' if j in high else 'other'))
        rbf={n:PixelRBF(n).fit(x[tr],y[tr]) for n in ['scaled','raw','floor']}
        for region,z in matched_noise(xt,low,high,SEED+40000+f).items():
            energy=float(((z-xt)**2).sum((1,2)).mean())
            for name,m in rbf.items():
                p=m.predict(z); sim,share,d2=m.diagnostics(z,xt)
                sv.append(dict(fold=f,model=name,region=region,n=len(te),accuracy=float((p==yt).mean()),kernel=float(sim),zero_share=float((p==m.zero_kernel_class()).mean()),raw_energy=energy,scaled_energy=float(d2)))
        hs=StandardScaler().fit(hf['clean',0][tr]); hm=LinearSVC(C=.1,max_iter=12000,random_state=SEED).fit(hs.transform(hf['clean',0][tr]),y[tr])
        hc=hm.predict(hs.transform(hf['clean',0][te])); g0=gradients(xt)
        for c,l in HARD:
            z=variants[c,l][te]; p=hm.predict(hs.transform(hf[c,l][te])); a,r,off=direction_metrics(g0,gradients(z))
            hg.append(dict(fold=f,corruption=c,severity=l,accuracy=float((p==yt).mean()),orientation_agreement=float(a.mean()),strong_edge_ratio=float(r.mean()),off_edge_share=float(off.mean()),orientation_error_auc=error_auc(yt,hc,p,1-a)))
        models={name:train(x[tr],y[tr],SEED+f,name) for name in NAMES}; preds={}
        for name,model in models.items():
            _,train_rep=cnn_outputs(model,x[tr]); proto=[prototypes(a,y[tr]) for a in train_rep]
            p0,clean_rep=cnn_outputs(model,xt)
            for c,l in HARD:
                p,rep=cnn_outputs(model,variants[c,l][te]); preds[name,c,l]=p
                cn.append(dict(fold=f,model=name,corruption=c,severity=l,n=len(te),accuracy=float((p==yt).mean())))
                for i,pr in zip(te,p): preds_rows.append(dict(fold=f,dataset_index=int(pool[i]),model=name,corruption=c,severity=l,true=int(y[i]),predicted=int(pr)))
                for layer,a,b,center in zip(LAYERS,clean_rep,rep,proto):
                    d=drift(a,b); nearest=(normalized(b)@center.T).argmax(1)
                    rp.append(dict(fold=f,model=name,layer=layer,corruption=c,severity=l,centroid_accuracy=float((nearest==yt).mean()),mean_drift=float(d.mean()),drift_error_auc=error_auc(yt,p0,p,d)))
        for name in NAMES[1:]:
            for c,l in HARD:
                a,b=preds['Clean only',c,l]==yt,preds[name,c,l]==yt
                pair.append(dict(fold=f,model=name,corruption=c,severity=l,n=len(te),improved=int((~a&b).sum()),worsened=int((a&~b).sum()),delta=float(b.mean()-a.mean())))
        if f==1: examples(xt,yt,te,variants,hf,hs,hm,models['Clean only'])
        print('  completed',flush=True)
    assert len(audit)==1437 and len({r['dataset_index'] for r in audit})==1437
    assert (len(sv),len(hg),len(cn),len(rp),len(pair),len(preds_rows))==(60,20,80,240,60,22992)
    for f in range(1,6):
        for n in ['scaled','raw','floor']:
            e=[find(sv,fold=f,model=n,region=r)['raw_energy'] for r in REGIONS[1:]]; assert np.allclose(e,e[0],atol=1e-6)
    for r in pair: assert np.isclose(r['delta'],(r['improved']-r['worsened'])/r['n'])
    specs=[('svm',sv,['model','region'],['accuracy','kernel','zero_share','raw_energy','scaled_energy']),('hog',hg,['corruption','severity'],['accuracy','orientation_agreement','strong_edge_ratio','off_edge_share','orientation_error_auc']),('cnn',cn,['model','corruption','severity'],['accuracy']),('representation',rp,['model','layer','corruption','severity'],['centroid_accuracy','mean_drift','drift_error_auc']),('paired',pair,['model','corruption','severity'],['delta'])]
    ss={}
    for name,rows,keys,fields in specs:
        write(name+'_fold',rows); ss[name]=summarize(rows,keys,fields); write(name+'_summary',ss[name])
    write('pixel_masks',masks); write('evaluation_indices',audit); write('cnn_predictions',preds_rows)
    charts(ss)
    meta={'python':platform.python_version(),'torch':torch.__version__,'evaluation_images':1437,'folds':5,'pilot_excluded':360,'notes':['Exploratory reuse of final folds, not independent confirmation.','Sign-reflected bounded perturbations, not Gaussian noise; matched L2 energy, not semantic impact.','12 lowest nonconstant SD and 12 highest SD pixels selected from fold training data.','New matched augmentation experiment, not replacement of original final experiment.','All augmented arms 25 epochs and 50% corruption in expectation; motion not in training.','Fold SD is descriptive, not a confidence interval.','Centroid probe is descriptive, not causal proof.']}
    (OUT/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('PASS: fold coverage, record counts, matched energy, paired deltas.')
    for n in ['scaled','raw','floor']: print(n,[round(find(ss['svm'],model=n,region=k)['accuracy_mean']*100,2) for k in REGIONS])
    for n in NAMES: print(n,[round(find(ss['cnn'],model=n,corruption=c,severity=l)['accuracy_mean']*100,2) for c,l in HARD])
    print('Saved',OUT)


def charts(ss):
    s=ss['svm']; fig,axs=plt.subplots(1,2,figsize=(11,4)); pos=np.arange(4)
    for i,n in enumerate(['scaled','raw','floor']):
        p=[find(s,model=n,region=r) for r in REGIONS]
        axs[0].bar(pos+(i-1)*.25,[v['accuracy_mean']*100 for v in p],width=.24,yerr=[v['accuracy_sd']*100 for v in p],capsize=2,label=n)
        axs[1].plot(pos,np.maximum([v['kernel_mean'] for v in p],1e-100),marker='o',label=n)
    axs[0].set(ylabel='Accuracy (%)',ylim=(0,105)); axs[1].set(yscale='log',ylabel='Mean of fold median max kernel (floor 1e-100)')
    for ax in axs: ax.set_xticks(pos,REGIONS); ax.legend(); ax.grid(alpha=.15)
    fig.suptitle('Matched pixel perturbations: equal per-image L2 energy'); save(fig,'01_pixel_intervention.png')
    h=ss['hog']; fig,axs=plt.subplots(1,2,figsize=(10,4)); cs=[c for c,l in HARD]; pp=[find(h,corruption=c,severity=l) for c,l in HARD]
    for key,label in [('orientation_agreement','Axial agreement'),('strong_edge_ratio','Strong-edge magnitude ratio'),('off_edge_share','Off-edge gradient share')]: axs[0].plot(cs,[r[key+'_mean'] for r in pp],marker='o',label=label)
    axs[0].legend(fontsize=8); axs[0].set(title='Gradient diagnostics',ylabel='Ratio or share')
    axs[1].bar(cs[1:],[r['orientation_error_auc_mean'] for r in pp[1:]],yerr=[r['orientation_error_auc_sd'] for r in pp[1:]],capsize=3); axs[1].axhline(.5,ls='--',color='gray'); axs[1].set(title='Orientation loss vs. new HOG errors',ylabel='ROC AUC',ylim=(0,1)); save(fig,'04_hog_diagnostics.png')
    c=ss['cnn']; fig,ax=plt.subplots(figsize=(8,4.3)); mat=np.array([[find(c,model=n,corruption=k,severity=l)['accuracy_mean']*100 for k,l in HARD] for n in NAMES]); im=ax.imshow(mat,vmin=0,vmax=100,cmap='viridis',aspect='auto'); ax.set_xticks(range(4),cs); ax.set_yticks(range(4),NAMES)
    for i in range(4):
        for j in range(4): ax.text(j,i,f'{mat[i,j]:.1f}%',ha='center',va='center',color='white' if mat[i,j]<65 else 'black')
    ax.set_title('Matched augmentation: L3 evaluation, motion never trained'); fig.colorbar(im,ax=ax,label='Accuracy (%)'); save(fig,'05_cross_corruption.png')
    r=ss['representation']; fig,axs=plt.subplots(1,2,figsize=(11,4)); pos=np.arange(3)
    for ax,n in zip(axs,['Clean only','Mixed']):
        for k,l in HARD:
            pp=[find(r,model=n,layer=layer,corruption=k,severity=l) for layer in LAYERS]; ax.plot(pos,[v['centroid_accuracy_mean']*100 for v in pp],marker='o',label=k)
        ax.set(xticks=pos,xticklabels=LAYERS,ylim=(0,105),ylabel='Clean-train centroid accuracy (%)',title=n); ax.legend(); ax.grid(alpha=.2)
    fig.suptitle('Auxiliary representation probe (not CNN classifier)'); save(fig,'06_representation_probe.png')


if __name__=='__main__': main()
