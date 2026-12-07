"""Check saved follow-up records without retraining models."""
import csv
from pathlib import Path
from collections import defaultdict
import math
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, StratifiedKFold

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'deep_results'

def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf-8',newline='') as f: return list(csv.DictReader(f))

def main():
    y=load_digits().target
    pool,pilot=train_test_split(np.arange(len(y)),test_size=.2,random_state=4424,stratify=y)
    expected={int(pool[i]):f for f,(_,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=1207).split(pool,y[pool]),1) for i in te}
    indices=read('evaluation_indices'); actual={int(r['dataset_index']):int(r['fold']) for r in indices}
    assert len(indices)==1437 and actual==expected and not set(actual)&set(pilot)
    predictions=read('cnn_predictions'); groups=defaultdict(dict)
    for r in predictions:
        f,i=int(r['fold']),int(r['dataset_index']); key=(f,r['model'],r['corruption'],int(r['severity']))
        assert expected[i]==f and int(r['true'])==y[i] and 0<=int(r['predicted'])<=9 and i not in groups[key]
        groups[key][i]=int(r['predicted'])==y[i]
    assert len(predictions)==22992 and len(groups)==80
    rows=read('cnn_fold'); assert len(rows)==80
    for r in rows:
        f=int(r['fold']); key=(f,r['model'],r['corruption'],int(r['severity'])); g=groups[key]
        assert set(g)=={i for i,v in expected.items() if v==f}
        assert len(g)==int(r['n']) and math.isclose(sum(g.values())/len(g),float(r['accuracy']),abs_tol=1e-10)
    pairs=read('paired_fold'); assert len(pairs)==60
    for r in pairs:
        f,c,l=int(r['fold']),r['corruption'],int(r['severity']); a=groups[f,'Clean only',c,l]; b=groups[f,r['model'],c,l]
        improved=sum(not a[i] and b[i] for i in a); worsened=sum(a[i] and not b[i] for i in a)
        assert improved==int(r['improved']) and worsened==int(r['worsened'])
        assert math.isclose((improved-worsened)/len(a),float(r['delta']),abs_tol=1e-10)
    svm=read('svm_fold'); assert len(svm)==60
    for f in range(1,6):
        for model in ['scaled','raw','floor']:
            e=[float(r['raw_energy']) for r in svm if int(r['fold'])==f and r['model']==model and r['region']!='clean']
            assert len(e)==3 and np.allclose(e,e[0],atol=1e-6)
    masks=read('pixel_masks'); assert len(masks)==320
    for f in range(1,6):
        rows=[r for r in masks if int(r['fold'])==f]
        for region in ['low SD','high SD']: assert sum(r['region']==region for r in rows)==12
    assert len(read('hog_fold'))==20 and len(read('representation_fold'))==240
    assert len(list((OUT/'figures').glob('*.png')))==6
    print('PASS: 1437 evaluation images, exact original fold assignment; pilot test excluded.')
    print('PASS: 22992 CNN predictions, 80 accuracy records and 60 paired comparisons.')
    print('PASS: saved energy checks, pixel mask counts, diagnostic rows and six figures.')
    print('Note: per-image energy assertions are performed during experiment execution.')

if __name__=='__main__': main()
