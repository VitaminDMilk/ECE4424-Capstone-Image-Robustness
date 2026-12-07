"""Check output completeness, fold coverage, and metric consistency."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent / 'final_results'

def read(name):
    with (ROOT / (name + '.csv')).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

def main():
    y = load_digits().target
    pool, pilot = train_test_split(np.arange(len(y)), test_size=.2, random_state=4424, stratify=y)
    ix = read('evaluation_indices')
    assigned = {int(r['dataset_index']):int(r['fold']) for r in ix}
    assert len(ix) == len(assigned) == 1437
    assert set(assigned) == set(pool) and not set(assigned).intersection(pilot)
    pred = defaultdict(list)
    for r in read('predictions'):
        k = (int(r['fold']), r['model'], r['corruption'], int(r['severity']))
        i = int(r['dataset_index'])
        assert assigned[i] == k[0] and y[i] == int(r['true'])
        pred[k].append((i, int(r['true']), int(r['predicted'])))
    metrics = read('fold_metrics')
    assert len(metrics) == len(pred) == 350
    for r in metrics:
        key = (int(r['fold']),r['model'],r['corruption'],int(r['severity']))
        a = np.array(pred[key]); assert len(a) == len(set(a[:,0])) == int(r['n_test'])
        assert set(a[:,0]) == {i for i,f in assigned.items() if f==key[0]}
        assert (a[:,1]==a[:,2]).sum() == int(r['correct'])
        assert np.isclose((a[:,1]==a[:,2]).mean(),float(r['accuracy']))
        assert np.isclose(f1_score(a[:,1],a[:,2],average='macro'),float(r['macro_f1']))
    assert len(read('gamma_fold')) == 180
    assert len(read('kernel_fold')) == 150
    assert len(read('feature_fold')) == 180
    assert len(read('latency_fold')) == 35
    assert len(list((ROOT/'figures').glob('*.png'))) == 6
    print(f'PASS: {len(ix)} unique evaluation images; 360 pilot images excluded.')
    print(f'PASS: {len(metrics)} fold/model/condition records and {sum(map(len,pred.values()))} predictions verified.')
    print('PASS: accuracy, macro-F1, diagnostic records, and six output figures.')

if __name__=='__main__':
    main()
