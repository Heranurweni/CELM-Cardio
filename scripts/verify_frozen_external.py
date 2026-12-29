"""Checks that the CheXpert predictions were produced by the frozen NIH-derived fusion: FPPR weights from
val_acc_fppr.json and the released XGBoost pickles applied to the CheXpert backbone probabilities.
Usage: python verify_frozen_external.py --results ../results --models ../models
"""
import argparse, json, os, pickle
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument('--results', default='results'); ap.add_argument('--models', default='models'); ap.add_argument('--out', default='stats')
a = ap.parse_args()
W = json.load(open(os.path.join(a.results, 'val_acc_fppr.json')))['fppr_weights']
out = {}
for coh in ('A', 'B'):
    d = pd.read_csv(os.path.join(a.results, f'predictions_chexpert_{coh}.csv'))
    r = {}
    for s in ('', '_tta'):
        pe, pdn, pr = d[f'p_EfficientNetB4{s}'], d[f'p_DenseNet121{s}'], d[f'p_ResNet50V2{s}']
        fppr = W['eff'] * pe + W['den'] * pdn + W['res'] * pr
        r[f'FPPR{s}_max_abs_diff'] = float(np.abs(fppr - d[f'p_FPPR{s}']).max())
        P = [np.c_[1 - x, x] for x in (pe, pdn, pr)]
        for name, wf in (('XGB_BB', False), ('XGB_BB_FPPR', True)):
            f = os.path.join(a.models, f'xgb_{name}{s}.pkl')
            if not os.path.exists(f):
                continue
            X = np.concatenate(P + ([W['eff'] * P[0] + W['den'] * P[1] + W['res'] * P[2]] if wf else []), axis=1)
            p = pickle.load(open(f, 'rb')).predict_proba(X)[:, 1]
            r[f'{name}{s}_max_abs_diff'] = float(np.abs(p - d[f'p_{name}{s}']).max())
    out[coh] = r
    print(coh, {k: f'{v:.1e}' for k, v in r.items()})
os.makedirs(a.out, exist_ok=True)
json.dump(out, open(os.path.join(a.out, 'frozen_external_check.json'), 'w'), indent=1)
