"""Re-runs the nested, patient-grouped XGBoost procedure on the released meta-partition predictions,
writes the fold manifest, and compares the out-of-fold predictions and refitted test predictions with
the released ones.  Usage: python xgb_nested_cv.py --results ../results --out ../stats
"""
import argparse, json, os
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser(); ap.add_argument('--results', default='results'); ap.add_argument('--out', default='stats')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
SEED, CV_FOLDS = 42, 5
GRID = {'max_depth': [2, 3, 4], 'n_estimators': [100, 300], 'learning_rate': [0.05], 'min_child_weight': [1, 5]}
cfg = json.load(open(os.path.join(a.results, 'val_acc_fppr.json')))
W = cfg['fppr_weights']

meta = pd.read_csv(os.path.join(a.results, 'predictions_meta.csv'))
test = pd.read_csv(os.path.join(a.results, 'predictions_test.csv'))
y, g = meta.y_true.values, meta.patient_id.values


def feats(df, tta, with_fppr):
    s = '_tta' if tta else ''
    P = [np.c_[1 - df[f'p_{k}{s}'], df[f'p_{k}{s}']] for k in ('eff', 'den', 'res')]
    if with_fppr:
        P.append(W['eff'] * P[0] + W['den'] * P[1] + W['res'] * P[2])
    return np.concatenate(P, axis=1)


def make_xgb(yy):
    spw = float((yy == 0).sum()) / max(float((yy == 1).sum()), 1)
    return xgb.XGBClassifier(subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
                             eval_metric='logloss', random_state=SEED, n_jobs=-1)


outer = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
inner = StratifiedGroupKFold(n_splits=CV_FOLDS - 1, shuffle=True, random_state=SEED)

# fold manifest (identical for all meta-learners: depends only on labels, patients and seed)
man = meta[['file', 'patient_id', 'y_true']].copy(); man['outer_fold'] = -1
for k, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y, g)):
    man.loc[te, 'outer_fold'] = k
    ytr, gtr = y[tr], g[tr]
    col = np.full(len(y), -1)
    for j, (_, te_in) in enumerate(inner.split(np.zeros(len(tr)), ytr, gtr)):
        col[tr[te_in]] = j
    man[f'inner_fold_when_outer_{k}_held_out'] = col
assert man.groupby('patient_id').outer_fold.nunique().max() == 1
man.to_csv(os.path.join(a.out, 'meta_fold_manifest.csv'), index=False)

rows = []
for name, tta, wf, col_oof, col_test in [('XGB(BB)', False, False, 'p_XGB_BB_oof', 'p_XGB_BB'),
                                         ('XGB(BB+FPPR)', False, True, 'p_XGB_BB_FPPR_oof', 'p_XGB_BB_FPPR'),
                                         ('XGB(BB) +TTA', True, False, 'p_XGB_BB_tta_oof', 'p_XGB_BB_tta'),
                                         ('XGB(BB+FPPR) +TTA', True, True, 'p_XGB_BB_FPPR_tta_oof', 'p_XGB_BB_FPPR_tta')]:
    X, Xt = feats(meta, tta, wf), feats(test, tta, wf)
    oof = np.zeros(len(y)); inner_best = []
    for k, (tr, te) in enumerate(outer.split(X, y, g)):
        gs = GridSearchCV(make_xgb(y[tr]), GRID, scoring='roc_auc', cv=inner, n_jobs=1)
        gs.fit(X[tr], y[tr], groups=g[tr]); oof[te] = gs.predict_proba(X[te])[:, 1]
        inner_best.append({'outer_fold': k, **gs.best_params_, 'inner_cv_auc': gs.best_score_})
    gs = GridSearchCV(make_xgb(y), GRID, scoring='roc_auc', cv=outer, n_jobs=1, refit=True)
    gs.fit(X, y, groups=g); pt = gs.best_estimator_.predict_proba(Xt)[:, 1]
    rows.append({'config': name, 'final_params': gs.best_params_, 'final_cv_auc_meta': gs.best_score_,
                 'oof_auc_meta': roc_auc_score(y, oof),
                 'max_abs_diff_oof_vs_released': float(np.abs(oof - meta[col_oof]).max()),
                 'max_abs_diff_test_vs_released': float(np.abs(pt - test[col_test]).max()),
                 'inner_selection_per_outer_fold': inner_best})
    print(f"{name:20s} params={gs.best_params_}  OOF meta AUC={roc_auc_score(y, oof):.4f}  "
          f"max|Δ| OOF={rows[-1]['max_abs_diff_oof_vs_released']:.2e}  test={rows[-1]['max_abs_diff_test_vs_released']:.2e}")
json.dump(rows, open(os.path.join(a.out, 'xgb_nested_cv_audit.json'), 'w'), indent=1, default=float)
