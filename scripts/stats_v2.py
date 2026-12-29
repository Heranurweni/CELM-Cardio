"""CELM-Cardio — statistical analysis from the released per-image predictions.

Reproduces model selection on the meta partition, the test metrics (Tables 4-5), and all paired
comparisons using a patient-cluster bootstrap (images of the same patient are resampled together).
Usage:  python stats_v2.py --results ../results --out ../stats
"""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss

ap = argparse.ArgumentParser()
ap.add_argument('--results', default='results'); ap.add_argument('--out', default='stats')
ap.add_argument('--n_boot', type=int, default=2000); ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()
R, OUT, B, SEED = a.results, a.out, a.n_boot, a.seed
os.makedirs(OUT, exist_ok=True)

BASE = ['EfficientNetB4', 'DenseNet121', 'ResNet50V2', 'Mean', 'FPPR', 'XGB(BB)', 'XGB(BB+FPPR)']
CONFIGS = BASE + [c + ' +TTA' for c in BASE]
FINAL = 'FPPR +TTA'


def col(cfg, split):
    tta = cfg.endswith(' +TTA'); b = cfg.replace(' +TTA', '')
    name = {'XGB(BB)': 'XGB_BB', 'XGB(BB+FPPR)': 'XGB_BB_FPPR'}.get(b, b)
    c = f'p_{name}' + ('_tta' if tta else '')
    if split == 'meta' and b.startswith('XGB'):
        c += '_oof'                                   # nested-CV out-of-fold predictions on meta
    return c


def youden(y, p):
    f, t, th = roc_curve(y, p); return float(np.clip(th[np.argmax(t - f)], 0, 1))


def ece(y, p, nb=10):
    bins = np.linspace(0, 1, nb + 1); idx = np.clip(np.digitize(p, bins[1:-1]), 0, nb - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(nb) if (idx == b).any()))


def point(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    tp = ((yh == 1) & (y == 1)).sum(); tn = ((yh == 0) & (y == 0)).sum()
    fp = ((yh == 1) & (y == 0)).sum(); fn = ((yh == 0) & (y == 1)).sum()
    return {'AUC': roc_auc_score(y, p), 'Accuracy': (tp + tn) / len(y), 'Sensitivity': tp / (tp + fn),
            'Specificity': tn / (tn + fp), 'Brier': brier_score_loss(y, p), 'ECE': ece(y, p),
            'TP': int(tp), 'FN': int(fn), 'FP': int(fp), 'TN': int(tn)}


def boot_idx(y, groups, n=B, seed=SEED):
    """Patient-cluster bootstrap indices (same generator as the training notebook)."""
    rng = np.random.default_rng(seed); ug = np.unique(groups)
    by = {g: np.where(groups == g)[0] for g in ug}; out = []
    while len(out) < n:
        idx = np.concatenate([by[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        if len(np.unique(y[idx])) == 2:
            out.append(idx)
    return out


def boot_p(est, draws):
    """Two-sided bootstrap p-value for H0: difference = 0 (null-shifted distribution)."""
    d = np.asarray(draws) - est
    return float((1 + np.sum(np.abs(d) >= abs(est))) / (len(d) + 1))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(run, 1.0)
    return adj


def ci(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


meta = pd.read_csv(f'{R}/predictions_meta.csv'); test = pd.read_csv(f'{R}/predictions_test.csv')
y_m, y_t = meta.y_true.values, test.y_true.values
g_t = test.patient_id.values

# ── 1. Model selection on the meta partition ────────────────────────────────
rows = []
for c in CONFIGS:
    p = meta[col(c, 'meta')].values
    rows.append({'Config': c, 'meta_AUC': roc_auc_score(y_m, p), 'meta_Brier': brier_score_loss(y_m, p),
                 'threshold_Youden_meta': youden(y_m, p)})
sel = pd.DataFrame(rows)
sel['meta_AUC_4dp'] = sel.meta_AUC.round(4)
sel = sel.sort_values(['meta_AUC_4dp', 'meta_Brier'], ascending=[False, True]).reset_index(drop=True)
sel['rank'] = np.arange(1, len(sel) + 1)
assert sel.Config.iloc[0] == FINAL, sel.head()
sel.to_csv(f'{OUT}/meta_selection.csv', index=False)
THR = dict(zip(sel.Config, sel.threshold_Youden_meta))

# ── 2. Test metrics (0.5 and frozen meta threshold) with cluster-bootstrap CIs ─
BI = boot_idx(y_t, g_t)
P = {c: test[col(c, 'test')].values for c in CONFIGS}
BOOT = {}
trow = []
for c in CONFIGS:
    p = P[c]; pt = point(y_t, p); op = point(y_t, p, THR[c])
    bs = {m: np.array([point(y_t[i], p[i])[m] for i in BI]) for m in ['AUC', 'Accuracy', 'Sensitivity', 'Specificity', 'Brier', 'ECE']}
    BOOT[c] = bs
    r = {'Config': c, 'final': c == FINAL, 'threshold_meta': THR[c]}
    for m in bs:
        r[m] = pt[m]; r[m + '_lo'], r[m + '_hi'] = ci(bs[m])
    r.update({f'{k}@0.5': pt[k] for k in ['TP', 'FN', 'FP', 'TN']})
    r.update({'Sensitivity@thr': op['Sensitivity'], 'Specificity@thr': op['Specificity'],
              **{f'{k}@thr': op[k] for k in ['TP', 'FN', 'FP', 'TN']}})
    trow.append(r)
pd.DataFrame(trow).to_csv(f'{OUT}/test_metrics.csv', index=False)

# ── 3. Paired comparisons, patient-cluster bootstrap, Holm within each family ──
FAM = {
    'F1_final_vs_all': [(FINAL, c) for c in CONFIGS if c != FINAL],
    'F2_fusion_ablation_plain': [('FPPR', 'Mean'), ('XGB(BB)', 'Mean'), ('XGB(BB+FPPR)', 'FPPR'), ('XGB(BB+FPPR)', 'XGB(BB)')],
    'F3_TTA_effect': [(c + ' +TTA', c) for c in BASE],
}
crow = []
for fam, pairs in FAM.items():
    block = []
    for A, Bc in pairs:
        r = {'family': fam, 'A': A, 'B': Bc}
        for m in ['AUC', 'Accuracy', 'Sensitivity', 'Specificity']:
            est = point(y_t, P[A])[m] - point(y_t, P[Bc])[m]
            draws = BOOT[A][m] - BOOT[Bc][m]
            r[f'd{m}'] = est; r[f'd{m}_lo'], r[f'd{m}_hi'] = ci(draws); r[f'p_{m}'] = boot_p(est, draws)
        block.append(r)
    for m in ['AUC', 'Accuracy']:
        adj = holm([b[f'p_{m}'] for b in block])
        for b, v in zip(block, adj):
            b[f'p_{m}_Holm'] = float(v)
    crow += block
cmp_df = pd.DataFrame(crow); cmp_df.to_csv(f'{OUT}/paired_comparisons_cluster_bootstrap.csv', index=False)

# ── 4. CTR baseline on exactly matched cases ─────────────────────────────────
ctr = pd.read_csv(f'{R}/ctr_measurements.csv')
out_ctr = {}
t = test.merge(ctr[ctr.set == 'test'][['file', 'ok', 'qc_reason', 'CTR']], on='file', how='left', validate='1:1')
pf = t[col(FINAL, 'test')].values
t['outcome'] = np.where(t.y_true == 1, np.where(pf >= .5, 'TP', 'FN'), np.where(pf >= .5, 'FP', 'TN'))
ok = t.ok.astype(bool).values
yq, gq, cq, pq = t.y_true.values[ok], t.patient_id.values[ok], t.CTR.values[ok], pf[ok]
biq = boot_idx(yq, gq)
auc_ctr, auc_mod = roc_auc_score(yq, cq), roc_auc_score(yq, pq)
d_ctr = np.array([roc_auc_score(yq[i], cq[i]) for i in biq]); d_mod = np.array([roc_auc_score(yq[i], pq[i]) for i in biq])
rho = pd.Series(pq).corr(pd.Series(cq), method='spearman')
rho_b = np.array([pd.Series(pq[i]).corr(pd.Series(cq[i]), method='spearman') for i in biq[:500]])


def med_diff(mask_a, mask_b, idxs):
    out = []
    for i in idxs:
        a_, b_ = cq[i][mask_a[i]], cq[i][mask_b[i]]
        if len(a_) and len(b_):
            out.append(np.median(a_) - np.median(b_))
    return np.array(out)


oc = t.outcome.values[ok]
cls_diff = np.median(cq[yq == 1]) - np.median(cq[yq == 0]); cls_b = med_diff(yq == 1, yq == 0, biq)
fn_tp = np.median(cq[oc == 'FN']) - np.median(cq[oc == 'TP']); fn_tp_b = med_diff(oc == 'FN', oc == 'TP', biq)
out_ctr['nih_test'] = {
    'n_total': int(len(t)), 'n_qc_pass': int(ok.sum()), 'n_patients_qc_pass': int(len(np.unique(gq))),
    'qc_pass_class_counts': {'cardiomegaly': int((yq == 1).sum()), 'non_cardiomegaly': int((yq == 0).sum())},
    'excluded': t.loc[~ok, ['file', 'y_true', 'outcome', 'qc_reason']].to_dict('records'),
    'auc_ctr': auc_ctr, 'auc_ctr_ci': ci(d_ctr), 'auc_model_same_cases': auc_mod, 'auc_model_ci': ci(d_mod),
    'auc_model_all_628': roc_auc_score(t.y_true, pf),
    'dAUC_model_minus_ctr': auc_mod - auc_ctr, 'dAUC_ci': ci(d_mod - d_ctr), 'dAUC_p': boot_p(auc_mod - auc_ctr, d_mod - d_ctr),
    'spearman_rho': float(rho), 'spearman_rho_ci': ci(rho_b),
    'median_ctr_cardio_minus_non': float(cls_diff), 'median_diff_ci': ci(cls_b), 'median_diff_p': boot_p(cls_diff, cls_b),
    'median_ctr_FN_minus_TP': float(fn_tp), 'FN_TP_ci': ci(fn_tp_b), 'FN_TP_p': boot_p(fn_tp, fn_tp_b),
    'medians': {k: float(np.median(cq[oc == k])) for k in ['TP', 'FN', 'FP', 'TN']},
    'n_by_outcome': {k: int((oc == k).sum()) for k in ['TP', 'FN', 'FP', 'TN']},
    'rule_0.50': {'sensitivity': float(((cq > .5) & (yq == 1)).sum() / (yq == 1).sum()),
                  'specificity': float(((cq <= .5) & (yq == 0)).sum() / (yq == 0).sum())},
    'clustering': 'patient-cluster bootstrap, %d resamples, seed %d' % (B, SEED),
}

chB = pd.read_csv(f'{R}/predictions_chexpert_B.csv').merge(
    ctr[ctr.set == 'chexpert_B'][['file', 'ok', 'qc_reason', 'CTR']], on='file', how='left', validate='1:1')
okB = chB.ok.astype(bool).values
yB, cB, pB, vB = chB.y_true.values[okB], chB.CTR.values[okB], chB[col(FINAL, 'test')].values[okB], chB.view.values[okB]
rng = np.random.default_rng(SEED)
bB = [i for i in (rng.integers(0, len(yB), len(yB)) for _ in range(B)) if len(np.unique(yB[i])) == 2]
dcB = np.array([roc_auc_score(yB[i], cB[i]) for i in bB]); dmB = np.array([roc_auc_score(yB[i], pB[i]) for i in bB])
out_ctr['chexpert_B'] = {
    'n_total': int(len(chB)), 'n_qc_pass': int(okB.sum()),
    'qc_pass_class_counts': {'cardiomegaly': int((yB == 1).sum()), 'non_cardiomegaly': int((yB == 0).sum())},
    'excluded_by_class': chB.loc[~okB, 'y_true'].value_counts().to_dict(),
    'excluded_by_view': chB.loc[~okB, 'view'].value_counts().to_dict(),
    'auc_ctr': roc_auc_score(yB, cB), 'auc_ctr_ci': ci(dcB),
    'auc_model_same_cases': roc_auc_score(yB, pB), 'auc_model_ci': ci(dmB),
    'auc_model_all_2000': roc_auc_score(chB.y_true, chB[col(FINAL, 'test')]),
    'dAUC_model_minus_ctr': roc_auc_score(yB, pB) - roc_auc_score(yB, cB), 'dAUC_ci': ci(dmB - dcB),
    'dAUC_p': boot_p(roc_auc_score(yB, pB) - roc_auc_score(yB, cB), dmB - dcB),
    'by_view': {v: {'n': int((vB == v).sum()), 'n_cardio': int(((vB == v) & (yB == 1)).sum()),
                    'auc_ctr': roc_auc_score(yB[vB == v], cB[vB == v]), 'auc_model': roc_auc_score(yB[vB == v], pB[vB == v]),
                    'median_ctr_cardio': float(np.median(cB[(vB == v) & (yB == 1)])),
                    'median_ctr_non': float(np.median(cB[(vB == v) & (yB == 0)])),
                    'rule_0.50_sens': float(((cB > .5) & (vB == v) & (yB == 1)).sum() / ((vB == v) & (yB == 1)).sum()),
                    'rule_0.50_spec': float(((cB <= .5) & (vB == v) & (yB == 0)).sum() / ((vB == v) & (yB == 0)).sum())}
                for v in ['PA', 'AP']},
    'clustering': 'one image per patient; ordinary bootstrap = patient bootstrap',
}
json.dump(out_ctr, open(f'{OUT}/ctr_matched.json', 'w'), indent=1, default=float)

# ── 5. External cohorts: composition, overlap and per-view discrimination ──────
ext = {}
EA = pd.read_csv(f'{R}/predictions_chexpert_A.csv'); EB = pd.read_csv(f'{R}/predictions_chexpert_B.csv')
for name, E in [('A', EA), ('B', EB)]:
    y, pe = E.y_true.values, E[col(FINAL, 'test')].values
    rng = np.random.default_rng(SEED); bi = [i for i in (rng.integers(0, len(y), len(y)) for _ in range(B))]
    d = {'n': int(len(E)), 'patients': int(E.patient.nunique()),
         'strata': {f'{v}_{"cardio" if k else "non"}': int(n) for (v, k), n in E.groupby(['view', 'y_true']).size().items()},
         'auc': roc_auc_score(y, pe), 'auc_ci': ci([roc_auc_score(y[i], pe[i]) for i in bi])}
    for v in ['PA', 'AP']:
        m = E.view.values == v
        d[f'auc_{v}'] = roc_auc_score(y[m], pe[m])
    # TTA effect on the external cohort
    pn = E[col('FPPR', 'test')].values
    dd = np.array([roc_auc_score(y[i], pe[i]) - roc_auc_score(y[i], pn[i]) for i in bi])
    est = roc_auc_score(y, pe) - roc_auc_score(y, pn)
    d['dAUC_FPPR_TTA_minus_FPPR'] = est; d['dAUC_TTA_ci'] = ci(dd); d['dAUC_TTA_p'] = boot_p(est, dd)
    ext[name] = d
ext['overlap'] = {'patients_in_both': len(set(EA.patient) & set(EB.patient)),
                  'identical_images_in_both': len(set(EA.file.str.split('/').str[-1]) & set(EB.file.str.split('/').str[-1]))}
json.dump(ext, open(f'{OUT}/external_cohorts.json', 'w'), indent=1, default=float)
print('Saved to', OUT)
print(sel[['rank', 'Config', 'meta_AUC', 'meta_Brier', 'threshold_Youden_meta']].to_string(index=False))
