"""Extra paired patient-cluster bootstrap comparisons per seed (same rules as stats_v2: 2000 resamples, seed 42,
null-centred two-sided p). Usage: python extra_cmp.py results_dir"""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata
R = sys.argv[1]
def auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
PAIRS = [('FPPR·EffT +TTA', 'EfficientNetB4-tuned +TTA'), ('FPPR·EffT +TTA', 'DenseNet121 +TTA'),
         ('FPPR·EffT +TTA', 'FPPR +TTA'), ('FPPR·EffT +TTA', 'FPPR·2BB +TTA'), ('XGB(BB·EffT)', 'FPPR·EffT'),
         ('FPPR +TTA', 'DenseNet121 +TTA'), ('FPPR·2BB +TTA', 'DenseNet121 +TTA'), ('FPPR +TTA', 'FPPR'),
         ('FPPR·EffT +TTA', 'FPPR·EffT'), ('EfficientNetB4-tuned +TTA', 'ConvNeXtTiny +TTA'), ('DenseNet121 +TTA', 'ConvNeXtTiny +TTA')]
rows = []
for seed in (42, 1, 2):
    d = pd.read_csv(f'{R}/predictions_test_seed{seed}.csv'); y = d.y.values.astype(int)
    pats = d.patient.unique(); idx = {p: np.where(d.patient.values == p)[0] for p in pats}
    rng = np.random.default_rng(42); boots = [np.concatenate([idx[p] for p in rng.choice(pats, len(pats))]) for _ in range(2000)]
    for a, b in PAIRS:
        A, B = d[a].values, d[b].values; obs = auc(y, A) - auc(y, B)
        bs = np.array([auc(y[i], A[i]) - auc(y[i], B[i]) for i in boots])
        p = min(1.0, (np.abs(bs - bs.mean()) >= abs(obs)).mean() * 1 + 1 / 2001) if True else None
        p = (1 + (np.abs(bs - bs.mean()) >= abs(obs)).sum()) / 2001
        rows.append({'seed': seed, 'A': a, 'B': b, 'AUC_A': auc(y, A), 'AUC_B': auc(y, B), 'dAUC': obs,
                     'lo': np.percentile(bs, 2.5), 'hi': np.percentile(bs, 97.5), 'p_boot': p})
out = pd.DataFrame(rows); out.to_csv('extra_comparisons_by_seed.csv', index=False)
pd.set_option('display.width', 220)
print(out.round(4).to_string(index=False))
print(out.groupby(['A', 'B']).dAUC.agg(['mean', 'std', 'min', 'max']).round(4).to_string())
