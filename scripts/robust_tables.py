"""Builds the robustness tables (Table 7: AUC across seeds; Table 8: paired differences across seeds).
NIH: patient-cluster bootstrap (2000, seed 42), Holm within each seed over the listed pairs.
CheXpert: DeLong results from the CheXpert notebook (Holm within seed and cohort over its own family).
Usage: python robust_tables.py v9_results_dir chexpert_results_dir out_dir"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import rankdata
R9, RC, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
def auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj
PAIRS = [('FPPR·EffT +TTA', 'EfficientNetB4-tuned +TTA'), ('FPPR·EffT +TTA', 'FPPR +TTA'), ('FPPR·EffT +TTA', 'FPPR·2BB +TTA'),
         ('FPPR·2BB +TTA', 'FPPR +TTA'), ('FPPR +TTA', 'DenseNet121 +TTA'), ('XGB(BB·EffT) +TTA', 'FPPR·EffT +TTA'),
         ('EfficientNetB4-tuned +TTA', 'EfficientNetB4 +TTA'), ('EfficientNetB4-tuned +TTA', 'ConvNeXtTiny +TTA'),
         ('FPPR +TTA', 'FPPR'), ('FPPR·EffT +TTA', 'FPPR·EffT'), ('EfficientNetB4-tuned +TTA', 'EfficientNetB4-tuned')]
rows = []
for seed in (42, 1, 2):
    d = pd.read_csv(f'{R9}/predictions_test_seed{seed}.csv'); y = d.y.values.astype(int)
    pats = d.patient.unique(); idx = {p: np.where(d.patient.values == p)[0] for p in pats}
    rng = np.random.default_rng(42); boots = [np.concatenate([idx[p] for p in rng.choice(pats, len(pats))]) for _ in range(2000)]
    tmp = []
    for a, b in PAIRS:
        A, B = d[a].values, d[b].values; obs = auc(y, A) - auc(y, B)
        bs = np.array([auc(y[i], A[i]) - auc(y[i], B[i]) for i in boots])
        tmp.append({'seed': seed, 'cohort': 'NIH', 'A': a, 'B': b, 'dAUC': obs, 'lo': np.percentile(bs, 2.5),
                    'hi': np.percentile(bs, 97.5), 'p': (1 + (np.abs(bs - bs.mean()) >= abs(obs)).sum()) / 2001})
    for r, pa in zip(tmp, holm([r['p'] for r in tmp])):
        r['p_holm'] = pa
    rows += tmp
nih = pd.DataFrame(rows)
ext = pd.read_csv(f'{RC}/ext_pairs_by_seed.csv')
ext = ext[[(a, b) in PAIRS for a, b in zip(ext.A, ext.B)]].drop_duplicates(['seed', 'cohort', 'A', 'B'])
allp = pd.concat([nih, ext[['seed', 'cohort', 'A', 'B', 'dAUC', 'lo', 'hi', 'p', 'p_holm']]])
allp.to_csv(f'{OUT}/paired_by_seed_all.csv', index=False)
g = allp.groupby(['A', 'B', 'cohort'])
t9 = g.agg(mean=('dAUC', 'mean'), mn=('dAUC', 'min'), mx=('dAUC', 'max'), sig=('p_holm', lambda p: int((p < .05).sum())),
           n=('p_holm', 'size')).reset_index()
t9['cell'] = [f"{m:+.3f} ({a:+.3f} to {b:+.3f}); {s}/{n}" for m, a, b, s, n in zip(t9['mean'], t9.mn, t9.mx, t9.sig, t9.n)]
t9w = t9.pivot_table(index=['A', 'B'], columns='cohort', values='cell', aggfunc='first')[['NIH', 'A', 'B']]
t9w = t9w.reindex(PAIRS); t9w.to_csv(f'{OUT}/table8_paired_by_seed.csv')
# Table 8
sv = pd.read_csv(f'{R9}/seed_variability.csv').set_index('Config')
es = pd.read_csv(f'{RC}/ext_summary_across_seeds.csv')
CF = ['EfficientNetB4 +TTA', 'DenseNet121 +TTA', 'ResNet50V2 +TTA', 'EfficientNetB4-tuned +TTA', 'ConvNeXtTiny +TTA',
      'FPPR +TTA', 'FPPR·2BB +TTA', 'FPPR·EffT +TTA', 'XGB(BB+FPPR) +TTA', 'XGB(BB·EffT) +TTA']
t8 = []
for c in CF:
    r = {'Config': c, 'NIH': f"{sv.loc[c, 'AUC_mean']:.3f} ± {sv.loc[c, 'AUC_sd']:.3f} ({sv.loc[c, 'AUC_min']:.3f}–{sv.loc[c, 'AUC_max']:.3f})"}
    for co in 'AB':
        e = es[(es.cohort == co) & (es.Config == c)].iloc[0]
        r[co] = f"{e.AUC_mean:.3f} ± {e.AUC_sd:.3f} ({e.AUC_min:.3f}–{e.AUC_max:.3f})"
    t8.append(r)
t8 = pd.DataFrame(t8); t8.to_csv(f'{OUT}/table7_seeds.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
print(t8.to_string(index=False)); print(t9w.to_string())
