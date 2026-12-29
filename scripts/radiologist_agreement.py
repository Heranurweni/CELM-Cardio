"""Agreement between the automated CTR and the radiologist CTR (ICC(A,1), Bland-Altman, kappa at 0.50,
patient-cluster bootstrap 2000/seed 42). Usage: python radiologist_agreement.py radiologist/radiologist_reading1.csv radiologist/sample_key.csv
Writes agreement.json, paired_ctr.csv and merged_all.csv in the current folder."""
import sys, json, numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from scipy import stats
rad = pd.read_csv(sys.argv[1])  # radiologist/radiologist_reading1.csv
key = pd.read_csv(sys.argv[2])
rad.columns = ['code','MHD_r','MTD_r','CTR_r','layak','kesan','catatan']
d = key.merge(rad, on='code')
d['patient'] = np.where(d.source=='NIH', d.file.str.extract(r'/(\d{8})_')[0], d.file.str.extract(r'(patient\d+)')[0])
d['rad_ok'] = d.layak.eq('yes'); d['auto_ok'] = d.ok.astype(str).eq('True') & d.CTR.notna()
out = {}
def icc(a, b):  # two-way random, absolute agreement, single measure ICC(2,1) and consistency ICC(3,1)
    Y = np.c_[a, b]; n, k = Y.shape; m = Y.mean()
    msr = k*((Y.mean(1)-m)**2).sum()/(n-1); msc = n*((Y.mean(0)-m)**2).sum()/(k-1)
    sse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + m)**2).sum(); mse = sse/((n-1)*(k-1))
    return (msr-mse)/(msr+(k-1)*mse+k*(msc-mse)/n), (msr-mse)/(msr+(k-1)*mse)
def summ(s, label, B=2000, seed=42):
    a, b = s.CTR.values, s.CTR_r.values; diff = a-b
    r = {'n': int(len(s)), 'patients': int(s.patient.nunique())}
    r['ICC_A1'], r['ICC_C1'] = icc(a, b)
    r['pearson_r'] = stats.pearsonr(a, b)[0]; r['spearman'] = stats.spearmanr(a, b)[0]
    r['bias'] = diff.mean(); sd = diff.std(ddof=1); r['LoA_lo'], r['LoA_hi'] = r['bias']-1.96*sd, r['bias']+1.96*sd
    r['MAE'] = np.abs(diff).mean(); r['within_0.05_pct'] = 100*np.mean(np.abs(diff) <= .05)
    ya, yb = (a > .5).astype(int), (b > .5).astype(int)
    r['kappa_0.50'] = cohen_kappa_score(ya, yb) if len(set(ya) | set(yb)) > 1 else np.nan
    r['pct_agree_0.50'] = 100*np.mean(ya == yb)
    r['auto_gt050_pct'] = 100*ya.mean(); r['rad_gt050_pct'] = 100*yb.mean()
    # patient-cluster bootstrap
    rng = np.random.default_rng(seed); pats = s.patient.unique(); g = {p: np.where(s.patient.values == p)[0] for p in pats}
    bs = {'ICC_A1': [], 'bias': [], 'kappa_0.50': []}
    for _ in range(B):
        idx = np.concatenate([g[p] for p in rng.choice(pats, len(pats))])
        aa, bb = a[idx], b[idx]; bs['ICC_A1'].append(icc(aa, bb)[0]); bs['bias'].append((aa-bb).mean())
        x, y = (aa > .5).astype(int), (bb > .5).astype(int)
        bs['kappa_0.50'].append(cohen_kappa_score(x, y) if len(set(x) | set(y)) > 1 else np.nan)
    for k, v in bs.items(): r[k+'_CI'] = [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    r['bias_p_ttest'] = stats.ttest_1samp(diff, 0).pvalue if len(s) > 2 else np.nan
    out[label] = {k: (float(v) if not isinstance(v, list) else v) for k, v in r.items()}
both = d[d.rad_ok & d.auto_ok].copy()
summ(both, 'all')
for v in ['AP', 'PA']: summ(both[both.view == v], 'view_'+v)
for s_ in ['NIH', 'CheXpert']: summ(both[both.source == s_], 'source_'+s_)
for b in ['borderline', 'other']: summ(both[both.band == b], 'band_'+b)
# bias differs by view? Welch
out['bias_AP_vs_PA_welch_p'] = float(stats.ttest_ind(*(both[both.view == v].pipe(lambda s: s.CTR-s.CTR_r) for v in ['AP', 'PA']), equal_var=False).pvalue)
# proportional bias: regress diff on mean
m = (both.CTR+both.CTR_r)/2; df_ = both.CTR-both.CTR_r; lr = stats.linregress(m, df_)
out['proportional_bias'] = {'slope': lr.slope, 'p': lr.pvalue}
# measurability
ct = pd.crosstab(d.auto_ok.map({True: 'auto ok', False: 'auto QC fail'}), d.rad_ok.map({True: 'rad measurable', False: 'rad not measurable'}))
out['measurability_table'] = ct.to_dict()
out['measurability_by_view'] = d.groupby('view').rad_ok.agg(['sum', 'count']).to_dict()
out['measurability_by_source'] = d.groupby('source').rad_ok.agg(['sum', 'count']).to_dict()
out['measurability_by_label'] = d.groupby('y_true').rad_ok.agg(['sum', 'count']).to_dict()
out['measurability_by_source_view'] = {f'{a}-{b}': [int(x.rad_ok.sum()), len(x)] for (a, b), x in d.groupby(['source', 'view'])}
out['fisher_view'] = float(stats.fisher_exact(pd.crosstab(d.view, d.rad_ok))[1])
out['fisher_source'] = float(stats.fisher_exact(pd.crosstab(d.source, d.rad_ok))[1])
out['fisher_autoqc_vs_rad'] = float(stats.fisher_exact(pd.crosstab(d.auto_ok, d.rad_ok))[1])
out['reasons'] = d[~d.rad_ok].catatan.str.strip().str.lower().str.replace(r'\s+', ' ', regex=True).value_counts().to_dict()
# visual impression and CTR vs dataset label (radiologist-measured cases)
k = d[d.rad_ok]
out['rad_visual_vs_label'] = pd.crosstab(k.kesan.fillna('kosong'), k.y_true).to_dict()
kk = k[k.kesan.isin(['yes', 'no'])]
out['kappa_visual_vs_label'] = float(cohen_kappa_score(kk.kesan.eq('yes').astype(int), kk.y_true))
out['kappa_radCTR_vs_label'] = float(cohen_kappa_score((k.CTR_r > .5).astype(int), k.y_true))
kb = both
out['kappa_autoCTR_vs_label_same_cases'] = float(cohen_kappa_score((kb.CTR > .5).astype(int), kb.y_true))
out['kappa_radCTR_vs_label_same_cases'] = float(cohen_kappa_score((kb.CTR_r > .5).astype(int), kb.y_true))
out['kappa_visual_vs_radCTR'] = float(cohen_kappa_score(kk.kesan.eq('yes').astype(int), (kk.CTR_r > .5).astype(int)))
from sklearn.metrics import roc_auc_score
out['AUC_label_auto_CTR_same_cases'] = float(roc_auc_score(kb.y_true, kb.CTR)); out['AUC_label_rad_CTR_same_cases'] = float(roc_auc_score(kb.y_true, kb.CTR_r))
out['time_sec'] = None
both[['code', 'source', 'view', 'y_true', 'band', 'CTR', 'CTR_r', 'kesan']].assign(diff=both.CTR-both.CTR_r).to_csv('paired_ctr.csv', index=False)
d.to_csv('merged_all.csv', index=False)
json.dump(out, open('agreement.json', 'w'), indent=1, default=float)
for k_, v in out.items():
    if isinstance(v, dict) and 'n' in v: print(f"{k_:16s} n={int(v['n']):2d} pts={int(v['patients'])} ICC={v['ICC_A1']:.3f} [{v['ICC_A1_CI'][0]:.3f},{v['ICC_A1_CI'][1]:.3f}] r={v['pearson_r']:.3f} bias={v['bias']:+.4f} [{v['bias_CI'][0]:+.4f},{v['bias_CI'][1]:+.4f}] LoA=({v['LoA_lo']:+.3f},{v['LoA_hi']:+.3f}) MAE={v['MAE']:.4f} ≤0.05:{v['within_0.05_pct']:.0f}% κ={v['kappa_0.50']:.3f} [{v['kappa_0.50_CI'][0]:.2f},{v['kappa_0.50_CI'][1]:.2f}] agree={v['pct_agree_0.50']:.0f}% auto>.5={v['auto_gt050_pct']:.0f}% rad>.5={v['rad_gt050_pct']:.0f}%")
    else: print(k_, v)
