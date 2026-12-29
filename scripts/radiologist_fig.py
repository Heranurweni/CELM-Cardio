import json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = pd.read_csv('paired_ctr.csv'); a = json.load(open('agreement.json'))['all']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(2, 1, figsize=(3.2, 5.9), dpi=400)
sty = {'PA': dict(c='#2a6fdb', marker='o'), 'AP': dict(c='#d9730d', marker='^')}
for v, s in sty.items():
    x = d[d.view == v]; ax[0].scatter(x.CTR_r, x.CTR, s=14, edgecolor='white', linewidth=.6, label=f'{v} (n={len(x)})', **s)
    ax[1].scatter((x.CTR+x.CTR_r)/2, x.CTR-x.CTR_r, s=14, edgecolor='white', linewidth=.6, label=f'{v} (n={len(x)})', **s)
lo, hi = .3, .72
ax[0].plot([lo, hi], [lo, hi], color='#666', lw=1, ls='--'); ax[0].axhline(.5, color='#bbb', lw=.8); ax[0].axvline(.5, color='#bbb', lw=.8)
ax[0].set(xlim=(lo, hi), ylim=(lo, hi), xlabel='Radiologist CTR', ylabel='Automated CTR')
ax[0].set_title(f"(a) ICC(A,1) = {a['ICC_A1']:.2f}, κ(0.50) = {a['kappa_0.50']:.2f}", fontsize=7.5, loc='left')
ax[0].legend(frameon=False, loc='upper left')
for y, l in [(a['bias'], f"Bias {a['bias']:+.3f}"), (a['LoA_hi'], f"+1.96 SD {a['LoA_hi']:+.3f}"), (a['LoA_lo'], f"−1.96 SD {a['LoA_lo']:+.3f}")]:
    ax[1].axhline(y, color='#333' if y == a['bias'] else '#888', lw=1, ls='-' if y == a['bias'] else '--')
    ax[1].text(.715, y+.003, l, ha='right', va='bottom', fontsize=6.5, color='#333')
ax[1].axhline(0, color='#ccc', lw=.8)
ax[1].set(xlim=(.32, .72), ylim=(-.1, .12), xlabel='Mean of automated and radiologist CTR', ylabel='Automated − radiologist CTR')
ax[1].set_title('(b) Bland–Altman (n = 52)', fontsize=7.5, loc='left')
fig.tight_layout(); fig.savefig('fig10_ctr_radiologist_agreement.png'); print('ok')
