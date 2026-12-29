"""Rebuilds Tables 1, 3, 4 and 5 of the article from the released files.
Usage: python make_tables.py --results ../results --stats ../stats --out ../tables
(run stats_v2.py first; it writes ../stats/test_metrics.csv and ../stats/meta_selection.csv)
"""
import argparse, json, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--results', default='results'); ap.add_argument('--stats', default='stats'); ap.add_argument('--out', default='tables')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

# Table 1 — partition sizes from the split manifest
m = pd.read_csv(os.path.join(a.results, 'split_manifest.csv'))
t1 = (m.groupby('split').agg(non_cardio=('cls', lambda s: int((s != 'Cardiomegaly').sum())),
                             cardio=('cls', lambda s: int((s == 'Cardiomegaly').sum())),
                             images=('cls', 'size'), patients=('Patient ID', 'nunique'))
        .reindex(['train', 'val', 'meta', 'test']))
t1.loc['total'] = [t1.non_cardio.sum(), t1.cardio.sum(), t1.images.sum(), m['Patient ID'].nunique()]
t1['cardio_pct'] = (100 * t1.cardio / t1.images).round(1)
assert m.groupby('Patient ID').split.nunique().max() == 1, 'patient in two partitions'
t1.to_csv(os.path.join(a.out, 'table1_partitions.csv'))

# Table 3 — retained checkpoints
v = json.load(open(os.path.join(a.results, 'val_acc_fppr.json')))
tm = pd.read_csv(os.path.join(a.stats, 'test_metrics.csv')).set_index('Config')
names = {'eff': 'EfficientNetB4', 'den': 'DenseNet121', 'res': 'ResNet50V2'}
rows = []
for k, n in names.items():
    ck = v['checkpoint'][k]
    rows.append({'Backbone': n, 'val_acc_pct': round(100 * v['val_accuracy'][k], 2),
                 'checkpoint_epoch_cumulative': ck['epoch'], 'phase2_epoch': ck['epoch'] - ck['phase1_epochs'],
                 'test_AUC': round(tm.loc[n, 'AUC'], 3), 'AUC_lo': round(tm.loc[n, 'AUC_lo'], 3),
                 'AUC_hi': round(tm.loc[n, 'AUC_hi'], 3), 'FPPR_weight': round(v['fppr_weights'][k], 3)})
pd.DataFrame(rows).to_csv(os.path.join(a.out, 'table3_backbones.csv'), index=False)

# Table 4 — all 14 configurations (meta AUC + test metrics)
sel = pd.read_csv(os.path.join(a.stats, 'meta_selection.csv')).set_index('Config')
t4 = tm[['AUC', 'AUC_lo', 'AUC_hi', 'Accuracy', 'Sensitivity', 'Specificity', 'Brier', 'ECE', 'threshold_meta',
         'Sensitivity@thr', 'Specificity@thr']].copy()
t4.insert(0, 'meta_AUC', sel.meta_AUC); t4.insert(1, 'meta_rank', sel['rank'])
t4.round(4).to_csv(os.path.join(a.out, 'table4_configurations.csv'))

# Table 5 — confusion matrix of the final model at 0.5 and at the frozen meta threshold
f = tm.loc['FPPR +TTA']
t5 = pd.DataFrame({'threshold': [0.5, round(f.threshold_meta, 4)],
                   'TN': [f['TN@0.5'], f['TN@thr']], 'FP': [f['FP@0.5'], f['FP@thr']],
                   'FN': [f['FN@0.5'], f['FN@thr']], 'TP': [f['TP@0.5'], f['TP@thr']]})
t5.to_csv(os.path.join(a.out, 'table5_confusion_final.csv'), index=False)
for n_ in ('table1_partitions', 'table3_backbones', 'table4_configurations', 'table5_confusion_final'):
    print(f'\n== {n_}'); print(pd.read_csv(os.path.join(a.out, n_ + '.csv')).to_string(index=False))
