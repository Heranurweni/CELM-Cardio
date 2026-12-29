"""Numerical check of the backbone-specific preprocessing actually used in CELM-Cardio.

1. Applies the three Keras `preprocess_input` functions (as imported by the training notebook)
   to a known pixel array and prints the resulting value ranges.
2. Lists the input-side layers of the trained EfficientNetB4 checkpoint (internal rescaling).
3. Optional end-to-end check: re-predicts test images with the released checkpoints and compares
   the probabilities with predictions_test.csv.

Usage: python check_preprocessing.py --models ../models [--images DIR --results ../results]
"""
import argparse, os, glob, json
import numpy as np
import tensorflow as tf, keras
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_pre
from tensorflow.keras.applications.densenet import preprocess_input as den_pre
from tensorflow.keras.applications.resnet_v2 import preprocess_input as res_pre

ap = argparse.ArgumentParser()
ap.add_argument('--models', default='models'); ap.add_argument('--images', default=None)
ap.add_argument('--results', default='results'); ap.add_argument('--out', default=None)
a = ap.parse_args()
report = {'tensorflow': tf.__version__, 'keras': keras.__version__}

# 1 ── preprocessing functions on known pixels (R, G, B) ─────────────────────
px = np.array([[[[0, 0, 0], [255, 255, 255], [255, 128, 0], [124, 116, 104]]]], dtype='float32')
print('TensorFlow', tf.__version__, '| Keras', keras.__version__)
print('Input pixels (RGB):', px[0, 0].tolist())
for name, fn in [('efficientnet', eff_pre), ('densenet', den_pre), ('resnet_v2', res_pre)]:
    out = fn(px.copy())
    report[f'preprocess_{name}'] = np.round(out[0, 0], 4).tolist()
    print(f'{name:12s} preprocess_input → {np.round(out[0, 0], 4).tolist()}')

# 2 ── input-side layers of the trained checkpoints ────────────────────────
layers = {}
for key, fn in [('eff', 'eff_v7.keras'), ('den', 'den_v7.keras'), ('res', 'res_v7.keras')]:
    p = os.path.join(a.models, fn)
    if not os.path.exists(p):
        continue
    m = keras.models.load_model(p, compile=False)
    first = []
    for L in m.layers[:8]:
        cfg = {'class': L.__class__.__name__, 'name': L.name}
        if isinstance(L, keras.layers.Rescaling):
            cfg.update(scale=np.round(np.array(L.scale, dtype=float), 6).tolist(), offset=float(np.array(L.offset).ravel()[0]))
        if isinstance(L, keras.layers.Normalization):
            cfg.update(mean=np.round(np.array(L.mean).ravel(), 4).tolist(), variance=np.round(np.array(L.variance).ravel(), 4).tolist())
        first.append(cfg)
    # nested functional backbone: look inside as well
    for L in m.layers:
        if isinstance(L, keras.Model):
            for S in L.layers[:6]:
                c = {'class': S.__class__.__name__, 'name': f'{L.name}/{S.name}'}
                if isinstance(S, keras.layers.Rescaling):
                    c.update(scale=np.round(np.array(S.scale, dtype=float).ravel(), 6).tolist(), offset=float(np.array(S.offset).ravel()[0]))
                if isinstance(S, keras.layers.Normalization):
                    c.update(mean=np.round(np.array(S.mean).ravel(), 4).tolist(), variance=np.round(np.array(S.variance).ravel(), 4).tolist())
                first.append(c)
            break
    layers[key] = (m, first)
    report[f'input_layers_{key}'] = first
    print(f'\n{fn}: first layers')
    for c in first:
        if c['class'] in ('Rescaling', 'Normalization', 'InputLayer') or 'rescal' in c['name'] or 'normal' in c['name']:
            print('   ', c)

# 3 ── end-to-end re-prediction of test images ─────────────────────────────
if a.images and layers:
    import pandas as pd
    t = pd.read_csv(os.path.join(a.results, 'predictions_test.csv'))
    t['img'] = t.file.str.split('/').str[-1]
    rows = []
    for f in sorted(glob.glob(os.path.join(a.images, '*.png'))):
        x = keras.utils.img_to_array(keras.utils.load_img(f, target_size=(224, 224), color_mode='rgb'))[None]
        r = {'image': os.path.basename(f), 'raw_min': float(x.min()), 'raw_max': float(x.max())}
        for key, pre in [('eff', eff_pre), ('den', den_pre), ('res', res_pre)]:
            if key in layers:
                r[f'p_{key}_now'] = float(layers[key][0].predict(pre(x.copy()), verbose=0)[0, 1])
                r[f'p_{key}_released'] = float(t.loc[t.img == r['image'], f'p_{key}'].iloc[0])
        rows.append(r)
    df = pd.DataFrame(rows)
    for key in ('eff', 'den', 'res'):
        if f'p_{key}_now' in df:
            df[f'absdiff_{key}'] = (df[f'p_{key}_now'] - df[f'p_{key}_released']).abs()
    pd.set_option('display.width', 200)
    print('\nRe-prediction vs released predictions_test.csv')
    print(df.round(5).to_string(index=False))
    report['reprediction'] = df.round(6).to_dict('records')
if a.out:
    json.dump(report, open(a.out, 'w'), indent=1, default=str)
