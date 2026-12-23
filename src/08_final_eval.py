# LostInSubtitles - compare all methods on the same lines (Google Colab, GPU helps LaBSE)
# Every threshold and the combination are fit on the validation set only.
# test: 705 lines with judge labels. hand: 150 lines approved by the human annotator.

# %% Cell 1: setup
!pip -q install sentence-transformers
!git clone -q https://github.com/roeeam9/lostinsubtitles /content/lostinsubtitles 2>/dev/null || git -C /content/lostinsubtitles pull -q

import glob
import json
import os
import sys
import numpy as np
import pandas as pd
from google.colab import drive
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = '/content/lostinsubtitles'
sys.path.insert(0, f'{REPO}/src')
import lis_utils as U

drive.mount('/content/drive')
PROC_DIR = '/content/drive/MyDrive/LostInSubtitles/data/processed'
OUT_DIR = '/content/drive/MyDrive/LostInSubtitles/results'

data = {n: pd.read_csv(f'{PROC_DIR}/split_{n}.csv') for n in ['val', 'test']}
hand = pd.read_csv(f'{REPO}/data/samples/hand_test_150_labels.csv')
hand['y'] = U.to_binary(hand.label_final)
labse = SentenceTransformer('sentence-transformers/LaBSE')
data['hand'] = hand


def pair_features(d):
    """Frozen LaBSE vectors of the two sides: u*v and |u-v|. Also returns the similarity."""
    u, v = (labse.encode(d[c].tolist(), batch_size=128, normalize_embeddings=True)
            for c in ['en', 'he_mt'])
    return np.hstack([u * v, np.abs(u - v)]), (u * v).sum(1)


train = pd.read_csv(f'{PROC_DIR}/split_train.csv')
x_train, _ = pair_features(train)
x = {n: pair_features(d) for n, d in data.items()}
hand['sim_src_mt'] = x['hand'][1]

# %% Cell 2: scores of every method (higher = more likely an error)
scores = {'LaBSE + threshold': {n: -d.sim_src_mt.values for n, d in data.items()}}
# Frozen embeddings + logistic regression. The regularization is chosen on validation.
fits = [make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000,
                                                           class_weight='balanced'))
        .fit(x_train, train.y) for c in [1e-4, 1e-3, 1e-2, 0.1]]
best = max(fits, key=lambda m: roc_auc_score(data['val'].y, m.predict_proba(x['val'][0])[:, 1]))
scores['Frozen LaBSE + logistic regression'] = {
    n: best.predict_proba(x[n][0])[:, 1] for n in data}
for path in sorted(glob.glob(f'{OUT_DIR}/pred_val_*.csv')):
    tag = os.path.basename(path)[len('pred_val_'):-len('.csv')]
    scores[tag] = {}
    for n, d in data.items():
        p = pd.read_csv(f'{OUT_DIR}/pred_{n}_{tag}.csv').set_index('pair_id').prob_error
        scores[tag][n] = p.loc[d.pair_id].values
base = [t for t in scores if t.startswith('xlm-roberta-base_s')]
scores['XLM-R base, mean of seeds'] = {
    n: np.mean([scores[t][n] for t in base], axis=0) for n in data}
combine = U.fit_combination(data['val'].y, scores['XLM-R base, mean of seeds']['val'],
                            scores['LaBSE + threshold']['val'])
scores['XLM-R base + LaBSE'] = {
    n: combine(scores['XLM-R base, mean of seeds'][n], scores['LaBSE + threshold'][n])
    for n in data}

# %% Cell 3: results
preds, rows = {}, []
for name, s in scores.items():
    t, _ = U.best_threshold(data['val'].y, s['val'])
    preds[name] = {n: U.apply_threshold(s[n], t) for n in data}
    row = {'method': name}
    for n, d in data.items():
        m = U.binary_metrics(d.y, preds[name][n], s[n])
        row.update({f'{n}_{k}': m[k] for k in ['f1', 'precision', 'recall', 'mcc', 'auc']})
        row[f'{n}_diff_ci'] = U.bootstrap_f1_diff(d.y, preds[name][n],
                                                  preds['LaBSE + threshold'][n])
        row[f'{n}_auc_diff_ci'] = U.bootstrap_auc_diff(d.y, s[n], scores['LaBSE + threshold'][n])
    rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(f'{OUT_DIR}/final_eval.csv', index=False)
for n, d in data.items():   # per-line scores, for the error analysis
    out = pd.DataFrame({'pair_id': d.pair_id, 'y': d.y})
    for name, s in scores.items():
        out[name], out[f'{name} (pred)'] = s[n], preds[name][n]
    out.to_csv(f'{OUT_DIR}/final_scores_{n}.csv', index=False)
for n in data:
    print(f'\n{n} ({len(data[n])} lines, {data[n].y.mean():.0%} errors)')
    print(table[['method'] + [c for c in table if c.startswith(n + '_')]].to_string())
