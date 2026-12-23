"""Shared helpers for the LostInSubtitles pipeline.

Pure functions only (no API calls, no GPU), so they can be unit-tested offline.
"""
import ast
import json
import os
import random
import re
import time
from collections import deque

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (cohen_kappa_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit

# Hand labels: ok / minor / major. Only "major" counts as an error.
ERROR_LABELS = {'major'}


def to_binary(labels):
    """Map ok/minor/major (or correct/error) to 0/1, where 1 = error."""
    return np.array([1 if str(x).strip().lower() in ERROR_LABELS | {'error', '1'} else 0
                     for x in labels])


def strip_dash(text):
    return re.sub(r'^\s*-\s*', '', str(text)).strip()


# ---------- sampling ----------

def select_lines(pool, n, max_per_title=3, seed=42, exclude_ids=()):
    """Sample n pairs, at most max_per_title per title, skipping exclude_ids."""
    df = pool[~pool['pair_id'].isin(set(exclude_ids))]
    df = df.sample(frac=1, random_state=seed)
    df = df.groupby('imdb_id', sort=False).head(max_per_title)
    return df.head(n).reset_index(drop=True)


def unseen_title_sample(pool, n, used_titles, seed=42):
    """Sample n pairs, one per title, only from titles that were never used before."""
    df = pool[~pool['imdb_id'].astype(str).isin({str(t) for t in used_titles})]
    return select_lines(df, n, max_per_title=1, seed=seed)


# ---------- scene context ----------

def title_key(imdb_id):
    """IMDb id as text without leading zeros (pandas drops them when it reads the CSV)."""
    return str(imdb_id).lstrip('0')


def collect_context(triples, targets, k=3, seed=42, keep_prob=0.005):
    """Find the k English lines that come before each target line in its subtitle file.

    triples: iterable of (file_id, en, he) in corpus order.
    targets: {(title_key(imdb_id), en, he): pair_id}. The title is the third part of file_id.
    The pool was built by a random draw per corpus line (01_data_pilot.py). Repeating the
    same draws finds the exact line that was sampled, not just a line with the same text.
    Returns {pair_id: [previous lines, oldest first]}. A line that opens a file gets [].
    """
    rng = random.Random(seed)
    found, prev, current = {}, deque(maxlen=k), None
    for file_id, en, he in triples:
        en, he = en.strip(), he.strip()
        if file_id != current:
            current = file_id
            prev.clear()
        if rng.random() <= keep_prob:
            pid = targets.get((title_key(file_id.split('/')[2]), en, he))
            if pid is not None and pid not in found:
                found[pid] = list(prev)
        prev.append(en)
    return found


# ---------- batch prompts (translation and judge) ----------

def chunk(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def build_batch_payload(rows, fields):
    """rows: list of dicts. Returns a JSON string with only the given fields."""
    return json.dumps([{k: r[k] for k in fields} for r in rows], ensure_ascii=False)


def parse_json_items(text, key, expected_ids):
    """Parse a model answer like {"<key>": [{"id": .., ...}, ...]}.

    Returns {id: item} for the ids we asked for. Missing or extra ids are dropped,
    so the caller can retry only what is missing.
    """
    text = text.strip()
    text = re.sub(r'^```(?:json)?|```$', '', text, flags=re.M).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r'\{.*\}', text, flags=re.S)
        if not m:
            return {}
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return {}
    items = data.get(key, []) if isinstance(data, dict) else data
    expected = {str(i) for i in expected_ids}
    out = {}
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict) and str(it.get('id')) in expected:
            out[str(it['id'])] = it
    return out


def is_daily_quota_error(err):
    """Groq returns 429 both for per-minute and per-day limits. Per-day means stop."""
    msg = str(err).lower()
    return '429' in msg and ('per day' in msg or 'tpd' in msg or 'rpd' in msg)


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def append_jsonl(path, records):
    with open(path, 'a') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def ask(client, model, system, user, retries=4, **kw):
    """One chat request: (text, total tokens). Waits on minute limits, raises on the daily quota."""
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=model, messages=[{'role': 'system', 'content': system},
                                       {'role': 'user', 'content': user}], **kw)
            return r.choices[0].message.content.strip(), r.usage.total_tokens
        except Exception as e:
            if is_daily_quota_error(e) or attempt == retries - 1:
                raise
            print(f'Retry {attempt + 1}: {str(e)[:150]}')
            time.sleep(15 * (attempt + 1))


def read_prompt(path, name):
    """Read a prompt constant from a stage script, so two stages use the same text."""
    with open(path) as f:
        source = f.read()
    start = source.index(f'{name} = (') + len(f'{name} = ')
    return ast.literal_eval(source[start:source.index('\n)', start) + 2])


# ---------- layered labels ----------

def layer_decision(sim_src_ref, sim_mt_ref, len_ratio, align_min=0.5,
                   ratio_range=(0.4, 2.0), hi=0.85, lo=0.5):
    """Decide what to do with one pair before the judge.

    Returns one of:
      'drop'     - the human reference is not a usable reference (layer 1)
      'correct'  - the cheap translation is very close to the reference (layer 2)
      'judge'    - unclear or suspicious, send to the LLM judge (layer 3)
    """
    if sim_src_ref < align_min or not ratio_range[0] <= len_ratio <= ratio_range[1]:
        return 'drop'
    if sim_mt_ref >= hi:
        return 'correct'
    return 'judge'


# ---------- splits ----------

def title_split(df, test_size=0.15, val_size=0.15, seed=42, group_col='imdb_id'):
    """Train/val/test split by title, so no title is in two splits."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trval_idx, test_idx = next(gss.split(df, groups=df[group_col]))
    trval, test = df.iloc[trval_idx], df.iloc[test_idx]
    rel_val = val_size / (1 - test_size)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed)
    tr_idx, val_idx = next(gss2.split(trval, groups=trval[group_col]))
    return (trval.iloc[tr_idx].reset_index(drop=True),
            trval.iloc[val_idx].reset_index(drop=True),
            test.reset_index(drop=True))


def frozen_split(df, assignment=None, group_col='imdb_id', **kw):
    """Title split that stays fixed when more labels are added later.

    assignment: {title: 'train' | 'val' | 'test'} from an earlier call, or None the first time.
    New titles always go to train. A new line of a known title stays with its title.
    Returns (train, val, test, assignment).
    """
    titles = df[group_col].astype(str)
    if assignment is None:
        parts = dict(zip(['train', 'val', 'test'], title_split(df, group_col=group_col, **kw)))
        assignment = {str(t): name for name, part in parts.items() for t in part[group_col]}
    where = titles.map(assignment).fillna('train')
    assignment = {**assignment, **dict(zip(titles, where))}
    train, val, test = (df[where == n].reset_index(drop=True) for n in ['train', 'val', 'test'])
    return train, val, test, assignment


def titles_overlap(*splits, group_col='imdb_id'):
    sets = [set(s[group_col]) for s in splits]
    return sum(len(a & b) for i, a in enumerate(sets) for b in sets[i + 1:])


# ---------- metrics ----------

def binary_metrics(y_true, y_pred, y_score=None):
    """Metrics for the 'error' class (label 1), plus macro-F1 and MCC."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'mcc': matthews_corrcoef(y_true, y_pred) if len(set(y_true)) > 1 else 0.0,
        'n': int(len(y_true)),
        'pos_rate': float(y_true.mean()) if len(y_true) else 0.0,
    }
    if y_score is not None and len(set(y_true)) > 1:
        out['auc'] = roc_auc_score(y_true, y_score)
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in out.items()}


def best_threshold(y_true, scores, higher_is_error=True):
    """Pick the threshold that maximizes F1 on a validation set."""
    s = np.asarray(scores) if higher_is_error else -np.asarray(scores)
    best_t, best_f1 = None, -1.0
    for t in np.unique(s):
        f1 = f1_score(y_true, (s >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return (best_t if higher_is_error else -best_t), best_f1


def apply_threshold(scores, t, higher_is_error=True):
    s = np.asarray(scores)
    return (s >= t).astype(int) if higher_is_error else (s <= t).astype(int)


def kappa(a, b):
    return round(float(cohen_kappa_score(a, b)), 4)


def fit_combination(y, *scores):
    """Logistic regression on several scores (fit on the validation set). Returns a scorer."""
    x = np.column_stack(scores)
    mean, std = x.mean(0), x.std(0) + 1e-9
    model = LogisticRegression(class_weight='balanced').fit((x - mean) / std, y)
    return lambda *s: model.predict_proba((np.column_stack(s) - mean) / std)[:, 1]


def _resample(y, a, b, n, seed):
    """n bootstrap samples of the same lines for the labels and for two systems."""
    y, a, b = (np.asarray(v) for v in (y, a, b))
    i = np.random.default_rng(seed).integers(0, len(y), (n, len(y)))
    return y[i], a[i], b[i]


def _interval(diffs):
    return [round(float(v), 3) for v in np.percentile(diffs, [2.5, 97.5])]


def bootstrap_f1_diff(y, pred_a, pred_b, n=2000, seed=0):
    """95% interval for F1(a) - F1(b) on the same lines."""
    y, a, b = _resample(y, pred_a, pred_b, n, seed)
    f1 = lambda p: 2 * (y & p).sum(1) / np.maximum(y.sum(1) + p.sum(1), 1)
    return _interval(f1(a) - f1(b))


def bootstrap_auc_diff(y, score_a, score_b, n=2000, seed=0):
    """95% interval for AUC(a) - AUC(b) on the same lines."""
    y, a, b = _resample(y, score_a, score_b, n, seed)
    pos = y.sum(1)
    ok = (pos > 0) & (pos < y.shape[1])
    y, a, b, pos = y[ok], a[ok], b[ok], pos[ok]
    neg = y.shape[1] - pos

    def auc(s):   # rank formula, ties get the mean rank
        return ((rankdata(s, axis=1) * y).sum(1) - pos * (pos + 1) / 2) / (pos * neg)
    return _interval(auc(a) - auc(b))


def paired_test(err_a, err_b):
    """Compare two systems on the same lines (1 = error) with an exact McNemar test."""
    a, b = np.asarray(err_a), np.asarray(err_b)
    fixed = int(((a == 1) & (b == 0)).sum())
    broken = int(((a == 0) & (b == 1)).sum())
    p = binomtest(fixed, fixed + broken, 0.5).pvalue if fixed + broken else 1.0
    return {'n': int(len(a)), 'errors_a': int(a.sum()), 'errors_b': int(b.sum()),
            'fixed': fixed, 'broken': broken, 'p_value': round(float(p), 4)}


def class_weights(y):
    """Inverse-frequency weights for [correct, error]."""
    y = np.asarray(y)
    n, pos = len(y), max(int(y.sum()), 1)
    neg = max(n - pos, 1)
    return [n / (2 * neg), n / (2 * pos)]


# ---------- EDA helpers ----------

def normalize(text):
    return re.sub(r'[^\w\s]', '', str(text).lower()).strip()


def eda_summary(df):
    """Basic sanity / coverage / variability numbers for the dataset."""
    en_len = df['en'].str.split().str.len()
    he_len = df['he_mt'].astype(str).str.split().str.len()
    return {
        'pairs': int(len(df)),
        'titles': int(df['imdb_id'].nunique()),
        'empty_mt': int(df['he_mt'].isna().sum() + (df['he_mt'].astype(str).str.strip() == '').sum()),
        'exact_dup_en': int(df['en'].duplicated().sum()),
        'near_dup_en': int(df['en'].map(normalize).duplicated().sum()),
        'en_words_mean': round(float(en_len.mean()), 2),
        'he_mt_words_mean': round(float(he_len.mean()), 2),
        'max_pairs_per_title': int(df['imdb_id'].value_counts().max()),
    }
