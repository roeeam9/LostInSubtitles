"""Error analysis of the final detector (XLM-R base + LaBSE similarity).

Runs locally from results/detector_lines.csv: python src/11_error_analysis.py
To rebuild that file, pass a folder with split_{val,test}.csv (data/processed) and
final_scores_{val,test,hand}.csv (results) and llm_baselines.jsonl from Google Drive: --source DIR
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'src'))
import lis_utils as U

FINAL = 'XLM-R base + LaBSE'
LINES = f'{ROOT}/results/detector_lines.csv'
LONG = 9   # a "long" line has at least 9 English words
# A capitalized word that is not the first word of a sentence. Mostly names of people and places.
NAME = r'(?<=[a-z,] )[A-Z][a-z]+'


def build_lines(source):
    """One row per line: label, error type, length, name, scores and decision (no text)."""
    hand = pd.read_csv(f'{ROOT}/data/samples/hand_test_150_labels.csv')
    causes = pd.read_csv(f'{ROOT}/data/samples/hand_test_error_causes.csv')
    hand = hand.merge(causes[['pair_id', 'cause']], on='pair_id', how='left')
    answers = pd.DataFrame(U.read_jsonl(f'{source}/llm_baselines.jsonl'))
    answers = answers.drop_duplicates(['job', 'id'], keep='last')
    parts = []
    for name in ['val', 'test', 'hand']:
        d = hand if name == 'hand' else pd.read_csv(f'{source}/split_{name}.csv')
        s = pd.read_csv(f'{source}/final_scores_{name}.csv')
        assert (d.pair_id.values == s.pair_id.values).all()
        kind = d.cause if name == 'hand' else d.judge_type
        llm = {}
        for size in ['20B', '120B']:   # zero-shot answers, where we have them
            a = answers[answers.job == f'zero-shot {size}, {name}'].set_index('id').label
            llm[f'llm_{size}'] = (d.pair_id.map(a).map({'error': 1, 'correct': 0})
                                  .astype('Int64'))
        parts.append(pd.DataFrame({
            'split': name, 'pair_id': d.pair_id, 'y': s.y, 'type': kind.where(s.y == 1),
            'awkward': d.label_final.eq('minor') if name == 'hand' else None,
            'words': d.en.str.split().str.len(), 'name': d.en.str.contains(NAME).astype(int),
            'xlmr': s['XLM-R base, mean of seeds'].round(5),
            'labse': s['LaBSE + threshold'].round(5),
            'score': s[FINAL].round(5), 'pred': s[f'{FINAL} (pred)'], **llm}))
    pd.concat(parts).to_csv(LINES, index=False)


def rate(values):
    """Share of 1s with a 95% Wilson interval."""
    k, n, z = int(values.sum()), len(values), 1.96
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {'k': k, 'n': n, 'rate': round(p, 3),
            'ci': [round(float(mid - half), 3), round(float(mid + half), 3)]}


def analyze(d):
    err, ok = d[d.y == 1], d[d.y == 0]
    out = {'caught_by_type': {t: rate(g.pred) for t, g in err.groupby('type')}}
    out['false_alarms'] = {
        'all': rate(ok.pred),
        'short': rate(ok[ok.words < LONG].pred), 'long': rate(ok[ok.words >= LONG].pred),
        'no name': rate(ok[ok.name_ == 0].pred), 'with name': rate(ok[ok.name_ == 1].pred),
        'short, no name': rate(ok[(ok.words < LONG) & (ok.name_ == 0)].pred),
        'long, with name': rate(ok[(ok.words >= LONG) & (ok.name_ == 1)].pred)}
    out['error_rate'] = {'short': rate(d[d.words < LONG].y), 'long': rate(d[d.words >= LONG].y)}
    out['auc'] = {k: round(roc_auc_score(g.y, g.score), 3) for k, g in
                  [('short', d[d.words < LONG]), ('long', d[d.words >= LONG])]}
    return out


def second_check(d, column):
    """Ask a large model only about the lines that the detector flagged."""
    llm, risky = d[column].astype(int).values, ((d.words >= LONG) | (d.name_ == 1)).values
    flagged = d.pred.values == 1
    systems = {'detector alone': (d.pred.values, 0),
               'LLM on every line': (llm, len(d)),
               'LLM on flagged lines': (flagged & (llm == 1), int(flagged.sum())),
               'LLM on flagged long or name lines': (
                   np.where(flagged & risky, llm, d.pred.values), int((flagged & risky).sum()))}
    out = {}
    for name, (pred, calls) in systems.items():
        pred = pred.astype(int)
        m = U.binary_metrics(d.y, pred)
        out[name] = {**{k: m[k] for k in ['f1', 'precision', 'recall', 'mcc']},
                     'llm_lines': calls, 'flagged': int(pred.sum()),
                     'f1_diff_ci_vs_detector': U.bootstrap_f1_diff(d.y, pred, d.pred)}
    return out


def length_fix(splits):
    """Would the combination improve if it also saw the length and the name flag?

    Chosen by cross-validated AUC on validation only. Test is reported for the record.
    """
    def features(d, extra):
        cols = [d.xlmr, d.labse]
        cols += [np.log(d.words)] if 'length' in extra else []
        cols += [d.name_] if 'name' in extra else []
        return np.column_stack(cols)

    out, y = {}, splits['val'].y
    for extra in ['none', 'length', 'name', 'length + name']:
        x = features(splits['val'], extra)
        mean, std = x.mean(0), x.std(0)
        model = LogisticRegression(class_weight='balanced')
        aucs = [roc_auc_score(y, cross_val_predict(
            model, (x - mean) / std, y, method='predict_proba',
            cv=StratifiedKFold(5, shuffle=True, random_state=r))[:, 1]) for r in range(10)]
        model.fit((x - mean) / std, y)
        score = lambda d: model.predict_proba((features(d, extra) - mean) / std)[:, 1]
        t, _ = U.best_threshold(y, score(splits['val']))
        test, s = splits['test'], score(splits['test'])
        pred = U.apply_threshold(s, t)
        long_ok = ((test.y == 0) & (test.words >= LONG)).values
        out[extra] = {'val_cv_auc': round(float(np.mean(aucs)), 4),
                      'test_auc': round(roc_auc_score(test.y, s), 4),
                      'test_f1': U.binary_metrics(test.y, pred)['f1'],
                      'test_false_alarms_long': round(float(pred[long_ok].mean()), 3)}
    return out


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--source')
    source = args.parse_args().source
    if source:
        build_lines(source)
    lines = pd.read_csv(LINES).rename(columns={'name': 'name_'})
    splits = {n: g.reset_index(drop=True) for n, g in lines.groupby('split')}
    report = {n: analyze(splits[n]) for n in ['hand', 'test']}
    ok = splits['hand'][splits['hand'].y == 0]
    awkward = ok.awkward.astype(str) == 'True'
    report['hand']['false_alarms'].update({'awkward': rate(ok[awkward].pred),
                                           'fully correct': rate(ok[~awkward].pred)})
    report['length_fix'] = length_fix(splits)
    report['second_check'] = {
        '20B, test': second_check(splits['test'], 'llm_20B'),
        '20B, hand': second_check(splits['hand'], 'llm_20B'),
        '120B, hand': second_check(splits['hand'], 'llm_120B')}
    with open(f'{ROOT}/results/error_analysis.json', 'w') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=1))
