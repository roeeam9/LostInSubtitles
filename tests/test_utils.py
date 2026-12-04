import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import lis_utils as U  # noqa: E402


def make_pool(n_titles=30, per_title=5):
    rows = []
    for t in range(n_titles):
        for i in range(per_title):
            rows.append({'pair_id': t * 100 + i, 'imdb_id': f't{t}',
                         'en': f'line {t} {i}', 'he_mt': f'שורה {t} {i}'})
    return pd.DataFrame(rows)


def test_to_binary():
    assert list(U.to_binary(['ok', 'minor', 'major', 'error', 'correct'])) == [0, 0, 1, 1, 0]


def test_select_lines_respects_cap_and_exclude():
    pool = make_pool()
    out = U.select_lines(pool, 50, max_per_title=2, exclude_ids=[0, 1])
    assert len(out) == 50
    assert out['imdb_id'].value_counts().max() <= 2
    assert not out['pair_id'].isin([0, 1]).any()


def test_parse_json_items_handles_fences_and_missing():
    text = '```json\n{"translations": [{"id": 1, "he": "א"}, {"id": 9, "he": "ב"}]}\n```'
    out = U.parse_json_items(text, 'translations', [1, 2])
    assert set(out) == {'1'}
    assert U.parse_json_items('not json', 'translations', [1]) == {}


def test_quota_detection():
    assert U.is_daily_quota_error('Error 429: Rate limit reached ... tokens per day (TPD)')
    assert not U.is_daily_quota_error('Error 429: tokens per minute (TPM)')


def test_layer_decision():
    assert U.layer_decision(0.3, 0.9, 1.0) == 'drop'
    assert U.layer_decision(0.8, 0.9, 3.0) == 'drop'
    assert U.layer_decision(0.8, 0.9, 1.0) == 'correct'
    assert U.layer_decision(0.8, 0.6, 1.0) == 'judge'


def test_title_split_has_no_overlap():
    tr, va, te = U.title_split(make_pool())
    assert U.titles_overlap(tr, va, te) == 0
    assert len(tr) + len(va) + len(te) == 150


def test_metrics_and_threshold():
    y = np.array([0, 0, 1, 1])
    m = U.binary_metrics(y, np.array([0, 1, 1, 1]), np.array([0.1, 0.6, 0.7, 0.9]))
    assert m['recall'] == 1.0 and m['auc'] == 1.0
    t, f1 = U.best_threshold(y, [0.1, 0.2, 0.7, 0.9])
    assert f1 == 1.0 and list(U.apply_threshold([0.1, 0.2, 0.7, 0.9], t)) == [0, 0, 1, 1]
    t2, _ = U.best_threshold(y, [0.9, 0.8, 0.2, 0.1], higher_is_error=False)
    assert list(U.apply_threshold([0.9, 0.8, 0.2, 0.1], t2, higher_is_error=False)) == [0, 0, 1, 1]


def test_class_weights():
    w = U.class_weights([0, 0, 0, 1])
    assert w[1] > w[0]


def test_eda_summary():
    s = U.eda_summary(make_pool(3, 2))
    assert s['pairs'] == 6 and s['titles'] == 3
