import os
import random
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import lis_utils as U  # noqa: E402
import run_stage  # noqa: E402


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


def test_frozen_split_keeps_test_when_data_grows():
    pool = make_pool(40)
    first = pool[pool.imdb_id.isin([f't{i}' for i in range(30)])]
    _, va, te, where = U.frozen_split(first)
    tr2, va2, te2, where2 = U.frozen_split(pool, where)
    assert set(te2.pair_id) == set(te.pair_id) and set(va2.pair_id) == set(va.pair_id)
    assert len(tr2) + len(va2) + len(te2) == len(pool)
    assert U.titles_overlap(tr2, va2, te2) == 0 and where2['t39'] == 'train'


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


def test_unseen_title_sample():
    out = U.unseen_title_sample(make_pool(), 10, used_titles=['t0', 't1'])
    assert len(out) == 10 and out['imdb_id'].is_unique
    assert not out['imdb_id'].isin(['t0', 't1']).any()


def test_collect_context_previous_lines_same_file_only():
    files = ['en/2000/7/a.xml.gz'] * 4 + ['en/2000/7/b.xml.gz'] * 3
    triples = [(f, f'line {i}\n', f'שורה {i}\n') for i, f in enumerate(files)]
    targets = {('7', f'line {i}', f'שורה {i}'): i for i in (0, 3, 5)}
    out = U.collect_context(triples, targets, k=2, keep_prob=1)
    assert out == {0: [], 3: ['line 1', 'line 2'], 5: ['line 4']}


def test_collect_context_picks_the_sampled_occurrence():
    # The same text appears many times. Only the line drawn when the pool was built counts.
    triples = [('en/2000/7/a.xml.gz', 'Come on, man.' if i % 2 else f'line {i}', 'x')
               for i in range(400)]
    rng = random.Random(42)
    drawn = [i for i in range(400) if rng.random() <= 0.05]
    first = next(i for i in drawn if i % 2)
    out = U.collect_context(triples, {('7', 'Come on, man.', 'x'): 1}, k=1, keep_prob=0.05)
    assert out == {1: [f'line {first - 1}']}


def test_paired_test():
    r = U.paired_test([1, 1, 1, 0, 0], [0, 0, 1, 1, 0])
    assert (r['fixed'], r['broken'], r['errors_a'], r['errors_b']) == (2, 1, 3, 2)
    assert U.paired_test([0, 1], [0, 1])['p_value'] == 1.0
    assert U.paired_test([1] * 10, [0] * 10)['p_value'] < 0.01


def test_split_cells():
    src = '# header\n# %% Cell 1: setup\n!pip install x\na = 1\n# %% Cell 2: next\nb = a + 1\n'
    cells = run_stage.split_cells(src)
    assert len(cells) == 2 and '!pip' not in cells[0]
    scope = {}
    for c in cells:
        exec(c, scope)
    assert scope['b'] == 2


def test_combination_and_bootstrap():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    a, b = y + rng.normal(0, 1, 400), y + rng.normal(0, 1, 400)
    combined = U.fit_combination(y, a, b)(a, b)
    auc = lambda s: U.binary_metrics(y, y, s)['auc']
    assert auc(combined) > max(auc(a), auc(b))
    low, high = U.bootstrap_f1_diff(y, y, 1 - y, n=200)
    assert 0.9 < low <= high <= 1


def test_auc_diff_and_prompt():
    y = np.array([0, 1] * 50)
    low, high = U.bootstrap_auc_diff(y, y, 1 - y, n=100)
    assert low == high == 1
    src = os.path.join(os.path.dirname(U.__file__), '04_eda_baselines.py')
    assert U.read_prompt(src, 'ZS_PROMPT').startswith('For each item')
