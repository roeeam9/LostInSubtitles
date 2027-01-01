"""Figures of the final comparison, from the files in results/ (run: python src/make_figures.py)."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
INK, MUTED, GRID, BLUE, GRAY = '#191919', '#666666', '#e4e4e4', '#257de0', '#8a8a8a'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK,
                     'axes.edgecolor': GRID, 'xtick.color': MUTED, 'ytick.color': INK})


def f1_interval(precision, recall, positives, lines, n=4000, seed=0):
    """Bootstrap interval of F1, rebuilt from precision and recall (tp, fp, fn, tn)."""
    tp = round(recall * positives)
    fp = round(tp / precision) - tp
    counts = np.random.default_rng(seed).multinomial(
        lines, np.array([tp, fp, positives - tp, lines - positives - fp]) / lines, n)
    f1 = 2 * counts[:, 0] / (2 * counts[:, 0] + counts[:, 1] + counts[:, 2])
    return np.percentile(f1, [2.5, 97.5])


def clean(ax):
    for side in ['top', 'right', 'left']:
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def hand_test_figure(table, llm):
    ours, other = BLUE, GRAY
    rows = [('LaBSE similarity + threshold', table.loc['LaBSE + threshold'], other),
            ('GPT-OSS 20B, zero-shot', llm['zero-shot 20B, hand'], other),
            ('GPT-OSS 120B, zero-shot', llm['zero-shot 120B, hand'], other),
            ('XLM-R, Hebrew side only', table.loc['xlm-roberta-base_he_only_s42'], ours),
            ('XLM-R base (3 seeds)', table.loc['XLM-R base, mean of seeds'], ours),
            ('Fine-tuned LaBSE (3 seeds)', table.loc['Fine-tuned LaBSE, mean of seeds'], ours),
            ('XLM-R base + LaBSE similarity', table.loc['XLM-R base + LaBSE'], ours),
            ('GPT-OSS 120B that sees\nthe human subtitle', llm['judge 120B, hand'], other)]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, (name, r, color) in enumerate(rows[::-1]):
        get = lambda k: r[f'hand_{k}'] if f'hand_{k}' in r else r[k]
        low, high = f1_interval(get('precision'), get('recall'), 51, 150)
        ax.plot([low, high], [i, i], color=color, lw=2, solid_capstyle='round')
        ax.plot(get('f1'), i, 'o', ms=9, color=color, mec='white', mew=1.5)
        ax.text(0.905, i, f"{get('f1'):.2f}", va='center', color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.set_xlim(0.4, 0.95)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.axvline(0.507, color=MUTED, lw=1, ls=(0, (2, 3)))
    ax.text(0.503, len(rows) - 0.42, 'always "error"', color=MUTED, fontsize=8.5, ha='right')
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    clean(ax)
    ax.set_xlabel('F1 of the error class, 150-line test set (line = 95% interval)', color=MUTED)
    handles = [plt.Line2D([], [], marker='o', ls='', color=c, ms=8) for c in (ours, other)]
    ax.legend(handles, ['trained in this project', 'baseline / large model'], frameon=False,
              loc='upper center', bbox_to_anchor=(0.45, 1.2), ncol=2)
    fig.savefig(f'{ROOT}/visuals/final_hand_f1.png', dpi=180, bbox_inches='tight')


def learning_curve_figure(table):
    x = [833, 1666, 3332]
    y = [table.loc[f'xlm-roberta-base{p}_s42', 'test_auc'] for p in ('_p25', '_p50', '')]
    seeds = [table.loc[f'xlm-roberta-base_s{s}', 'test_auc'] for s in (43, 44)]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(x, y, '-o', color=BLUE, lw=2, ms=8, mec='white', mew=1.5)
    ax.plot([3332] * 2, seeds, 'o', color='white', mec=BLUE, mew=1.5, ms=7)
    base = table.loc['LaBSE + threshold', 'test_auc']
    ax.axhline(base, color=GRAY, lw=1.5, ls=(0, (4, 3)))
    ax.text(800, base + 0.003, f'LaBSE similarity, no training ({base:.2f})', color=MUTED,
            fontsize=9)
    for a, b in zip(x, y):
        ax.text(a, b - 0.013, f'{b:.2f}', ha='center', color=INK, fontsize=9)
    ax.text(3270, seeds[0], 'other seeds', color=MUTED, fontsize=8.5, ha='right', va='center')
    ax.set_xticks(x, [f'{v:,}' for v in x])
    ax.set_ylim(0.72, 0.84)
    ax.set_yticks([0.72, 0.76, 0.80, 0.84])
    ax.grid(axis='y', color=GRID, lw=0.8)
    clean(ax)
    ax.set_xlabel('Training lines (XLM-R base)', color=MUTED)
    ax.set_ylabel('AUC, 705 test lines', color=MUTED)
    fig.savefig(f'{ROOT}/visuals/learning_curve.png', dpi=180, bbox_inches='tight')


def error_analysis_figure(report):
    """Left: which errors are caught. Right: where the false alarms are. 705 test lines."""
    test = report['test']
    names = {'nonword': 'Invented word', 'word': 'Wrong word', 'idiom': 'Literal idiom',
             'omission': 'Omission', 'name': 'Name', 'grammar': 'Grammar'}
    caught = [(label, test['caught_by_type'][k]) for k, label in names.items()]
    alarms = [(k.capitalize(), test['false_alarms'][k]) for k in
              ['short, no name', 'short', 'no name', 'with name', 'long', 'long, with name']]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for ax, rows, color, title in [
            (axes[0], caught, BLUE, 'Errors caught, by type'),
            (axes[1], alarms, GRAY, 'Correct lines flagged by mistake')]:
        for i, (label, r) in enumerate(rows[::-1]):
            ax.plot(r['ci'], [i, i], color=color, lw=2, solid_capstyle='round')
            ax.plot(r['rate'], i, 'o', ms=9, color=color, mec='white', mew=1.5)
            ax.text(1.04, i, f"{r['rate']:.0%}", va='center', color=INK)
        ax.set_yticks(range(len(rows)), [f"{a} ({r['n']})" for a, r in rows[::-1]])
        ax.set_xlim(0, 1.16)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ['0%', '25%', '50%', '75%', '100%'])
        ax.grid(axis='x', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        clean(ax)
        ax.set_title(title, loc='left', fontsize=11)
    fig.text(0.5, -0.04, '705 test lines, judge labels. Number of lines in brackets, '
             'line = 95% interval. Long = 9 or more English words.',
             ha='center', color=MUTED, fontsize=9)
    fig.tight_layout(w_pad=3)
    fig.savefig(f'{ROOT}/visuals/error_analysis.png', dpi=180, bbox_inches='tight')


def visual_abstract():
    """One picture of the whole project."""
    boxes = [('Cheap LLM translates', 'GPT-OSS 20B', '"...getting a divorce."',
              'הוא ומדליין מתחתנים.', '(they are getting married)'),
             ('Large LLM labels, once', 'GPT-OSS 120B + human check', '4,823 lines',
              '34% errors', '(training data)'),
             ('Small detector learns', 'XLM-R + LaBSE similarity', 'input: EN + HE',
              'no human subtitle', '12 ms per line'),
             ('It flags suspicious lines', '150 unseen lines', '47 of 51 errors caught',
              '87 lines flagged', 'AUC 0.86')]
    fig, ax = plt.subplots(figsize=(13, 3.4))
    for i, (title, sub, *lines) in enumerate(boxes):
        x, last = i * 3.3, i == len(boxes) - 1
        ax.add_patch(plt.Rectangle((x, 0), 2.9, 2.6, fc=BLUE if last else '#f4f4f2',
                                   ec=BLUE if last else GRID, lw=1.5))
        ink, soft = ('white', 'white') if last else (INK, MUTED)
        ax.text(x + 1.45, 2.25, title, ha='center', color=ink, fontsize=11.5, weight='bold')
        ax.text(x + 1.45, 1.9, sub, ha='center', color=soft, fontsize=9.5)
        for k, line in enumerate(lines):
            ax.text(x + 1.45, 1.3 - 0.42 * k, line, ha='center', color=ink, fontsize=11)
        if not last:
            ax.annotate('', (x + 3.25, 1.3), (x + 2.95, 1.3),
                        arrowprops={'arrowstyle': '->', 'color': INK, 'lw': 1.8})
    ax.set_xlim(-0.1, 12.95)
    ax.set_ylim(-0.1, 2.7)
    ax.axis('off')
    fig.savefig(f'{ROOT}/visuals/visual_abstract.png', dpi=170, bbox_inches='tight')


if __name__ == '__main__':
    visual_abstract()
    results = pd.read_csv(f'{ROOT}/results/final_eval.csv').set_index('method')
    with open(f'{ROOT}/results/llm_baselines.json') as f:
        hand_test_figure(results, json.load(f))
    learning_curve_figure(results)
    with open(f'{ROOT}/results/error_analysis.json') as f:
        error_analysis_figure(json.load(f))
