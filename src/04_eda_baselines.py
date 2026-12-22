# LostInSubtitles - EDA (8 checks) and baselines (Google Colab)
# Input: labels_main.csv from 03_label.py, hand_labels_test.csv (real test set).
# Baselines are reference-free, like the detector: at inference time there is no human subtitle.

# %% Cell 1: setup
!pip -q install groq sacrebleu
!git clone -q https://github.com/roeeam9/lostinsubtitles /content/lostinsubtitles 2>/dev/null || git -C /content/lostinsubtitles pull -q

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from google.colab import drive, userdata

sys.path.insert(0, '/content/lostinsubtitles/src')
import lis_utils as U

drive.mount('/content/drive')
PROC_DIR = '/content/drive/MyDrive/LostInSubtitles/data/processed'
OUT_DIR = '/content/drive/MyDrive/LostInSubtitles/results'
FIG_DIR = '/content/drive/MyDrive/LostInSubtitles/visuals'
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

df = pd.read_csv(f'{PROC_DIR}/labels_main.csv')
df = df[df.label.notna()].reset_index(drop=True)
df['y'] = U.to_binary(df.label)
# The split is created once and saved, so more labels never change the test set.
SPLIT_PATH = f'{PROC_DIR}/title_split_v1.json'
assignment = None
if os.path.exists(SPLIT_PATH):
    with open(SPLIT_PATH) as f:
        assignment = json.load(f)
train, val, test, assignment = U.frozen_split(df, assignment)
with open(SPLIT_PATH, 'w') as f:
    json.dump(assignment, f)
print(f'{len(df)} labeled lines: train {len(train)}, val {len(val)}, test {len(test)}')
for name, part in [('train', train), ('val', val), ('test', test)]:
    part.to_csv(f'{PROC_DIR}/split_{name}.csv', index=False)

# %% Cell 2: the 8 EDA checks
report = {}

# 1. Sanity: duplicates, empty outputs, lengths
report['sanity'] = U.eda_summary(df)

# 2. Coverage: labels, error types, years
report['label_dist'] = df.label.value_counts().to_dict()
report['error_types'] = df.loc[df.y == 1, 'judge_type'].value_counts().to_dict()
report['decades'] = (df.year[df.year > 0] // 10 * 10).value_counts().sort_index().to_dict()

# 3. Realism: source lines are real subtitles, translations are real model outputs (nothing injected)

# 4. Variability: titles and near-duplicates
report['titles'] = int(df.imdb_id.nunique())
report['near_dup_share'] = round(report['sanity']['near_dup_en'] / len(df), 4)

# 5. Label quality: judge vs hand labels (from 03, pilot) - copy the kappa here
report['label_quality'] = 'see 03_label.py, pilot kappa'

# 6. Leakage: no title in two splits; can a shortcut feature predict the label?
report['title_overlap'] = U.titles_overlap(train, val, test)
lr = (df.he_mt.str.len() / df.en.str.len().clip(lower=1)).values
report['auc_len_ratio_only'] = round(float(U.binary_metrics(df.y, df.y, np.abs(np.log(lr)))['auc']), 4)

# 7. Balance
report['error_rate'] = {n: round(float(p.y.mean()), 4) for n, p in
                        [('train', train), ('val', val), ('test', test)]}

# 8. Difficulty: see the baselines below (a weak baseline far from 1.0 means room to improve)
print(json.dumps(report, indent=2, ensure_ascii=False))
with open(f'{OUT_DIR}/eda_report.json', 'w') as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
df.label.value_counts().plot.bar(ax=ax[0], title='Labels')
df.loc[df.y == 1, 'judge_type'].value_counts().plot.barh(ax=ax[1], title='Error types')
df.boxplot(column='sim_src_mt', by='label', ax=ax[2])
ax[2].set_title('LaBSE(source, translation) by label')
plt.suptitle('')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/eda_main.png', dpi=150)
plt.show()

# %% Cell 3: baseline 1 - LaBSE(source, translation) threshold (reference-free)
results = {}
t, _ = U.best_threshold(val.y, val.sim_src_mt, higher_is_error=False)
pred = U.apply_threshold(test.sim_src_mt, t, higher_is_error=False)
results['labse_threshold'] = U.binary_metrics(test.y, pred, -test.sim_src_mt)
print('LaBSE threshold:', results['labse_threshold'])

# %% Cell 4: baseline 2 - LLM zero-shot (no reference), on a fixed sample of the test set
from groq import Groq
client = Groq(api_key=userdata.get('GROQ_API_KEY'))
ZS_MODEL = 'openai/gpt-oss-20b'
ZS_SAMPLE = 200
ZS_PROMPT = (
    'For each item you get an English subtitle line (en) and its Hebrew machine translation '
    '(mt). Is the translation correct? Awkward but understandable is still correct. Answer '
    'only with JSON: {"judgments": [{"id": <id>, "label": "correct" | "error"}]}'
)
zs = test.sample(min(ZS_SAMPLE, len(test)), random_state=42)
zs_pred = {}
for batch in U.chunk(zs.to_dict('records'), 10):
    payload = U.build_batch_payload(
        [{'id': r['pair_id'], 'en': r['en'], 'mt': r['he_mt']} for r in batch], ['id', 'en', 'mt'])
    r = client.chat.completions.create(
        model=ZS_MODEL, temperature=0, reasoning_effort='low',
        response_format={'type': 'json_object'},
        messages=[{'role': 'system', 'content': ZS_PROMPT}, {'role': 'user', 'content': payload}])
    for k, v in U.parse_json_items(r.choices[0].message.content, 'judgments',
                                   [x['pair_id'] for x in batch]).items():
        zs_pred[int(k)] = v.get('label')
    time.sleep(2.1)
zs['zs'] = zs.pair_id.map(zs_pred)
zs = zs[zs.zs.notna()]
results['llm_zero_shot'] = U.binary_metrics(zs.y, U.to_binary(zs.zs))
zs[['pair_id']].to_csv(f'{PROC_DIR}/zero_shot_sample_ids.csv', index=False)
print('LLM zero-shot:', results['llm_zero_shot'])

# %% Cell 5: (optional) CometKiwi, needs a HF login and accepting the model license
# !pip -q install "unbabel-comet>=2.0.0"
# from huggingface_hub import login; login()
# from comet import download_model, load_from_checkpoint
# kiwi = load_from_checkpoint(download_model('Unbabel/wmt22-cometkiwi-da'))
# score = lambda d: np.array(kiwi.predict([{'src': s, 'mt': m} for s, m in zip(d.en, d.he_mt)],
#                                         batch_size=32, gpus=1).scores)
# val_s, test_s = score(val), score(test)
# t, _ = U.best_threshold(val.y, val_s, higher_is_error=False)
# results['cometkiwi'] = U.binary_metrics(test.y, U.apply_threshold(test_s, t, False), -test_s)

with open(f'{OUT_DIR}/baselines.json', 'w') as f:
    json.dump(results, f, indent=2)
pd.DataFrame(results).T
