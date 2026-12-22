# LostInSubtitles - build the final hand-labeled test set (Google Colab, CPU is enough)
# 150 new lines, one per title, from titles that are not in the pilot or the main sample.
# They get the same batch translation as the main data. No filtering and no judge, so the
# set shows the real error rate. Label the output by hand and save it as hand_labels_test.csv.

# %% Cell 1: setup
!pip -q install groq
!git clone -q https://github.com/roeeam9/lostinsubtitles /content/lostinsubtitles 2>/dev/null || git -C /content/lostinsubtitles pull -q

import os
import sys
import json
import time
import pandas as pd
from groq import Groq
from google.colab import drive, userdata

sys.path.insert(0, '/content/lostinsubtitles/src')
import lis_utils as U

drive.mount('/content/drive')
PROC_DIR = '/content/drive/MyDrive/LostInSubtitles/data/processed'

N_TEST = 150
SEED = 2026
BATCH_SIZE = 20
SLEEP_SEC = 2.1
SAMPLE_PATH = f'{PROC_DIR}/hand_test_sample.csv'
OUT_PATH = f'{PROC_DIR}/hand_test_to_label.csv'

# Same translator settings as the main dataset, read from its log.
with open(f'{PROC_DIR}/translations.jsonl') as f:
    main_run = json.loads(f.readline())
MODEL, TEMPERATURE, SYSTEM_PROMPT = (main_run[k] for k in ['model', 'temperature', 'prompt'])
print(MODEL, TEMPERATURE)

# %% Cell 2: fixed sample from unseen titles (created once, then reused)
used = set(pd.read_csv(f'{PROC_DIR}/main_sample.csv').imdb_id) | set(
    pd.read_csv(f'{PROC_DIR}/pilot_200.csv').imdb_id)
if not os.path.exists(SAMPLE_PATH):
    pool = pd.read_csv(f'{PROC_DIR}/pool.csv')
    sample = U.unseen_title_sample(pool, N_TEST, used, SEED)
    for col in ['en', 'he_ref']:
        sample[col] = sample[col].map(U.strip_dash)
    sample.to_csv(SAMPLE_PATH, index=False)
sample = pd.read_csv(SAMPLE_PATH)
assert not set(sample.imdb_id) & used
print(f'{len(sample)} lines from {sample.imdb_id.nunique()} unseen titles')

# %% Cell 3: translate (rerun if some lines are missing)
client = Groq(api_key=userdata.get('GROQ_API_KEY'))
translations = {}
for _ in range(3):
    todo = [r for r in sample.to_dict('records') if not translations.get(r['pair_id'])]
    for batch in U.chunk(todo, BATCH_SIZE):
        payload = U.build_batch_payload(
            [{'id': r['pair_id'], 'en': r['en']} for r in batch], ['id', 'en'])
        r = client.chat.completions.create(
            model=MODEL, temperature=TEMPERATURE, reasoning_effort='low',
            response_format={'type': 'json_object'},
            messages=[{'role': 'system', 'content': SYSTEM_PROMPT},
                      {'role': 'user', 'content': payload}])
        items = U.parse_json_items(r.choices[0].message.content, 'translations',
                                   [x['pair_id'] for x in batch])
        translations.update({int(k): v.get('he', '').strip() for k, v in items.items()})
        time.sleep(SLEEP_SEC)

sample['he_mt'] = sample.pair_id.map(translations)
missing = int((sample.he_mt.fillna('') == '').sum())
if missing:
    print(f'{missing} lines are missing, rerun this cell. Nothing was saved.')
else:
    sample['model'] = MODEL
    sample.to_csv(OUT_PATH, index=False)
    print(f'Saved {len(sample)} lines to {OUT_PATH}')
sample[['en', 'he_mt']].head(10)
