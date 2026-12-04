# LostInSubtitles - translate the main dataset in batches (Google Colab)
# Requires: Colab secret GROQ_API_KEY, Google Drive mounted, pool.csv from 01_data_pilot.py.
# Rerun the same cell every day: it continues from where it stopped and stops
# by itself when the daily free quota is used up.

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

MODEL = 'openai/gpt-oss-20b'
TEMPERATURE = 0.2
REASONING_EFFORT = 'low'
BATCH_SIZE = 20          # lines per request
N_TARGET = 5000          # lines in the main dataset
MAX_PER_TITLE = 3
SEED = 42
SLEEP_SEC = 2.1          # free tier: 30 requests per minute

SYSTEM_PROMPT = (
    'You are a subtitle translator. You get a JSON list of unrelated English subtitle '
    'lines from different movies, each with an id. Translate each line into natural '
    'Hebrew on its own. Answer only with JSON: '
    '{"translations": [{"id": <id>, "he": "<Hebrew translation>"}, ...]}'
)

SAMPLE_PATH = f'{PROC_DIR}/main_sample.csv'
OUT_PATH = f'{PROC_DIR}/translations.jsonl'   # append-only, one line per pair
client = Groq(api_key=userdata.get('GROQ_API_KEY'))

# %% Cell 2: fixed sample (created once, then reused)
if not os.path.exists(SAMPLE_PATH):
    pool = pd.read_csv(f'{PROC_DIR}/pool.csv')
    pilot_ids = pd.read_csv(f'{PROC_DIR}/pilot_200.csv')['pair_id']
    sample = U.select_lines(pool, N_TARGET, MAX_PER_TITLE, SEED, exclude_ids=pilot_ids)
    sample['en'] = sample['en'].map(U.strip_dash)
    sample['he_ref'] = sample['he_ref'].map(U.strip_dash)
    sample.to_csv(SAMPLE_PATH, index=False)
sample = pd.read_csv(SAMPLE_PATH)
print(f'Sample: {len(sample):,} pairs from {sample.imdb_id.nunique():,} titles')


# %% Cell 3: translate (rerun daily)
def load_done(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {json.loads(line)['pair_id'] for line in f}


def call_model(batch):
    payload = U.build_batch_payload(
        [{'id': r['pair_id'], 'en': r['en']} for r in batch], ['id', 'en'])
    r = client.chat.completions.create(
        model=MODEL,
        messages=[{'role': 'system', 'content': SYSTEM_PROMPT},
                  {'role': 'user', 'content': payload}],
        temperature=TEMPERATURE,
        reasoning_effort=REASONING_EFFORT,
        response_format={'type': 'json_object'},
    )
    return r.choices[0].message.content, r.usage.total_tokens


def translate_batch(batch, retries=3):
    """Returns ({pair_id: hebrew}, tokens). Raises on daily quota."""
    ids = [r['pair_id'] for r in batch]
    for attempt in range(retries):
        try:
            text, tokens = call_model(batch)
            items = U.parse_json_items(text, 'translations', ids)
            return {int(k): v.get('he', '').strip() for k, v in items.items()}, tokens
        except Exception as e:
            if U.is_daily_quota_error(e):
                raise
            print(f'Retry {attempt + 1}: {str(e)[:200]}')
            time.sleep(15 * (attempt + 1))
    return {}, 0


done = load_done(OUT_PATH)
todo = sample[~sample.pair_id.isin(done)].to_dict('records')
print(f'Done: {len(done):,} | To do: {len(todo):,}')

tokens_today = 0
try:
    with open(OUT_PATH, 'a') as f:
        for i, batch in enumerate(U.chunk(todo, BATCH_SIZE)):
            got, tokens = translate_batch(batch)
            tokens_today += tokens
            for r in batch:
                if got.get(r['pair_id']):
                    rec = {**r, 'he_mt': got[r['pair_id']], 'model': MODEL,
                           'temperature': TEMPERATURE, 'prompt': SYSTEM_PROMPT,
                           'batch_size': BATCH_SIZE,
                           'batch_tokens': tokens, 'ts': time.strftime('%Y-%m-%d %H:%M')}
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            f.flush()
            if i % 10 == 0:
                print(f'batch {i}: +{len(got)}/{len(batch)}, tokens today {tokens_today:,}')
            time.sleep(SLEEP_SEC)
except Exception as e:
    if U.is_daily_quota_error(e):
        print('Daily quota reached. Rerun this cell tomorrow, it will continue.')
    else:
        raise

done = load_done(OUT_PATH)
print(f'Total translated: {len(done):,}/{len(sample):,} | tokens this run: {tokens_today:,}')

# %% Cell 4: (optional) does batching change quality? Re-translate the pilot in batches
# and compare with the single-line pilot translations.
pilot = pd.read_csv(f'{PROC_DIR}/pilot_200_translated.csv')
rows = pilot[['pair_id', 'en']].to_dict('records')
batch_mt = {}
for batch in U.chunk(rows, BATCH_SIZE):
    got, _ = translate_batch(batch)
    batch_mt.update(got)
    time.sleep(SLEEP_SEC)
pilot['he_mt_batch'] = pilot.pair_id.map(batch_mt)
same = (pilot.he_mt.str.strip() == pilot.he_mt_batch.str.strip()).mean()
print(f'Identical to single-line translation: {same:.0%}')
pilot.to_csv(f'{PROC_DIR}/pilot_200_batch_vs_single.csv', index=False)
