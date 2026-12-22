# LostInSubtitles - does scene context help the cheap translator? (Google Colab, CPU is enough)
# The detector stays single-line. This experiment is only about the translator.
# The 200 pilot lines are translated twice on the same day with the same model:
#   A) the line alone
#   B) the line with the 3 English lines that come before it in the same subtitle file
# Both versions use batches of 10 lines, because the free tier allows only 100 requests a day.
# The judge checks both versions, and we count fixed and new errors (exact McNemar test).
# Lines where the judge disagrees between A and B are exported for a blind manual check.

# %% Cell 1: setup
!pip -q install groq
!git clone -q https://github.com/roeeam9/lostinsubtitles /content/lostinsubtitles 2>/dev/null || git -C /content/lostinsubtitles pull -q

import ast
import glob
import json
import os
import sys
import time
import pandas as pd
from groq import Groq
from google.colab import drive, userdata

sys.path.insert(0, '/content/lostinsubtitles/src')
import lis_utils as U

drive.mount('/content/drive')
RAW_DIR = '/content/drive/MyDrive/LostInSubtitles/data/raw'
PROC_DIR = '/content/drive/MyDrive/LostInSubtitles/data/processed'
OUT_DIR = '/content/drive/MyDrive/LostInSubtitles/results'
os.makedirs(OUT_DIR, exist_ok=True)

TRANSLATOR = 'openai/gpt-oss-20b'
JUDGE = 'openai/gpt-oss-120b'
TEMPERATURE = 0.2
K_LINES = 3
JUDGE_BATCH = 10
SLEEP_SEC = 2.1
MT_BATCH = 10
OUTPUT_FORMAT = ('Answer only with JSON: '
                 '{"translations": [{"id": <id>, "he": "<Hebrew translation>"}, ...]}')
PROMPTS = {
    'alone': ('You are a subtitle translator. You get a JSON list of unrelated English subtitle '
              'lines from different movies, each with an id. Translate each line (en) into '
              'natural Hebrew on its own. ' + OUTPUT_FORMAT),
    'context': ('You are a subtitle translator. You get a JSON list of unrelated English subtitle '
                'lines from different movies, each with an id and the previous lines of its scene. '
                'Use the previous lines only to understand the meaning, do not translate them. '
                'Translate each line (en) into natural Hebrew on its own. ' + OUTPUT_FORMAT)}
CONTEXT_PATH = f'{PROC_DIR}/pilot_context.jsonl'
MT_PATH = f'{PROC_DIR}/context_translations_batch.jsonl'
JUDGE_PATH = f'{PROC_DIR}/context_judge_v2.jsonl'
client = Groq(api_key=userdata.get('GROQ_API_KEY'))


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def append_jsonl(path, records):
    with open(path, 'a') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def ask(model, system, user, retries=4, **kw):
    """One chat request. Waits on per-minute limits, raises on the daily quota."""
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=model, messages=[{'role': 'system', 'content': system},
                                       {'role': 'user', 'content': user}], **kw)
            return r.choices[0].message.content.strip(), r.usage.total_tokens
        except Exception as e:
            if U.is_daily_quota_error(e) or attempt == retries - 1:
                raise
            print(f'Retry {attempt + 1}: {str(e)[:150]}')
            time.sleep(15 * (attempt + 1))


# %% Cell 2: previous lines of every pilot line (one pass over the corpus, a few minutes)
pilot = pd.read_csv(f'{PROC_DIR}/pilot_200.csv')
if not os.path.exists(CONTEXT_PATH):
    targets = {(U.title_key(r.imdb_id), r.en, r.he_ref): int(r.pair_id)
               for r in pilot.itertuples()}
    paths = [glob.glob(f'{RAW_DIR}/*.en-he.{ext}')[0] for ext in ['ids', 'en', 'he']]
    with open(paths[0]) as fi, open(paths[1]) as fe, open(paths[2]) as fh:
        triples = ((ids.split('\t')[0], en, he) for ids, en, he in zip(fi, fe, fh))
        found = U.collect_context(triples, targets, k=K_LINES)
    append_jsonl(CONTEXT_PATH, [{'pair_id': k, 'context': v} for k, v in found.items()])
context = {r['pair_id']: r['context'] for r in read_jsonl(CONTEXT_PATH)}
print(f'Found {len(context)}/{len(pilot)} lines, '
      f'{sum(1 for c in context.values() if c)} of them have previous lines')

# %% Cell 3: translate both versions (rerun to continue)
pilot['en'] = pilot['en'].map(U.strip_dash)
pilot['he_ref'] = pilot['he_ref'].map(U.strip_dash)
# Lines without previous lines are the same task in A and B, so they are left out.
lines = pilot[pilot.pair_id.map(lambda i: bool(context.get(i)))].reset_index(drop=True)
for arm, system in PROMPTS.items():
    for attempt in range(3):   # later passes pick up lines that were missing in the answer
        done = {r['pair_id'] for r in read_jsonl(MT_PATH) if r['arm'] == arm}
        todo = [r for r in lines.to_dict('records') if r['pair_id'] not in done]
        if not todo:
            break
        print(f'{arm}: {len(todo)} lines to translate')
        for batch in U.chunk(todo, MT_BATCH):
            items = [{'id': r['pair_id'], 'en': r['en']} for r in batch]
            if arm == 'context':
                items = [{**x, 'previous': context[x['id']]} for x in items]
            text, used = ask(TRANSLATOR, system, U.build_batch_payload(items, list(items[0])),
                             temperature=TEMPERATURE, reasoning_effort='low',
                             response_format={'type': 'json_object'})
            got = U.parse_json_items(text, 'translations', [x['id'] for x in items])
            append_jsonl(MT_PATH, [
                {'pair_id': int(k), 'arm': arm, 'he_mt': v['he'].strip(), 'model': TRANSLATOR,
                 'temperature': TEMPERATURE, 'prompt': system, 'batch_size': len(batch),
                 'tokens': round(used / len(batch), 1)}
                for k, v in got.items() if v.get('he', '').strip()])
            time.sleep(SLEEP_SEC)
mt = pd.DataFrame(read_jsonl(MT_PATH))
print(mt.groupby('arm').tokens.agg(['count', 'mean']).round(0))

# %% Cell 4: judge both versions (uses the daily quota of the judge, rerun to continue)
# The judge prompt is read from 03_label.py, so both experiments use the same one.
with open('/content/lostinsubtitles/src/03_label.py') as f:
    source = f.read()
start = source.index('JUDGE_PROMPT = (') + len('JUDGE_PROMPT = ')
JUDGE_PROMPT = ast.literal_eval(source[start:source.index('\n)', start) + 2])

todo = mt.merge(lines[['pair_id', 'en', 'he_ref']], on='pair_id')
judged = {(j['id'], j['arm']) for j in read_jsonl(JUDGE_PATH)}
for arm in ['alone', 'context']:
    rows = [{'id': r.pair_id, 'en': r.en, 'mt': r.he_mt, 'ref': r.he_ref}
            for r in todo[todo.arm == arm].itertuples() if (r.pair_id, arm) not in judged]
    print(arm, len(rows), 'to judge')
    for batch in U.chunk(rows, JUDGE_BATCH):
        text, _ = ask(JUDGE, JUDGE_PROMPT, U.build_batch_payload(batch, ['id', 'en', 'mt', 'ref']),
                      temperature=0, reasoning_effort='medium',
                      response_format={'type': 'json_object'})
        items = U.parse_json_items(text, 'judgments', [b['id'] for b in batch])
        append_jsonl(JUDGE_PATH, [{**v, 'id': int(k), 'arm': arm} for k, v in items.items()])
        time.sleep(SLEEP_SEC)

# %% Cell 5: compare, and export the disagreements for a blind manual check
judge = pd.DataFrame(read_jsonl(JUDGE_PATH)).pivot(index='id', columns='arm', values='label').dropna()
err = {arm: U.to_binary(judge[arm]) for arm in ['alone', 'context']}
result = U.paired_test(err['alone'], err['context'])
result['tokens_per_line'] = mt.groupby('arm').tokens.mean().round(1).to_dict()
with open(f'{OUT_DIR}/context_experiment.json', 'w') as f:
    json.dump(result, f, indent=2)
print(json.dumps(result, indent=2))

changed = judge.index[err['alone'] != err['context']]
key = todo[todo.pair_id.isin(changed)].sample(frac=1, random_state=42).reset_index(drop=True)
key['row_id'] = key.index
key['context'] = key.pair_id.map(lambda i: ' / '.join(context[i]))
key[['row_id', 'pair_id', 'arm']].to_csv(f'{PROC_DIR}/context_blind_key.csv', index=False)
(key[['row_id', 'context', 'en', 'he_mt', 'he_ref']]
 .rename(columns={'row_id': 'pair_id'})
 .to_csv(f'{PROC_DIR}/context_blind_to_label.csv', index=False))
print(f'{len(changed)} lines changed, {len(key)} translations to check by hand')
