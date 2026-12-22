# LostInSubtitles - does scene context help the cheap translator? (Google Colab, CPU is enough)
# The detector stays single-line. This experiment is only about the translator.
# The 200 pilot lines are translated twice on the same day with the same model:
#   A) the line alone, with the original pilot prompt
#   B) the line after the 3 English lines that come before it in the same subtitle file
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
PROMPT_ALONE = ('You are a subtitle translator. Translate the English subtitle line '
                'into natural Hebrew. Output only the Hebrew translation.')
PROMPT_CONTEXT = ('You are a subtitle translator. You get the previous lines of a scene and '
                  'one English subtitle line. Use the previous lines only to understand the '
                  'meaning. Translate only the last line into natural Hebrew. '
                  'Output only the Hebrew translation of that line.')
CONTEXT_PATH = f'{PROC_DIR}/pilot_context.jsonl'
MT_PATH = f'{PROC_DIR}/context_translations.jsonl'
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
done = {(r['pair_id'], r['arm']) for r in read_jsonl(MT_PATH)}
tokens = 0
for i, r in enumerate(lines.itertuples()):
    jobs = {'alone': (PROMPT_ALONE, r.en),
            'context': (PROMPT_CONTEXT, U.context_message(context[r.pair_id], r.en))}
    for arm, (system, user) in jobs.items():
        if (r.pair_id, arm) in done:
            continue
        he, used = ask(TRANSLATOR, system, user, temperature=TEMPERATURE, reasoning_effort='low')
        tokens += used
        append_jsonl(MT_PATH, [{'pair_id': int(r.pair_id), 'arm': arm, 'he_mt': he,
                                'model': TRANSLATOR, 'temperature': TEMPERATURE,
                                'system': system, 'user': user, 'tokens': used}])
        time.sleep(SLEEP_SEC)
    if i % 25 == 0:
        print(f'{i}/{len(lines)}, tokens {tokens:,}')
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
