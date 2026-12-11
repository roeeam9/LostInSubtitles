# LostInSubtitles - layered labeling (Google Colab, GPU runtime recommended)
# Layer 1: drop pairs where the human reference is not usable (alignment filter)
# Layer 2: cheap translation very close to the reference -> "correct"
# Layer 3: everything else -> LLM judge (GPT-OSS 120B on Groq)
# Layer 4: check the judge against hand labels on the pilot (Cohen's kappa)
#
# Run first with MODE = 'pilot' (200 hand-labeled lines) to tune the thresholds
# and check the judge. Then MODE = 'main'.

# %% Cell 1: setup
!pip -q install groq sentence-transformers
!git clone -q https://github.com/roeeam9/lostinsubtitles /content/lostinsubtitles 2>/dev/null || git -C /content/lostinsubtitles pull -q

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from groq import Groq
from google.colab import drive, userdata
from sentence_transformers import SentenceTransformer

sys.path.insert(0, '/content/lostinsubtitles/src')
import lis_utils as U

drive.mount('/content/drive')
PROC_DIR = '/content/drive/MyDrive/LostInSubtitles/data/processed'

MODE = 'pilot'   # 'pilot' or 'main'
JUDGE_MODEL = 'openai/gpt-oss-120b'
JUDGE_BATCH = 10
SLEEP_SEC = 2.1
ALIGN_MIN = 0.5          # layer 1: min LaBSE(en, he_ref)
HI = 0.95                # layer 2: LaBSE(he_mt, he_ref) above this -> correct (0.85 let 22/50 pilot errors through)
PROMPT_V = 'v2'

JUDGE_PROMPT = (
    'You check Hebrew subtitle translations made by a machine. For each item you get the '
    'English source line (en), the machine translation (mt) and a human subtitle (ref). '
    'The human subtitle can be shortened, misaligned or wrong, so use it only as a hint. '
    'Decide if the machine translation correctly conveys the meaning of the English line '
    'in Hebrew. Awkward but understandable wording is still "correct". Mark "error" for: '
    'wrong meaning or wrong word, idiom or slang translated literally, a word that does not '
    'exist in Hebrew, missing or added content that changes the meaning, wrong numbers or '
    'names, or a tone change that changes the meaning. '
    'Read every Hebrew word carefully: an invented form or a wrong verb pattern (binyan) '
    'is an error even if the intended word can be guessed. Check that no English word was '
    'confused with a similar-looking or similar-sounding word. '
    'Not errors: the gender of "you" when the line does not tell it, a different but '
    'reasonable spelling of a foreign name, and loose wording that keeps the meaning. '
    'Answer only with JSON: {"judgments": [{"id": <id>, "label": "correct" | "error", '
    '"error_type": "none" | "word" | "idiom" | "slang" | "nonword" | "omission" | '
    '"addition" | "number" | "name" | "grammar" | "other", "ref_usable": true | false}]}'
)

if MODE == 'pilot':
    df = pd.read_csv(f'{PROC_DIR}/pilot_200_translated.csv')
else:
    df = pd.read_json(f'{PROC_DIR}/translations.jsonl', lines=True)
OUT_PATH = f'{PROC_DIR}/labels_{MODE}.csv'
print(len(df), 'pairs')

# %% Cell 2: layers 1-2 with LaBSE similarities
labse = SentenceTransformer('sentence-transformers/LaBSE')


def cos(a, b):
    ea = labse.encode(list(a), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    eb = labse.encode(list(b), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    return (ea * eb).sum(1)


df['sim_src_ref'] = cos(df.en, df.he_ref)   # is the reference aligned with the source?
df['sim_mt_ref'] = cos(df.he_mt, df.he_ref)  # is the cheap translation close to the reference?
df['sim_src_mt'] = cos(df.en, df.he_mt)      # reference-free score, used as a baseline in 04
df['len_ratio'] = df.he_ref.str.len() / df.en.str.len().clip(lower=1)
df['layer'] = [U.layer_decision(a, b, r, ALIGN_MIN, hi=HI)
               for a, b, r in zip(df.sim_src_ref, df.sim_mt_ref, df.len_ratio)]
print(df.layer.value_counts())

# %% Cell 3: layer 3, LLM judge on the 'judge' rows (and on everything in pilot mode)
client = Groq(api_key=userdata.get('GROQ_API_KEY'))


def judge_batch(rows, retries=3):
    payload = U.build_batch_payload(
        [{'id': r['pair_id'], 'en': r['en'], 'mt': r['he_mt'], 'ref': r['he_ref']} for r in rows],
        ['id', 'en', 'mt', 'ref'])
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{'role': 'system', 'content': JUDGE_PROMPT},
                          {'role': 'user', 'content': payload}],
                temperature=0,
                reasoning_effort='medium',
                response_format={'type': 'json_object'},
            )
            return U.parse_json_items(r.choices[0].message.content, 'judgments',
                                      [x['pair_id'] for x in rows])
        except Exception as e:
            if U.is_daily_quota_error(e):
                raise
            print(f'Retry {attempt + 1}: {str(e)[:200]}')
            time.sleep(15 * (attempt + 1))
    return {}


# In pilot mode the judge sees every line, so we can measure it on all 200.
to_judge = df if MODE == 'pilot' else df[df.layer == 'judge']
cache_path = f'{PROC_DIR}/judge_cache_{MODE}_{PROMPT_V}.jsonl'
cache = {}
if os.path.exists(cache_path):
    with open(cache_path) as f:
        cache = {str(j['id']): j for j in map(json.loads, f)}

todo = [r for r in to_judge.to_dict('records') if str(r['pair_id']) not in cache]
print(f'Judge: {len(todo)} to do, {len(cache)} cached')
try:
    with open(cache_path, 'a') as f:
        for batch in U.chunk(todo, JUDGE_BATCH):
            for k, v in judge_batch(batch).items():
                cache[k] = v
                f.write(json.dumps(v, ensure_ascii=False) + '\n')
            time.sleep(SLEEP_SEC)
except Exception as e:
    print('Stopped:', str(e)[:200], '- rerun later, the cache keeps the progress.')

df['judge_label'] = df.pair_id.astype(str).map(lambda i: cache.get(i, {}).get('label'))
df['judge_type'] = df.pair_id.astype(str).map(lambda i: cache.get(i, {}).get('error_type'))
df['ref_usable'] = df.pair_id.astype(str).map(lambda i: cache.get(i, {}).get('ref_usable'))

# Final label: layer 2 decides 'correct' rows, the judge decides the rest, 'drop' is removed.
df['label'] = np.where(df.layer == 'correct', 'correct', df.judge_label)
df.loc[df.layer == 'drop', 'label'] = None
df.to_csv(OUT_PATH, index=False)
print(df.label.value_counts(dropna=False))

# %% Cell 4: layer 4, agreement with hand labels (pilot only)
# hand_labels.csv comes from the labeling tool: pair_id, label (ok/minor/major), ref_bad
if MODE == 'pilot':
    hand = pd.read_csv(f'{PROC_DIR}/hand_labels_pilot.csv')
    m = df.merge(hand[['pair_id', 'label']].rename(columns={'label': 'hand'}), on='pair_id')
    m = m[m.judge_label.notna()]
    y_hand, y_judge = U.to_binary(m.hand), U.to_binary(m.judge_label)
    print('Judge vs hand, kappa:', U.kappa(y_hand, y_judge))
    print('Judge as a classifier:', U.binary_metrics(y_hand, y_judge))

    # Would layer 2 alone have been safe? Errors that layer 2 marked "correct":
    leak = m[(m.layer == 'correct') & (U.to_binary(m.hand) == 1)]
    print(f'Hand-labeled errors that layer 2 calls correct: {len(leak)}')
    for t in [0.75, 0.8, 0.85, 0.9, 0.95]:
        sel = m.sim_mt_ref >= t
        print(f'HI={t}: {sel.mean():.0%} of lines skip the judge, '
              f'{(U.to_binary(m.hand[sel]) == 1).sum()} hand errors among them')

    dis = m[y_hand != y_judge][['en', 'he_ref', 'he_mt', 'hand', 'judge_label', 'judge_type']]
    dis.to_csv(f'{PROC_DIR}/judge_disagreements_pilot.csv', index=False)
    print(dis.head(20).to_string())
