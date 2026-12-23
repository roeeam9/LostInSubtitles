# LostInSubtitles - large language models on the same test lines (Google Colab, CPU is enough)
# 1) Zero-shot, without the human subtitle: the same input that the detector gets.
#    The 150-line test set for both models, and all judge-labeled test lines for the 20B model.
#    (The test labels come from the 120B model, so scoring it there would not be fair.)
# 2) The labeling judge (it sees the human subtitle) on the 150 lines: how good are our labels?
# Answers are cached, so the script can be rerun after the daily quota ends.

# %% Cell 1: setup
!pip -q install groq
!git clone -q https://github.com/roeeam9/lostinsubtitles /content/lostinsubtitles 2>/dev/null || git -C /content/lostinsubtitles pull -q

import json
import sys
import time
import pandas as pd
from groq import Groq
from google.colab import drive, userdata

REPO = '/content/lostinsubtitles'
sys.path.insert(0, f'{REPO}/src')
import lis_utils as U

drive.mount('/content/drive')
PROC_DIR = '/content/drive/MyDrive/LostInSubtitles/data/processed'
OUT_DIR = '/content/drive/MyDrive/LostInSubtitles/results'
CACHE = f'{PROC_DIR}/llm_baselines.jsonl'
SLEEP_SEC = 2.1

ZS_PROMPT = U.read_prompt(f'{REPO}/src/04_eda_baselines.py', 'ZS_PROMPT')
JUDGE_PROMPT = U.read_prompt(f'{REPO}/src/03_label.py', 'JUDGE_PROMPT')
hand = pd.read_csv(f'{REPO}/data/samples/hand_test_150_labels.csv')
hand['y'] = U.to_binary(hand.label_final)
test = pd.read_csv(f'{PROC_DIR}/split_test.csv')
client = Groq(api_key=userdata.get('GROQ_API_KEY'))

# name: (model, prompt, fields, reasoning effort, batch size, lines). Small jobs come first.
JOBS = {
    'zero-shot 20B, hand': ('openai/gpt-oss-20b', ZS_PROMPT, ['id', 'en', 'mt'], 'low', 20, hand),
    'zero-shot 120B, hand': ('openai/gpt-oss-120b', ZS_PROMPT, ['id', 'en', 'mt'], 'low', 20, hand),
    'judge 120B, hand': ('openai/gpt-oss-120b', JUDGE_PROMPT, ['id', 'en', 'mt', 'ref'],
                         'medium', 10, hand),
    'zero-shot 20B, test': ('openai/gpt-oss-20b', ZS_PROMPT, ['id', 'en', 'mt'], 'low', 20, test)}

# %% Cell 2: ask the models (rerun to continue)
for job, (model, prompt, fields, effort, size, lines) in JOBS.items():
    done = {r['id'] for r in U.read_jsonl(CACHE) if r['job'] == job}
    todo = [{'id': r.pair_id, 'en': r.en, 'mt': r.he_mt, 'ref': r.he_ref}
            for r in lines.itertuples() if r.pair_id not in done]
    print(f'{job}: {len(todo)} lines to do')
    try:
        for batch in U.chunk(todo, size):
            start = time.time()
            text, used = U.ask(client, model, prompt, U.build_batch_payload(batch, fields),
                               temperature=0, reasoning_effort=effort,
                               response_format={'type': 'json_object'})
            got = U.parse_json_items(text, 'judgments', [b['id'] for b in batch])
            U.append_jsonl(CACHE, [
                {'job': job, 'id': int(k), 'label': v.get('label'), 'model': model,
                 'batch_size': len(batch), 'tokens': round(used / len(batch), 1),
                 'seconds': round((time.time() - start) / len(batch), 3)}
                for k, v in got.items()])
            time.sleep(SLEEP_SEC)
    except Exception as e:
        print('Stopped:', str(e)[:200])

# %% Cell 3: results
answers = pd.DataFrame(U.read_jsonl(CACHE)).drop_duplicates(['job', 'id'], keep='last')
results = {}
for job, (model, prompt, fields, effort, size, lines) in JOBS.items():
    a = answers[(answers.job == job) & answers.label.isin(['correct', 'error'])]
    m = lines[['pair_id', 'y']].merge(a, left_on='pair_id', right_on='id')
    if len(m):
        pred = U.to_binary(m.label)
        results[job] = {**U.binary_metrics(m.y, pred), 'kappa': U.kappa(m.y, pred),
                        'lines': len(m), 'of': len(lines),
                        'tokens_per_line': round(m.tokens.mean(), 1),
                        'seconds_per_line': round(m.seconds.mean(), 3)}
with open(f'{OUT_DIR}/llm_baselines.json', 'w') as f:
    json.dump(results, f, indent=2, default=float)
print(pd.DataFrame(results).T.to_string())
