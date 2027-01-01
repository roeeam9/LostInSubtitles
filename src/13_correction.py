# LostInSubtitles - correct only the flagged lines with a large model (Google Colab, CPU)
# The detector flagged 87 of the 150 test lines. GPT-OSS 120B gets these lines, without the
# human subtitle, and may rewrite them. The labeling judge then marks the line before and after.
# Everything it needs is in the repo, so no Google Drive approval.

# %% Cell 1: correct and judge
import json
import subprocess
import sys
import time
subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'groq'], check=True)
import pandas as pd
from google.colab import userdata
from groq import Groq

REPO = '/content/lostinsubtitles'
sys.path.insert(0, f'{REPO}/src')
import lis_utils as U

MODEL = 'openai/gpt-oss-120b'
FIX_PROMPT = (
    'You edit Hebrew subtitles that were translated by a machine. For each item you get the '
    'English source line (en) and the machine translation (mt). The line was flagged as '
    'suspicious, but it may be correct. If the translation has a wrong word, a wrong meaning, '
    'an idiom translated literally or a word that does not exist in Hebrew, write a corrected, '
    'natural Hebrew subtitle. If it is fine, return it unchanged. Answer only with JSON: '
    '{"items": [{"id": <id>, "he": "<Hebrew subtitle>"}]}'
)
JUDGE_PROMPT = U.read_prompt(f'{REPO}/src/03_label.py', 'JUDGE_PROMPT')

hand = pd.read_csv(f'{REPO}/data/samples/hand_test_150_labels.csv')
lines = pd.read_csv(f'{REPO}/results/detector_lines.csv')
flagged = lines[(lines.split == 'hand') & (lines.pred == 1)].pair_id
d = hand[hand.pair_id.isin(flagged)].copy()
client = Groq(api_key=userdata.get('GROQ_API_KEY').strip())
tokens = {}


def ask_all(rows, prompt, key, job, effort):
    """Ask in batches of 10. A second round asks again about the missing ids."""
    out = {}
    for _ in range(2):
        for batch in U.chunk([r for r in rows if str(r['id']) not in out], 10):
            text, used = U.ask(client, MODEL, prompt, U.build_batch_payload(batch, batch[0].keys()),
                               temperature=0, reasoning_effort=effort,
                               response_format={'type': 'json_object'})
            out.update(U.parse_json_items(text, key, [r['id'] for r in batch]))
            tokens[job] = tokens.get(job, 0) + used
            time.sleep(2.1)
    return out


fixed = ask_all([{'id': r.pair_id, 'en': r.en, 'mt': r.he_mt} for r in d.itertuples()],
                FIX_PROMPT, 'items', 'correct', 'low')
d['he_fixed'] = [fixed.get(str(i), {}).get('he') or mt for i, mt in zip(d.pair_id, d.he_mt)]
for col, job in [('he_mt', 'judge_before'), ('he_fixed', 'judge_after')]:
    marks = ask_all([{'id': r['pair_id'], 'en': r['en'], 'mt': r[col], 'ref': r['he_ref']}
                     for _, r in d.iterrows()], JUDGE_PROMPT, 'judgments', job, 'medium')
    d[job] = [marks.get(str(i), {}).get('label') for i in d.pair_id]

# %% Cell 2: print the result, one line per subtitle
print('TOKENS', json.dumps({k: round(v / len(d), 1) for k, v in tokens.items()}), 'lines', len(d))
for r in d.itertuples():
    marks = f'{str(r.judge_before)[:1]}{str(r.judge_after)[:1]}'
    print(f"FIX|{r.pair_id}|{marks}|{'=' if r.he_fixed == r.he_mt else r.he_fixed}")
