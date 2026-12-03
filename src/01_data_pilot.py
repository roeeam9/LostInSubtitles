# LostInSubtitles - data pilot (runs in Google Colab, cell by cell)
# Requires: Colab secret GROQ_API_KEY, Google Drive mounted.

# %% Cell 1: download OpenSubtitles en-he from OPUS
from google.colab import drive
import os
import glob
import zipfile
import requests

drive.mount('/content/drive')

DATA_DIR = '/content/drive/MyDrive/LostInSubtitles/data/raw'
OPUS_API = ('https://opus.nlpl.eu/opusapi/?source=en&target=he'
            '&corpus=OpenSubtitles&version=v2018&preprocessing=moses')

os.makedirs(DATA_DIR, exist_ok=True)


def get_opus_zip_info(api_url):
    corpora = requests.get(api_url, timeout=60).json()['corpora']
    return next(c for c in corpora if c['url'].endswith('.zip'))


def download(url, path):
    if os.path.exists(path):
        return
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(path, 'wb') as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)


info = get_opus_zip_info(OPUS_API)
print(f"URL: {info['url']}")
print(f"Size: {int(info['size']) / 1024:.1f} MB")

zip_path = os.path.join(DATA_DIR, 'en-he.zip')
download(info['url'], zip_path)
zipfile.ZipFile(zip_path).extractall(DATA_DIR)

en_path = glob.glob(f'{DATA_DIR}/*.en-he.en')[0]
he_path = glob.glob(f'{DATA_DIR}/*.en-he.he')[0]
ids_path = glob.glob(f'{DATA_DIR}/*.en-he.ids')[0]

# Sanity check: first aligned pairs and corpus size
with open(en_path) as fe, open(he_path) as fh, open(ids_path) as fi:
    for _ in range(5):
        print(fi.readline().strip())
        print('  EN:', fe.readline().strip())
        print('  HE:', fh.readline().strip())

with open(en_path) as f:
    print('Total pairs:', sum(1 for _ in f))

# %% Cell 2: build a clean pool and sample the pilot
import re
import random
import pandas as pd

PROC_DIR = '/content/drive/MyDrive/LostInSubtitles/data/processed'
os.makedirs(PROC_DIR, exist_ok=True)

SEED = 42
KEEP_PROB = 0.005
MIN_WORDS, MAX_WORDS = 3, 25
MIN_RATIO, MAX_RATIO = 0.4, 2.0
PILOT_SIZE = 200

HEB = re.compile(r'[֐-׿]')
LATIN = re.compile(r'[A-Za-z]')
NOISE = re.compile(r'(subtitle|sync|www\.|http|♪|translated by|\[|\])', re.I)


def parse_ids(line):
    # en/<year>/<imdb_id>/<file>
    year, imdb_id = line.split('\t')[0].split('/')[1:3]
    return int(year), imdb_id


def is_clean(en, he):
    n_words = len(en.split())
    if not MIN_WORDS <= n_words <= MAX_WORDS:
        return False
    if not HEB.search(he) or LATIN.search(he):
        return False
    if NOISE.search(en) or NOISE.search(he):
        return False
    ratio = len(he) / max(len(en), 1)
    return MIN_RATIO <= ratio <= MAX_RATIO


random.seed(SEED)
rows = []
with open(en_path) as fe, open(he_path) as fh, open(ids_path) as fi:
    for en, he, ids in zip(fe, fh, fi):
        if random.random() > KEEP_PROB:
            continue
        en, he = en.strip(), he.strip()
        if is_clean(en, he):
            year, imdb_id = parse_ids(ids)
            rows.append((imdb_id, year, en, he))

pool = pd.DataFrame(rows, columns=['imdb_id', 'year', 'en', 'he_ref'])
pool = pool.drop_duplicates(subset='en', keep='first').reset_index(drop=True)
pool.insert(0, 'pair_id', range(len(pool)))
pool.to_csv(f'{PROC_DIR}/pool.csv', index=False)

pilot = (pool.sample(frac=1, random_state=SEED)
             .drop_duplicates(subset='imdb_id')
             .head(PILOT_SIZE)
             .reset_index(drop=True))
pilot.to_csv(f'{PROC_DIR}/pilot_200.csv', index=False)

print(f'Pool: {len(pool):,} pairs from {pool.imdb_id.nunique():,} titles')
print(f'Pilot: {len(pilot)} pairs from {pilot.imdb_id.nunique()} titles')
print(pilot[['en', 'he_ref']].head(10).to_string())

# %% Cell 3: translate the pilot with the cheap model (Groq)
import time
from groq import Groq
from google.colab import userdata

MODEL = 'openai/gpt-oss-20b'
TEMPERATURE = 0.2
REASONING_EFFORT = 'low'
SLEEP_SEC = 2.1
SYSTEM_PROMPT = ('You are a subtitle translator. Translate the English subtitle line '
                 'into natural Hebrew. Output only the Hebrew translation.')

OUT_PATH = f'{PROC_DIR}/pilot_200_translated.csv'
client = Groq(api_key=userdata.get('GROQ_API_KEY'))


def strip_dash(text):
    return re.sub(r'^\s*-\s*', '', str(text)).strip()


def translate(text, retries=3):
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[{'role': 'system', 'content': SYSTEM_PROMPT},
                          {'role': 'user', 'content': text}],
                temperature=TEMPERATURE,
                reasoning_effort=REASONING_EFFORT,
            )
            return r.choices[0].message.content.strip(), r.usage.total_tokens
        except Exception as e:
            print(f'Retry {attempt + 1}: {e}')
            time.sleep(10 * (attempt + 1))
    return None, 0


pilot = pd.read_csv(f'{PROC_DIR}/pilot_200.csv')
pilot['en'] = pilot['en'].map(strip_dash)
pilot['he_ref'] = pilot['he_ref'].map(strip_dash)

done = pd.read_csv(OUT_PATH) if os.path.exists(OUT_PATH) else pd.DataFrame()
done_ids = set(done['pair_id']) if len(done) else set()

results = []
for _, row in pilot.iterrows():
    if row.pair_id in done_ids:
        continue
    he_mt, tokens = translate(row.en)
    results.append({**row.to_dict(), 'he_mt': he_mt, 'model': MODEL,
                    'temperature': TEMPERATURE, 'prompt': SYSTEM_PROMPT,
                    'tokens': tokens})
    if len(results) % 20 == 0:
        print(f'{len(done_ids) + len(results)}/{len(pilot)}')
        pd.concat([done, pd.DataFrame(results)]).to_csv(OUT_PATH, index=False)
    time.sleep(SLEEP_SEC)

out = pd.concat([done, pd.DataFrame(results)], ignore_index=True)
out.to_csv(OUT_PATH, index=False)

print(f'Translated: {out.he_mt.notna().sum()}/{len(out)}')
print(f'Total tokens: {out.tokens.sum():,}')
print(out[['en', 'he_ref', 'he_mt']].head(15).to_string())
