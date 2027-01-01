# LostInSubtitles - speed of the detector and CometKiwi on the 150-line test set
# (Google Colab, GPU). Everything it needs is in the repo, so no Google Drive approval.
# Install first: Cell 1 of notebooks/12_final_gpu_run.ipynb.

# %% Cell 1: setup
import json
import sys
import time
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO = '/content/lostinsubtitles'
sys.path.insert(0, f'{REPO}/src')
import lis_utils as U

hand = pd.read_csv(f'{REPO}/data/samples/hand_test_150_labels.csv')
y = U.to_binary(hand.label_final)
pairs = hand[['en', 'he_mt']].values.tolist()

# %% Cell 2: speed of the final detector (the weights do not matter for the timing)


def ms_per_line(score, lines, repeats=3):
    """Median time per line. The first pass is a warm-up and is not counted."""
    times = []
    for _ in range(repeats + 1):
        start = time.time()
        for batch in U.chunk(lines, 50):
            score(batch)
        times.append(1000 * (time.time() - start) / len(lines))
    return round(sorted(times[1:])[repeats // 2], 2)


speed = {'gpu': torch.cuda.get_device_name(0), 'batch_size': 50}
for device in ['cuda', 'cpu']:
    tok = AutoTokenizer.from_pretrained('xlm-roberta-base')
    xlmr = AutoModelForSequenceClassification.from_pretrained('xlm-roberta-base', num_labels=2)
    xlmr.eval().to(device)
    labse = SentenceTransformer('sentence-transformers/LaBSE', device=device)

    def run_xlmr(batch):
        enc = tok(*map(list, zip(*batch)), truncation=True, max_length=128, padding=True,
                  return_tensors='pt').to(device)
        with torch.no_grad():
            xlmr(**enc).logits.cpu()

    def run_labse(batch):
        for side in zip(*batch):
            labse.encode(list(side), batch_size=50, normalize_embeddings=True)

    lines = pairs * 4 if device == 'cuda' else pairs
    a, b = ms_per_line(run_xlmr, lines), ms_per_line(run_labse, lines)
    speed[device] = {'xlmr_one_seed_ms': a, 'labse_similarity_ms': b,
                     'final_detector_ms': round(3 * a + b, 2)}   # 3 seeds are averaged
print('SPEED', json.dumps(speed))

# %% Cell 3: CometKiwi on the 150 lines (no threshold, so AUC only)
from comet import download_model, load_from_checkpoint
from google.colab import userdata
from huggingface_hub import login

login(userdata.get('HF_TOKEN').strip())
kiwi = load_from_checkpoint(download_model('Unbabel/wmt22-cometkiwi-da'))
scores = kiwi.predict([{'src': s, 'mt': m} for s, m in pairs], batch_size=32, gpus=1).scores
print('KIWI AUC', U.binary_metrics(y, y, [-s for s in scores])['auc'])
print('KIWI', json.dumps([round(float(s), 4) for s in scores]))

# %% Cell 4: is the detector better than CometKiwi on the same lines?
lines = pd.read_csv(f'{REPO}/results/detector_lines.csv')
final = lines[lines.split == 'hand'].set_index('pair_id').score.loc[hand.pair_id].values
minus = [-s for s in scores]
print('DETECTOR AUC', U.binary_metrics(y, y, final)['auc'],
      'DIFF CI', U.bootstrap_auc_diff(y, final, minus))
