# LostInSubtitles - CometKiwi, an off-the-shelf quality estimation model (Google Colab, GPU)
# Needs a Hugging Face login that accepted the license of Unbabel/wmt22-cometkiwi-da
# (secret HF_TOKEN). It does not work with transformers 5, so run Cell 1 and then restart the
# session (Runtime > Restart session) before Cell 2.
# The scores are saved like a detector, so 08_final_eval.py adds CometKiwi to the table.

# %% Cell 1: install (restart the session after this cell)
!pip -q install --no-deps "unbabel-comet>=2.0.0"
!pip -q install pytorch-lightning jsonargparse entmax sacrebleu "transformers<5"
!git clone -q https://github.com/roeeam9/lostinsubtitles /content/lostinsubtitles 2>/dev/null || git -C /content/lostinsubtitles pull -q

# %% Cell 2: score validation, test and the 150-line test set
import sys
import pandas as pd
from comet import download_model, load_from_checkpoint
from google.colab import drive, userdata
from huggingface_hub import login

REPO = '/content/lostinsubtitles'
sys.path.insert(0, f'{REPO}/src')
import lis_utils as U

drive.mount('/content/drive')
PROC_DIR = '/content/drive/MyDrive/LostInSubtitles/data/processed'
OUT_DIR = '/content/drive/MyDrive/LostInSubtitles/results'
login(userdata.get('HF_TOKEN').strip())

data = {n: pd.read_csv(f'{PROC_DIR}/split_{n}.csv') for n in ['val', 'test']}
data['hand'] = pd.read_csv(f'{REPO}/data/samples/hand_test_150_labels.csv')
data['hand']['y'] = U.to_binary(data['hand'].label_final)
kiwi = load_from_checkpoint(download_model('Unbabel/wmt22-cometkiwi-da'))
for n, d in data.items():
    pairs = [{'src': s, 'mt': m} for s, m in zip(d.en, d.he_mt)]
    d['prob_error'] = [-s for s in kiwi.predict(pairs, batch_size=32, gpus=1).scores]
    d[['pair_id', 'prob_error']].to_csv(f'{OUT_DIR}/pred_{n}_CometKiwi.csv', index=False)
    print(n, 'AUC', U.binary_metrics(d.y, (d.prob_error > 0).astype(int), d.prob_error)['auc'])
