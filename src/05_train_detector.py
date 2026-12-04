# LostInSubtitles - fine-tune the detector (Google Colab, GPU runtime)
# Input: split_train/val/test.csv from 04_eda_baselines.py.
# Main model: XLM-R base, input "EN [SEP] HE", binary label (1 = error).
# Ablation: the same model sees only the Hebrew translation (can it cheat without the source?).
# Final test: the real hand-labeled set (hand_labels_test.csv), if it exists.

# %% Cell 1: setup
!pip -q install transformers datasets accelerate
!git clone -q https://github.com/roeeam9/lostinsubtitles /content/lostinsubtitles 2>/dev/null || git -C /content/lostinsubtitles pull -q

import os
import sys
import json
import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          EarlyStoppingCallback, Trainer, TrainingArguments)
from google.colab import drive

sys.path.insert(0, '/content/lostinsubtitles/src')
import lis_utils as U

drive.mount('/content/drive')
PROC_DIR = '/content/drive/MyDrive/LostInSubtitles/data/processed'
OUT_DIR = '/content/drive/MyDrive/LostInSubtitles/results'
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
MAX_LEN = 128
EPOCHS = 5
LR = 2e-5
BATCH = 32

train = pd.read_csv(f'{PROC_DIR}/split_train.csv')
val = pd.read_csv(f'{PROC_DIR}/split_val.csv')
test = pd.read_csv(f'{PROC_DIR}/split_test.csv')

# The real hand-labeled test set must not share titles with training data.
hand_path = f'{PROC_DIR}/hand_labels_test.csv'
hand = None
if os.path.exists(hand_path):
    hand = pd.read_csv(hand_path)
    hand['y'] = U.to_binary(hand.label)
    train = train[~train.imdb_id.isin(hand.imdb_id)]
    val = val[~val.imdb_id.isin(hand.imdb_id)]
print(f'train {len(train)}, val {len(val)}, test {len(test)}, '
      f'hand test {0 if hand is None else len(hand)}')


# %% Cell 2: training function
class WeightedTrainer(Trainer):
    """Cross-entropy with class weights, because errors are the minority class."""

    def __init__(self, class_weights, **kw):
        super().__init__(**kw)
        self.cw = torch.tensor(class_weights, dtype=torch.float)

    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        labels = inputs.pop('labels')
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits, labels, weight=self.cw.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss


def compute_metrics(p):
    probs = torch.softmax(torch.tensor(p.predictions), -1)[:, 1].numpy()
    return U.binary_metrics(p.label_ids, (probs >= 0.5).astype(int), probs)


def run(model_name, use_source=True, tag=None):
    tag = tag or model_name.split('/')[-1] + ('' if use_source else '_he_only')
    tok = AutoTokenizer.from_pretrained(model_name)

    def encode(df):
        ds = Dataset.from_pandas(df[['en', 'he_mt', 'y']].rename(columns={'y': 'labels'}),
                                 preserve_index=False)
        if use_source:
            fn = lambda b: tok(b['en'], b['he_mt'], truncation=True, max_length=MAX_LEN)
        else:
            fn = lambda b: tok(b['he_mt'], truncation=True, max_length=MAX_LEN)
        return ds.map(fn, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    args = TrainingArguments(
        output_dir=f'/content/runs/{tag}', num_train_epochs=EPOCHS, learning_rate=LR,
        per_device_train_batch_size=BATCH, per_device_eval_batch_size=64,
        eval_strategy='epoch', save_strategy='epoch', load_best_model_at_end=True,
        metric_for_best_model='f1', save_total_limit=1, warmup_ratio=0.1,
        weight_decay=0.01, fp16=torch.cuda.is_available(), seed=SEED, report_to='none')
    trainer = WeightedTrainer(
        class_weights=U.class_weights(train.y), model=model, args=args,
        train_dataset=encode(train), eval_dataset=encode(val), tokenizer=tok,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
    trainer.train()

    res = {'model': model_name, 'use_source': use_source,
           'val': trainer.evaluate(encode(val)),
           'test': trainer.evaluate(encode(test))}
    if hand is not None:
        res['hand_test'] = trainer.evaluate(encode(hand))
    res['train_loss_history'] = [h for h in trainer.state.log_history if 'loss' in h]
    with open(f'{OUT_DIR}/{tag}.json', 'w') as f:
        json.dump(res, f, indent=2, default=float)
    print(tag, {k: res[k] for k in ['val', 'test'] + (['hand_test'] if hand is not None else [])})
    return res


# %% Cell 3: main detector
res_main = run('xlm-roberta-base')

# %% Cell 4: ablation - Hebrew translation only (no source)
res_he_only = run('xlm-roberta-base', use_source=False)

# %% Cell 5: Hebrew encoder
res_dicta = run('dicta-il/dictabert')

# %% Cell 6: results table
rows = []
for r in [res_main, res_he_only, res_dicta]:
    for split in ['test', 'hand_test']:
        if split in r:
            m = r[split]
            rows.append({'model': r['model'], 'source': r['use_source'], 'split': split,
                         **{k: m.get(f'eval_{k}') for k in ['f1', 'precision', 'recall', 'mcc', 'auc', 'macro_f1']}})
table = pd.DataFrame(rows)
table.to_csv(f'{OUT_DIR}/detector_results.csv', index=False)
table
