# LostInSubtitles - fine-tune the detector (Google Colab, GPU runtime)
# Input: split_train/val/test.csv from 04_eda_baselines.py.
# Main model: XLM-R base, input "EN [SEP] HE", binary label (1 = error).
# Ablation: the same model sees only the Hebrew translation (can it cheat without the source?).
# The decision threshold is chosen on the validation set only.
# Final test: the hand-labeled set (hand_labels_test.csv). Until it is labeled, the
# predictions for hand_test_to_label.csv are saved, so no retraining is needed later.

# %% Cell 1: setup
!pip -q install transformers datasets accelerate
!git clone -q https://github.com/roeeam9/lostinsubtitles /content/lostinsubtitles 2>/dev/null || git -C /content/lostinsubtitles pull -q

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          EarlyStoppingCallback, Trainer, TrainingArguments, set_seed)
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
hand = pd.read_csv(f'{PROC_DIR}/hand_test_to_label.csv')
assert U.titles_overlap(train, val, test, hand) == 0
print(f'train {len(train)}, val {len(val)}, test {len(test)}, hand test {len(hand)}')
print('error rate:', {n: round(float(d.y.mean()), 3)
                      for n, d in [('train', train), ('val', val), ('test', test)]})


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
            outputs.logits.float(), labels, weight=self.cw.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss


def error_probs(logits):
    return torch.softmax(torch.tensor(np.asarray(logits), dtype=torch.float), -1)[:, 1].numpy()


def compute_metrics(p):
    probs = error_probs(p.predictions)
    return U.binary_metrics(p.label_ids, (probs >= 0.5).astype(int), probs)


def run(model_name, use_source=True, seed=SEED):
    set_seed(seed)
    tag = model_name.split('/')[-1] + ('' if use_source else '_he_only') + f'_s{seed}'
    tok = AutoTokenizer.from_pretrained(model_name)

    def encode(df):
        text = [df.en.tolist(), df.he_mt.tolist()] if use_source else [df.he_mt.tolist()]
        enc = dict(tok(*text, truncation=True, max_length=MAX_LEN))
        enc['labels'] = df.y.tolist() if 'y' in df else [0] * len(df)
        return Dataset.from_dict(enc)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    steps = EPOCHS * (len(train) // BATCH + 1)
    args = TrainingArguments(
        output_dir=f'/content/runs/{tag}', num_train_epochs=EPOCHS, learning_rate=LR,
        per_device_train_batch_size=BATCH, per_device_eval_batch_size=64,
        eval_strategy='epoch', save_strategy='epoch', load_best_model_at_end=True,
        metric_for_best_model='f1', save_total_limit=1, warmup_steps=steps // 10,
        weight_decay=0.01, fp16=torch.cuda.is_available(), seed=seed, report_to='none')
    trainer = WeightedTrainer(
        class_weights=U.class_weights(train.y), model=model, args=args,
        train_dataset=encode(train), eval_dataset=encode(val), processing_class=tok,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
    trainer.train()

    probs = {n: error_probs(trainer.predict(encode(d)).predictions)
             for n, d in [('val', val), ('test', test), ('hand', hand)]}
    t, _ = U.best_threshold(val.y, probs['val'])
    res = {'model': model_name, 'use_source': use_source, 'seed': seed, 'threshold': float(t),
           'val': U.binary_metrics(val.y, U.apply_threshold(probs['val'], t), probs['val']),
           'test': U.binary_metrics(test.y, U.apply_threshold(probs['test'], t), probs['test']),
           'log': [h for h in trainer.state.log_history if 'eval_f1' in h or 'loss' in h]}
    with open(f'{OUT_DIR}/{tag}.json', 'w') as f:
        json.dump(res, f, indent=2, default=float)
    for n, d in [('test', test), ('hand', hand)]:
        pd.DataFrame({'pair_id': d.pair_id, 'prob_error': probs[n],
                      'pred': U.apply_threshold(probs[n], t)}).to_csv(
            f'{OUT_DIR}/pred_{n}_{tag}.csv', index=False)
    print(tag, 'test:', res['test'])
    del trainer, model
    torch.cuda.empty_cache()
    return res


# %% Cell 3: main detector
runs = [run('xlm-roberta-base')]

# %% Cell 4: ablation - Hebrew translation only (no source)
runs.append(run('xlm-roberta-base', use_source=False))

# %% Cell 5: Hebrew encoder
runs.append(run('dicta-il/dictabert'))

# %% Cell 6: results table, with the LaBSE threshold baseline on the same split
t, _ = U.best_threshold(val.y, val.sim_src_mt, higher_is_error=False)
labse = U.binary_metrics(test.y, U.apply_threshold(test.sim_src_mt, t, False), -test.sim_src_mt)
rows = [{'model': 'LaBSE + threshold', 'source': True, 'seed': None, **labse}]
rows += [{'model': r['model'], 'source': r['use_source'], 'seed': r['seed'], **r['test']} for r in runs]
table = pd.DataFrame(rows)[['model', 'source', 'seed', 'f1', 'precision', 'recall', 'mcc', 'auc', 'macro_f1']]
table.to_csv(f'{OUT_DIR}/detector_results.csv', index=False)
print(table.to_string())

# %% Cell 7: recall per error type (which errors does the detector miss?)
pred = pd.read_csv(f'{OUT_DIR}/pred_test_xlm-roberta-base_s{SEED}.csv')
m = test.merge(pred, on='pair_id')
print(m[m.y == 1].groupby('judge_type').pred.agg(['count', 'mean']).round(2)
      .sort_values('count', ascending=False).to_string())
