# LostInSubtitles - fine-tune the detector (Google Colab, GPU runtime)
# Input: split_train/val/test.csv from 04_eda_baselines.py.
# Main model: XLM-R base, input "EN [SEP] HE", binary label (1 = error).
# Ablation: the same model sees only the Hebrew translation (can it cheat without the source?).
# The best epoch is chosen by validation AUC and the decision threshold by validation F1.
# Predictions for val, test and the 150-line hand test set are saved for 08_final_eval.py.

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
EPOCHS = 6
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


def run(model_name, use_source=True, seed=SEED, lr=LR, batch=BATCH, percent=100, save_dir=None):
    set_seed(seed)
    tag = (model_name.split('/')[-1] + ('' if use_source else '_he_only')
           + ('' if percent == 100 else f'_p{percent}') + ('_demo' if save_dir else '')
           + f'_s{seed}')
    fit = train if percent == 100 else train.sample(frac=percent / 100, random_state=seed)
    tok = AutoTokenizer.from_pretrained(model_name)

    def encode(df):
        text = [df.en.tolist(), df.he_mt.tolist()] if use_source else [df.he_mt.tolist()]
        enc = dict(tok(*text, truncation=True, max_length=MAX_LEN))
        enc['labels'] = df.y.tolist() if 'y' in df else [0] * len(df)
        return Dataset.from_dict(enc)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    steps = EPOCHS * (len(fit) // batch + 1)
    args = TrainingArguments(
        output_dir=f'/content/runs/{tag}', num_train_epochs=EPOCHS, learning_rate=lr,
        per_device_train_batch_size=batch, per_device_eval_batch_size=64,
        eval_strategy='epoch', save_strategy='epoch', load_best_model_at_end=True,
        metric_for_best_model='auc', save_total_limit=1, warmup_steps=steps // 10,
        weight_decay=0.01, fp16=torch.cuda.is_available(), seed=seed, report_to='none')
    trainer = WeightedTrainer(
        class_weights=U.class_weights(fit.y), model=model, args=args,
        train_dataset=encode(fit), eval_dataset=encode(val), processing_class=tok,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)])
    trainer.train()

    probs = {n: error_probs(trainer.predict(encode(d)).predictions)
             for n, d in [('val', val), ('test', test), ('hand', hand)]}
    t, _ = U.best_threshold(val.y, probs['val'])
    res = {'model': model_name, 'use_source': use_source, 'seed': seed, 'lr': lr,
           'train_lines': len(fit), 'threshold': float(t),
           'val': U.binary_metrics(val.y, U.apply_threshold(probs['val'], t), probs['val']),
           'test': U.binary_metrics(test.y, U.apply_threshold(probs['test'], t), probs['test']),
           'log': [h for h in trainer.state.log_history if 'eval_f1' in h or 'loss' in h]}
    with open(f'{OUT_DIR}/{tag}.json', 'w') as f:
        json.dump(res, f, indent=2, default=float)
    for n, d in [('val', val), ('test', test), ('hand', hand)]:
        pd.DataFrame({'pair_id': d.pair_id, 'prob_error': probs[n],
                      'pred': U.apply_threshold(probs[n], t)}).to_csv(
            f'{OUT_DIR}/pred_{n}_{tag}.csv', index=False)
    print(tag, 'test:', res['test'])
    if save_dir:   # half precision, with the validation threshold next to the weights
        model.config.id2label = {0: 'correct', 1: 'error'}
        model.config.label2id = {'correct': 0, 'error': 1}
        model.config.error_threshold = float(t)
        model.half().save_pretrained(save_dir)
        tok.save_pretrained(save_dir)
    del trainer, model
    torch.cuda.empty_cache()
    return res


# %% Cell 3: main detector, three seeds
runs = [run('xlm-roberta-base', seed=s) for s in (42, 43, 44)]

# %% Cell 4: ablation - Hebrew translation only (no source)
runs.append(run('xlm-roberta-base', use_source=False))

# %% Cell 5: Hebrew encoder
runs.append(run('dicta-il/dictabert'))

# %% Cell 6: larger multilingual encoder
runs.append(run('xlm-roberta-large', lr=1e-5, batch=16))

# %% Cell 7: learning curve - would more training lines help?
runs += [run('xlm-roberta-base', percent=p) for p in (25, 50)]

# %% Cell 8: the LaBSE encoder itself, fine-tuned on pairs (it already knows translation pairs)
runs += [run('sentence-transformers/LaBSE', seed=s) for s in (42, 43, 44)]

# %% Cell 9: one model for the live demo (the seed with the best validation AUC), saved to Drive
DEMO_DIR = '/content/drive/MyDrive/LostInSubtitles/models/labse_detector'
demo = run('sentence-transformers/LaBSE', seed=44, save_dir=DEMO_DIR)

# %% Cell 10: summary of the runs (final comparison is in 08_final_eval.py)
rows = [{'model': r['model'], 'source': r['use_source'], 'seed': r['seed'],
         'train_lines': r['train_lines'],
         'val_auc': r['val']['auc'], **r['test']} for r in runs]
print(pd.DataFrame(rows)[['model', 'source', 'seed', 'train_lines', 'val_auc', 'f1', 'precision', 'recall',
                          'mcc', 'auc']].to_string())
