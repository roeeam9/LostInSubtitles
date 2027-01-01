# LostInSubtitles - learning rate check for the main detector (Google Colab, GPU, Google Drive)
# XLM-R base, seed 42, everything else as in 05_train_detector.py. The choice uses validation only.
# Files go to results/tuning/, so the reported runs are not overwritten.

# %% Cell 1: train with other learning rates
import json
import os
import run_stage

scope = run_stage.run('05_train_detector', [1, 2])
base = scope['OUT_DIR']
rows = [{'lr': 2e-5, 'val_auc': json.load(open(f'{base}/xlm-roberta-base_s42.json'))['val']['auc']}]
for lr in [1e-5, 3e-5, 5e-5]:
    scope['OUT_DIR'] = f'{base}/tuning/lr_{lr:.0e}'
    os.makedirs(scope['OUT_DIR'], exist_ok=True)
    rows.append({'lr': lr, 'val_auc': scope['run']('xlm-roberta-base', lr=lr)['val']['auc']})
with open(f'{base}/tuning/learning_rate.json', 'w') as f:
    json.dump(rows, f, indent=2)
print('TUNING', json.dumps(rows))
