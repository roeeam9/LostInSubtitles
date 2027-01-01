# Progress

## 2026-11-11
- Defined the task, data plan, methods and metrics.
- Prepared the proposal slides (`slides/proposal.pdf`) and sent them to the instructor.
- Received feedback: switch from injected errors to real errors of a cheap LLM translator (see `DECISIONS.md`).

## 2026-11-21
- Updated README and docs to the revised plan.

## 2026-12-03
- Updated the proposal slides to the feedback (`slides/proposal_v2.pdf`, `.pptx`) and sent them to the instructor.
- Downloaded OpenSubtitles EN–HE from OPUS (29.9M pairs). Built a filtered pool of 108,459 pairs from 35,685 titles.
- Pilot: translated 200 lines (one per title) with GPT-OSS 20B on Groq. First manual check: ~23% real errors, ~11% of pairs not directly comparable to the human subtitle. Details in the README.
- Interim report moved to Dec 16.

## 2026-12-04
- Related work table with 6 papers (`docs/RELATED_WORK.md`). CometKiwi checked: covers Hebrew, non-commercial license, gated download. Usable as an off-the-shelf baseline.
- Code for stages 02-05 (batch translation, layered labeling with an LLM judge, EDA + baselines, detector training) and shared helpers with unit tests.
- Pilot figures in `visuals/`. Errors are more frequent in longer lines.
- Labeling page for the hand labels.
- Decision: all baselines are reference-free (source + translation only), like the detector. chrF vs. the human subtitle is used only to analyze labels.

## 2026-12-22
- Interim presentation given on Dec 16.
- Label status before the last judge run: 3,991 of 4,979 lines labeled (2,719 correct, 1,272 error), 156 dropped, 832 left.
- Checked the causes slide against the hand labels: few errors really need context. See `DECISIONS.md`.
- New code: `06_hand_test_set.py` (final test set) and `07_context_experiment.py` (context for the translator), with unit tests.

## 2026-12-23
- Labels: 4,751 lines (3,131 correct, 1,620 error), 72 left for the judge.
- First detector run (XLM-R base, seed 42), 705 test lines, judge labels: F1 0.685, MCC 0.47, AUC 0.79. The LaBSE threshold on the same lines: F1 0.693, MCC 0.48, AUC 0.81. The difference is within noise (95% bootstrap interval for the F1 difference: -0.05 to 0.04).
- Not run yet: Hebrew-only ablation, DictaBERT, more seeds. The zero-shot and CometKiwi baselines were measured on an earlier split and must be rerun on the frozen one.
- Final test set: 150 lines, `data/samples/hand_test_150_labels.csv`, column `label_final` (51 errors). Labeled by one human annotator with LLM assistance. An LLM reviewed the labels before seeing the detector predictions; the annotator approved its 13 changes, and also approved the LLM labels for 18 lines he was unsure about. Agreement before the changes: 90%, kappa 0.79 (132 lines). `decided_by` shows the source of every label.
- Detector on the 150 lines (seed 42): F1 0.62 (95% interval 0.51 to 0.71), precision 0.50, recall 0.80, AUC 0.79.

### Evening
- Labeling finished: 4,823 lines (3,172 correct, 1,651 error). The last 72 are not in the frozen split.
- Trained: XLM-R base and LaBSE (3 seeds each), Hebrew-only, DictaBERT, XLM-R large, and a learning curve. Results in the README and `results/`.
- Best by validation AUC: XLM-R base + LaBSE similarity. AUC 0.85 on test and 0.86 on the 150 lines, against 0.81 and 0.78 for the similarity alone. F1 differences are within noise.
- Failed run: XLM-R large (lr 1e-5, batch 16) predicts one class, AUC 0.52.
- Context experiment: no improvement (65 vs. 71 errors of 198, p = 0.29).
- Checked an earlier guess that translating in batches adds errors: the same 198 pilot lines had 62 judge errors one by one and 65 in batches of 10. No evidence for it. The judge marks 32% of the pilot as errors, the hand labels 23%, so the judge is stricter.
- Large models on the same 150 lines: zero-shot 20B F1 0.63, zero-shot 120B 0.66, the labeling judge (sees the human subtitle) 0.75.

## 2027-01-01
- Error analysis of the final detector (`src/11_error_analysis.py`, `results/error_analysis.json`). It misses 4 of 51 errors on the 150 lines, and flags 40 of 99 acceptable lines, 16 of them awkward translations.
- False alarms are higher on long lines (60% vs. 22%) and on lines with names (56% vs. 27%), 705 test lines.
- Failed fix: line length and a name flag in the score combination. No gain in cross-validated AUC on validation, so the detector stays as it was.
- Speed: 12 ms per line on a T4, 0.46 s on a CPU.
- CometKiwi on the 150 lines: AUC 0.77, the detector 0.86 (interval of the difference 0.01 to 0.17).
- Second check of flagged lines by an LLM: higher precision, lower recall, no F1 gain.

- Related work extended to 9 papers. An English-Hebrew quality benchmark was published in February 2026 (MTQE.en-he), so the novelty claim was made more precise.

## Next
- [x] Learning rate check on validation (`src/14_tuning.py`): 2e-5 stays (AUC 0.806, the others 0.791 to 0.799, one seed).
- [ ] CometKiwi on the 705 test lines (needs Google Drive).
- [ ] Annotator check of the LLM-assigned causes (`data/samples/hand_test_error_causes.csv`).
- [ ] Update the "causes" slide: separate fixes for the detector from fixes for the translator.
- [ ] Final slides (PPTX + PDF).
- [ ] Optional: correct only the flagged lines with the 120B model (`src/13_correction.py`, written, not run).
