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
- Final test set labeled: `data/samples/hand_test_150_labels.csv`. `label_human` is the annotator's own label (132 lines; 18 lines marked `claude` were left undecided). `label_claude` is a second pass by an LLM, done before looking at the detector predictions: it changed the error/correct decision on 13 of the 132 lines (agreement 90%, kappa 0.79) and labeled the 18 undecided ones. This is an LLM-assisted review, not a second independent human annotator.
- Detector on the hand labels (seed 42): F1 0.66, precision 0.56, recall 0.82, AUC 0.77 on the 132 human labels (95% interval for F1: 0.56 to 0.75). With the reviewed labels on the same lines: F1 0.64.

## Next (interim report, Dec 16)
- [x] Update the proposal slides to the feedback and upload them (PDF + PPTX).
- [x] Download OpenSubtitles EN–HE from OPUS, clean and filter alignment.
- [x] Pick a free LLM translator. Pilot on 200 lines and read them by hand.
- [ ] Translate a few thousand lines in batches. Save prompt, model, temperature and output.
- [ ] Build the layered labels. Label ~150 real test pairs and ~100 for the label-quality check.
- [ ] EDA (sanity, coverage, realism, variability, label quality, leakage, balance, difficulty).
- [ ] Baseline: LLM zero-shot and embedding-similarity threshold.
- [ ] First fine-tuning run of the cross-encoder.
- [ ] Error analysis grouped by cause.
- [x] Review at least three papers (quality estimation, critical error detection, OpenSubtitles).
- [ ] Compare to an existing QE model (e.g. CometKiwi), if the instructor asks for it.
- [ ] Interim slides, checked with the course midterm reviewer bot.
