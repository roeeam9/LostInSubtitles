# Progress

## 2026-11-11
- Defined the task, data plan, methods and metrics.
- Prepared the proposal slides (`slides/proposal.pdf`) and sent them to the instructor.
- Received feedback: switch from injected errors to real errors of a cheap LLM translator (see `DECISIONS.md`).

## 2026-11-21
- Updated README and docs to the revised plan.

## Next (interim report, week 9)
- [ ] Update the proposal slides to the feedback and upload them (PDF + PPTX).
- [ ] Download OpenSubtitles EN–HE from OPUS, clean and filter alignment.
- [ ] Pick a free LLM translator. Pilot on 200 lines and read them by hand.
- [ ] Translate a few thousand lines in batches. Save prompt, model, temperature and output.
- [ ] Build the layered labels. Label ~150 real test pairs and ~100 for the label-quality check.
- [ ] EDA (sanity, coverage, realism, variability, label quality, leakage, balance, difficulty).
- [ ] Baseline: LLM zero-shot and embedding-similarity threshold.
- [ ] First fine-tuning run of the cross-encoder.
- [ ] Error analysis grouped by cause.
- [ ] Review at least three papers (quality estimation, critical error detection, OpenSubtitles).
- [ ] Interim slides, checked with the course midterm reviewer bot.
