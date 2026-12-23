# LostInSubtitles

Detecting translation errors in English to Hebrew subtitles with LLMs.

Course project, **Large Language Models and Their Applications**, Bar-Ilan University.
Author: Roee Amsalem

> Status: interim presentation given on Dec 16 2026 (`slides/interim.pdf`, `slides/interim.pptx`). Judge labeling is almost done; detector training is planned for January. Progress log: [`docs/PROGRESS.md`](docs/PROGRESS.md).

## Project motivation

Israelis watch most of their TV in English with Hebrew subtitles, so the subtitles carry the meaning.
Bad subtitles are a known problem here. The most famous example: in the series *Rude Awakening*, the line
"I had to chase Christian Slater down the street" was subtitled as "לרדוף אחרי מניח רעפים שהוא נוצרי".
The translator didn't recognize the actor's name and translated it word by word.

Today subtitles are checked by hand, and automatic quality scores only give one number without saying what went wrong.
There is also no labeled English–Hebrew dataset of subtitle errors.

## Problem statement

A dedicated, high-quality subtitle translation model would solve the problem, and such models exist.
But training and running one for every language pair is costly. A cheap, generic LLM is the practical choice, and it makes mistakes.
We do not need a dedicated translator. We need a **small detector** that flags the mistakes of a cheap LLM translator, so they can be fixed.

**Task.** Input: an English subtitle line and a Hebrew translation produced by a cheap LLM.
Output: a binary label, `correct` or `error`.
Error type (meaning, literal idiom, omission, wrong tone) is kept as a secondary analysis, not as the main label.

**Optional extension.** A small generative model fine-tuned to fix the flagged lines.

### Change from the proposal
The proposal injected errors on purpose with an LLM. After the instructor's feedback (Nov 11, 2026), the errors now come from
**real translations by a cheap LLM**, compared against the human translations in OpenSubtitles. The errors are real errors that a cheap model actually makes.

## Input / Output examples

| English | Hebrew translation | Label | Error type (analysis only) |
|---|---|---|---|
| I'm not going anywhere | אני לא הולך לשום מקום | correct | |
| You can't miss it | אסור לך לפספס את זה | error | meaning |
| Break a leg | תשבור רגל | error | literal idiom |
| Sorry, I didn't mean it, I swear | סליחה | error | omission |
| Would you mind closing the door? | סגור את הדלת | error | wrong tone |

These examples illustrate the error types. Real examples from the dataset will replace them in the interim report.

## Visual abstract

```
OpenSubtitles EN–HE pairs ──► alignment filter ──► cheap LLM translates EN → HE
                                                        │
                       compare LLM translation with the human translation
                (semantic similarity + LLM judge + manual check on a sample)
                                                        │
                                        labeled dataset: correct / error
                                                        │
        ┌───────────────────────────────┬───────────────┴──────────────┐
        ▼                               ▼                              ▼
  prompted LLMs (baselines)    fine-tuned cross-encoder        (optional) small model
                               EN [SEP] HE → correct/error     that fixes the error
        └──────────► evaluation: held-out split + hand-labeled real test set
```

## Datasets

- **Source pairs:** English–Hebrew aligned subtitle lines from OpenSubtitles (OPUS). Focus on comedies and sitcoms, where idioms and humor are common.
- **Cheap LLM translations:** each English line is translated by a free, generic LLM: `openai/gpt-oss-20b` on Groq, temperature 0.2, `reasoning_effort="low"`. Model, prompt, temperature, output and token count are saved for every line.
- **Real test set:** ~150 pairs labeled by hand. Used only for the final test, never for training or tuning.

Splits are done by movie/show, so the same title never appears in both train and test.

## Labeling

"Different from the human translation" does not always mean "wrong". It can be a valid paraphrase, a human subtitle that was shortened to fit the screen,
a misaligned line, or an error in the human subtitle itself. Labels are therefore built in layers:

1. **Alignment filter:** drop pairs where the English line and the human Hebrew line are not semantically close (multilingual sentence embeddings), or where the length ratio is extreme.
2. **Automatic score:** semantic similarity between the LLM translation and the human translation. Very high = `correct`, very low = candidate `error`, the middle is uncertain.
3. **LLM judge** on candidates and uncertain pairs: do the two Hebrew lines mean the same thing? The judge returns a label, not a numeric score.
4. **Manual check** of a random sample, with Cohen's kappa between the automatic label and the manual label.

All prompts, model names, temperatures and raw outputs are saved, so every sample can be traced and reproduced.

## Models and pipelines

| Method | Kind | Role |
|---|---|---|
| Multilingual sentence-embedding similarity (EN vs. HE) + threshold | Off-the-shelf | simple baseline |
| LLM zero-shot | Off-the-shelf | baseline |
| LLM + system prompt with an error guide | Off-the-shelf | prompted |
| LLM few-shot with solved examples | Off-the-shelf | prompted |
| Frozen embeddings + logistic regression | Composition | trained head |
| Multilingual cross-encoder (e.g. XLM-R), input `EN [SEP] HE` | Fine-tuned | **main detector** |
| Hebrew encoder (e.g. DictaBERT / AlephBERT) | Fine-tuned | comparison |
| Small LLM + LoRA | Fine-tuned | comparison (if time allows) |

Specific checkpoints will be fixed in the interim report.

## Training process and parameters

TBD (interim report).

## Metrics

- **Detection:** precision, recall, F1 and AUC for the `error` class (accuracy alone is misleading when classes are imbalanced)
- **Per error type:** recall per type, to see which errors are hardest
- **Real test set:** the same metrics on the hand-labeled set
- **Label quality:** Cohen's kappa between automatic and manual labels on a sample
- **Cost:** inference time and cost of the detector vs. a large LLM judge

## Results

### Pilot (200 lines, Dec 2026)

Data: OpenSubtitles v2018 EN–HE from OPUS (29.9M pairs). After filtering (3–25 English words, length ratio 0.4–2.0, no Latin letters on the Hebrew side, no credits/song markers, dedup) and sampling 0.5% of the corpus, the pool has 108,459 pairs from 35,685 titles. The pilot takes 200 pairs, one per title. Sample: [`data/samples/pilot_200_translated.csv`](data/samples/pilot_200_translated.csv). Code: [`src/01_data_pilot.py`](src/01_data_pilot.py).

First manual check (one annotator, to be verified):

| | Lines | % |
|---|---|---|
| Correct | 119 | 59.5 |
| Awkward, meaning kept | 35 | 17.5 |
| Real error | 46 | 23.0 |

- Most common errors: wrong word choice, literal idioms/slang, and **non-existent Hebrew words** (wrong inflection), which seems specific to Hebrew.
- About 11% of the pairs can't be compared directly to the human subtitle: misaligned lines (3.5%), shortened or partial subtitles (5%), and a few real mistakes in the human subtitle (2.5%). This is why the labeling is layered.
- Surface similarity is not enough: chrF between the cheap translation and the human subtitle separates real errors from the rest with AUC 0.61 only.
- Cost: ~155 tokens per line with single-line requests, so the free tier (~200K tokens/day) allows ~1,250 lines/day. `src/02_translate_batches.py` sends 20 lines per request to cut this down.
- Errors are more common in longer lines: 9.6 English words on average for real errors vs. 7.3 for the rest.

![Pilot overview](visuals/pilot_overview.png)
![Lengths and references](visuals/pilot_lengths_refs.png)

## How to run

All stages run in Google Colab (GPU runtime for stages 03 and 05). Data lives in Google Drive under `MyDrive/LostInSubtitles/`. Each script is split into cells (`# %%`) and clones this repo to import `src/lis_utils.py`.

| Stage | Script | Output |
|---|---|---|
| 1. Download, filter, pilot | `src/01_data_pilot.py` | `pool.csv`, `pilot_200_translated.csv` |
| 2. Translate the main sample in batches (rerun daily, resumes) | `src/02_translate_batches.py` | `translations.jsonl` |
| 3. Layered labels: LaBSE filter, similarity, LLM judge (GPT-OSS 120B), agreement with hand labels | `src/03_label.py` | `labels_pilot.csv`, `labels_main.csv` |
| 4. EDA (8 checks) and reference-free baselines (LaBSE threshold, LLM zero-shot, CometKiwi optional) | `src/04_eda_baselines.py` | `eda_report.json`, `baselines.json`, title-level splits |
| 5. Fine-tune detectors: XLM-R (`EN [SEP] HE`), Hebrew-only ablation, DictaBERT | `src/05_train_detector.py` | `detector_results.csv` |
| 6. Final test set: 150 new lines from unseen titles, for manual labeling | `src/06_hand_test_set.py` | `hand_test_to_label.csv` |
| 7. Context experiment: translate the pilot with and without the previous 3 lines (translator only) | `src/07_context_experiment.py` | `context_experiment.json` |
| 8. Final comparison of all methods on the test set and the 150-line hand test set | `src/08_final_eval.py` | `final_eval.csv` |

Unit tests for the shared helpers: `python -m pytest tests`. The Groq key goes in a Colab secret named `GROQ_API_KEY` (see `.env.example`).

Hand labels are made with a small labeling page (one line at a time, keyboard shortcuts, CSV export).

## Limitations

The detector sees one line at a time, so it cannot catch errors that depend on the scene. For example, "If he gets off..." was translated as
"אם הוא יורד" (gets down), but in the scene it means "is acquitted". Out of the 50 hand-labeled errors in the pilot, 3 clearly depend on context and
3 more are borderline. This is too few to measure a context-aware detector on a 150-line test set, so the detector stays single-line.
Stage 7 checks the other side: whether the previous lines help the *translator* avoid these errors.

## Repository structure

```
slides/    proposal (v1, v2), interim and final presentations (PDF/PPTX)
src/       Python code (data, models, training, evaluation)
notebooks/ numbered notebooks (EDA, baseline, experiments)
configs/   experiment configs
data/      datasets (JSON/CSV)
results/   experiment results (CSV/JSON)
visuals/   figures and visual abstract
tests/     unit tests for src/lis_utils.py
docs/      project notes, decisions and progress log (related work: docs/RELATED_WORK.md)
```

## Team

Roee Amsalem
