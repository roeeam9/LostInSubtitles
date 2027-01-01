# LostInSubtitles

**Catching translation errors in English to Hebrew subtitles with a small fine-tuned model.**

A cheap LLM translated *"He and Madeline are getting a divorce"* into Hebrew as *"He and Madeline are getting **married**"*.
The sentence is fluent, so a viewer will not notice. This project trains a small detector that flags such lines, without needing a human translation to compare to.

`Python` `PyTorch` `Hugging Face Transformers` `scikit-learn` `LLM-as-a-judge` `knowledge distillation`

![Visual abstract](visuals/visual_abstract.png)

## Key results

- **Built a labeled dataset of 4,823 lines** (1,651 errors) with real mistakes of a cheap LLM, starting from 29.9M subtitle pairs. The labels come from an LLM judge and were checked against human labels.
- **The final detector** (fine-tuned XLM-R + a LaBSE similarity score) **caught 47 of 51 errors** on a separate 150-line test set, while flagging 87 lines (precision 0.54, recall 0.92).
- **It ranks errors better than the similarity baseline:** AUC 0.86 vs. 0.78 (95% interval of the difference: 0.03 to 0.13). The F1 gain, 0.68 vs. 0.65, is within noise.
- **It ranks better than CometKiwi, an off-the-shelf quality model:** AUC 0.86 vs. 0.77 on the same 150 lines (95% interval of the difference: 0.01 to 0.17).
- **Fast:** 12 ms per line on a free T4 GPU, and no LLM calls.
- **Similar F1 to a 120B-parameter LLM** that gets the same input (0.68 vs. 0.66, also within noise).

![F1 on the 150-line test set](visuals/final_hand_f1.png)

The precision means it fits as a filter that decides which lines a person or a large model should re-check, not as a final judge.

## How it works

```mermaid
flowchart TB
    A["29.9M subtitle pairs<br/>(OpenSubtitles)"] --> B["Filter and sample<br/>5,000 lines"]
    B --> C["Cheap LLM translates<br/>EN to HE (20B)"]
    C --> D["Layered labels:<br/>similarity + LLM judge (120B)<br/>+ human check"]
    D --> E["Fine-tune a small<br/>cross-encoder"]
    E --> F["Detector:<br/>EN + HE in,<br/>correct / error out"]
```

A large model labels the data once, with the human subtitle in front of it. A small model learns from these labels and works without the human subtitle. This is knowledge distillation.

## Real examples from the test set

| English | Cheap LLM translation | What it says | Label |
|---|---|---|---|
| He and madeline are getting a divorce. | הוא ומדליין מתחתנים. | He and Madeline are getting married | error |
| Some girl you dated in high school, okay? | אישה מסוימת שפגשת במבוגרים, בסדר? | "high school" became "among adults" | error |
| We became homeless. | הפכנו לנתקנים. | an invented Hebrew word | error |
| How much time does she have? | כמה זמן יש לה? | same meaning | correct |

The detector gets these four right. An error it misses: "That was the first time you said it" was translated with a wrong verb form, "שהגידת" instead of "שאמרת".

## What I learned

- **A simple baseline is hard to beat.** The first detector (XLM-R) only tied with a similarity threshold. The gain came from combining the two, because they catch different errors.
- **Check for shortcuts.** A detector that sees only the Hebrew side still reaches F1 0.64 on the test set. Much of the signal is broken Hebrew and not a change of meaning.
- **Look at the false alarms, not only at the score.** They are much more common on long lines and on lines with names.
- **LLM labels are noisy.** The judge saw 107 identical translations twice and changed its mind on 7.
- **Some ideas failed, and they are reported here:** a larger encoder collapsed to one class, and giving the translator the previous lines of the scene did not reduce errors.

## Motivation

Israelis watch most of their foreign TV with Hebrew subtitles, so the subtitles carry the meaning.
The most famous mistake: in the series *Rude Awakening*, the line "I had to chase Christian Slater down the street" was subtitled as "לרדוף אחרי מניח רעפים שהוא נוצרי" (chasing a Christian roof-tiler). The actor's name was translated word by word.

A dedicated, high-quality translation model for every language pair is expensive. A cheap general LLM is practical, but it makes mistakes: 23% of the lines in the pilot had a real error. A cheap translator with a small detector on top is a cheaper alternative.

**What is new here:** binary error labels on Hebrew subtitles with the real mistakes of a cheap LLM. The closest work, [MTQE.en-he](https://arxiv.org/abs/2602.06546) (2026), has quality scores for Google Translate output and no subtitles. **Reused:** OpenSubtitles, XLM-R, LaBSE, DictaBERT, CometKiwi and the GPT-OSS models.

## Problem statement

- **Task:** binary classification of one subtitle line.
- **Input:** the English line and its Hebrew translation by a cheap LLM. No human translation and no scene context.
- **Output:** `correct` or `error`, and a suspicion score from 0 to 1.
- **Error:** a viewer would understand something wrong. Awkward but clear wording is `correct`.
- **Who it is for:** a subtitle editor, or a pipeline that sends only the suspicious lines to a larger model.

## Full results

F1 is for the `error` class. "Test" is 705 lines labeled by the LLM judge. "150 lines" is the final test set, labeled by one human annotator with LLM assistance. Full table: [`results/final_eval.csv`](results/final_eval.csv).

| Method | Test F1 | Test AUC | 150 lines F1 | 150 lines AUC |
|---|---|---|---|---|
| LaBSE similarity + threshold | 0.69 | 0.81 | 0.65 | 0.78 |
| Frozen LaBSE + logistic regression | 0.71 | 0.83 | 0.65 | 0.80 |
| XLM-R, Hebrew side only (ablation) | 0.65 | 0.76 | 0.64 | 0.77 |
| DictaBERT | 0.65 | 0.79 | 0.58 | 0.74 |
| XLM-R base, 3 seeds averaged | 0.69 | 0.81 | 0.64 | 0.83 |
| Fine-tuned LaBSE, 3 seeds averaged | 0.72 | 0.85 | 0.69 | 0.84 |
| **XLM-R base + LaBSE similarity** (best validation AUC) | 0.71 | 0.85 | 0.68 | 0.86 |
| Fine-tuned LaBSE + XLM-R | 0.71 | 0.84 | 0.75 | 0.86 |
| CometKiwi, off-the-shelf quality estimation | | | | 0.77 |
| GPT-OSS 20B, zero-shot | 0.62 | | 0.63 | |
| GPT-OSS 120B, zero-shot | not fair* | | 0.66 | |
| GPT-OSS 120B that sees the human subtitle (our labeling judge) | | | 0.75 | |

\* The test labels come from the same 120B model.

- The final method was chosen by validation AUC. The last combination got 0.75 on the 150 lines, but it was not the choice of the validation set, so it is not the headline number.
- Encoders that start from LaBSE, which was trained on translation pairs, do better than XLM-R base on validation and test with all three seeds. On the 150 lines the seeds overlap.
- XLM-R large failed with the one configuration I tried (lr 1e-5, batch 16). This says nothing about larger models in general.
- More training lines help a little: AUC 0.76, 0.79, 0.80 with 25%, 50% and 100% of the lines (one seed, and seeds differ by up to 0.05).

![Learning curve](visuals/learning_curve.png)

### Why the combination helps

The two parts catch different errors. Of the 267 errors in the 705 test lines, both methods find 180, XLM-R alone finds 37, the similarity score alone finds 32, and 18 are found by neither. On the 150 lines: 38, 7, 5 and 1. Each method uses its own validation threshold.

Single runs of the same model differ. AUC on the 150 lines is 0.77 to 0.83 for the three XLM-R seeds and 0.82 to 0.85 for the three LaBSE seeds.

### Error analysis of the final detector

What it misses and where it raises false alarms (code: [`src/11_error_analysis.py`](src/11_error_analysis.py), numbers: [`results/error_analysis.json`](results/error_analysis.json)).

![Error analysis](visuals/error_analysis.png)

- **Few misses.** On the 150 lines it misses 4 of 51 errors. Two are wrong verb forms (such as "שהגידת") where the meaning is mostly clear, so the similarity score is high. On the 705 test lines the weakest types are also grammar (13 of 19 caught) and names (10 of 14), and the strongest is invented words (34 of 37). Some of these groups are small.
- **The main problem is false alarms.** On the 150 lines it flags 40 of 99 acceptable lines. 16 of the 40 are awkward translations that the annotator did not count as errors.
- **False alarms are concentrated in long lines and lines with names.** On the test set it flags 60% of the correct lines with 9 or more words, against 22% of the shorter ones, and 56% of the correct lines with a name, against 27% without one. Long lines do contain more real errors (56% vs. 29%), so part of this is a reasonable guess, but the ranking inside long lines is also weaker (AUC 0.71 vs. 0.88). The 150 lines point the same way, with groups too small to be sure.
- **A fix that did not work:** adding the line length and a name flag to the score combination. Cross-validated AUC on validation did not improve (0.848 without, 0.848 with length, 0.847 with both), so the detector was not changed.
- **A second check by a large model is a trade, not a gain.** I kept only the flagged lines that an LLM (zero-shot, same input) also calls an error. On the test set with the 20B model, precision goes from 0.62 to 0.84 but recall drops from 0.83 to 0.48, so F1 falls (0.71 to 0.61). Checking only the long or name lines also lowers F1 (0.66). On the 150 lines with the 120B model F1 stays the same (0.69 vs. 0.68), with precision 0.68 and recall 0.71. That is about the score of asking the 120B model about every line (0.66), with 87 lines sent to it in place of 150.

The causes of the 51 errors ([`hand_test_error_causes.csv`](data/samples/hand_test_error_causes.csv)) were assigned by an LLM: wrong word 24, idiom or fixed phrase 11, broken word 9, grammar 4, sentence meaning 2, name 1.

### Cost and speed

| Who checks the line | Tokens per line |
|---|---|
| GPT-OSS 120B with the human subtitle (labeling judge) | 266 |
| GPT-OSS 120B, zero-shot | 76 |
| GPT-OSS 20B, zero-shot | 72 |
| This detector | 0 |

The final detector (three XLM-R seeds and the LaBSE score) takes 12 ms per line on a T4 GPU and 0.46 s on a Colab CPU, in batches of 50, model loading not included ([`results/detector_speed.json`](results/detector_speed.json)).

### Label quality

- The judge against the 150 lines: kappa 0.61, precision 0.71, recall 0.78.
- The judge is not fully consistent. In the context experiment it saw 107 identical translations twice and changed its label on 7 of them (6.5%).

### Does scene context help the translator?

Not in this test. 198 pilot lines were translated twice by the same model, with and without the 3 previous lines. Judge errors: 65 without context, 71 with it (8 fixed, 14 new, exact McNemar p = 0.29), and context costs 57% more tokens. The sample is small, so a small effect in either direction is still possible.

## Data

- **Source pairs:** English-Hebrew subtitle lines from OpenSubtitles v2018 (OPUS), all genres.
- **License:** the subtitles come from [opensubtitles.org](http://www.opensubtitles.org/) through [OPUS](https://opus.nlpl.eu/), see their terms of use. Only small samples are stored here. The full data is rebuilt with stages 1 to 3.
- **Translations:** `openai/gpt-oss-20b` on Groq, temperature 0.2. Model, prompt, temperature, output and token count are saved for every line.
- **Final test set:** 150 lines from 150 unseen titles ([`data/samples/hand_test_150_labels.csv`](data/samples/hand_test_150_labels.csv)). Used only for the final test, never for training or tuning.
- Splits are by movie or show, so a title never appears in both train and test.

### Labeling

"Different from the human translation" does not always mean "wrong". It can be a valid paraphrase, a human subtitle that was shortened to fit the screen,
a misaligned line, or an error in the human subtitle itself. Labels are therefore built in layers:

1. **Alignment filter:** drop pairs where the English line and the human Hebrew line do not match (LaBSE similarity below 0.5, or an extreme length ratio). About 3% of the lines.
2. **Automatic `correct`:** the LLM translation is almost the same as the human one (LaBSE similarity of 0.95 or more). The threshold was 0.85 at first, but then 22 of 50 known pilot errors skipped the judge. With 0.95 only 3 do.
3. **LLM judge** (`openai/gpt-oss-120b`) on everything else. It sees the English line, the translation and the human subtitle, and returns a label and an error type.
4. **Human check** of 103 pilot lines, compared to the judge with Cohen's kappa (0.62).

All prompts, model names, temperatures and raw outputs are saved, so every sample can be traced and reproduced.

## Training

- Data: 4,823 labeled lines (3,172 correct, 1,651 error). The split was frozen when 4,751 were labeled: 3,332 train, 714 validation, 705 test, no shared titles.
- Input `EN [SEP] HE`, max length 128, cross-entropy with class weights, AdamW, learning rate 2e-5, batch 32, up to 6 epochs. The best epoch is chosen by validation AUC (patience 3).
- Learning rate check (one seed, validation AUC only): 1e-5 0.793, **2e-5 0.806**, 3e-5 0.791, 5e-5 0.799. The gaps are small, so 2e-5 was kept. Code: [`src/14_tuning.py`](src/14_tuning.py), numbers: [`results/learning_rate.json`](results/learning_rate.json).
- Thresholds and the score combination (logistic regression) are fit on validation only.
- Hardware: one T4 GPU on Google Colab. All settings: [`configs/detector.json`](configs/detector.json).
- Three seeds (42, 43, 44) for the main models, one seed for the ablations. Code: [`src/05_train_detector.py`](src/05_train_detector.py), [`src/08_final_eval.py`](src/08_final_eval.py).

### Pilot (200 lines, Dec 2026)

Data: OpenSubtitles v2018 EN–HE from OPUS (29.9M pairs). After filtering (3–25 English words, length ratio 0.4–2.0, no Latin letters on the Hebrew side, no credits/song markers, dedup) and sampling 0.5% of the corpus, the pool has 108,459 pairs from 35,685 titles. The pilot takes 200 pairs, one per title. Sample: [`data/samples/pilot_200_translated.csv`](data/samples/pilot_200_translated.csv). Code: [`src/01_data_pilot.py`](src/01_data_pilot.py).

First manual check:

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
| 5. Fine-tune detectors: XLM-R (`EN [SEP] HE`), LaBSE, Hebrew-only ablation, DictaBERT, XLM-R large, learning curve | `src/05_train_detector.py` | one `.json` and three `pred_*.csv` per run |
| 6. Final test set: 150 new lines from unseen titles, for manual labeling | `src/06_hand_test_set.py` | `hand_test_to_label.csv` |
| 7. Context experiment: translate the pilot with and without the previous 3 lines (translator only) | `src/07_context_experiment.py` | `context_experiment.json` |
| 8. Final comparison of all methods on the test set and the 150-line hand test set | `src/08_final_eval.py` | `final_eval.csv` |
| 9. Large models on the same lines: zero-shot 20B and 120B, and the labeling judge | `src/09_llm_baselines.py` | `llm_baselines.json` |
| 11. Error analysis of the final detector (runs locally, from `results/`) | `src/11_error_analysis.py` | `error_analysis.json` |
| 12. Speed of the detector and CometKiwi on the 150 lines (no Google Drive needed) | `src/12_gpu_test_150.py` | `detector_speed.json`, `cometkiwi_150.json` |
| Figures (runs locally, from `results/`) | `src/make_figures.py` | `visuals/` |

To check the reported analysis without a GPU or API keys:

```bash
conda env create -f environment.yml && conda activate lostinsubtitles
python src/11_error_analysis.py   # writes results/error_analysis.json
python src/make_figures.py        # writes the figures in visuals/
python -m pytest tests
```

 The Groq key goes in a Colab secret named `GROQ_API_KEY` (see `.env.example`).

Hand labels are made with a small labeling page (one line at a time, keyboard shortcuts, CSV export).

## Limitations

The detector sees one line at a time, so it cannot catch errors that depend on the scene. For example, "If he gets off..." was translated as
"אם הוא יורד" (gets down), but in the scene it means "is acquitted". Out of the 50 hand-labeled errors in the pilot, 3 clearly depend on context and
3 more are borderline. This is too few to measure a context-aware detector on a 150-line test set, so the detector stays single-line.
Stage 7 checks the other side: whether the previous lines help the *translator* avoid these errors.

- The 150-line test set is small, so F1 intervals are about ±0.09.
- The training labels come from an LLM judge that agrees with the human labels at kappa 0.61.
- CometKiwi was scored on the 150 lines without fitting a threshold, so it has an AUC and no F1. On an earlier 499-line split it got F1 0.63, against 0.64 for the similarity baseline there.

## Repository structure

```
src/       Python code, one file per stage
notebooks/ the same stages as Colab notebooks
configs/   settings of the reported runs
data/      small samples (full data is built by stages 1-3)
results/   result tables (CSV/JSON)
visuals/   figures
tests/     unit tests
slides/    proposal and interim presentation (PDF/PPTX)
docs/      decisions, progress log, related work
```

## License

The code is under the [MIT License](LICENSE). The subtitle lines in `data/samples/` come from OpenSubtitles and are not covered by it.

## About

Course project in **Large Language Models and Their Applications**, Bar-Ilan University, 2026-27.
Status: training, evaluation and error analysis are done, the final presentation is next ([progress log](docs/PROGRESS.md)).

**Author and contribution:** Roee Amsalem, solo project (idea, data, labeling, training, evaluation, slides).

Related work, with nine papers and how each one shaped the project: [`docs/RELATED_WORK.md`](docs/RELATED_WORK.md).
