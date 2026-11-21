# LostInSubtitles

Detecting translation errors in English to Hebrew subtitles with LLMs.

Course project, **Large Language Models and Their Applications**, Bar-Ilan University.
Author: Roee Amsalem

> Status: proposal approved with changes (Nov 2026). Working toward the interim report (week 9). Slides are in [`slides/`](slides/). Progress log: [`docs/PROGRESS.md`](docs/PROGRESS.md).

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
- **Cheap LLM translations:** each English line is translated by a free, generic LLM (candidates: GPT-OSS 20B on Groq, Gemini Flash, a local Qwen through Ollama). Temperature is kept low, to get the translation the model really produces.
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

TBD.

## Limitations

The model sees one line at a time. Errors that depend on wider context, like the "Hold the door / Hodor" wordplay in *Game of Thrones*,
are out of scope. A possible extension is to add the previous lines of the scene as input.

## Repository structure

```
slides/    proposal, interim and final presentations (PDF/PPTX)
src/       Python code (data, models, training, evaluation)
notebooks/ numbered notebooks (EDA, baseline, experiments)
configs/   experiment configs
data/      datasets (JSON/CSV)
results/   experiment results (CSV/JSON)
visuals/   figures and visual abstract
docs/      project notes, decisions and progress log
```

## Team

Roee Amsalem
