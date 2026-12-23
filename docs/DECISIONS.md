# Decisions

## 2026-11-11
- **Topic:** translation error detection in English to Hebrew subtitles. Chosen over two other ideas (canon consistency in Harry Potter fan fiction, step-level error detection in math solutions) because real data exists for the correct pairs, Hebrew makes it novel, and it is easy to evaluate.
- **Solo project.**
- **Data source:** OpenSubtitles (OPUS) for correct pairs; errors injected by an LLM.
- **Error types (v1):** meaning error, literal idiom, omission, wrong tone.
- **Size (v1):** ~6,000 pairs, ~150 hand-labeled real pairs for testing.
- **Scope:** single line, no scene context. Context-dependent wordplay is out of scope.

## 2026-11-11 (instructor feedback)
- **Errors come from real LLM translations, not injection.** A cheap, generic LLM translates the English lines; differences from the OpenSubtitles human translation form the error dataset.
- **Main label is binary** (`correct` / `error`). Error type is kept for analysis.
- **Main model:** a small BERT-like detector that receives two sentences (source and translation). LLMs serve as baselines.
- **Optional:** a small generative model fine-tuned to fix flagged lines.
- **Story:** a cheap LLM plus a small detector is cheaper than a dedicated high-quality translation model for every language.

## 2026-11-18 (course announcement)
- No paid LLM budget this semester. Use free options: Groq, Gemini AI Studio, OpenRouter free models, or Ollama locally.
- Interim report (week 9) is graded (20%). Repo must stay public and contain the proposal slides.

## 2026-11-21
- **Labeling in layers:** alignment filter, similarity score, LLM judge, manual check with Cohen's kappa. Reason: a different translation is not always a wrong one.
- **Split by title**, to avoid leakage between train and test.

## 2026-12-22 (after the interim presentation)
- **The detector stays single-line.** Errors that need the scene are a stated limitation. In the pilot, 3 of the 50 hand-labeled errors clearly need context, and 3 more are borderline.
- **Context is tested on the translator only** (`src/07_context_experiment.py`): the same 200 pilot lines, with and without the previous 3 lines, same model, same day, exact McNemar test.
- **Fixes are split by who applies them:** the detector (cross-encoder, Hebrew encoder) or the translator (context). The interim slide mixed the two.
- **Final test set:** 150 lines from titles that are not in the pilot or the main sample, one per title, not filtered and not judged.
- Groq now allows 100 requests per day for the 20B translator (seen on Dec 22), so the context experiment sends 10 lines per request in both versions.

## 2026-12-23
- **LaBSE is also fine-tuned as a detector.** It was trained on translation pairs, so it is a natural starting point, and the similarity score carries signal that XLM-R misses.
- **The final method is chosen by validation AUC**, not by the 150-line test set. Several methods were scored on that set, so the best number on it is optimistic.
- **Context stays out of the pipeline:** no gain for the translator and 57% more tokens.
