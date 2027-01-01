# Questions from the start of the project, and the answers

- **Which LLM is the cheap translator?** GPT-OSS 20B on Groq (free tier). One translator only.
- **Which similarity score separates a paraphrase from an error?** chrF against the human subtitle was weak (AUC 0.61 on the pilot). LaBSE similarity is used for labeling layers 1 and 2, and as a baseline.
- **Which LLM is the judge?** GPT-OSS 120B, different from the translator. Kappa 0.61 against the 150 human-checked lines.
- **Comedies and sitcoms only?** No. OPUS has no genre information, so all genres are used.
- **Error type as an output?** Analysis only.
- **Which encoder is best for Hebrew?** XLM-R base with the LaBSE similarity (validation AUC). DictaBERT was weaker in one run.

## Still open

- Does the detector catch errors of a translator it was not trained on?
- How many flagged lines can a larger model fix, and how many new errors does it add? (`src/13_correction.py`)
- Would a second human annotator agree with the 150 labels?
