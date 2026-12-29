# CS 415 – Deception Detection via Sentiment Analysis

Working notes for the team (not a public README).

## The project in brief

Lie detection on the Diplomacy dataset (Peskov et al., 2020). Does a message's sentiment, and how it changes from the sender's earlier messages (*tone change*), help detect lies? Metrics: macro F1 + lie F1 on the official test games. Peskov's best: 57.2 / 27.0.

## Data

Download `train.jsonl`, `validation.jsonl`, `test.jsonl` from https://github.com/DenisPeskov/2020_acl_diplomacy and put them in `data/`. The `data/` folder is not committed.

## Before you start

- Use `src/data_loader.py` to load the data and `src/scoring.py` to score, so everyone works from the same version.
- In the raw files the label means "truthful" (`true` = truthful, so a lie is `false`). The loader flips it, so `is_lie` = 1 means a lie. This way lie F1 and the models' "probability of class 1" both refer to lies, which is what we want to detect.
- Quick check: `python src/data_loader.py` should print 13,132 / 1,416 / 2,741 messages.
- Example:

```python
from data_loader import load_split
from scoring import score

train = load_split("train")   # a table, one row per message ("val" and "test" work the same)
train["text"]                 # the message
train["is_lie"]               # 1 = lie, 0 = truthful
# other columns: game_id, sender, receiver, msg_index (order in the game),
#                season, year, score, score_delta (sender's score minus receiver's)

score(test["is_lie"], predictions)   # predictions: 0 or 1 for each message
# -> {"macro_f1": ..., "lie_f1": ...}  on a 0-100 scale, like Peskov
```
- Each message has two labels: the sender's ("this is a lie") and the receiver's ("I think this is a lie"). We always predict the **sender's** label.
- Tuning (settings, the cutoff for calling a message a lie) is done on the validation game or with leave-one-game-out. The test games are kept for the final results only, so they stay a fair comparison with Peskov.

## Where things stand after the progress report

### Plans in the progress report

**1. Go/no-go decision**\
→ Sentiment adds very little, but the change of sentiment gives us something to work with. Leaning towards continuing.

**2. Removing the length confound**\
→ Done for sentiment and tone change (23–25). Still to do: give RoBERTa length as an input too.

**3. More robust model selection**\
→ Run RoBERTa with leave-one-game-out, so H3/H4 don't rest on one test game. Options:
- a) every model, 10 games × 5 seeds (~10 h)
- b) models (c), (d), (e), 10 games × 1 seed (~2 h)
- c) best model only (~1 h, doesn't test H3/H4)

**4. Relative and two-sided tone change**\
→ No difference (24). Comparing the sender with their own earlier messages works better, so use that in RoBERTa.

**5. Politeness** *(optional)*\
→ Would need the same length checks as 23–24. Stays optional.

### Other directions to explore

**RoBERTa without sentiment, with the new tone change**\
→ Sentiment hurt RoBERTa. Does tone change help when sentiment is left out?

**RoBERTa with a longer context**\
→ 5 messages is short; Peskov's LSTM reads the whole conversation.

**Our own LSTM**\
→ Does tone change / sentiment help a Peskov-style model?

## A rough idea of the steps

**Setup**
- [x] 1. Data loader for the official split, keeping sender, receiver, message order and score difference
- [x] 2. Scoring script: macro F1 + lie F1
- [x] 3. Table I stats + test-count check — needs 1

**Baselines and sufficiency check**
- [x] 4. Majority + bag-of-words baselines, compared with Peskov — needs 1, 2
- [x] 5. Learning curve — needs 4
- [x] 6. VADER sentiment for all messages — needs 1
- [x] 7. Mann–Whitney test, lies vs truths (H1) — needs 6
- [x] 8. RoBERTa (TweetEval) sentiment for all messages — needs 1
- [x] 9. Leave-one-game-out CV folds — needs 1
- [x] 10. Tone-change features — needs 6, 8
- [ ] 11. Go / no-go decision — needs 5, 7 *(evidence and a proposal are in the notebook; team to confirm)*

**Sentiment-only model**
- [x] 12. Logistic regression on sentiment only, then + tone change (H2) — needs 9, 10, 11

**RoBERTa models**
- [x] 13. RoBERTa fine-tuning setup with previous messages as context — needs 1
- [x] 14. Model (c): fine-tuned RoBERTa + power feature, class-weighted loss, threshold chosen on validation / leave-one-game-out — needs 9, 11, 13
- [x] 15. Model (d): (c) + sentiment features — needs 8, 14
- [x] 16. Model (e): (d) + tone-change features — needs 10, 15
- [x] 17. 5-seed runs for (c)–(e) — needs 16

**Results and write-up**
- [x] 18. Results table vs Peskov, check H1–H4 — needs 12, 17
- [x] 19. Error analysis — needs 17
- [x] 20. Figures — needs 18
- [ ] 21. Final report — needs 19, 20
- [x] 22. Code cleanup — needs 17

Optional: politeness features (needs 1), feeding into 12 and 16.

**After the progress report** *(draft, to be discussed)*
- [x] 23. Length-controlled sentiment
- [x] 24. New tone-change features
- [x] 25. Logistic regression with the new features
- [ ] 26. Per-game and precision / recall results on test
  - new RoBERTa setups: notebook 28 *(done)*
  - progress-report models (c)–(e): **Doğukan**, since it needs the saved predictions in his `outputs/`
- [ ] 27. RoBERTa experiments
  - with length and the new tone change, no sentiment *(done on validation)*
  - with a longer context *(done on validation)*
  - with leave-one-game-out *(done: L_long and LT_long, notebook 27)*
- [ ] 28. Try an LSTM model

## How the models are doing

One table for all RoBERTa models, old and new: validation AP (chance ≈ 4) and test scores (new setups: notebook 28, scored once).

| Model | Val AP, mean over 5 seeds | Val AP, ensemble | Test macro F1 / lie F1 (ensemble) |
|---|---|---|---|
| (c) power | 8.0 | – | 55.7 / 21.6 |
| (d) + sentiment | 6.7 | – | 54.6 / 16.4 |
| (e) + sentiment + old tone change | 8.4 | – | 57.1 / 20.6 |
| L (power + length) | 7.9 | 7.7 | 55.6 / 18.3 |
| LT (+ new tone change) | 9.1 | 10.1 | 54.1 / 14.2 |
| LST (+ sentiment + new tone change) | 8.6 | 10.0 | 54.5 / 14.7 |
| L_long (longer context) | 10.1 | 13.4 | 55.3 / 17.8 |
| LT_long (longer context + new tone change) | 10.2 | 13.0 | 54.0 / 16.6 |

The ensemble val AP of (c)–(e) is not computed yet: it needs the saved predictions in Doğukan's `outputs/`.

For reference on test (macro F1 / lie F1): Peskov's best model 57.2 / 27.0, human receivers 58.1 / 22.5, bag of words + power 54.7 / 19.8, length-only logistic regression 55.8 / 17.4.

- **Longer context** is the clearest gain on validation.
- **New tone change** helps with the short context, not with the long one.
- **Sentiment** adds nothing.
- L matches the old model (c) on validation (7.9 vs 8.0), so old and new are comparable.

**Leave-one-game-out** (notebook 27): across the 10 development games, the long-context gain mostly disappears.

| | L_long | LT_long | Chance |
|---|---|---|---|
| Held-out AP, mean over games | 7.7 | 7.7 | ≈ 5.1 |
| Held-out AP, pooled | 5.3 | 5.2 | 4.4 |
| Macro F1 / lie F1, pooled | 51.4 / 8.0 | 51.4 / 7.6 | |

- Only modestly above chance across games; games differ a lot.
- Tone change adds nothing with the long context (better in 4 of 10 games).
- The length-only logistic regression does better under leave-one-game-out (53.4 / 12.3, notebook 25).

**Test** (notebook 28):

- No new setup beats (c), (e) or Peskov.
- Longer context, tone change and sentiment give no reliable gain for RoBERTa.

## Where things are

| Path | What |
|---|---|
| `src/data_loader.py`, `src/scoring.py` | shared loader and scorer (steps 1–2) |
| `src/03_dataset_stats.ipynb` | step 3 |
| `src/test.ipynb` | steps 4–20 and 22, with results and conclusions |
| `src/test_post_progress/` | steps 23–25: `23_length_controlled_sentiment.ipynb`, `24_tone_change_new.ipynb`, `25_lr_new_features.ipynb`. Run 23 first: it caches the RoBERTa sentence labels in `cache/` |
| `src/test/` | helper modules, one per part: `baselines.py` (4–5), `sentiment.py` (6, 8), `folds.py` (9), `tone.py` (10), `lr_models.py` (12), `finetune.py` (13–17), `results.py` (18–19), `figures.py` (20) |
| `figures/` | report figures, PNG and PDF (step 20) |
| `report/` | progress report in LaTeX (IEEE two-column): `main.tex`, `references.bib`, built `main.pdf`; build with `latexmk -pdf main.tex` from `report/` |
| `cache/`, `outputs/` | sentiment scores and fine-tuning predictions (not committed) |

## Reproduce

1. `pip install -r requirements.txt` (Python 3.14; a CUDA GPU for steps 8 and 14–17). These are the versions that produced the results in `src/test.ipynb`.
2. Put the data in `data/` (see **Data**).
3. From `src/`: `bash test/run_finetune.sh` — the 15 fine-tuning runs, about 4 minutes each on an RTX 3070 laptop GPU. Finished runs are skipped, so it can be restarted.
4. Run `src/test.ipynb` from `src/`. VADER and RoBERTa sentiment are computed on first use and cached in `cache/`; figures are written to `figures/`.

GPU runs are not bit-for-bit reproducible, so re-running step 3 gives slightly different numbers (about ±1 F1 per seed).

## Out of scope (only if time is left)

LLM-labelled extra games, emotion features, PU-Lie re-run, full Context LSTM reproduction.