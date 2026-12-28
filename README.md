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

1. **Taking the go/no-go decision**: whether to continue with the classifiers, or to narrow the final report to a statistical analysis of sentiment in lies.
   - → Currently sentiment contributes very little, but the change of sentiment gives us something and we can work with that. Progress report v1 also tended to continue.
2. **Removing the length confound from the evaluation**: to separate what sentiment and tone add *on top of* length.
   - *Feedback:* make the length-controlled comparisons central in the final report.
   - *Progress report:* give RoBERTa length as an input too, so one can compare (text + L + S + T), (text + L), (text + S + T) and such in RoBERTa.
   - Other explorations for length control: length-controlled sentiment scores and their correlations with lies (23); tone change built on those scores, checked the same way (24); logistic regression with the length baseline, trying (L+S) and (L+S+T) (25).
3. **More robust model selection**: better cutoffs and RoBERTa with LOGO.
   - *Feedback:* report per-game results or a reduced leave-one-game-out run so the H3/H4 conclusions do not rest on that one game.
   - Options: **a) Full:** every model, 10 games × 5 seeds, about 150 runs, roughly 10 hours on a GPU. **b) Enough for H3/H4:** models (c), (d) and (e), 10 games × 1 seed, roughly 2 hours. **c) Best model only:** 10 games × 1–2 seeds, about 1 hour; fixes the cutoff, but doesn't test H3/H4.
4. **Relative and two-sided tone change**: notebook 24 shows this makes no difference, but what makes a difference is comparing the sender with **their own** earlier messages to that player, and not their whole game or 5 messages only.
   - → So try the RoBERTa model with the new tone-change features, and apply that to the LOGO run if it seems to help. Even if not, using this tone-change feature might be a better idea.
5. **Politeness** *(optional)*: Niculae saw betrayers become *less polite* right before attacking, which resembles the drop in tone we found before lies. Politeness scores count strategies like "please" or hedges, and longer messages contain more of them, so it would need the same length-controlled checks as notebooks 23–24.
   - → It makes sense to still leave it optional.

### Other directions to explore

- **RoBERTa with length and the new tone change, but no sentiment.** Previous results show sentiment only hurt RoBERTa, while tone change reversed the damage. What if sentiment did not hurt in the first place?
- **RoBERTa with a longer context.** 5 messages is very short. It might be the difference between our RoBERTa and Peskov's LSTM. Can we increase the 5-message limit?
- **Our own LSTM.** Adding tone change / sentiment to Peskov's model could maybe increase its performance.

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
- [ ] 27. RoBERTa experiments
  - with length and the new tone change, no sentiment
  - with a longer context
  - with leave-one-game-out
- [ ] 28. Try an LSTM model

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