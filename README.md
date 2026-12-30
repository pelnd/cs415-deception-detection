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
→ Done for sentiment and tone change (23–25), and RoBERTa now gets length as an input (setup L, 26).

**3. More robust model selection**\
→ Run RoBERTa with leave-one-game-out, so H3/H4 don't rest on one test game. Options:
- a) every model, 10 games × 5 seeds (~10 h)
- b) models (c), (d), (e), 10 games × 1 seed (~2 h)
- c) best model only (~1 h, doesn't test H3/H4)

**4. Relative and two-sided tone change**\
→ No difference (24). Comparing the sender with their own earlier messages works better, so use that in RoBERTa.

**5. Politeness** *(optional)*\
→ Tried together with sentiment and two-sided tone change (`src/experiments/`): 58.2 / 24.2 on test, but no reliable gain across the development games.

### Other directions to explore

**RoBERTa without sentiment, with the new tone change**\
→ Sentiment hurt RoBERTa. Does tone change help when sentiment is left out?

**RoBERTa with a longer context**\
→ 5 messages is short; Peskov's LSTM reads the whole conversation.

**Our own LSTM**\
→ Does tone change / sentiment help a Peskov-style model? LSTM without them: done (28). Peskov's own model over 20 seeds: done (29).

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
- [x] 26. Per-game and precision / recall results on test
  - new RoBERTa setups: notebook 28
  - progress-report models (c)–(e): table below
- [x] 27. RoBERTa experiments
  - with length and the new tone change, no sentiment *(done on validation)*
  - with a longer context *(done on validation)*
  - with leave-one-game-out *(done: L_long and LT_long, notebook 27)*
- [x] 28. Try an LSTM model *(`src/experiments/plan27_28_30.py`)*
- [x] 29. Rerun Peskov's best model over 20 seeds, with their code and with our port *(`src/peskov_rerun/`)*
- [x] 30. Combine LSTM, Llama and RoBERTa *(`src/combine/`)*
- [x] 31. Sentiment and tone change on top of Llama *(`src/combine/llama_sentiment.py`)*

## How the models are doing

One table for all RoBERTa models, old and new: validation AP (chance ≈ 4) and test scores (new setups: notebook 28, scored once).

| Model | Val AP, mean over 5 seeds | Val AP, ensemble | Test macro F1 / lie F1 (ensemble) |
|---|---|---|---|
| (c) power | 8.0 | 9.7 | 55.7 / 21.6 |
| (d) + sentiment | 6.7 | 7.8 | 54.6 / 16.4 |
| (e) + sentiment + old tone change | 8.4 | 11.1 | 57.1 / 20.6 |
| L (power + length) | 7.9 | 7.7 | 55.6 / 18.3 |
| LT (+ new tone change) | 9.1 | 10.1 | 54.1 / 14.2 |
| LST (+ sentiment + new tone change) | 8.6 | 10.0 | 54.5 / 14.7 |
| L_long (longer context) | 10.1 | 13.4 | 55.3 / 17.8 |
| LT_long (longer context + new tone change) | 10.2 | 13.0 | 54.0 / 16.6 |

Models (c)–(e) on test, per game (5-seed ensembles; game 4 has 193 lies, game 12 has 47):

| Model | Precision / recall | Game 4 macro / lie F1 | Game 12 macro / lie F1 |
|---|---|---|---|
| (c) | 17.5 / 28.3 | 54.2 / 23.4 | 54.9 / 14.5 |
| (d) | 18.1 / 15.0 | 53.7 / 17.9 | 53.7 / 10.9 |
| (e) | 25.0 / 17.5 | 57.2 / 23.6 | 52.4 / 7.8 |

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

**Peskov's best model over 20 seeds** (`src/peskov_rerun/`): their Context LSTM + power, run with their own unmodified code and with our PyTorch port, on the same 20 seeds. Their config uses one fixed seed (1994). Test games, macro F1 / lie F1:

| | Their code | Our port |
|---|---|---|
| Mean ± std over 20 seeds | 56.0 ± 2.0 / 19.3 ± 5.0 | 56.4 ± 1.2 / 21.1 ± 3.2 |
| Lowest to highest seed | 49.3–58.7 / 3.7–27.1 | 53.9–58.2 / 14.8–26.0 |
| Seed 1994 | 54.9 / 16.3 | 55.7 / 20.9 |
| Seeds reaching the published 57.2 / 27.0 | 4 / 1 of 20 | 5 / 0 of 20 |

- The published macro F1 is within the normal range of this model. The published lie F1 is at the high end: only one of their 20 seeds reaches it (seed 11, 58.7 / 27.1).
- Their code and our port do not differ significantly (Mann–Whitney p = .44 for macro F1, .20 for lie F1), so an error in the port is an unlikely reason for the gap.
- Scoring only the 2,475 receiver-labelled messages does not explain the gap either (lie F1 19.2, port).
- So single-run comparisons with 27.0 are unreliable. This does not show that the published number is wrong: their repository does not say which PyTorch version they used (we used 1.8.1), so our seed 1994 is not an exact repeat of their run.
- For comparison, single-run means over 5 seeds: message-only LSTM (28) 57.5 / 23.1 ± 1.7, RoBERTa (e) 54.8 / 16.6 ± 3.3 (its cutoff is tuned on validation, the reruns use 0.5).

**LSTM and LLMs** (`src/experiments/`): the best test scores are the message-only LSTM ensemble (58.6 / 24.9) and Llama 3.1 8B with the last 5 messages (58.7 / 24.7). Many models were scored on test, so the best one is partly luck.

**Combining LSTM, Llama and RoBERTa** (`src/combine/`): equal-weight averages of the message-only LSTM, Llama 3.1 8B with the last 5 messages, and RoBERTa (c). All three were rerun to get out-of-game scores. The mix and its cutoff were chosen on the 10 development games; only the chosen mix, LSTM + Llama, was scored on test, once.

| Model | Development AUC, mean over 10 games | Test macro F1 [95% interval] | Test lie F1 [95% interval] | Test AUC |
|---|---|---|---|---|
| LSTM + Llama (chosen) | .638 | 58.6 [55.0, 61.8] | 26.1 [18.5, 32.7] | .723 |
| LSTM + Llama + RoBERTa | .631 | – | – | – |
| Llama + RoBERTa | .630 | – | – | – |
| LSTM + RoBERTa | .591 | – | – | – |
| Llama | .642 | 58.5 [54.8, 62.0] | 24.4 [16.4, 32.0] | .698 |
| LSTM | .592 | 56.0 [53.0, 58.6] | 18.0 [12.2, 23.1] | .696 |
| RoBERTa (c) | .557 | 49.7 [47.8, 51.5] | 4.0 [0.0, 8.0] | .673 |

- 26.1 is our highest test lie F1, but **not evidence that combining helps**: on the development games the mix is no better than Llama alone (better in 4 of 10 games, p = .49), and the test intervals overlap almost completely.
- The reruns match `src/experiments/`: development AUC .592 vs .591 (LSTM) and .642 vs .638 (Llama); Llama's test scores match too (58.5 / 24.4 vs 58.7 / 24.7).
- The LSTM ranks as well as before (test AUC .696 vs .699) but gets 18.0 lie F1 instead of 24.9. The main difference is the cutoff (10 development games here, the validation game there), so its lie F1 depends heavily on the cutoff.
- RoBERTa's 4.0 is a weakness of this setup: the cutoff comes from single-seed folds but is applied to a 5-seed average, which flags only 12 messages. With its own validation cutoff it scores 55.7 / 21.6.

**Sentiment and tone change on top of Llama** (`src/combine/llama_sentiment.py`): the features are added to the classifier on Llama 3.1 8B with the last 5 messages, our best single model. All setups were fixed in advance and all are reported on test; none was selected there.

| Setup | Development AUC, mean over 10 games | Test AUC | Test macro F1 / lie F1 |
|---|---|---|---|
| Llama | .642 | .698 | 58.5 / 24.4 |
| + sentiment (8 scores) | .640 | .695 | 56.1 / 18.6 |
| + sentiment + old tone change | .651 | .676 | 57.5 / 23.4 |
| + new tone change | .648 | .696 | 58.6 / 24.3 |
| + all | .654 | .675 | 57.0 / 22.4 |

- **Sentiment adds nothing**: better in 3 of 10 development games, slightly lower on test.
- **Tone change gives small development gains that do not hold on test.** The strongest comparison, tone change on top of sentiment, is better in 8 of 10 games (p = .027, not significant after Holm correction over the 5 comparisons) but lower on test (AUC −.018 [−.040, +.006]).
- Same picture as for logistic regression (25) and RoBERTa (26–28): no reliable gain beyond message length and the text itself.

## Where things are

| Path | What |
|---|---|
| `src/data_loader.py`, `src/scoring.py` | shared loader and scorer (steps 1–2) |
| `src/03_dataset_stats.ipynb` | step 3 |
| `src/test.ipynb` | steps 4–20 and 22, with results and conclusions |
| `src/test_post_progress/` | steps 23–27: `23_length_controlled_sentiment.ipynb`, `24_tone_change_new.ipynb`, `25_lr_new_features.ipynb`, `26_roberta_new.ipynb`, `27_roberta_logo.ipynb`, `28_test_scores.ipynb`. Run 23 first: it caches the RoBERTa sentence labels in `cache/` |
| `src/experiments/` | LSTM / GRU, emotions, politeness, LLMs (Qwen, Llama, Gemma), comparison with humans; see its own README |
| `src/combine/` | step 30: `lstm_msg.py` (LSTM runs), `llama_last5.py` (Llama states), `combine.py` (mixes and scores); step 31: `llama_sentiment.py` |
| `src/peskov_rerun/` | step 29: `train.py` (port of Peskov's Context LSTM + power), `summary.py` (spread over seeds), `run_original.sh` (their own code), `compare_original.py` (their code next to the port) |
| `src/test/` | helper modules, one per part: `baselines.py` (4–5), `sentiment.py` (6, 8), `folds.py` (9), `tone.py` (10), `lr_models.py` (12), `finetune.py` (13–17), `results.py` (18–19), `figures.py` (20) |
| `figures/` | report figures, PNG and PDF (step 20) |
| `report/` | progress report in LaTeX (IEEE two-column): `main.tex`, `references.bib`, built `main.pdf`; build with `latexmk -pdf main.tex` from `report/` |
| `cache/`, `outputs/` | sentiment scores and fine-tuning predictions (not committed) |

## Reproduce

1. `pip install -r requirements.txt` (Python 3.14; a CUDA GPU for steps 8 and 14–17). These are the versions that produced the results in `src/test.ipynb`.
2. Put the data in `data/` (see **Data**).
3. From `src/`: `bash test/run_finetune.sh` — the 15 fine-tuning runs, about 4 minutes each on an RTX 3070 laptop GPU. Finished runs are skipped, so it can be restarted.
4. Run `src/test.ipynb` from `src/`. VADER and RoBERTa sentiment are computed on first use and cached in `cache/`; figures are written to `figures/`.

For step 29, our port: download [glove-twitter-200.gz](https://github.com/piskvorky/gensim-data/releases/download/glove-twitter-200/glove-twitter-200.gz) (795 MB; keep it outside the repo), then run from the repo root (about 1 minute per seed; one job at a time on an 8 GB GPU):

```
python src/peskov_rerun/train.py --glove PATH/glove-twitter-200.gz
python src/peskov_rerun/train.py --seeds 1994 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18
python src/peskov_rerun/summary.py
```

Step 29, their own code: needs Linux or WSL with a GPU, about 2 minutes per seed. In `~/peskov_orig` (or set `PESKOV_ENV`), put:

- `venv/`: Python 3.7 with `allennlp==0.9.0`, `torch==1.8.1+cu111`, `spacy==2.1.9`, `numpy==1.18.5`, and other packages from before 15 June 2020
- `code/`: a copy of [their repository](https://github.com/DenisPeskov/2020_acl_diplomacy)
- `glove/glove.twitter.27B.zip`: the Stanford GloVe Twitter vectors (1.5 GB)

Then, from the repo root:

```
bash src/peskov_rerun/run_original.sh "$PWD/outputs/peskov_original" 1994 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18
python src/peskov_rerun/compare_original.py
```

For steps 30 and 31, after step 3 of this list, from the repo root, one job at a time (about 1.5 hours in total on an RTX 3070 laptop GPU; downloads about 10 GB of Llama weights):

```
python -X utf8 src/combine/lstm_msg.py
cd src/test_post_progress
python finetune_new.py --name c --features power --seed 0 --holdout 1    # repeat for games 2 3 5 6 7 8 9 10 11
cd ../..
python -X utf8 src/combine/llama_last5.py
python -X utf8 src/combine/combine.py            # development games; add --test for the final score
python -X utf8 src/combine/llama_sentiment.py    # step 31, about 5 minutes
```

GPU runs are not bit-for-bit reproducible, so re-running step 3 gives slightly different numbers (about ±1 F1 per seed).

## Out of scope (only if time is left)

LLM-labelled extra games, PU-Lie re-run.