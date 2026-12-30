# Experiments after the progress report (Betül)

Code and result logs behind Sections "Q1", "Q2", "Q3", "Who lies" and "Comparison with humans" of the final report.
No model sees future messages or orders of the current turn.

## Files

All files of these experiments are in this folder. Files ending in `_run.py` and `emo_*.py` are runner scripts for Kaggle (2 x T4):
they patch one of the model scripts, run a short check, then the full runs. The `.txt` files are saved output of the runs;
the numbers in the report come from there. `players.csv` holds lies and final result per player.

## Which script gives which result

| Question | Scripts | Log |
|---|---|---|
| Sentiment path (GRU) | `sent_path.py`, `sent_pure.py`, `sent_path_eval.py` | - |
| Tone change without sentiment | `tone_lr.py`, `tone_path.py`, `tone_only_run.py` | `tone_only.txt` |
| 28 emotions, SiEBERT, RoBERTa + GRU | `emo_driver.py`, `emo_worker.py` | `emotions.txt` |
| RoBERTa with two-sided tone and politeness | `roberta_soz.py`, `promised_exp.py` | `roberta_tone_politeness.txt` |
| Qwen3-4B reads the history; Qwen3-1.7B LoRA | `colab_llm_history.py`, `colab_llm_lora.py` | `qwen_and_lora.txt` |
| LoRA + sentiment | `sent_run.py` | `lora_sentiment.txt` |
| Llama 3.1 8B | `llama_run.py` | `llama.txt` |
| Mismatched-history control | `control_run.py` (Qwen), `control_llama_run.py` (Llama) | `control_qwen.txt`, `control_llama.txt` |
| Gemma 4 31B, zero-shot | `gemma_run.py`, `gemma_history_run.py` | `gemma.txt` (start of the run), `analysis_2.txt` |
| New tone change without sentiment, 20 previous messages for RoBERTa, LSTM | `plan27_28_30.py` | `plan27_28_30.txt` |
| Precision and recall per test game | `pr_per_game.py` | `per_game.txt` |
| Sentiment on length-matched lies and truths | `length_matched.py` | `length_matched.txt` |
| Wrong labels in the data | `label_repeats.py` | `label_repeats.txt` |
| Humans, top-k, timing features | `analysis_1.py` to `analysis_4.py` | `analysis_1.txt`, `analysis_2.txt` |

## Earlier checks (not in the final report)

| Check | Script | Result |
|---|---|---|
| RoBERTa with an auxiliary task and with extra pretraining on the game messages | `colab_roberta_next.py` | no gain (`qwen_and_lora.txt`) |
| Do the game moves carry a signal? | `moves_signal.py`, `moves_signal2.py`, `moves_lr.py` | `.txt` files of the same name |
| Words, moves and sentiment with a length control | `exp_word_action.py` | `exp_word_action.txt` |
| Conversation history without an LLM | `history_test.py` | no significant gain (`history_test.txt`) |
| What the receiver could know from earlier turns | `revealed_test.py` | no significant gain (`revealed_test.txt`) |

Warning: rows named "next turn", "post-hoc" or "after the turn resolves" use orders that are given AFTER the message.
They only describe the data and are not lie detectors. The "oracle" row uses true labels of earlier lies, which nobody has in the game.

## Main numbers (AUC)

| Model | 10 held-out games | Test games |
|---|---|---|
| Length + power | .563 | .658 |
| Length + power + timing | .601 | .667 |
| Qwen3-4B, message | .582 | .685 |
| Qwen3-4B, message + ANOTHER pair's chat (control) | .633 | - |
| Qwen3-4B, whole chat | .646 | .691 |
| Llama 3.1 8B, message | .593 | .697 |
| Llama 3.1 8B, message + ANOTHER pair's chat (control, 2 draws) | .647, .653 | .689, .684 |
| Llama 3.1 8B, whole chat (same run) | .659 | .706 |
| Llama 3.1 8B, chat + revealed orders | .668 | .707 |
| GRU without any score (control) | .600 | .600 |
| GRU, sentiment path | .587 | .572 |
| GRU, tone-change path | .587 | .589 |
| Logistic regression, tone change only | .547 | .514 |
| RoBERTa + context, new tone change | .568 | .663 |
| RoBERTa with 20 previous messages | .595 | .673 |
| LSTM, message only | .591 | .699 |
| LSTM, whole chat | .624 | .689 |
| RoBERTa + context, without / with tone change (no sentiment) | .563 / .568 | .668 / .658 |

## Running

The data and the feature tables are not committed. In a working folder with an `out/` directory:

```
python load_data.py <peskov_repo> out/messages.csv
python build_features.py <peskov_repo> out/messages.csv out/vader.csv out/roberta.csv out/features.csv
python build_events.py <peskov_repo> out/features.csv out/features_llm.csv
python promised_features.py                      # writes out/features_promised.csv (needs convokit, spacy)
python tone_lr.py out/features_promised.csv
python tone_path.py 0 1                          # also sent_path.py, sent_pure.py; then sent_path_eval.py
```

`out/vader.csv` and `out/roberta.csv` hold the VADER and Twitter-RoBERTa scores per message (same models as `src/test/sentiment.py`).
The Kaggle runners expect `features_llm.csv` / `features_promised.csv` and the model scripts as an input dataset.
The Gemma scripts read the API key from the environment or Kaggle Secrets; no key is stored here.

Data: Peskov et al. (2020), CC BY 4.0. The logs quote a few messages from it.
