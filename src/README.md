# Experiments after the progress report (Betül)

Code and result logs behind Sections "Q1", "Q2", "Q3", "Who lies" and "Comparison with humans" of the final report.
No model sees future messages or orders of the current turn.

## Folders

| Folder | What |
|---|---|
| `features/` | builds the feature tables from the Peskov et al. repository |
| `models/` | the models themselves |
| `kaggle/` | runner scripts for Kaggle (2 x T4): they patch a script of `models/`, run a short check, then the full runs |
| `analysis/` | comparisons, statistics, report figures, `players.csv` (lies and final result per player) |
| `logs/` | saved output of the runs; the numbers in the report come from here |

## Which script gives which result

| Question | Scripts | Log |
|---|---|---|
| Sentiment path (GRU) | `models/sent_path.py`, `sent_pure.py`, `sent_path_eval.py` | - |
| Tone change without sentiment | `models/tone_lr.py`, `models/tone_path.py`, `kaggle/tone_only_run.py` | `tone_only.txt` |
| 28 emotions, SiEBERT, RoBERTa + GRU | `kaggle/emo_driver.py`, `emo_worker.py` | `emotions.txt` |
| RoBERTa with two-sided tone and politeness | `models/roberta_soz.py`, `models/promised_exp.py` | `roberta_tone_politeness.txt` |
| Qwen3-4B reads the history; Qwen3-1.7B LoRA | `models/colab_llm_history.py`, `models/colab_llm_lora.py` | `qwen_and_lora.txt` |
| LoRA + sentiment | `kaggle/sent_run.py` | `lora_sentiment.txt` |
| Llama 3.1 8B | `kaggle/llama_run.py` | `llama.txt` |
| Mismatched-history control | `kaggle/control_run.py` (Qwen), `kaggle/control_llama_run.py` (Llama, still running) | `control_qwen.txt` |
| Gemma 4 31B, zero-shot | `kaggle/gemma_run.py`, `gemma_history_run.py` | `gemma.txt` (start of the run), `analysis_2.txt` |
| Humans, top-k, timing features | `analysis/analysis_1.py` to `analysis_4.py` | `analysis_1.txt`, `analysis_2.txt` |

## Main numbers (AUC)

| Model | 10 held-out games | Test games |
|---|---|---|
| Length + power | .563 | .658 |
| Length + power + timing | .601 | .667 |
| Qwen3-4B, message | .582 | .685 |
| Qwen3-4B, message + ANOTHER pair's chat (control) | .633 | - |
| Qwen3-4B, whole chat | .646 | .691 |
| Llama 3.1 8B, chat + revealed orders | .668 | .707 |
| GRU without any score (control) | .600 | .600 |
| GRU, sentiment path | .587 | .572 |
| GRU, tone-change path | .587 | .589 |
| Logistic regression, tone change only | .547 | .514 |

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
The Kaggle runners expect `features_llm.csv` / `features_promised.csv` and the scripts of `models/` as an input dataset.
The Gemma scripts read the API key from the environment or Kaggle Secrets; no key is stored here.

Data: Peskov et al. (2020), CC BY 4.0. The logs quote a few messages from it.
