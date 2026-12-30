"""Post-progress features (steps 23-25), shared by the notebooks and finetune_new.py.

    from features_new import new_features, LENGTH, BASE, TONE_NEW
    feats = new_features(df)   # df: rows from load_split (any splits)
    df = df.merge(feats, on=KEY)

Columns returned (besides KEY):
    log_words                        log(1 + number of words): the length control
    vader_per_word                   VADER's raw sum of word values / number of words (notebook 23)
    roberta_pos_share                share of sentences RoBERTa labels positive (notebook 23)
    <base>_hist                      this message minus the mean of all the sender's earlier
                                     messages to the same receiver (notebook 24)
    <base>_season                    the sender's mean to that receiver this season so far
                                     (incl. this message) minus their mean in earlier seasons
    has_hist, has_earlier_season     1 if that history exists; missing tone values are set to 0

Only earlier messages (plus the message itself) are used, so nothing leaks from the future.
RoBERTa sentence labels are cached in cache/roberta_sentences_all.csv at the repo root.
"""
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["game_id", "msg_index"]
LENGTH = ["log_words"]
BASE = ["vader_per_word", "roberta_pos_share"]
TONE_NEW = [f"{b}_{k}" for b in BASE for k in ["hist", "season"]] + ["has_hist", "has_earlier_season"]

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache" / "roberta_sentences_all.csv"
OLD_CACHE = ROOT / "cache" / "roberta_sentences.csv"   # notebook 23: train + val only
ROBERTA_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
SEASON_ORDER = {"Spring": 0, "Fall": 1, "Winter": 2}


# ---------------------------------------------------------------- base scores
def split_sentences(texts):
    """Same rule as notebook 23: spaCy's rule-based sentencizer, empty pieces dropped,
    a message with no sentence left counts as one sentence."""
    import spacy
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    out = []
    for text, doc in zip(texts, nlp.pipe(texts, batch_size=256)):
        out.append([s.text.strip() for s in doc.sents if s.text.strip()] or [text])
    return out


def vader_per_word(texts):
    """Undo VADER's squashing, compound = s / sqrt(s^2 + 15), and divide the raw sum s by words."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    sia = SentimentIntensityAnalyzer()
    c = np.array([sia.polarity_scores(t)["compound"] for t in texts])
    words = np.array([len(t.split()) for t in texts])
    return c * np.sqrt(15 / (1 - c**2)) / np.maximum(words, 1)


def _roberta_labels(sentences, batch_size=64):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(ROBERTA_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(ROBERTA_MODEL).to(device).eval()
    labels = [model.config.id2label[i].lower() for i in range(3)]
    assert labels == ["negative", "neutral", "positive"], labels
    texts = [" ".join("@user" if w.startswith("@") and len(w) > 1 else "http" if w.startswith("http") else w
                      for w in t.split()) for t in sentences]
    order = np.argsort([len(t) for t in texts])
    out = np.empty(len(texts), dtype=object)
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            idx = order[i:i + batch_size]
            enc = tok([texts[j] for j in idx], padding=True, truncation=True,
                      max_length=512, return_tensors="pt").to(device)
            out[idx] = [labels[k] for k in model(**enc).logits.argmax(-1).tolist()]
    return out


def _old_cache_rows():
    """Notebook 23's labels (train + val, in its own row order), turned into keyed rows."""
    if not OLD_CACHE.exists():
        return None
    from data_loader import load_split
    dev = pd.concat([load_split("train"), load_split("val")], ignore_index=True)
    sents = split_sentences(dev.text.tolist())
    old = pd.read_csv(OLD_CACHE)
    msg = np.repeat(np.arange(len(dev)), [len(s) for s in sents])
    if len(old) != len(msg) or not (old.msg.values == msg).all():
        return None
    k = np.concatenate([np.arange(len(s)) for s in sents])
    return pd.DataFrame({"game_id": dev.game_id.values[msg], "msg_index": dev.msg_index.values[msg],
                         "sent_no": k, "roberta_label": old.roberta_label.values})


def roberta_sentence_labels(df):
    """RoBERTa label of every sentence of every message in df: KEY + sent_no + roberta_label.
    Uses the cache; only missing messages are run through the model (minutes on a GPU)."""
    sents = split_sentences(df.text.tolist())
    want = pd.DataFrame({"game_id": np.repeat(df.game_id.values, [len(s) for s in sents]),
                         "msg_index": np.repeat(df.msg_index.values, [len(s) for s in sents]),
                         "sent_no": np.concatenate([np.arange(len(s)) for s in sents]),
                         "sentence": [x for s in sents for x in s]})
    cached = pd.read_csv(CACHE) if CACHE.exists() else _old_cache_rows()
    if cached is None:
        cached = pd.DataFrame(columns=KEY + ["sent_no", "roberta_label"])
    m = want.merge(cached, on=KEY + ["sent_no"], how="left")
    missing = m.roberta_label.isna()
    if missing.any():
        print(f"RoBERTa: labelling {missing.sum()} sentences not in the cache ...", flush=True)
        m.loc[missing, "roberta_label"] = _roberta_labels(m.loc[missing, "sentence"].tolist())
        allrows = pd.concat([cached, m[KEY + ["sent_no", "roberta_label"]]]).drop_duplicates(KEY + ["sent_no"])
        CACHE.parent.mkdir(exist_ok=True)
        allrows.to_csv(CACHE, index=False)
    return m[KEY + ["sent_no", "roberta_label"]]


# ---------------------------------------------------------------- tone change
def tone_features_new(df, x):
    """hist and season features for base score column x (notebook 24). NaN where no history."""
    out = pd.DataFrame(np.nan, index=df.index, columns=[f"{x}_hist", f"{x}_season"])
    season_key = df.year * 3 + df.season.map(SEASON_ORDER)
    order = df.assign(_k=season_key).sort_values(["game_id", "msg_index"])
    for _, g in order.groupby("game_id", sort=False):
        pair, season = {}, {}   # running [sum, count]: per (sender, receiver), and per season
        for idx, s, r, k, v in zip(g.index, g.sender, g.receiver, g._k, g[x]):
            ps, pn = pair.get((s, r), (0.0, 0))
            ss, sn = season.get((s, r, k), (0.0, 0))
            if pn > 0:
                out.at[idx, f"{x}_hist"] = v - ps / pn
            if pn - sn > 0:
                out.at[idx, f"{x}_season"] = (ss + v) / (sn + 1) - (ps - ss) / (pn - sn)
            pair[(s, r)] = (ps + v, pn + 1)
            season[(s, r, k)] = (ss + v, sn + 1)
    return out


# ---------------------------------------------------------------- all together
def new_features(df):
    """KEY + LENGTH + BASE + TONE_NEW for every row of df (loader rows, any splits).
    Tone change is computed within each game, so splits never mix."""
    d = df.reset_index(drop=True).copy()
    d["log_words"] = np.log1p(d.text.str.split().str.len())
    d["vader_per_word"] = vader_per_word(d.text.tolist())
    labels = roberta_sentence_labels(d)
    share = labels.assign(pos=labels.roberta_label == "positive").groupby(KEY).pos.mean().rename("roberta_pos_share")
    d = d.merge(share.reset_index(), on=KEY, how="left")
    for b in BASE:
        d = d.join(tone_features_new(d, b))
    d["has_hist"] = d[f"{BASE[0]}_hist"].notna().astype(float)
    d["has_earlier_season"] = d[f"{BASE[0]}_season"].notna().astype(float)
    tone = [c for c in TONE_NEW if not c.startswith("has_")]
    d[tone] = d[tone].fillna(0)
    return d[KEY + LENGTH + BASE + TONE_NEW]
