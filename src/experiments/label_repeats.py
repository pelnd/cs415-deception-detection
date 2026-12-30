"""Label noise: a sender repeats exactly the same message (4+ different words, within the sender's next 3 messages) but gives it another label.
python label_repeats.py out/features_llm.csv"""
import re, sys
import pandas as pd

d = pd.read_csv(sys.argv[1], keep_default_na=False).sort_values(["conv_id", "pos"]).reset_index(drop=True)
words = lambda s: re.findall(r"[a-z']+", str(s).lower())
pairs = []
for _, g in d.groupby(["conv_id", "speaker"], sort=False):
    ix = g.index.to_list()
    for a in range(len(ix)):
        for b in range(a + 1, min(a + 4, len(ix))):
            if words(d.text[ix[a]]) == words(d.text[ix[b]]) and len(set(words(d.text[ix[a]]))) >= 4:
                pairs.append((ix[a], ix[b]))
lie = [(a, b) for a, b in pairs if d.lie[a] or d.lie[b]]
print(f"exact repeats: {len(pairs)}, with at least one lie: {len(lie)}, label changed: {sum(d.lie[a] != d.lie[b] for a, b in lie)}")
for a, b in lie:
    print(f"game {d.game_id[a]} {d.speaker[a]} -> {d.receiver[a]}: lie={d.lie[a]} then lie={d.lie[b]} | {d.text[a][:100]} | next message: {str(d.text[b + 1])[:130]}")
