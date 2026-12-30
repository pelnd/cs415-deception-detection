import sys, json, os, numpy as np, pandas as pd
from scipy.stats import fisher_exact
sys.argv = ["x", sys.argv[1] if len(sys.argv) > 1 else "2020_acl_diplomacy", "out/messages.csv"]
exec(open("moves_signal.py").read().split("m = pd.read_csv")[0])   # reuse phase()/feats() helpers
def prev_feats(g, y, season, s, r):
    s_low, y = season.lower(), int(y)
    # previous movement phase (already resolved when the message is sent)
    y2, s2 = {"spring": (y - 1, "Fall"), "fall": (y, "Spring"), "winter": (y, "Fall")}[s_low]
    f = feats(g, y2, s2, s, r) if y2 >= 1901 else dict(has_moves=0)
    return {("prev_" + k): v for k, v in f.items()}
m = pd.read_csv("out/messages_with_moves.csv", keep_default_na=False)
P = pd.DataFrame([prev_feats(r.game_id, r.year, r.season, r.speaker, r.receiver) for r in m.itertuples()])
m = pd.concat([m, P], axis=1)
v = pd.read_csv("out/vader.csv"); m["vader"] = v.vader_compound.values
for c in [c for c in m.columns if "attacks" in c or "supports" in c]: m[c] = pd.to_numeric(m[c], errors="coerce").fillna(0).astype(int)
m.to_csv("out/messages_with_moves.csv", index=False)
def show(name, mask):
    a, b = m[mask].lie, m[~mask].lie
    OR, p = fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])
    print(f"{name:52s} lie rate {a.mean():6.2%} (n={len(a):5d})  vs  {b.mean():6.2%}   OR={OR:.2f} p={p:.1e}")
pos = m.vader >= 0.5
print("-- at send time (previous, resolved turn) --")
show("sender attacked receiver last turn", m.prev_s_attacks_r == 1)
show("receiver attacked sender last turn", m.prev_r_attacks_s == 1)
show("sender supported receiver last turn", m.prev_s_supports_r == 1)
print("-- after the turn resolves (next turn) --")
show("sender attacks receiver next turn", m.s_attacks_r == 1)
show("betrayal onset: supported last turn, attacks next", (m.prev_s_supports_r == 1) & (m.s_attacks_r == 1))
print("-- sentiment x action --")
show("very positive message (VADER>=0.5)", pos)
show("positive AND sender attacks next turn", pos & (m.s_attacks_r == 1))
show("positive AND NO attack next turn", pos & (m.s_attacks_r == 0))
show("not positive AND attack next turn", ~pos & (m.s_attacks_r == 1))
