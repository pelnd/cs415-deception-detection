"""Quick test: do the sender's actual orders (moves/ folder, unused by Peskov) carry a lie signal?
python3 -I moves_signal.py <peskov_repo> out/messages.csv"""
import json, os, sys, pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
repo, msgs = sys.argv[1], sys.argv[2]
P = {p: p.lower() for p in "Austria England France Germany Italy Russia Turkey".split()}
norm = lambda t: t.split("/")[0].lower() if isinstance(t, str) else None

def phase(g, y, s):
    f = os.path.join(repo, "moves", f"DiplomacyGame{g}_{y}_{s}.json")
    return json.load(open(f)) if os.path.exists(f) else None

cache = {}
def feats(g, y, season, s, r):
    # next movement phase after the message
    s_low = season.lower()
    y, s_low = (int(y) + 1, "spring") if s_low == "winter" else (int(y), s_low)
    key = (g, y, s_low)
    if key not in cache: cache[key] = phase(g, y, s_low)
    d = cache[key]
    if d is None: return dict(has_moves=0)
    orders = {p.lower(): u for p, u in d["orders"].items()}
    units = {p: {norm(k) for k in u} for p, u in orders.items()}
    sc = {}
    for t, o in d.get("territories", {}).items(): sc.setdefault(o.lower(), set()).add(norm(t))
    r_area = units.get(r, set()) | sc.get(r, set())
    s_area = units.get(s, set()) | sc.get(s, set())
    def hits(a, b_area, b_units):
        att = sup = 0
        for loc, o in orders.get(a, {}).items():
            to, fr = norm(o.get("to")), norm(o.get("from"))
            if o["type"] == "MOVE" and to in b_area: att += 1
            if o["type"] == "SUPPORT" and to in b_area and fr not in b_units: att += 1
            if o["type"] == "SUPPORT" and fr in b_units: sup += 1
        return att, sup
    sa, ss = hits(s, r_area, units.get(r, set()))
    ra, rs = hits(r, s_area, units.get(s, set()))
    return dict(has_moves=1, s_attacks_r=int(sa > 0), s_supports_r=int(ss > 0),
                r_attacks_s=int(ra > 0), r_supports_s=int(rs > 0))

m = pd.read_csv(msgs, keep_default_na=False)
F = pd.DataFrame([feats(r.game_id, r.year, r.season, r.speaker, r.receiver) for r in m.itertuples()])
m = pd.concat([m, F], axis=1)
m.to_csv("out/messages_with_moves.csv", index=False)
print("messages matched to a movement phase:", int(m.has_moves.sum()), "of", len(m))
mm = m[m.has_moves == 1]
print(f"base lie rate {mm.lie.mean():.3%}")
for c in ["s_attacks_r", "s_supports_r", "r_attacks_s", "r_supports_s"]:
    g = mm.groupby(c).lie.agg(["size", "mean"])
    print(c, {int(k): (int(v['size']), f"{v['mean']:.2%}") for k, v in g.iterrows()})
mm = mm.assign(attack_no_support=((mm.s_attacks_r == 1) & (mm.s_supports_r == 0)).astype(int))
g = mm.groupby("attack_no_support").lie.agg(["size", "mean"]); print("attack_no_support", g.round(4).to_dict())
print("\nper game: lie rate when sender attacks receiver vs not")
for gid, d in mm.groupby("game_id"):
    a, b = d[d.s_attacks_r == 1].lie, d[d.s_attacks_r == 0].lie
    print(f" game {gid:2d} split {d.split.iloc[0]:5s}  attack {a.mean():6.2%} (n={len(a):4d})  no attack {b.mean():6.2%} (n={len(b):4d})")
