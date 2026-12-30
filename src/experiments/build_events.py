"""Adds a causal 'event' text to every message: orders between the two players that were ALREADY resolved
before the message was sent and not announced earlier in this conversation.  Never uses the current turn's orders.
python3 -I build_events.py <peskov_repo> out/features.csv out/features_llm.csv"""
import json, os, sys, pandas as pd
repo, fin, fout = sys.argv[1:4]
norm = lambda t: t.split("/")[0].lower() if isinstance(t, str) else None
PH = {}
for fn in os.listdir(os.path.join(repo, "moves")):
    g, y, s = fn[:-5].replace("DiplomacyGame", "").split("_")
    if s in ("spring", "fall"): PH.setdefault(int(g), {})[int(y) * 2 + (s == "fall")] = os.path.join(repo, "moves", fn)
cache = {}
def acts(g, k, a, b):
    if (g, k) not in cache:
        d = json.load(open(PH[g][k])); o = {p.lower(): u for p, u in d["orders"].items()}
        sc = {}
        for t, w in d.get("territories", {}).items(): sc.setdefault(w.lower(), set()).add(norm(t))
        cache[(g, k)] = (o, {p: {norm(x) for x in u} for p, u in o.items()}, sc)
    o, un, sc = cache[(g, k)]
    ub = un.get(b, set()); area = ub | sc.get(b, set()); att, sup = set(), set()
    for x in o.get(a, {}).values():
        to, fr = norm(x.get("to")), norm(x.get("from"))
        if x["type"] == "MOVE" and to in area: att.add(to)
        elif x["type"] == "SUPPORT" and fr in ub: sup.add(fr)
        elif x["type"] == "SUPPORT" and to in area: att.add(to)
    A, B = a.capitalize(), b.capitalize(); out = []
    if att: out.append(f"{A} attacked {B} at {', '.join(sorted(att)).upper()}")
    if sup: out.append(f"{A} supported {B}'s unit in {', '.join(sorted(sup)).upper()}")
    return out
key = lambda y, s: {"spring": int(y) * 2, "fall": int(y) * 2 + 1, "winter": int(y) * 2 + 2}[s.lower()]
d = pd.read_csv(fin, keep_default_na=False).sort_values(["conv_id", "pos"]).reset_index(drop=True)
d["pkey"] = [key(y, s) for y, s in zip(d.year, d.season)]
ev, backwards, checked = [], 0, 0
for _, c in d.groupby("conv_id", sort=False):
    last = None; g = c.game_id.iloc[0]; a, b = sorted({c.speaker.iloc[0], c.receiver.iloc[0]})
    prev = None
    for r in c.itertuples():
        backwards += prev is not None and r.pkey < prev; prev = r.pkey
        txt = []
        for k in sorted(PH[g]):
            if k < r.pkey and (last is None or k > last):          # strictly earlier phases only
                e = acts(g, k, a, b) + acts(g, k, b, a); checked += 1; last = k
                txt.append(f"[Orders revealed, {'Fall' if k % 2 else 'Spring'} {k // 2}: " + ("; ".join(e) if e else "no contact between them") + "]")
        ev.append(" ".join(txt))
d["event"] = ev
d.drop(columns=["next_s_att", "next_s_sup", "next_r_att", "next_r_sup", "onset", "mention_att", "has_next", "pkey"]).to_csv(fout, index=False)
print("rows", len(d), "| messages preceded by revealed orders:", (d.event != "").sum(), "| out-of-order seasons:", backwards)
# consistency with the separately built send-time flags
x = d[(d.has_prev == 1) & (d.event != "")]
lastev = x.event.str.rsplit("[", n=1).str[-1]
f = [f"{s.capitalize()} attacked {r.capitalize()}" in e for s, r, e in zip(x.speaker, x.receiver, lastev)]
print("agreement of last event with prev_s_att:", round((pd.Series(f, index=x.index).astype(int) == x.prev_s_att).mean(), 4))
print(x.event[x.event.str.contains("attacked")].iloc[0][-300:])
