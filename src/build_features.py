"""Idea 1: word-action features from the game moves (moves/ folder of the Peskov repo).

Usage:  python3 -I build_features.py <peskov_repo> out/messages.csv out/vader.csv out/roberta.csv out/features.csv

For a message sent by s to r, "phase t" is the next movement phase after the message
(Spring msg -> Spring orders, Fall -> Fall, Winter -> next Spring).

SEND-TIME features (known when the message is sent; no look-ahead):
  prev_*      : what happened in the last resolved movement phase (t-1)
  hist_*      : how many earlier movement phases (< t) had s attacking / supporting r, and r -> s
  sc_s, sc_r  : supply centres of sender / receiver at phase t-1
POST-HOC features (known only after phase t resolves):
  next_*      : orders of phase t
  onset       : s supported r in t-1 and attacks r in t (betrayal onset)
  mention_att : the message names a province that s then attacks (in r's area) in phase t
Other: loglen (log word count), 4 VADER + 4 RoBERTa sentiment scores, mention_any.
"attack": a MOVE into, or a SUPPORT of someone else's move into, a province that holds r's unit
or is r's supply centre. "support": a SUPPORT whose supported unit is r's unit.
"""
import json, os, re, sys
import numpy as np, pandas as pd

repo, f_msg, f_vad, f_rob, f_out = sys.argv[1:6]
SEASONS = ["spring", "fall"]
NAMES = {"adr": "adriatic", "aeg": "aegean", "alb": "albania", "ank": "ankara", "apu": "apulia",
         "arm": "armenia", "bal": "baltic", "bar": "barents", "bla": "black sea", "bot": "bothnia",
         "bel": "belgium", "ber": "berlin", "boh": "bohemia", "bre": "brest", "bud": "budapest",
         "bul": "bulgaria", "bur": "burgundy", "cly": "clyde", "con": "constantinople", "den": "denmark",
         "eas": "eastern med", "eng": "english channel", "edi": "edinburgh", "fin": "finland",
         "gal": "galicia", "gas": "gascony", "gre": "greece", "hel": "heligoland", "hol": "holland",
         "ion": "ionian", "iri": "irish sea", "kie": "kiel", "lyo": "lyon", "lon": "london",
         "lvn": "livonia", "lvp": "liverpool", "mao": "mid-atlantic", "mar": "marseille", "mos": "moscow",
         "mun": "munich", "nao": "north atlantic", "nth": "north sea", "nwg": "norwegian sea",
         "naf": "north africa", "nap": "naples", "nwy": "norway", "par": "paris", "pic": "picardy",
         "pie": "piedmont", "por": "portugal", "pru": "prussia", "rom": "rome", "ruh": "ruhr",
         "rum": "rumania", "ska": "skagerrak", "ser": "serbia", "sev": "sevastopol", "sil": "silesia",
         "smy": "smyrna", "spa": "spain", "stp": "st petersburg", "swe": "sweden", "syr": "syria",
         "tys": "tyrrhenian", "tri": "trieste", "tun": "tunis", "tus": "tuscany", "tyr": "tyrol",
         "ukr": "ukraine", "ven": "venice", "vie": "vienna", "wes": "western med", "wal": "wales",
         "war": "warsaw", "yor": "york"}
# abbreviations that are also ordinary English words only count when written in capitals
AMBIG = {"war", "con", "pie", "par", "gas", "bar", "den", "gal", "mar", "eng", "ion", "bot", "eas",
         "hel", "wes", "spa", "ser", "tun", "nap", "fin", "edi", "rom", "bel", "hol", "por", "tri",
         "bud", "smy", "swe", "ber", "bre", "mos", "lon", "vie", "rum", "pic", "ska", "sil", "bal"}
norm = lambda t: t.split("/")[0].lower() if isinstance(t, str) else None


def mentioned(text):
    low, out = text.lower(), set()
    for ab, name in NAMES.items():
        if name in low:
            out.add(ab)
        elif ab in AMBIG:
            if re.search(rf"\b{ab.upper()}\b", text): out.add(ab)
        elif re.search(rf"\b{ab}\b", low):
            out.add(ab)
    return out


def load_phase(g, y, s):
    f = os.path.join(repo, "moves", f"DiplomacyGame{g}_{y}_{s}.json")
    return json.load(open(f)) if os.path.exists(f) else None


def phase_summary(d):
    """per ordered pair (a, b): attack flag, support flag, attacked provinces; and SC counts"""
    orders = {p.lower(): u for p, u in d["orders"].items()}
    units = {p: {norm(k) for k in u} for p, u in orders.items()}
    sc = {}
    for t, o in d.get("territories", {}).items():
        sc.setdefault(o.lower(), set()).add(norm(t))
    powers = set(orders) | set(sc)
    rel = {}
    for a in powers:
        for b in powers:
            if a == b: continue
            area = units.get(b, set()) | sc.get(b, set())
            att, sup, targets = 0, 0, set()
            for loc, o in orders.get(a, {}).items():
                to, fr = norm(o.get("to")), norm(o.get("from"))
                if o["type"] == "MOVE" and to in area:
                    att, targets = 1, targets | {to}
                elif o["type"] == "SUPPORT" and to and to in area and fr not in units.get(b, set()):
                    att, targets = 1, targets | {to}
                elif o["type"] == "SUPPORT" and fr in units.get(b, set()):
                    sup = 1
            rel[(a, b)] = (att, sup, targets)
    return rel, {p: len(v) for p, v in sc.items()}


# ordered list of movement phases per game
games = {}
for fn in os.listdir(os.path.join(repo, "moves")):
    g, y, s = fn[:-5].replace("DiplomacyGame", "").split("_")
    if s in SEASONS: games.setdefault(int(g), []).append((int(y), SEASONS.index(s), s))
PH = {}
for g, lst in games.items():
    lst.sort()
    PH[g] = [(y, s) + phase_summary(load_phase(g, y, s)) for y, _, s in lst]


def idx_of(g, year, season):
    y, s = int(year), season.lower()
    if s == "winter": y, s = y + 1, "spring"
    for i, (yy, ss, *_ ) in enumerate(PH[g]):
        if (yy, ss) == (y, s): return i
    return None


m = pd.read_csv(f_msg, keep_default_na=False)
rows = []
for r in m.itertuples():
    s, rc, g = r.speaker, r.receiver, r.game_id
    t = idx_of(g, r.year, r.season)
    f = dict(has_next=0, has_prev=0)
    if t is not None:
        rel, scn = PH[g][t][2], PH[g][t][3]
        att, sup, tg = rel.get((s, rc), (0, 0, set()))
        ratt, rsup, _ = rel.get((rc, s), (0, 0, set()))
        f.update(has_next=1, next_s_att=att, next_s_sup=sup, next_r_att=ratt, next_r_sup=rsup)
        f["mention_att"] = int(bool(mentioned(r.text) & tg))
        hist = [PH[g][i][2] for i in range(t)]
        f["hist_s_att"] = sum(h.get((s, rc), (0,))[0] for h in hist)
        f["hist_s_sup"] = sum(h.get((s, rc), (0, 0))[1] for h in hist)
        f["hist_r_att"] = sum(h.get((rc, s), (0,))[0] for h in hist)
        f["hist_r_sup"] = sum(h.get((rc, s), (0, 0))[1] for h in hist)
        if t > 0:
            prel, pscn = PH[g][t - 1][2], PH[g][t - 1][3]
            pa, ps, _ = prel.get((s, rc), (0, 0, set()))
            pra, prs, _ = prel.get((rc, s), (0, 0, set()))
            f.update(has_prev=1, prev_s_att=pa, prev_s_sup=ps, prev_r_att=pra, prev_r_sup=prs,
                     sc_s=pscn.get(s, 0), sc_r=pscn.get(rc, 0))
        f["onset"] = int(f.get("prev_s_sup", 0) == 1 and att == 1)
    f["mention_any"] = int(bool(mentioned(r.text)))
    rows.append(f)
F = pd.DataFrame(rows).fillna(0)
v = pd.read_csv(f_vad); rb = pd.read_csv(f_rob)
assert (v.conv_id.values == m.conv_id.values).all() and (rb.pos.values == m.pos.values).all()
out = pd.concat([m, F], axis=1)
out["loglen"] = np.log1p(m.text.str.split().str.len())
for c in ["vader_neg", "vader_neu", "vader_pos", "vader_compound"]: out[c] = v[c].values
for c in ["rob_neg", "rob_neu", "rob_pos", "rob_score"]: out[c] = rb[c].values
out.to_csv(f_out, index=False)

print("messages:", len(out), "| with next phase:", int(out.has_next.sum()), "| with prev phase:", int(out.has_prev.sum()))
for c in ["prev_s_att", "prev_s_sup", "prev_r_att", "next_s_att", "next_s_sup", "next_r_att",
          "onset", "mention_att", "mention_any"]:
    g = out.groupby(c).lie.agg(["size", "mean"])
    if 1 in g.index:
        print(f"{c:12s} =1: n={int(g.loc[1,'size']):5d} lie {g.loc[1,'mean']:6.2%} | =0: lie {g.loc[0,'mean']:6.2%}")
print("hist_s_att>0:", f"{out[out.hist_s_att>0].lie.mean():.2%}", "vs", f"{out[out.hist_s_att==0].lie.mean():.2%}")
