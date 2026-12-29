"""Lies per player and final result of the 12 games.  python winners.py <peskov_repo> out/features_llm.csv players.csv"""
import json,glob,re,sys,numpy as np,pandas as pd
from scipy.stats import spearmanr,wilcoxon
P=["austria","england","france","germany","italy","russia","turkey"]; O={"spring":0,"fall":1,"winter":2}
S={}
for f in glob.glob(sys.argv[1]+"/moves/*.json"):
    g,y,s=re.search(r"Game(\d+)_(\d+)_(\w+)",f).groups(); j=json.load(open(f)); sc={p:0 for p in P}
    for a,b in re.findall(r"([A-Z][a-z]+)\s+(\d+)",j["sc"]): 
        if a.lower() in sc: sc[a.lower()]=int(b)
    S[int(g),int(y)*3+O[s]]=(sc,j["territories"])
d=pd.read_csv(sys.argv[2],keep_default_na=False); d["lie"]=d.lie.astype(int)
rows=[]
for g in range(1,13):
    K=sorted(k for q,k in S if q==g); last=K[-1]; sc,te=S[g,last]; cnt=pd.Series([v.lower() for v in te.values()]).value_counts()
    prev=S[g,K[-2]][0]
    print("game",g,"last",last//3,["spring","fall","winter"][last%3],{p:v for p,v in sc.items() if v},"sum",sum(sc.values()),"| terr same:",all(cnt.get(p,0)==sc[p] for p in P))
    for p in P:
        m=d[(d.game_id==g)&(d.speaker==p)]; r=d[(d.game_id==g)&(d.receiver==p)]; e=m[m.year.astype(int)<=1903]
        rows.append(dict(game=g,player=p,sc=sc[p],msgs=len(m),lies=m.lie.sum(),rate=m.lie.mean()*100 if len(m) else np.nan,e_msgs=len(e),e_lies=e.lie.sum(),e_rate=e.lie.mean()*100 if len(e) else np.nan,recv=len(r),lied_to=r.lie.sum(),lied_rate=r.lie.mean()*100 if len(r) else np.nan,
          fooled=((m.lie==1)&(m.recv_label.astype(str)=="True")).sum(),lab=((m.lie==1)&m.recv_label.astype(str).isin(["True","False"])).sum()))
T=pd.DataFrame(rows); T["win"]=T.sc==T.groupby("game").sc.transform("max"); T["alive"]=T.sc>0; T.to_csv(sys.argv[3],index=False)
pd.set_option("display.width",200); print(T[T.win][["game","player","sc","msgs","lies","rate","e_rate","lied_rate"]].round(1).to_string(index=False))
A=T[T.msgs>0]; print("players",len(A),"zero lies",(A.lies==0).sum(),"median rate",round(float(A.rate.median()),1),"quartiles",A.rate.quantile([.25,.75]).round(1).tolist(),"max",round(float(A.rate.max()),1)); q=A.lies.sort_values(ascending=False); print("top 10% players' share of lies",q.head(round(len(A)*.1)).sum()/q.sum(), "top5",q.head(5).sum()/q.sum()); print(A.sort_values("lies",ascending=False).head(8)[["game","player","sc","win","msgs","lies","rate"]].round(1).to_string(index=False))
print("pooled: winners",A[A.win].lies.sum(),A[A.win].msgs.sum(),"others alive",A[~A.win&A.alive].lies.sum(),A[~A.win&A.alive].msgs.sum(),"eliminated",A[~A.alive].lies.sum(),A[~A.alive].msgs.sum())
for k in("rate","e_rate","lies","lied_rate"): print("mean per player",k,A.groupby(np.where(A.win,"winner",np.where(A.alive,"survived","eliminated")))[k].agg(["mean","median","count"]).round(2).to_dict("index"))
w=A[A.win].groupby("game")
for k in("rate","e_rate","lied_rate"):
    a=w[k].mean(); b=A[~A.win].groupby("game")[k].mean(); D=(a-b); print("winner - others",k,D.round(1).tolist(),"mean",round(float(D.mean()),2),"higher in",(D>0).sum(),"of",len(D),"p",round(float(wilcoxon(D).pvalue),3))
rng=np.random.default_rng(0)
def wc(k,X): return np.mean([spearmanr(x[k],x.sc)[0] for _,x in X.groupby("game") if x[k].nunique()>1])
for k in("rate","e_rate","lied_rate","msgs"):
    X=A[A[k].notna()]; o=wc(k,X); n=[wc(k,X.assign(sc=X.groupby("game").sc.transform(lambda s:rng.permutation(s.values)))) for _ in range(2000)]; print("within-game Spearman with final centres:",k,round(o,3),"p",round(float(np.mean(np.abs(n)>=abs(o))),3))
print("fooled share: winners",A[A.win].fooled.sum(),A[A.win].lab.sum(),"others",A[~A.win].fooled.sum(),A[~A.win].lab.sum())
# robustness: rank of the winner among the players of its game by lie rate; without the heaviest liar; relation to rate over time
A=A.assign(rk=A.groupby("game").rate.rank(ascending=False,method="min"),n=A.groupby("game").rate.transform("size")); print("winner's place in lie-rate order:",A[A.win][["game","player","rk","n"]].values.tolist())
R=[a for q in A.game.unique() for a in [A[(A.game==q)&A.win].rate.mean()-A[(A.game==q)&~A.win].rate.mean()]]; print("median difference",np.median(R).round(2))
print("zero-lie players:",A[A.lies==0][["game","player","sc","msgs"]].values.tolist())
print("rate bands:",pd.cut(A.rate,[-1,0,2,5,10,100],labels=["0","0-2","2-5","5-10",">10"]).value_counts(sort=False).to_dict())
print("biggest liar per game:",A.loc[A.groupby("game").rate.idxmax()][["game","player","sc","win","msgs","lies","rate"]].round(1).values.tolist())
print("least lying per game:",A.loc[A[A.msgs>=20].groupby("game").rate.idxmin()][["game","player","sc","win","msgs","lies","rate"]].round(1).values.tolist())
