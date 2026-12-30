import numpy as np,pandas as pd; from sklearn.metrics import roc_auc_score as A; from scipy.stats import wilcoxon
d=pd.read_csv("out/features_llm.csv",keep_default_na=False).sort_values(["conv_id","pos"]).reset_index(drop=True); y,g,te=d.lie.values.astype(int),d.game_id.values,(d.split=="test").values; dg=np.unique(g[~te])
nw=d.text.str.split().str.len().values; bins=np.zeros(len(d),int)
for m in(te,~te): bins[m]=pd.qcut(pd.Series(nw[m]).rank(method="first"),5,labels=False)
def binauc(p,m): return np.average([A(y[m&(bins==b)],p[m&(bins==b)]) for b in range(5)],weights=[(m&(bins==b)).sum() for b in range(5)])
C=["pure_sent","message+pure_sent","now_sent","rhythm","sent_path","message","message+now_sent","message+rhythm","message+sent_path"]; EP=(5,10,20,30); F={};G={}
for c in C:
    G0={e:np.array([A(y[g==q],np.load(f"out/sp_{c}_g{q}_{e}.npy")) for q in dg]) for e in EP}
    # epochs for held-out game picked on the other nine; test uses the best over all ten
    G[c]=np.array([G0[max(EP,key=lambda e:np.delete(G0[e],i).mean())][i] for i in range(10)]); b=max(EP,key=lambda e:G0[e].mean())
    p=np.full(len(d),np.nan); p[te]=np.load(f"out/sp_{c}_test_{b}.npy")
    for q in dg: z=np.load(f"out/sp_{c}_g{q}_{b}.npy"); p[g==q]=(z-z.mean())/z.std()
    F[c]=p; print(f"{c:18s} ep {b:2d} dev AUC {G[c].mean():.3f} dev binAUC {binauc(p,~te):.3f} | test AUC {A(y[te],p[te]):.3f} binAUC {binauc(p,te):.3f}")
conv=[v.index.to_numpy() for _,v in d[te].groupby("conv_id")]; r=np.random.default_rng(0); B=[np.concatenate([conv[k] for k in r.integers(0,len(conv),len(conv))]) for _ in range(1000)]
for a,b in(("pure_sent","rhythm"),("message+pure_sent","message"),("sent_path","now_sent"),("sent_path","rhythm"),("message+now_sent","message"),("message+rhythm","message"),("message+sent_path","message"),("message+sent_path","message+rhythm")):
    D=G[a]-G[b]; t=[A(y[s],F[a][s])-A(y[s],F[b][s]) for s in B]; print(f"{a} - {b}: dev {D.mean():+.3f} {(D>0).sum()}/10 p={wilcoxon(D).pvalue:.3f} | test {np.mean(t):+.3f} [{np.percentile(t,2.5):+.3f}, {np.percentile(t,97.5):+.3f}]")
