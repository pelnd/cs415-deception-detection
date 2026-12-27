import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.5,"axes.edgecolor":"#9A9893","xtick.color":"#52514E","ytick.color":"#1b1b1a","pdf.fonttype":42,"xtick.major.width":.5,"ytick.major.width":0})
B,O,G,I="#2A78D6","#EB6834","#B9B7B1","#52514E"
fig,(a,b)=plt.subplots(2,1,figsize=(3.45,3.0),gridspec_kw=dict(height_ratios=[1.28,1],hspace=.62))
R=[("length + power (no LLM)",.563,G),("length + power + timing (no LLM)",.601,G),("message",.582,B),("message + timing features",.634,O),("message + another pair's chat",.633,O),("message + real chat",.646,B),("message + real chat + timing",.647,B)]
for i,(n,v,c) in enumerate(R[::-1]): a.barh(i,v-.5,left=.5,height=.66,color=c); a.text(v+.002,i,f"{v:.3f}",va="center",color=I,fontsize=6.6)
a.set_yticks(range(len(R)),[r[0] for r in R[::-1]]); a.set_xlim(.5,.67); a.set_xticks([.5,.55,.6,.65]); a.set_xlabel("mean AUC over the 10 held-out games (0.5 = chance)",color=I,labelpad=2); a.set_title("(a) What Qwen3-4B reads",loc="left",fontsize=7.4,fontweight="bold",pad=3)
d=pd.read_csv("out/features_llm.csv",keep_default_na=False).sort_values(["conv_id","pos"]); d["n"]=d.groupby("conv_id").cumcount(); E=[-1,9,24,49,99,199,9999]; L=["0–9","10–24","25–49","50–99","100–199","200+"]; d["bin"]=pd.cut(d.n,E,labels=L)
for m,c,n,dy in ((d.split=="test","#9A9893","2 test games",0),(d.split!="test","#1b1b1a","10 development games",0)):
    r=100*d[m].groupby("bin",observed=True).lie.mean(); print(n,r.round(1).to_dict(),d[m].groupby("bin",observed=True).size().to_dict()); b.plot(range(6),r.values,color=c,lw=1.5,ls="--" if c=="#9A9893" else "-",marker="o",ms=4,mec="white",mew=.7,clip_on=False); b.text(3.08 if c=="#9A9893" else -.05,10.9 if c=="#9A9893" else 1.7,n,color=I,fontsize=6.8)
b.set_xticks(range(6),L); b.set_ylim(0,14); b.set_yticks([0,5,10]); b.grid(axis="y",lw=.4,color="#E6E5E1"); b.set_axisbelow(True); b.set_ylabel("lies (%)",color=I); b.set_xlabel("earlier messages between the two players",color=I,labelpad=2); b.set_title("(b) When players lie",loc="left",fontsize=7.4,fontweight="bold",pad=3)
fig.savefig("history.pdf",bbox_inches="tight",pad_inches=.01); pass
