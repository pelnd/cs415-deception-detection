import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.5,"axes.edgecolor":"#9A9893","xtick.color":"#52514E","ytick.color":"#52514E","pdf.fonttype":42,"xtick.major.width":.5,"ytick.major.width":0})
T=pd.read_csv("players.csv"); T=T[T.msgs>0]; f,a=plt.subplots(figsize=(3.8,1.4))
for w,c,m,n,z in ((False,"#B9B7B1","o","other players",2),(True,"#2A78D6","D","leader at the end of the game",3)): x=T[T.win==w]; a.scatter(x.sc,x.rate,s=17,color=c,marker=m,edgecolor="white",linewidth=.6,label=n,zorder=z,clip_on=False)
a.set_xlim(-.4,20); a.set_xticks([0,5,10,15,20]); a.set_ylim(0,27); a.set_yticks([0,10,20]); a.grid(axis="y",lw=.4,color="#E6E5E1"); a.set_axisbelow(True); a.set_xlabel("supply centres at the end of the game (0 = eliminated)",color="#52514E",labelpad=2); a.set_ylabel("lies (%)",color="#52514E"); a.legend(frameon=False,fontsize=6.6,loc="lower left",bbox_to_anchor=(0,.98),ncol=2,columnspacing=1.2,borderpad=0,handletextpad=.2,labelcolor="#52514E")
f.savefig("players.pdf",bbox_inches="tight",pad_inches=.01)
