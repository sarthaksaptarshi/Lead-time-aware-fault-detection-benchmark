#!/usr/bin/env python3
import sys, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT, FIG = sys.argv[1], sys.argv[2]
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],
 "font.size":8,"axes.labelsize":8,"legend.fontsize":7,"xtick.labelsize":7,"ytick.labelsize":7,
 "axes.linewidth":0.6,"lines.linewidth":1.2,"figure.dpi":300,"savefig.dpi":300,
 "legend.frameon":False,"axes.grid":True,"grid.alpha":0.3,"grid.linewidth":0.4})
C={"PCA-recon":"#0072B2","Grad-boosting":"#D55E00","Matrix-profile":"#009E73","EWMA":"#CC79A7"}
MK={"PCA-recon":"o","Grad-boosting":"s","Matrix-profile":"^","EWMA":"D"}
DETS=list(C.keys())
S=json.load(open(f"{OUT}/summary2.json")); cost=S["cost"]; tab={r["det"]:r for r in S["table"]}

# Fig 2: EEW vs FA/day
fig,ax=plt.subplots(figsize=(3.4,2.7))
for d in DETS:
    df=pd.read_csv(f"{OUT}/sweep2_{d}.csv").sort_values("fa_per_day")
    df=df[df.fa_per_day>0]
    ax.plot(df.fa_per_day,df.ew,color=C[d],marker=MK[d],ms=3,mfc="white",mew=0.8,
            label=f"{d} ({cost[d]['total_us']:.1f} µs/obs)")
ax.set_xscale("log"); ax.set_xlabel("False alarms per normal-day (log scale)")
ax.set_ylabel("Expected early warning (min / fault)")
ax.axvspan(1e-3,1,color="#999999",alpha=0.10)
ax.text(0.02,ax.get_ylim()[1]*0.4,"budget\n1/day or less",fontsize=6,color="#555555")
ax.legend(loc="upper left",handlelength=1.6)
fig.tight_layout(pad=0.3); fig.savefig(f"{FIG}/fig_tradeoff2.pdf",bbox_inches="tight"); plt.close(fig)

# Fig 3: efficiency frontier EEW@1 vs cost, annotate CNE
fig,ax=plt.subplots(figsize=(3.4,2.6))
off={"EWMA":(8,6),"PCA-recon":(10,-16),"Grad-boosting":(-4,-20),"Matrix-profile":(-6,10)}
for d in DETS:
    x=cost[d]["total_us"]; y=tab[d]["eew"]; s=30+600*tab[d]["detect"]/100
    ax.scatter(x,y,s=s,color=C[d],marker=MK[d],alpha=0.85,edgecolor="k",linewidth=0.5)
    ax.annotate(f"{d}\nCNE={tab[d]['cne']:.1f}",(x,y),textcoords="offset points",
                xytext=off[d],fontsize=6.3)
ax.set_xscale("log"); ax.set_xlabel("Total inference cost (us / obs, log scale)")
ax.set_ylabel("Early warning within 1/day budget (min/fault)")
ax.set_title("Marker area scales with detection rate;  CNE = early warning / cost",fontsize=6.3,color="#555555",pad=8)
ax.set_xlim(0.18,110); ax.set_ylim(2.5,6.6)
fig.tight_layout(pad=0.3); fig.savefig(f"{FIG}/fig_efficiency2.pdf",bbox_inches="tight"); plt.close(fig)

# Fig 4: sensitivity CNE vs W at B=1 (+ mark B=0.1 flip)
fig,ax=plt.subplots(figsize=(3.4,2.5))
sens=S["sensitivity"]
Ws=sorted(set(s["W"] for s in sens))
for d in DETS:
    ys=[next(s for s in sens if s["W"]==W and s["B"]==1.0)["cne"][d] for W in Ws]
    ax.plot(Ws,ys,color=C[d],marker=MK[d],ms=4,mfc="white",mew=0.8,label=d)
ax.set_yscale("log"); ax.set_xlabel("Early-warning window $W$ (min), budget $B=1$/day")
ax.set_ylabel("Cost-normalized earliness (log)")
ax.set_xticks(Ws); ax.legend(loc="center right",handlelength=1.6,fontsize=6.2)
fig.tight_layout(pad=0.3); fig.savefig(f"{FIG}/fig_sensitivity.pdf",bbox_inches="tight"); plt.close(fig)
print("figs done:",sorted(os.listdir(FIG)))
