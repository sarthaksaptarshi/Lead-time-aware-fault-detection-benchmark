#!/usr/bin/env python3
"""Revised SMD pilot addressing reviewer M2-M5.

M2: all four detectors share an identical k-PC subspace front-end; PCA projection
    cost is measured separately and added to each detector's inference cost.
M3: point F1, point-adjusted F1 (Su et al. protocol), and PR-AUC per detector.
M4: AULFA reported; sensitivity of the CNE ranking over W and B.
M5: bootstrap 95% CIs across the 28 entities for EEW@1, detection rate, CNE1.

Run: python3 -I scripts/pilot2.py <SMD_DIR> <OUT_DIR>
"""
import sys, os, time, json
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score

SMD, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))  # NumPy >=2.0 vs <2.0

MACHINES = ["1-1","1-2","1-3","1-4","1-5","1-6","1-7","1-8",
            "2-1","2-2","2-3","2-4","2-5","2-6","2-7","2-8","2-9",
            "3-1","3-2","3-3","3-4","3-5","3-6","3-7","3-8","3-9","3-10","3-11"]
K = 10            # shared PC-subspace dimensionality (identical for all detectors)
SAMPLE_MIN = 1
LAG = 10          # GB lag window
M = 20            # MP subsequence length
REF_CAP = 1500    # MP normal-reference windows
MP_STRIDE = 2     # MP query stride (cost control)
ALPHA = 0.1       # EWMA smoothing
W_LIST = [30, 60, 120, 240]
B_LIST = [0.1, 1.0, 5.0]
W_PRIMARY, B_PRIMARY = 120, 1.0
DETS = ["PCA-recon","Grad-boosting","Matrix-profile","EWMA"]

def load(m):
    tr=np.loadtxt(f"{SMD}/train/machine-{m}.txt",delimiter=",")
    te=np.loadtxt(f"{SMD}/test/machine-{m}.txt",delimiter=",")
    lab=np.loadtxt(f"{SMD}/test_label/machine-{m}.txt",delimiter=",").astype(int)
    mu=tr.mean(0); sd=tr.std(0); sd[sd==0]=1.0
    return (tr-mu)/sd, (te-mu)/sd, lab

def events_from_labels(lab):
    ev=[]; i=0; n=len(lab)
    while i<n:
        if lab[i]==1:
            j=i
            while j+1<n and lab[j+1]==1: j+=1
            ev.append((i,j)); i=j+1
        else: i+=1
    return ev

def znorm_windows(x,m,idx):
    W=np.stack([x[i:i+m].ravel() for i in idx])  # flatten k*m
    # per-window z-norm across the whole flattened vector
    mu=W.mean(1,keepdims=True); sd=W.std(1,keepdims=True); sd[sd==0]=1
    return (W-mu)/sd

def score_machine(trs, tes):
    """Return dict det->score(len n), plus projection cost and per-head infer cost (us/obs)."""
    n=len(tes)
    # shared front-end: PCA to K comps (fit on normal train)
    pca=PCA(n_components=K).fit(trs)
    t0=time.perf_counter(); Ztr=pca.transform(trs); _=pca.transform(tes); proj_us=(time.perf_counter()-t0)/(len(trs)+n)*1e6
    Zte=pca.transform(tes)
    out={}; cost={}
    # PCA-recon head: residual energy outside K-subspace
    t0=time.perf_counter(); rec=pca.inverse_transform(Zte); err=((tes-rec)**2).mean(1); cost["PCA-recon"]=(time.perf_counter()-t0)/n*1e6
    out["PCA-recon"]=err
    # EWMA head: mean |z| of per-PC EWMA standardized deviation (vectorized, C-level IIR filter)
    from scipy.signal import lfilter
    muP=Ztr.mean(0); varP=Ztr.var(0)+1e-9
    t0=time.perf_counter()
    zi=((1-ALPHA)*muP)[None,:]                       # state so y_0 = a*x_0 + (1-a)*muP
    mrun,_=lfilter([ALPHA],[1,-(1-ALPHA)],Zte,axis=0,zi=zi)
    mprev=np.vstack([muP[None,:],mrun[:-1]])         # mean available before step t
    sc=np.mean(np.abs(Zte-mprev)/np.sqrt(varP),axis=1)
    cost["EWMA"]=(time.perf_counter()-t0)/n*1e6
    out["EWMA"]=sc
    # GB head: multi-output next-step prediction of K-PC vector from lagged K-PC window
    def lagmat(Z):
        X=np.stack([Z[i:i+LAG].ravel() for i in range(len(Z)-LAG)]); y=Z[LAG:]; return X,y
    Xtr,ytr=lagmat(Ztr)
    base=HistGradientBoostingRegressor(max_depth=3,max_iter=60,learning_rate=0.12,random_state=0)
    gb=MultiOutputRegressor(base).fit(Xtr,ytr)
    Xte=np.stack([Zte[i:i+LAG].ravel() for i in range(n-LAG)])
    t0=time.perf_counter(); pred=gb.predict(Xte); cost["Grad-boosting"]=(time.perf_counter()-t0)/len(Xte)*1e6
    res=np.sqrt(((Zte[LAG:]-pred)**2).sum(1))
    gsc=np.full(n,res.min()); gsc[LAG:]=res; out["Grad-boosting"]=gsc
    # MP head: multivariate NN discord on flattened K-PC subsequences
    ref_idx=np.arange(0,len(Ztr)-M)
    if len(ref_idx)>REF_CAP: ref_idx=rng.choice(ref_idx,REF_CAP,replace=False)
    Wref=znorm_windows(Ztr,M,ref_idx)
    nn=NearestNeighbors(n_neighbors=1).fit(Wref)
    q_idx=np.arange(0,n-M,MP_STRIDE)
    Wq=znorm_windows(Zte,M,q_idx)
    t0=time.perf_counter(); d,_=nn.kneighbors(Wq); mp_us=(time.perf_counter()-t0)/len(Wq)*1e6
    d=d[:,0]; msc=np.full(n,d.min())
    for j,qi in enumerate(q_idx): msc[qi+M-1]=d[j]
    # forward-fill between strided queries
    last=d.min()
    for i in range(n):
        if msc[i]!=last and msc[i]>d.min(): last=msc[i]
        else: msc[i]=last
    out["Matrix-profile"]=msc; cost["Matrix-profile"]=mp_us
    return out, proj_us, cost

def eval_threshold(score, events, n, thr, W):
    prot=np.zeros(n,bool)
    for (a,b) in events: prot[max(0,a-W):b+1]=True
    fire=score>=thr
    fa=0; i=0
    while i<n:
        if fire[i] and not prot[i]:
            while i+1<n and fire[i+1] and not prot[i+1]: i+=1
            fa+=1
        i+=1
    normal_min=int((~prot).sum())
    res=[]
    for (a,b) in events:
        lo=max(0,a-W); reg=np.where(fire[lo:b+1])[0]
        if len(reg)==0: res.append((False,0.0,False))
        else:
            ta=lo+reg[0]; lead=(a-ta)*SAMPLE_MIN
            res.append((True,max(lead,0.0),lead>0))
    return res, fa, normal_min

def point_f1(score, lab, adjust=False, grid=60):
    thrs=np.percentile(score,np.linspace(80,99.9,grid))
    best=0.0
    for thr in thrs:
        pred=(score>=thr).astype(int)
        if adjust:
            pred=pred.copy(); i=0; n=len(lab)
            # point-adjust: if any point in a GT segment is predicted, whole segment=1
            for (a,b) in events_from_labels(lab):
                if pred[a:b+1].any(): pred[a:b+1]=1
        tp=int(((pred==1)&(lab==1)).sum()); fp=int(((pred==1)&(lab==0)).sum()); fn=int(((pred==0)&(lab==1)).sum())
        if tp==0: continue
        p=tp/(tp+fp); r=tp/(tp+fn); f=2*p*r/(p+r)
        best=max(best,f)
    return best

def main():
    data={}; proj=[]; headcost={d:[] for d in DETS}; meta=[]
    for mc in MACHINES:
        trs,tes,lab=load(mc); ev=events_from_labels(lab)
        sc,pj,ck=score_machine(trs,tes)
        data[mc]=dict(scores=sc,lab=lab,events=ev,n=len(tes))
        proj.append(pj)
        for d in DETS: headcost[d].append(ck[d])
        meta.append((mc,len(tes),len(ev),int(lab.sum())))
        print("scored",mc,"events",len(ev),flush=True)
    proj_us=float(np.mean(proj))
    cost={d:dict(head_us=float(np.mean(headcost[d])),
                 total_us=float(np.mean(headcost[d]))+proj_us) for d in DETS}
    for d in DETS: cost[d]["throughput_kpts"]=1000.0/cost[d]["total_us"]
    cost["_projection_us"]=proj_us

    # ---- F1 / PA-F1 / PR-AUC (per entity, averaged) ----
    acc={d:dict(f1=[],paf1=[],prauc=[]) for d in DETS}
    global events_from_labels_cache
    for mc in MACHINES:
        lab=data[mc]["lab"]
        for d in DETS:
            s=data[mc]["scores"][d]
            acc[d]["f1"].append(point_f1(s,lab,adjust=False))
            acc[d]["paf1"].append(point_f1(s,lab,adjust=True))
            acc[d]["prauc"].append(average_precision_score(lab,s) if lab.sum()>0 else np.nan)
    accsum={d:dict(f1=float(np.nanmean(acc[d]["f1"])),
                   paf1=float(np.nanmean(acc[d]["paf1"])),
                   prauc=float(np.nanmean(acc[d]["prauc"]))) for d in DETS}

    # ---- primary sweep (W=120) + operating point (B=1) + AULFA ----
    pcts=np.concatenate([np.linspace(90,99,19),np.linspace(99.1,99.95,10)])
    def sweep_at_W(W):
        sw={}
        for d in DETS:
            rows=[]
            for p in pcts:
                lead=[]; det=0; early=0; nev=0; fa=0; nmin=0
                for mc in MACHINES:
                    s=data[mc]["scores"][d]; thr=np.percentile(s,p)
                    res,f,nm=eval_threshold(s,data[mc]["events"],data[mc]["n"],thr,W)
                    fa+=f; nmin+=nm
                    for (dt,ld,er) in res:
                        nev+=1
                        if dt: det+=1
                        if er: early+=1; lead.append(ld)
                fa_day=fa/(nmin/1440.0)
                rows.append(dict(pct=float(p),fa_per_day=fa_day,detect_rate=det/nev,
                                 early_rate=early/nev,mean_lead=float(np.mean(lead)) if lead else 0.0,
                                 ew=(early/nev)*(float(np.mean(lead)) if lead else 0.0)))
            sw[d]=rows
        return sw

    def oppoint(sw,d,B):
        import numpy as _np
        rows=sw[d]; feas=[r for r in rows if r["fa_per_day"]<=B]
        pool=feas if feas else rows
        best=max(pool,key=lambda r:r["ew"])
        # AULFA over admissible region
        adm=sorted([r for r in rows if r["fa_per_day"]<=B],key=lambda r:r["fa_per_day"])
        if len(adm)>=2:
            xs=_np.array([r["fa_per_day"] for r in adm]); ys=_np.array([r["ew"] for r in adm])
            aulfa=float(_trapz(ys,xs)/(xs.max()-xs.min()+1e-9))
        else:
            aulfa=best["ew"]
        return best, aulfa

    sw120=sweep_at_W(W_PRIMARY)
    import csv
    for d in DETS:
        with open(f"{OUT}/sweep2_{d}.csv","w",newline="") as fcsv:
            w=csv.DictWriter(fcsv,fieldnames=list(sw120[d][0].keys())); w.writeheader(); w.writerows(sw120[d])
    table=[]
    for d in DETS:
        best,aulfa=oppoint(sw120,d,B_PRIMARY)
        c=cost[d]["total_us"]; eew=best["ew"]
        table.append(dict(det=d,mean_lead=round(best["mean_lead"],1),detect=round(100*best["detect_rate"],1),
                          early=round(100*best["early_rate"],1),fa=round(best["fa_per_day"],3),
                          eew=round(eew,2),aulfa=round(aulfa,2),
                          head_us=round(cost[d]["head_us"],2),total_us=round(c,2),
                          cne=round(eew/c,2),kpts=int(round(cost[d]["throughput_kpts"])),
                          f1=round(accsum[d]["f1"],3),paf1=round(accsum[d]["paf1"],3),prauc=round(accsum[d]["prauc"],3)))

    # ---- bootstrap CIs across entities (W=120,B=1) ----
    # per-entity contributions at each detector's budget-threshold (threshold fixed on full data)
    thr_fixed={}
    for d in DETS:
        best,_=oppoint(sw120,d,B_PRIMARY); thr_fixed[d]=best["pct"]
    per_entity={d:[] for d in DETS}
    for mc in MACHINES:
        for d in DETS:
            s=data[mc]["scores"][d]; thr=np.percentile(s,thr_fixed[d])
            res,fa,nm=eval_threshold(s,data[mc]["events"],data[mc]["n"],thr,W_PRIMARY)
            nev=len(res); det=sum(1 for r in res if r[0]); early=sum(1 for r in res if r[2])
            sumlead=sum(r[1] for r in res if r[2])
            per_entity[d].append(dict(nev=nev,det=det,early=early,sumlead=sumlead,fa=fa,nmin=nm))
    boot={d:{} for d in DETS}
    NB=1000; idxs=np.arange(len(MACHINES))
    for d in DETS:
        pe=per_entity[d]; eews=[]; drs=[]; cnes=[]
        for _ in range(NB):
            bi=rng.choice(idxs,len(idxs),replace=True)
            nev=sum(pe[i]["nev"] for i in bi); det=sum(pe[i]["det"] for i in bi)
            early=sum(pe[i]["early"] for i in bi); sumlead=sum(pe[i]["sumlead"] for i in bi)
            eew=sumlead/nev if nev else 0
            eews.append(eew); drs.append(det/nev if nev else 0); cnes.append(eew/cost[d]["total_us"])
        boot[d]=dict(eew_ci=[round(np.percentile(eews,2.5),2),round(np.percentile(eews,97.5),2)],
                     detect_ci=[round(100*np.percentile(drs,2.5),1),round(100*np.percentile(drs,97.5),1)],
                     cne_ci=[round(np.percentile(cnes,2.5),2),round(np.percentile(cnes,97.5),2)])

    # ---- sensitivity: CNE ranking over W and B ----
    sens=[]
    for W in W_LIST:
        swW=sweep_at_W(W)
        for B in B_LIST:
            r={}
            for d in DETS:
                best,_=oppoint(swW,d,B); r[d]=round(best["ew"]/cost[d]["total_us"],2)
            order=sorted(DETS,key=lambda d:r[d],reverse=True)
            sens.append(dict(W=W,B=B,cne=r,rank=order))

    json.dump(dict(meta=meta,cost=cost,table=table,accuracy=accsum,bootstrap=boot,
                   sensitivity=sens,params=dict(K=K,LAG=LAG,M=M,REF_CAP=REF_CAP,MP_STRIDE=MP_STRIDE,
                   ALPHA=ALPHA,W_primary=W_PRIMARY,B_primary=B_PRIMARY)),
              open(f"{OUT}/summary2.json","w"),indent=2)
    print("\n=== TABLE ==="); print(json.dumps(table,indent=2))
    print("=== ACC ==="); print(json.dumps(accsum,indent=2))
    print("=== BOOT ==="); print(json.dumps(boot,indent=2))
    print("=== SENS ===");
    for s in sens: print("W=%d B=%.1f rank=%s cne=%s"%(s["W"],s["B"],s["rank"],s["cne"]))
    print("proj_us=%.3f"%proj_us)

if __name__=="__main__":
    main()
