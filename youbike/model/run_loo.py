# -*- coding: utf-8 -*-
"""Leave-one-out (LOO) feature-layer ablation, order-independent.
Full model = all 4 layers; drop each layer in turn and measure the loss.
Mirrors run_compare.py's split / filter / params (400 trees, as in its
cumulative ablation) so numbers line up with the cumulative table."""
import argparse, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
import lightgbm as lgb

TEMPORAL=["occ_lag0","occ_lag5","occ_lag10","occ_lag15","occ_lag30","occ_lag60",
          "occ_rollmean30","occ_rollstd30","occ_rollmean60","occ_rollstd60"]
CALENDAR=["tod_sin","tod_cos","dow","is_weekend"]
GEO=["BikesCapacity","PositionLat","PositionLon","mrt_distance_m","mrt_stations_500m","school_distance_m"]
WEATHER=["AirTemperature_Instantaneous","RelativeHumidity_Instantaneous","Precipitation_Accumulation"]
LAYERS=[("temporal",TEMPORAL),("calendar",CALENDAR),("geo",GEO),("weather",WEATHER)]
ALL=TEMPORAL+CALENDAR+GEO+WEATHER

def best_f1(y,s):
    p,r,thr=precision_recall_curve(y,s); f1=2*p*r/(p+r+1e-12)
    return float(np.nanmax(f1))

def fit_eval(tr,te,feats,emptycol,pos_w):
    c=lgb.LGBMClassifier(n_estimators=400,learning_rate=0.05,num_leaves=127,
        scale_pos_weight=pos_w,subsample=0.8,colsample_bytree=0.8,n_jobs=-1,verbose=-1)
    c.fit(tr[feats],tr[emptycol])
    s=c.predict_proba(te[feats])[:,1]
    return (round(roc_auc_score(te[emptycol],s),4),
            round(average_precision_score(te[emptycol],s),4),
            round(best_f1(te[emptycol].values,s),4))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--table",required=True)
    ap.add_argument("--horizon",type=int,default=30)
    ap.add_argument("--cutoff",default="2026-11-22")
    ap.add_argument("--out",default="loo_ablation_h30.csv")
    a=ap.parse_args(); h=a.horizon
    print(f"load {a.table}",flush=True)
    df=pd.read_parquet(a.table,columns=["t","StationUID",f"y_occ_{h}",f"y_empty_{h}",
        f"y_fwdmin_rent_{h}"]+ALL)
    ycol,emptycol,fmincol=f"y_occ_{h}",f"y_empty_{h}",f"y_fwdmin_rent_{h}"
    df=df[df[fmincol].notna() & df[ycol].notna() & df["occ_lag0"].notna()].copy()
    df[emptycol]=(df[fmincol]<=0).astype("int8")
    cutoff=pd.Timestamp(a.cutoff,tz="Asia/Taipei")
    tr,te=df[df["t"]<cutoff],df[df["t"]>=cutoff]
    pos_w=(tr[emptycol]==0).sum()/max(1,(tr[emptycol]==1).sum())
    print(f"train {len(tr):,}  test {len(te):,}  empty-rate {te[emptycol].mean()*100:.1f}%  pos_w {pos_w:.2f}\n",flush=True)

    rows=[]
    roc,pr,f1=fit_eval(tr,te,ALL,emptycol,pos_w)
    print(f"FULL (all {len(ALL)} feats):  ROC {roc}  PR-AUC {pr}  F1 {f1}",flush=True)
    rows.append({"variant":"FULL (all layers)","removed":"-","n_feat":len(ALL),
                 "ROC_AUC":roc,"PR_AUC":pr,"best_F1":f1,"dPR":0.0,"dF1":0.0})
    full_pr,full_f1=pr,f1
    for name,grp in LAYERS:
        feats=[f for f in ALL if f not in grp]
        r2,p2,f2=fit_eval(tr,te,feats,emptycol,pos_w)
        dpr=round(full_pr-p2,4); df1=round(full_f1-f2,4)
        print(f"  - {name:9s} removed ({len(feats)} feats):  ROC {r2}  PR-AUC {p2}  F1 {f2}   "
              f"drop PR {dpr:+.4f}  F1 {df1:+.4f}",flush=True)
        rows.append({"variant":f"- {name}","removed":name,"n_feat":len(feats),
                     "ROC_AUC":r2,"PR_AUC":p2,"best_F1":f2,"dPR":dpr,"dF1":df1})
    out=pd.DataFrame(rows)
    out.to_csv(a.out,index=False)
    print("\n"+out.to_string(index=False))
    print(f"\nsaved {a.out}")

if __name__=="__main__":
    main()
