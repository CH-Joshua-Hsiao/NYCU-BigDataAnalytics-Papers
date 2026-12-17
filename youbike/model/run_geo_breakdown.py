# -*- coding: utf-8 -*-
"""Where is the +30-min model more accurate? Scenario breakdown by GEO.
Train the full-feature LightGBM (same split/params as run_compare LightGBM(all)),
then slice test-set accuracy by MRT proximity / MRT density / capacity.

Metrics per bucket:
  n, empty_rate, ROC_AUC, PR_AUC, best_F1  (stockout classification)
  occ_MAE, occ_RMSE                        (occupancy regression)
Note: PR-AUC & F1 depend on each bucket's empty_rate (base rate); ROC-AUC and
the regression errors are the fairer cross-bucket comparison.
"""
import argparse, sys, numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_curve, mean_absolute_error)
import lightgbm as lgb

TEMPORAL=["occ_lag0","occ_lag5","occ_lag10","occ_lag15","occ_lag30","occ_lag60",
          "occ_rollmean30","occ_rollstd30","occ_rollmean60","occ_rollstd60"]
CALENDAR=["tod_sin","tod_cos","dow","is_weekend"]
GEO=["BikesCapacity","PositionLat","PositionLon","mrt_distance_m","mrt_stations_500m","school_distance_m"]
WEATHER=["AirTemperature_Instantaneous","RelativeHumidity_Instantaneous","Precipitation_Accumulation"]
ALL=TEMPORAL+CALENDAR+GEO+WEATHER

def best_f1(y,s):
    p,r,_=precision_recall_curve(y,s); f1=2*p*r/(p+r+1e-12); return float(np.nanmax(f1))

def grp_metrics(g):
    y=g["emp"].values; s=g["score"].values
    out={"n":len(g),"empty_rate":round(float(y.mean()),4)}
    if y.min()!=y.max() and y.sum()>=20:
        out["ROC_AUC"]=round(roc_auc_score(y,s),4)
        out["PR_AUC"]=round(average_precision_score(y,s),4)
        out["best_F1"]=round(best_f1(y,s),4)
    else:
        out["ROC_AUC"]=out["PR_AUC"]=out["best_F1"]=np.nan
    out["occ_MAE"]=round(mean_absolute_error(g["yocc"],g["pocc"]),4)
    out["occ_RMSE"]=round(float(np.sqrt(np.mean((g["yocc"]-g["pocc"])**2))),4)
    return pd.Series(out)

def show(df,col,order=None):
    r=df.groupby(col,observed=True)[["emp","score","yocc","pocc"]].apply(grp_metrics)
    if order is not None: r=r.reindex(order)
    return r.reset_index().rename(columns={col:"bucket"}).assign(cut=col)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--table",required=True); ap.add_argument("--horizon",type=int,default=30)
    ap.add_argument("--cutoff",default="2026-11-22"); ap.add_argument("--out",default="geo_breakdown_h30.csv")
    a=ap.parse_args(); h=a.horizon
    print(f"load {a.table}",flush=True)
    df=pd.read_parquet(a.table,columns=["t",f"y_occ_{h}",f"y_empty_{h}",f"y_fwdmin_rent_{h}","occ"]+ALL)
    ycol,empcol,fmin=f"y_occ_{h}",f"y_empty_{h}",f"y_fwdmin_rent_{h}"
    df=df[df[fmin].notna() & df[ycol].notna() & df["occ_lag0"].notna()].copy()
    df[empcol]=(df[fmin]<=0).astype("int8")
    cut=pd.Timestamp(a.cutoff,tz="Asia/Taipei")
    tr,te=df[df["t"]<cut].copy(),df[df["t"]>=cut].copy()
    pos_w=(tr[empcol]==0).sum()/max(1,(tr[empcol]==1).sum())
    print(f"train {len(tr):,}  test {len(te):,}  empty {te[empcol].mean()*100:.1f}%  pos_w {pos_w:.2f}",flush=True)

    print("train classifier…",flush=True)
    clf=lgb.LGBMClassifier(n_estimators=600,learning_rate=0.05,num_leaves=127,
        subsample=0.8,colsample_bytree=0.8,scale_pos_weight=pos_w,n_jobs=-1,verbose=-1)
    clf.fit(tr[ALL],tr[empcol])
    print("train regressor…",flush=True)
    reg=lgb.LGBMRegressor(n_estimators=600,learning_rate=0.05,num_leaves=127,
        subsample=0.8,colsample_bytree=0.8,n_jobs=-1,verbose=-1)
    reg.fit(tr[ALL],tr[ycol])

    te["score"]=clf.predict_proba(te[ALL])[:,1]
    te["pocc"]=np.clip(reg.predict(te[ALL]),0,1)
    te["emp"]=te[empcol].values; te["yocc"]=te[ycol].values

    te["mrt_dist_bucket"]=pd.cut(te["mrt_distance_m"],[-1,150,400,800,1e9],
        labels=["≤150 m (at exit)","150–400 m","400–800 m",">800 m (far)"])
    te["mrt_density"]=pd.cut(te["mrt_stations_500m"],[-1,0,2,100],
        labels=["0 (none)","1–2","3+ (interchange)"])
    te["capacity_bucket"]=pd.cut(te["BikesCapacity"],[-1,19,40,1e9],
        labels=["<20 (small)","20–40 (medium)",">40 (large)"])

    allr=[]
    allr.append(show(te,"mrt_dist_bucket",["≤150 m (at exit)","150–400 m","400–800 m",">800 m (far)"]))
    allr.append(show(te,"mrt_density",["0 (none)","1–2","3+ (interchange)"]))
    allr.append(show(te,"capacity_bucket",["<20 (small)","20–40 (medium)",">40 (large)"]))
    res=pd.concat(allr,ignore_index=True)
    res.to_csv(a.out,index=False,encoding="utf-8-sig")
    print(f"\nsaved {a.out}\n")
    for cutname in ["mrt_dist_bucket","mrt_density","capacity_bucket"]:
        print(f"### by {cutname}")
        print(res[res.cut==cutname].drop(columns="cut").to_string(index=False))
        print()

if __name__=="__main__":
    main()
