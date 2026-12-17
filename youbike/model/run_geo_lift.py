# -*- coding: utf-8 -*-
"""Where does the GEO layer actually buy accuracy?
Train WITHOUT geo (temporal+calendar+weather) vs WITH geo (all), then compare
per MRT-distance bucket. Hypothesis: geo's lift is largest at the HARD, high-
turnover near-MRT stations, not the easy far ones -> resolves the paradox
'far-from-MRT is easier, yet geo is the biggest booster'."""
import argparse, sys, numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
import lightgbm as lgb

TEMPORAL=["occ_lag0","occ_lag5","occ_lag10","occ_lag15","occ_lag30","occ_lag60",
          "occ_rollmean30","occ_rollstd30","occ_rollmean60","occ_rollstd60"]
CALENDAR=["tod_sin","tod_cos","dow","is_weekend"]
GEO=["BikesCapacity","PositionLat","PositionLon","mrt_distance_m","mrt_stations_500m","school_distance_m"]
WEATHER=["AirTemperature_Instantaneous","RelativeHumidity_Instantaneous","Precipitation_Accumulation"]
NOGEO=TEMPORAL+CALENDAR+WEATHER
ALL=TEMPORAL+CALENDAR+GEO+WEATHER

def best_f1(y,s):
    p,r,_=precision_recall_curve(y,s); f1=2*p*r/(p+r+1e-12); return float(np.nanmax(f1))
def rmse(a,b): return float(np.sqrt(np.mean((a-b)**2)))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--table",required=True); ap.add_argument("--horizon",type=int,default=30)
    ap.add_argument("--cutoff",default="2026-11-22"); ap.add_argument("--out",default="geo_lift_h30.csv")
    a=ap.parse_args(); h=a.horizon
    print(f"load {a.table}",flush=True)
    df=pd.read_parquet(a.table,columns=["t",f"y_occ_{h}",f"y_empty_{h}",f"y_fwdmin_rent_{h}"]+ALL)
    ycol,empcol,fmin=f"y_occ_{h}",f"y_empty_{h}",f"y_fwdmin_rent_{h}"
    df=df[df[fmin].notna() & df[ycol].notna() & df["occ_lag0"].notna()].copy()
    df[empcol]=(df[fmin]<=0).astype("int8")
    cut=pd.Timestamp(a.cutoff,tz="Asia/Taipei")
    tr,te=df[df["t"]<cut].copy(),df[df["t"]>=cut].copy()
    pos_w=(tr[empcol]==0).sum()/max(1,(tr[empcol]==1).sum())
    print(f"train {len(tr):,}  test {len(te):,}  pos_w {pos_w:.2f}",flush=True)

    def fit_clf(feats):
        c=lgb.LGBMClassifier(n_estimators=600,learning_rate=0.05,num_leaves=127,
            subsample=0.8,colsample_bytree=0.8,scale_pos_weight=pos_w,n_jobs=-1,verbose=-1)
        c.fit(tr[feats],tr[empcol]); return c.predict_proba(te[feats])[:,1]
    def fit_reg(feats):
        r=lgb.LGBMRegressor(n_estimators=600,learning_rate=0.05,num_leaves=127,
            subsample=0.8,colsample_bytree=0.8,n_jobs=-1,verbose=-1)
        r.fit(tr[feats],tr[ycol]); return np.clip(r.predict(te[feats]),0,1)

    print("clf  no-geo…",flush=True); te["s_ng"]=fit_clf(NOGEO)
    print("clf  full…",flush=True);   te["s_full"]=fit_clf(ALL)
    print("reg  no-geo…",flush=True); te["p_ng"]=fit_reg(NOGEO)
    print("reg  full…",flush=True);   te["p_full"]=fit_reg(ALL)
    te["emp"]=te[empcol].values; te["yocc"]=te[ycol].values

    te["bucket"]=pd.cut(te["mrt_distance_m"],[-1,150,400,800,1e9],
        labels=["≤150 m (at exit)","150–400 m","400–800 m",">800 m (far)"])

    rows=[]
    def metrics(g,tag):
        y=g["emp"].values
        roc_ng=roc_auc_score(y,g["s_ng"]); roc_fu=roc_auc_score(y,g["s_full"])
        pr_ng=average_precision_score(y,g["s_ng"]); pr_fu=average_precision_score(y,g["s_full"])
        rm_ng=rmse(g["yocc"],g["p_ng"]); rm_fu=rmse(g["yocc"],g["p_full"])
        return {"group":tag,"n":len(g),"empty_rate":round(float(y.mean()),4),
                "ROC_nogeo":round(roc_ng,4),"ROC_full":round(roc_fu,4),"dROC":round(roc_fu-roc_ng,4),
                "PR_nogeo":round(pr_ng,4),"PR_full":round(pr_fu,4),"dPR":round(pr_fu-pr_ng,4),
                "RMSE_nogeo":round(rm_ng,4),"RMSE_full":round(rm_fu,4),
                "RMSE_cut%":round((rm_ng-rm_fu)/rm_ng*100,1)}
    rows.append(metrics(te,"ALL"))
    for b in ["≤150 m (at exit)","150–400 m","400–800 m",">800 m (far)"]:
        g=te[te["bucket"]==b]
        if len(g): rows.append(metrics(g,b))
    res=pd.DataFrame(rows)
    res.to_csv(a.out,index=False,encoding="utf-8-sig")
    print("\n"+res.to_string(index=False))
    print(f"\nsaved {a.out}")

if __name__=="__main__":
    main()
