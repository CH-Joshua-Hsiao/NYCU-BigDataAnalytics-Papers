"""
Compare forecasting methods on the YouBike modeling table, strict time split.

Task (headline, horizon configurable, default +30 min):
  - regression : occupancy ratio at t+h           -> MAE, RMSE
  - classify   : will the station be EMPTY (rent<=0) within (t, t+h]  (the
                 practical 調車 / stockout trigger)  -> ROC-AUC, PR-AUC, best-F1

Methods (tiered):
  1 persistence      y_hat = occ_now ; empty score = 1-occ_now
  2 seasonal mean    mean over train of (station, dow, tod-bin)
  3 linear           Ridge (reg) / LogisticRegression (clf)
  4 LightGBM         gradient-boosted trees  (+ feature-layer ablation)

Split: train t < --cutoff, test t >= --cutoff (no shuffle).
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_absolute_error, roc_auc_score,
                             average_precision_score, precision_recall_curve)
import lightgbm as lgb

TEMPORAL = ["occ_lag0", "occ_lag5", "occ_lag10", "occ_lag15", "occ_lag30",
            "occ_lag60", "occ_rollmean30", "occ_rollstd30", "occ_rollmean60",
            "occ_rollstd60"]
CALENDAR = ["tod_sin", "tod_cos", "dow", "is_weekend"]
GEO = ["BikesCapacity", "PositionLat", "PositionLon", "mrt_distance_m",
       "mrt_stations_500m", "school_distance_m"]
WEATHER = ["AirTemperature_Instantaneous", "RelativeHumidity_Instantaneous",
           "Precipitation_Accumulation"]
ALL_FEATS = TEMPORAL + CALENDAR + GEO + WEATHER


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def best_f1(y, score):
    p, r, thr = precision_recall_curve(y, score)
    f1 = 2 * p * r / (p + r + 1e-12)
    i = int(np.nanargmax(f1))
    return float(f1[i]), float(thr[min(i, len(thr) - 1)])


def eval_reg(name, yt, yp, rows):
    rows.append({"method": name, "MAE": round(mean_absolute_error(yt, yp), 4),
                 "RMSE": round(rmse(yt, yp), 4)})


def eval_clf(name, yt, score, rows):
    rows.append({"method": name,
                 "ROC_AUC": round(roc_auc_score(yt, score), 4),
                 "PR_AUC": round(average_precision_score(yt, score), 4),
                 "best_F1": round(best_f1(yt, score)[0], 4),
                 "pos_rate": round(float(yt.mean()), 4)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--cutoff", default="2026-11-22")
    ap.add_argument("--lin-sample", type=int, default=2_000_000)
    args = ap.parse_args()
    h = args.horizon

    print(f"load {args.table}")
    df = pd.read_parquet(args.table)
    ycol, emptycol, fmincol = f"y_occ_{h}", f"y_empty_{h}", f"y_fwdmin_rent_{h}"
    # valid rows: known forward window + known target + known current occ
    df = df[df[fmincol].notna() & df[ycol].notna() & df["occ_lag0"].notna()].copy()
    df[emptycol] = (df[fmincol] <= 0).astype("int8")

    cutoff = pd.Timestamp(args.cutoff, tz="Asia/Taipei")
    tr, te = df[df["t"] < cutoff], df[df["t"] >= cutoff]
    print(f"train {len(tr):,}  test {len(te):,}  (cutoff {args.cutoff}, horizon +{h}m)")
    print(f"test empty-rate {te[emptycol].mean()*100:.1f}%\n")

    reg_rows, clf_rows = [], []

    # ---- 1 persistence ----
    eval_reg("1 persistence", te[ycol].values, te["occ_lag0"].values, reg_rows)
    eval_clf("1 persistence", te[emptycol], (1 - te["occ_lag0"]).values, clf_rows)

    # ---- 2 seasonal mean (station, dow, tod-bin of 30 min) ----
    tod_bin = (df["tod_sin"].notna()).astype(int)  # placeholder to keep index
    df["todbin"] = (pd.to_datetime(df["t"]).dt.hour * 2 +
                    (pd.to_datetime(df["t"]).dt.minute >= 30).astype(int)).astype("int16")
    tr2, te2 = df[df["t"] < cutoff], df[df["t"] >= cutoff]
    key = ["StationUID", "dow", "todbin"]
    occ_map = tr2.groupby(key, observed=True)["occ"].mean()
    emp_map = tr2.groupby(key, observed=True)[emptycol].mean()
    glob_occ, glob_emp = tr2["occ"].mean(), tr2[emptycol].mean()
    te_occ = te2.set_index(key).index.map(occ_map).to_numpy(dtype="float64")
    te_emp = te2.set_index(key).index.map(emp_map).to_numpy(dtype="float64")
    te_occ = np.where(np.isnan(te_occ), glob_occ, te_occ)
    te_emp = np.where(np.isnan(te_emp), glob_emp, te_emp)
    eval_reg("2 seasonal-mean", te2[ycol].values, te_occ, reg_rows)
    eval_clf("2 seasonal-mean", te2[emptycol], te_emp, clf_rows)

    # ---- 3 linear (subsample train for speed) ----
    feats = ALL_FEATS
    med = tr[feats].median(numeric_only=True)
    Xtr = tr[feats].fillna(med)
    Xte = te[feats].fillna(med)
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    ridge = Ridge(alpha=1.0).fit(Xtr_s, tr[ycol].values)
    eval_reg("3 linear(ridge/logit)", te[ycol].values,
             np.clip(ridge.predict(Xte_s), 0, 1), reg_rows)
    n = min(args.lin_sample, len(tr))
    idx = np.random.RandomState(0).choice(len(tr), n, replace=False)
    logit = LogisticRegression(max_iter=200, class_weight="balanced", n_jobs=-1)
    logit.fit(Xtr_s[idx], tr[emptycol].values[idx])
    eval_clf("3 linear(ridge/logit)", te[emptycol],
             logit.predict_proba(Xte_s)[:, 1], clf_rows)

    # ---- 4 LightGBM full ----
    reg = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=127,
                            subsample=0.8, colsample_bytree=0.8, n_jobs=-1)
    reg.fit(tr[feats], tr[ycol])
    eval_reg("4 LightGBM(all)", te[ycol].values,
             np.clip(reg.predict(te[feats]), 0, 1), reg_rows)
    pos_w = (tr[emptycol] == 0).sum() / max(1, (tr[emptycol] == 1).sum())
    clf = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=127,
                             subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=pos_w, n_jobs=-1)
    clf.fit(tr[feats], tr[emptycol])
    eval_clf("4 LightGBM(all)", te[emptycol],
             clf.predict_proba(te[feats])[:, 1], clf_rows)

    # ---- ablation: cumulative feature layers on LightGBM classifier ----
    print("=== LightGBM ablation (empty classification, add layers) ===")
    abl_rows = []
    cumulative, groups = [], [("temporal", TEMPORAL), ("+calendar", CALENDAR),
                              ("+geo", GEO), ("+weather", WEATHER)]
    for label, grp in groups:
        cumulative = cumulative + grp
        c = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=127,
                               scale_pos_weight=pos_w, subsample=0.8,
                               colsample_bytree=0.8, n_jobs=-1)
        c.fit(tr[cumulative], tr[emptycol])
        s = c.predict_proba(te[cumulative])[:, 1]
        abl_rows.append({"layers": label, "n_feat": len(cumulative),
                         "ROC_AUC": round(roc_auc_score(te[emptycol], s), 4),
                         "PR_AUC": round(average_precision_score(te[emptycol], s), 4),
                         "best_F1": round(best_f1(te[emptycol].values, s)[0], 4)})

    # ---- reports ----
    print("\n### Regression: occupancy ratio at +%dm (lower=better)" % h)
    print(pd.DataFrame(reg_rows).to_string(index=False))
    print("\n### Classification: EMPTY within +%dm (higher=better)" % h)
    print(pd.DataFrame(clf_rows).to_string(index=False))
    print("\n### Ablation (cumulative feature layers, LightGBM)")
    print(pd.DataFrame(abl_rows).to_string(index=False))

    print("\n### LightGBM top-15 feature importance (empty classifier)")
    imp = pd.Series(clf.feature_importances_, index=feats).sort_values(ascending=False)
    print(imp.head(15).to_string())

    outdir = args.table.rsplit("/", 1)[0] if "/" in args.table else "."
    pd.DataFrame(reg_rows).to_csv(f"{outdir}/cmp_reg_h{h}.csv", index=False)
    pd.DataFrame(clf_rows).to_csv(f"{outdir}/cmp_clf_h{h}.csv", index=False)
    pd.DataFrame(abl_rows).to_csv(f"{outdir}/cmp_ablation_h{h}.csv", index=False)
    print(f"\nsaved cmp_*_h{h}.csv to {outdir}")


if __name__ == "__main__":
    main()
