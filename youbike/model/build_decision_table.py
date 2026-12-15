"""
Train the decision-layer models and score the held-out test period.

Trains three LightGBM models at a horizon (default +30 min) on the time-split
train set:
  - empty classifier  P(rent hits 0 within h)   -> REFILL signal (sink)
  - full  classifier  P(dock hits 0 within h)   -> REMOVE signal (source)
  - occ   regressor   occupancy at t+h          -> magnitude (how many bikes)

Then scores every test row and writes a small parquet the Streamlit app loads:
  StationUID, name, t, lat, lon, cap, rent_now, dock_now,
  p_empty, p_full, pred_occ, y_empty, y_full   (last two = actual future, for truth view)

Usage:
  python build_decision_table.py --table C:/NYCU/youbike_data/model_table_2026-11.parquet \
      --data-root C:/NYCU/youbike_data/processed_2026-12-11 \
      --horizon 30 --cutoff 2026-11-22 \
      --out C:/NYCU/youbike_data/decision_table_h30.parquet
"""
import argparse
import pathlib
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

TEMPORAL = ["occ_lag0", "occ_lag5", "occ_lag10", "occ_lag15", "occ_lag30",
            "occ_lag60", "occ_rollmean30", "occ_rollstd30", "occ_rollmean60",
            "occ_rollstd60"]
CALENDAR = ["tod_sin", "tod_cos", "dow", "is_weekend"]
GEO = ["BikesCapacity", "PositionLat", "PositionLon", "mrt_distance_m",
       "mrt_stations_500m", "school_distance_m"]
WEATHER = ["AirTemperature_Instantaneous", "RelativeHumidity_Instantaneous",
           "Precipitation_Accumulation"]
FEATS = TEMPORAL + CALENDAR + GEO + WEATHER


def lgbm_clf(pos_w):
    return lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=127,
                              subsample=0.8, colsample_bytree=0.8,
                              scale_pos_weight=pos_w, n_jobs=-1, verbosity=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--cutoff", default="2026-11-22")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    h = args.horizon

    print("load table ...")
    df = pd.read_parquet(args.table)
    emp_c, full_c = f"y_empty_{h}", f"y_full_{h}"
    fmr, fmd = f"y_fwdmin_rent_{h}", f"y_fwdmin_dock_{h}"
    occ_c = f"y_occ_{h}"
    df = df[df[fmr].notna() & df[fmd].notna() & df["occ_lag0"].notna()].copy()
    df[emp_c] = (df[fmr] <= 0).astype("int8")
    df[full_c] = (df[fmd] <= 0).astype("int8")

    cutoff = pd.Timestamp(args.cutoff, tz="Asia/Taipei")
    tr, te = df[df["t"] < cutoff], df[df["t"] >= cutoff]
    print(f"train {len(tr):,}  test {len(te):,}")

    pw_e = (tr[emp_c] == 0).sum() / max(1, (tr[emp_c] == 1).sum())
    pw_f = (tr[full_c] == 0).sum() / max(1, (tr[full_c] == 1).sum())
    print(f"train empty {tr[emp_c].mean()*100:.1f}%  full {tr[full_c].mean()*100:.1f}%")

    print("train empty classifier ..."); clf_e = lgbm_clf(pw_e).fit(tr[FEATS], tr[emp_c])
    print("train full  classifier ..."); clf_f = lgbm_clf(pw_f).fit(tr[FEATS], tr[full_c])
    print("train occ regressor ...")
    reg = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=127,
                            subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                            verbosity=-1).fit(tr[FEATS], tr[occ_c])

    print("score test ...")
    p_empty = clf_e.predict_proba(te[FEATS])[:, 1]
    p_full = clf_f.predict_proba(te[FEATS])[:, 1]
    pred_occ = np.clip(reg.predict(te[FEATS]), 0, 1)

    # station names from bike_station (latest version per station)
    st = pd.read_parquet(pathlib.Path(args.data_root) / "data" / "processed" /
                         "bike_station.parquet",
                         columns=["StationUID", "StationNameZh_tw", "valid_from"])
    st = st.sort_values("valid_from").groupby("StationUID").tail(1)
    name_map = dict(zip(st["StationUID"], st["StationNameZh_tw"]))

    out = pd.DataFrame({
        "StationUID": te["StationUID"].astype(str).values,
        "t": te["t"].values,
        "lat": te["PositionLat"].astype("float32").values,
        "lon": te["PositionLon"].astype("float32").values,
        "cap": te["BikesCapacity"].astype("float32").values,
        "rent_now": te["rent"].astype("float32").values,
        "dock_now": te["dock"].astype("float32").values,
        "p_empty": p_empty.astype("float32"),
        "p_full": p_full.astype("float32"),
        "pred_occ": pred_occ.astype("float32"),
        "y_empty": te[emp_c].astype("int8").values,
        "y_full": te[full_c].astype("int8").values,
    })
    out["name"] = out["StationUID"].map(name_map).fillna(out["StationUID"])
    out["name"] = out["name"].str.replace("YouBike2.0_", "", regex=False)

    op = pathlib.Path(args.out)
    out.to_parquet(op, index=False)
    mp = op.with_suffix(".models.joblib")
    joblib.dump({"clf_empty": clf_e, "clf_full": clf_f, "reg_occ": reg,
                 "feats": FEATS, "horizon": h}, mp)
    print(f"\nSAVED scored table {op}  shape={out.shape}")
    print(f"SAVED models        {mp}")
    print(f"test timestamps: {out['t'].nunique()}  stations: {out['StationUID'].nunique()}")


if __name__ == "__main__":
    main()
