#!/usr/bin/env python
"""
05_build_predict.py  ->  predict.json

Per-station +30-min predictions for ONE held-out test weekday, used by the
map's 建議 (borrow/return recommendation) mode.

Source: youbike/model/build_decision_table.py output
  <DATA>/decision_table_h30.parquet
  columns: StationUID, t, lat, lon, cap, rent_now, dock_now,
           p_empty, p_full, pred_occ, y_empty, y_full, name
  (genuine out-of-sample LightGBM predictions over 2026-11-21..29, 5-min grid)

Usage:   python 05_build_predict.py [--day 2026-11-24]
Env:     YOUBIKE_DATA  (default C:/NYCU/youbike_data)
Output:  youbike/flowmap/predict.json
Note: p_empty / p_full / pred_occ are stored as 0-100 integers to keep it small.
"""
import os, json, argparse, pathlib
import pandas as pd, numpy as np

AP = argparse.ArgumentParser()
AP.add_argument("--day", default="2026-11-24")   # a full Tuesday in the test window
AP.add_argument("--grid", default="15min")
args = AP.parse_args()

ROOT = pathlib.Path(os.environ.get("YOUBIKE_DATA", "C:/NYCU/youbike_data"))
TABLE = ROOT / "decision_table_h30.parquet"
OUT = pathlib.Path(__file__).resolve().parents[1] / "predict.json"

df = pd.read_parquet(TABLE)
df["t"] = pd.to_datetime(df["t"])
df = df[df["t"].dt.strftime("%Y-%m-%d") == args.day].copy()
df["bin"] = df["t"].dt.floor(args.grid)
df = df.sort_values("t").groupby(["StationUID", "bin"], as_index=False).last()

grid = pd.date_range(f"{args.day} 00:00", f"{args.day} 23:45", freq=args.grid)
labels = [g.strftime("%H:%M") for g in grid]
meta = df.sort_values("t").groupby("StationUID", as_index=False).last().set_index("StationUID")

def piv(col):
    return df.pivot(index="StationUID", columns="bin", values=col)\
             .reindex(columns=grid).ffill(axis=1).bfill(axis=1)

bikes, pocc, pe, pf = piv("rent_now"), piv("pred_occ"), piv("p_empty"), piv("p_full")
uids = [u for u in bikes.index if u in meta.index and meta.loc[u, "cap"] > 0
        and pd.notna(meta.loc[u, "lat"])]

stations, A_bike, A_pb, A_pe, A_pf = [], [], [], [], []
for u in uids:
    r = meta.loc[u]; cap = int(r["cap"])
    stations.append({"id": u, "name": str(r["name"]).replace("YouBike2.0_", ""),
                     "lat": round(float(r["lat"]), 5), "lon": round(float(r["lon"]), 5), "cap": cap})
    A_bike.append(bikes.loc[u].round().clip(0, cap).astype(int).tolist())
    A_pb.append((pocc.loc[u] * cap).round().clip(0, cap).astype(int).tolist())
    A_pe.append((pe.loc[u] * 100).round().clip(0, 100).astype(int).tolist())
    A_pf.append((pf.loc[u] * 100).round().clip(0, 100).astype(int).tolist())

out = {"day": args.day, "grid": args.grid, "horizon": 30, "labels": labels,
       "stations": stations, "bikes": A_bike, "pred_bikes": A_pb,
       "p_empty": A_pe, "p_full": A_pf}
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(f"wrote {OUT}  stations={len(stations)} bins={len(labels)} "
      f"KB={round(OUT.stat().st_size/1024,1)}")
