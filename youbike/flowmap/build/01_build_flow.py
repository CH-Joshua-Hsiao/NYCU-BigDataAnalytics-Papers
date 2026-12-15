#!/usr/bin/env python
"""
01_build_flow.py  ->  ubike_flow.json

Per-station 15-min time series for ONE representative day, used by the map's
animation layers (存量 / 車流 / 流向 / 區域).

Source: teammate's processed dataset
  <DATA>/processed_2026-12-11/data/processed/
    bike_availability/<week>.parquet   (AvailableRentBikes, SrcUpdateTime, ...)
    bike_station.parquet               (PositionLat/Lon, BikesCapacity, versions)

Usage:
  python 01_build_flow.py [--day 2025-12-09] [--week 2025-12-07_2025-12-13]
Env:
  YOUBIKE_DATA  root that contains processed_2026-12-11/  (default C:/NYCU/youbike_data)
Output:
  youbike/flowmap/ubike_flow.json   (next to this build/ folder's parent)
"""
import os, json, math, argparse, pathlib
import pandas as pd

AP = argparse.ArgumentParser()
AP.add_argument("--day", default="2025-12-09")                 # a Tuesday
AP.add_argument("--week", default="2025-12-07_2025-12-13")     # weekly parquet file
AP.add_argument("--grid", default="15min")
args = AP.parse_args()

ROOT = pathlib.Path(os.environ.get("YOUBIKE_DATA", "C:/NYCU/youbike_data"))
SRC = ROOT / "processed_2026-12-11" / "data" / "processed"
OUT = pathlib.Path(__file__).resolve().parents[1] / "ubike_flow.json"

st = pd.read_parquet(SRC / "bike_station.parquet")
st = st.sort_values("valid_from").groupby("StationUID", as_index=False).last()
st["name"] = st["StationNameZh_tw"].str.replace("YouBike2.0_", "", regex=False)
m = st.set_index("StationUID")

av = pd.read_parquet(SRC / "bike_availability" / f"{args.week}.parquet",
                     columns=["StationUID", "AvailableRentBikes", "SrcUpdateTime"])
av["t"] = pd.to_datetime(av["SrcUpdateTime"])
av = av[av["t"].dt.strftime("%Y-%m-%d") == args.day].copy()
av["bin"] = av["t"].dt.floor(args.grid)
av = av.sort_values("t").groupby(["StationUID", "bin"], as_index=False).last()

grid = pd.date_range(f"{args.day} 00:00", f"{args.day} 23:45",
                     freq=args.grid, tz=av["bin"].dt.tz)
labels = [g.strftime("%H:%M") for g in grid]

piv = av.pivot(index="StationUID", columns="bin", values="AvailableRentBikes")
piv = piv.reindex(columns=grid).ffill(axis=1).bfill(axis=1).dropna(how="all")

uids = [u for u in piv.index if u in m.index and m.loc[u, "BikesCapacity"] > 0
        and pd.notna(m.loc[u, "PositionLat"])]
piv = piv.loc[uids]

stations, series = [], []
for u in piv.index:
    r = m.loc[u]; cap = int(r["BikesCapacity"])
    vals = [min(int(v), cap) for v in piv.loc[u].round().clip(lower=0)]
    stations.append({"id": u, "name": str(r["name"]),
                     "lat": round(float(r["PositionLat"]), 5),
                     "lon": round(float(r["PositionLon"]), 5), "cap": cap,
                     "mrt": None if pd.isna(r["mrt_distance_m"]) else round(float(r["mrt_distance_m"]))})
    series.append(vals)

data = {"day": args.day, "grid": args.grid, "labels": labels,
        "stations": stations, "bikes": series}
OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(f"wrote {OUT}  stations={len(stations)} bins={len(labels)} "
      f"KB={round(OUT.stat().st_size/1024,1)}")
