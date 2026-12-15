"""
Build a modeling table from the teammate's processed YouBike parquet.

Pipeline (per the agreed strategy):
  raw irregular availability  ->  regular 5-min panel per station
  + capacity (station version, by date)  ->  occupancy_ratio
  + static/geo feature layers (MRT, school, lat/lon)
  + weather (nearest CODiS station, previous completed hour)
  + temporal lag / rolling features
  + multi-horizon targets:
        y_occ_h          occupancy ratio at t+h   (regression)
        y_rent_h         AvailableRentBikes at t+h
        y_fwdmin_rent_h  min rent over (t, t+h]   -> REFILL / empty label
        y_fwdmin_dock_h  min dock over (t, t+h]   -> REMOVE  / full  label

Output: one compact parquet (float32) ready for baselines / LightGBM / GNN.

Usage:
  python build_dataset.py --data-root C:/NYCU/youbike_data/processed_2026-12-11 \
      --weeks 2026-11-01_2026-11-07 2026-11-08_2026-11-14 2026-11-15_2026-11-21 \
              2026-11-22_2026-11-28 2026-11-29_2026-11-29 \
      --out C:/NYCU/youbike_data/model_table_2026-11.parquet
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

GRID_MIN = 5
HORIZONS = [15, 30, 60]          # minutes
LAGS = [0, 5, 10, 15, 30, 60]    # minutes back
ROLL = [30, 60]                  # rolling windows (minutes)
EMPTY_THR = 0                    # rent <= thr  -> cannot rent (empty)
FULL_THR = 0                     # dock <= thr  -> cannot return (full)
WEATHER_COLS = ["AirTemperature_Instantaneous", "RelativeHumidity_Instantaneous",
                "Precipitation_Accumulation"]


def log(m):
    print(m, flush=True)


def load_availability(data_root: pathlib.Path, weeks):
    """Load the needed columns, reduce each week to last-obs-per-5min-bin."""
    cols = ["StationUID", "SrcUpdateTime", "AvailableRentBikes", "AvailableReturnBikes"]
    parts = []
    for wk in weeks:
        f = data_root / "data" / "processed" / "bike_availability" / f"{wk}.parquet"
        if not f.exists():
            log(f"  !! missing {f.name}, skip")
            continue
        df = pd.read_parquet(f, columns=cols)
        df["StationUID"] = df["StationUID"].astype("category")
        # floor to 5-min grid, keep the LAST observation in each bin (as-of state)
        df["t"] = df["SrcUpdateTime"].dt.floor(f"{GRID_MIN}min")
        df = df.sort_values("SrcUpdateTime").drop_duplicates(
            ["StationUID", "t"], keep="last")
        df = df[["StationUID", "t", "AvailableRentBikes", "AvailableReturnBikes"]]
        parts.append(df)
        log(f"  loaded {wk}: {len(df):,} binned rows")
    out = pd.concat(parts, ignore_index=True)
    out["StationUID"] = out["StationUID"].astype("category")
    return out


def to_regular_panel(df):
    """Reindex every station onto a continuous 5-min grid; ffill the state
    (limit=6 bins = 30 min so long outages stay NaN instead of being faked)."""
    tmin, tmax = df["t"].min(), df["t"].max()
    grid = pd.date_range(tmin, tmax, freq=f"{GRID_MIN}min")
    log(f"  grid {grid[0]} .. {grid[-1]}  ({len(grid)} steps)")
    frames = []
    for sid, g in df.groupby("StationUID", observed=True):
        g = g.set_index("t").reindex(grid)
        g[["AvailableRentBikes", "AvailableReturnBikes"]] = (
            g[["AvailableRentBikes", "AvailableReturnBikes"]].ffill(limit=6))
        g["StationUID"] = sid
        frames.append(g)
    panel = pd.concat(frames)
    panel.index.name = "t"
    panel = panel.reset_index()
    panel = panel.rename(columns={"AvailableRentBikes": "rent",
                                   "AvailableReturnBikes": "dock"})
    return panel


def join_station_version(panel, data_root):
    """merge_asof each grid row to the station version valid on its date."""
    st = pd.read_parquet(data_root / "data" / "processed" / "bike_station.parquet")
    keep = ["StationUID", "valid_from", "BikesCapacity", "PositionLat", "PositionLon",
            "mrt_distance_m", "mrt_stations_500m", "school_distance_m",
            "weather_station_id"]
    keep = [c for c in keep if c in st.columns]
    st = st[keep].copy()
    st["valid_from"] = pd.to_datetime(st["valid_from"])
    st = st.sort_values(["valid_from"])
    panel["date"] = panel["t"].dt.floor("D").dt.tz_localize(None) \
        if panel["t"].dt.tz is not None else panel["t"].dt.floor("D")
    # merge_asof needs global sort on the 'on' key
    left = panel.sort_values("date")
    merged = pd.merge_asof(left, st, left_on="date", right_on="valid_from",
                           by="StationUID", direction="backward")
    merged = merged.sort_values(["StationUID", "t"]).reset_index(drop=True)
    return merged


def join_weather(panel, data_root):
    """Join nearest CODiS station's observation for the previous completed hour."""
    wf = data_root / "data" / "processed" / "weather.parquet"
    w = pd.read_parquet(wf)
    have = [c for c in WEATHER_COLS if c in w.columns]
    idcol = "StationID" if "StationID" in w.columns else (
        "station_id" if "station_id" in w.columns else None)
    if idcol is None or "time" not in w.columns or not have:
        log(f"  !! weather join skipped (cols={list(w.columns)[:8]}...)")
        for c in WEATHER_COLS:
            panel[c] = np.nan
        return panel
    w = w[[idcol, "time"] + have].copy()
    w["hour_end"] = pd.to_datetime(w["time"]).dt.floor("h")
    w = w.rename(columns={idcol: "weather_station_id"})
    w["weather_station_id"] = w["weather_station_id"].astype(str)
    # grid row at t uses the hour that has already ended: floor(t) to hour
    panel["hour_end"] = panel["t"].dt.floor("h")
    if panel["hour_end"].dt.tz is not None:
        panel["hour_end"] = panel["hour_end"].dt.tz_localize(None)
    w["hour_end"] = w["hour_end"].dt.tz_localize(None) if w["hour_end"].dt.tz is not None else w["hour_end"]
    panel["weather_station_id"] = panel["weather_station_id"].astype(str)
    out = panel.merge(w[["weather_station_id", "hour_end"] + have],
                      on=["weather_station_id", "hour_end"], how="left")
    return out


def add_time_features(df):
    t = df["t"]
    minute_of_day = t.dt.hour * 60 + t.dt.minute
    df["tod_sin"] = np.sin(2 * np.pi * minute_of_day / 1440.0)
    df["tod_cos"] = np.cos(2 * np.pi * minute_of_day / 1440.0)
    dow = t.dt.dayofweek  # 0=Mon
    df["dow"] = dow.astype("int8")
    df["is_weekend"] = (dow >= 5).astype("int8")
    return df


def add_lag_roll(df):
    df = df.sort_values(["StationUID", "t"])
    g = df.groupby("StationUID", observed=True)
    df["occ"] = (df["rent"] / df["BikesCapacity"]).clip(0, 1)
    for L in LAGS:
        k = L // GRID_MIN
        if k == 0:
            df["occ_lag0"] = df["occ"]
        else:
            df[f"occ_lag{L}"] = g["occ"].shift(k)
    for R in ROLL:
        k = R // GRID_MIN
        df[f"occ_rollmean{R}"] = g["occ"].transform(
            lambda s: s.rolling(k, min_periods=max(2, k // 2)).mean())
        df[f"occ_rollstd{R}"] = g["occ"].transform(
            lambda s: s.rolling(k, min_periods=max(2, k // 2)).std())
    return df


def add_targets(df):
    df = df.sort_values(["StationUID", "t"])
    g = df.groupby("StationUID", observed=True)
    for h in HORIZONS:
        k = h // GRID_MIN
        df[f"y_occ_{h}"] = g["occ"].shift(-k)
        df[f"y_rent_{h}"] = g["rent"].shift(-k)
        # forward-window min over (t, t+h]  -> stockout / rebalance labels
        fmin_rent = None
        fmin_dock = None
        for j in range(1, k + 1):
            rj = g["rent"].shift(-j)
            dj = g["dock"].shift(-j)
            fmin_rent = rj if fmin_rent is None else np.minimum(fmin_rent, rj)
            fmin_dock = dj if fmin_dock is None else np.minimum(fmin_dock, dj)
        df[f"y_fwdmin_rent_{h}"] = fmin_rent
        df[f"y_fwdmin_dock_{h}"] = fmin_dock
        df[f"y_empty_{h}"] = (fmin_rent <= EMPTY_THR).astype("float32")
        df[f"y_full_{h}"] = (fmin_dock <= FULL_THR).astype("float32")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--weeks", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data_root = pathlib.Path(args.data_root)

    log("[1/6] load + bin availability")
    df = load_availability(data_root, args.weeks)
    log(f"  total binned rows: {len(df):,}  stations: {df.StationUID.nunique()}")

    log("[2/6] regular 5-min panel")
    panel = to_regular_panel(df)
    del df
    log(f"  panel rows: {len(panel):,}")

    log("[3/6] join station version (capacity + geo)")
    panel = join_station_version(panel, data_root)
    panel = panel[panel["BikesCapacity"].fillna(0) > 0].copy()
    log(f"  rows with capacity: {len(panel):,}")

    log("[4/6] join weather")
    panel = join_weather(panel, data_root)

    log("[5/6] time + lag/rolling features")
    panel = add_time_features(panel)
    panel = add_lag_roll(panel)

    log("[6/6] multi-horizon targets")
    panel = add_targets(panel)

    # tidy dtypes
    for c in panel.select_dtypes("float64").columns:
        panel[c] = panel[c].astype("float32")
    drop = ["date", "valid_from", "hour_end", "weather_station_id"]
    panel = panel.drop(columns=[c for c in drop if c in panel.columns])

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out, index=False)
    log(f"\nSAVED {out}  shape={panel.shape}")
    log("columns: " + ", ".join(panel.columns))


if __name__ == "__main__":
    sys.exit(main())
