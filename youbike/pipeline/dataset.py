"""
資料組裝：把收集到的快照整合成「對齊時間格點的站點面板」，並併上所有外部特徵層。

輸入來源（自動偵測，雲端 / 本機皆可）：
  - 雲端樹狀：   <data_dir>/youbike/<date>/*.csv.gz   + <data_dir>/weather/<date>/*.csv
  - 本機逐日檔： <data_dir>/youbike_*.csv              + <data_dir>/weather_*.csv

輸出：一個 long DataFrame，一列 = 一個 (站, 5分鐘時間格) 的狀態 + 特徵。

用法：
  python pipeline/dataset.py --data-dir data --out pipeline/panel.parquet
  （雲端資料：先 `git worktree add ../ybdata data`，再 --data-dir ../ybdata）
"""
import argparse
import glob
import gzip
import math
import pathlib
import sys

import pandas as pd

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent                      # youbike/
sys.path.insert(0, str(ROOT))           # cloud_snapshot (WEATHER_POINTS)
sys.path.insert(0, str(ROOT / "features"))
from cloud_snapshot import WEATHER_POINTS          # noqa: E402
import calendar_features as cal                     # noqa: E402

WEATHER_COLS = ["temperature_2m", "relative_humidity_2m", "precipitation",
                "rain", "weather_code", "wind_speed_10m", "wind_direction_10m"]


def _read_many(paths, **kw):
    frames = []
    for p in paths:
        try:
            frames.append(pd.read_csv(p, **kw))
        except Exception as e:  # noqa: BLE001
            print(f"  略過 {p}: {e}", file=sys.stderr)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_youbike(data_dir: pathlib.Path) -> pd.DataFrame:
    gz = sorted(glob.glob(str(data_dir / "youbike" / "**" / "*.csv.gz"), recursive=True))
    flat = sorted(glob.glob(str(data_dir / "youbike_*.csv")))
    if gz:
        df = _read_many(gz, compression="gzip")
    elif flat:
        df = _read_many(flat)
    else:
        raise SystemExit(f"找不到 YouBike 資料於 {data_dir}")
    df["pulled_at"] = pd.to_datetime(df["pulled_at"])
    for c in ["Quantity", "available_rent_bikes", "available_return_bikes",
              "latitude", "longitude"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_weather(data_dir: pathlib.Path) -> pd.DataFrame:
    tree = sorted(glob.glob(str(data_dir / "weather" / "**" / "*.csv"), recursive=True))
    flat = sorted(glob.glob(str(data_dir / "weather_*.csv")))
    df = _read_many(tree or flat)
    if df.empty:
        print("  （無天氣資料，之後天氣特徵為 NaN）", file=sys.stderr)
        return df
    df["pulled_at"] = pd.to_datetime(df["pulled_at"])
    for c in WEATHER_COLS:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _haversine(a_lat, a_lon, b_lat, b_lon):
    r = 6371000.0
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dp = math.radians(b_lat - a_lat); dl = math.radians(b_lon - a_lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def assemble(data_dir, mrt_csv=None, freq="5min") -> pd.DataFrame:
    yb = load_youbike(data_dir)
    yb["time_bin"] = yb["pulled_at"].dt.floor(freq)
    # 同一格內若有多筆，保留最後一筆
    yb = (yb.sort_values("pulled_at")
            .drop_duplicates(["sno", "time_bin"], keep="last")
            .reset_index(drop=True))
    yb["occ"] = (yb["available_rent_bikes"] / yb["Quantity"]).clip(0, 1)
    yb.loc[yb["Quantity"] <= 0, "occ"] = pd.NA

    # ---- 靜態站點座標（供天氣點指派 / 鄰居） ----
    coords = (yb.dropna(subset=["latitude", "longitude"])
                .groupby("sno")[["latitude", "longitude"]].first())

    # ---- C 層：捷運靜態特徵（由 features/mrt_distance.py 事先算好） ----
    mrt_csv = pathlib.Path(mrt_csv) if mrt_csv else (ROOT / "features" / "station_mrt_features.csv")
    if mrt_csv.exists():
        mrt = pd.read_csv(mrt_csv, usecols=["sno", "dist_nearest_mrt_m",
                                            "n_mrt_within_300m", "n_mrt_within_500m"])
        yb = yb.merge(mrt, on="sno", how="left")
    else:
        print(f"  找不到 {mrt_csv}，先跳過捷運特徵（請先跑 features/mrt_distance.py）", file=sys.stderr)
        for c in ["dist_nearest_mrt_m", "n_mrt_within_300m", "n_mrt_within_500m"]:
            yb[c] = pd.NA

    # ---- B 層：時間 / 假日特徵 ----
    tables = {}
    def _calfeat(ts):
        y = ts.year
        if y not in tables:
            tables[y] = cal.build_calendar_table(y)
        return cal.timestamp_features(ts.to_pydatetime(), tables[y])
    cal_df = pd.DataFrame([_calfeat(t) for t in yb["time_bin"]], index=yb.index)
    yb = pd.concat([yb, cal_df], axis=1)

    # ---- D 層：天氣（每站指派最近的天氣點後，依 time_bin 併入） ----
    wx = load_weather(data_dir)
    if not wx.empty:
        wx["time_bin"] = wx["pulled_at"].dt.floor(freq)
        wx = (wx.sort_values("pulled_at")
                .drop_duplicates(["point_id", "time_bin"], keep="last"))
        # 每站 -> 最近天氣點
        def nearest_pt(row):
            best, bid = 1e18, None
            for pid, _name, plat, plon in WEATHER_POINTS:
                d = _haversine(row["latitude"], row["longitude"], plat, plon)
                if d < best:
                    best, bid = d, pid
            return bid
        pt_map = coords.assign(point_id=coords.apply(nearest_pt, axis=1))["point_id"]
        yb["point_id"] = yb["sno"].map(pt_map)
        keep = ["point_id", "time_bin"] + [c for c in WEATHER_COLS if c in wx]
        yb = yb.merge(wx[keep], on=["point_id", "time_bin"], how="left")
    else:
        for c in WEATHER_COLS:
            yb[c] = pd.NA

    yb = yb.sort_values(["sno", "time_bin"]).reset_index(drop=True)
    print(f"面板: {len(yb):,} 列, {yb['sno'].nunique()} 站, "
          f"{yb['time_bin'].nunique()} 個時間格 "
          f"({yb['time_bin'].min()} ~ {yb['time_bin'].max()})")
    return yb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--mrt-csv", default=None)
    ap.add_argument("--freq", default="5min")
    ap.add_argument("--out", default=str(HERE / "panel.parquet"))
    a = ap.parse_args()
    df = assemble(pathlib.Path(a.data_dir), a.mrt_csv, a.freq)
    df.to_parquet(a.out, index=False)
    print(f"已存面板 -> {a.out}")


if __name__ == "__main__":
    main()
