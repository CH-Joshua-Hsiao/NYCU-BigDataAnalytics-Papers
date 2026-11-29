"""
捷運鄰近特徵（static，每站一列）

對每個 YouBike 站點計算：
  - dist_nearest_mrt_m    : 到最近捷運站的距離 (公尺, Haversine)
  - nearest_mrt           : 最近捷運站名
  - n_mrt_within_300m     : 300m 內捷運站數
  - n_mrt_within_500m     : 500m 內捷運站數

捷運站座標取自 OpenStreetMap Overpass（免金鑰），會快取到
features/mrt_stations.csv；之後直接讀快取，除非 --refresh-mrt。

用法：
  # 自動找最新的本機 youbike 快照當站點清單
  python features/mrt_distance.py
  # 或指定站點來源（任何含 sno/sna/latitude/longitude 的 csv 或 csv.gz）
  python features/mrt_distance.py --stations data/youbike_2026-11-30.csv
輸出：features/station_mrt_features.csv
"""
import argparse
import csv
import glob
import gzip
import io
import math
import pathlib
import sys
import time

import requests

HERE = pathlib.Path(__file__).parent
DATA_DIR = HERE.parent / "data"
MRT_CACHE = HERE / "mrt_stations.csv"
OUT_CSV = HERE / "station_mrt_features.csv"

# 大台北 bbox（含新北內環，YouBike 站最近捷運可能在市界外）
BBOX = (24.95, 121.40, 25.22, 121.68)
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def fetch_mrt_stations():
    s, w, n, e = BBOX
    query = (
        f'[out:json][timeout:90];'
        f'node["station"="subway"]({s},{w},{n},{e});out center;'
    )
    for ep in OVERPASS_ENDPOINTS:
        for attempt in range(2):
            try:
                r = requests.post(
                    ep, data={"data": query},
                    headers={"User-Agent": "youbike-research/1.0",
                             "Accept": "application/json"},
                    timeout=100,
                )
                if r.status_code == 200 and len(r.content) > 1000:
                    els = r.json().get("elements", [])
                    rows = []
                    for x in els:
                        t = x.get("tags", {})
                        rows.append({
                            "name": t.get("name") or "",
                            "name_en": t.get("name:en") or "",
                            "lat": x.get("lat"),
                            "lon": x.get("lon"),
                        })
                    if rows:
                        return rows
                print(f"  {ep} -> http={r.status_code} 重試", flush=True)
            except Exception as ex:  # noqa: BLE001
                print(f"  {ep} 失敗: {ex}", flush=True)
            time.sleep(4)
    return []


def load_mrt_stations(refresh: bool):
    if MRT_CACHE.exists() and not refresh:
        with MRT_CACHE.open(encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f)]
        rows = [{"name": r["name"], "name_en": r["name_en"],
                 "lat": float(r["lat"]), "lon": float(r["lon"])} for r in rows]
        print(f"讀取捷運站快取 {MRT_CACHE.name}: {len(rows)} 站")
        return rows
    print("向 Overpass 抓捷運站座標…")
    rows = fetch_mrt_stations()
    if not rows:
        print("無法取得捷運站座標（Overpass 不穩），請稍後重跑或用 --refresh-mrt", file=sys.stderr)
        sys.exit(2)
    with MRT_CACHE.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["name", "name_en", "lat", "lon"])
        w.writeheader()
        w.writerows(rows)
    print(f"已快取 {len(rows)} 個捷運站 -> {MRT_CACHE.name}")
    return rows


def open_maybe_gzip(path: pathlib.Path):
    if path.suffix == ".gz":
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8-sig")
    return path.open(encoding="utf-8-sig")


def load_stations(stations_arg):
    if stations_arg:
        path = pathlib.Path(stations_arg)
    else:
        # 自動找最新的本機 youbike 快照（per-day append 或 snapshot gz）
        cands = sorted(glob.glob(str(DATA_DIR / "youbike_*.csv"))) + \
                sorted(glob.glob(str(DATA_DIR / "youbike" / "**" / "*.csv.gz"), recursive=True))
        if not cands:
            print("找不到站點來源，請用 --stations 指定一個 youbike 快照 CSV", file=sys.stderr)
            sys.exit(2)
        path = pathlib.Path(cands[-1])
    print(f"站點來源: {path}")
    seen = {}
    with open_maybe_gzip(path) as f:
        for row in csv.DictReader(f):
            sno = row.get("sno")
            if not sno or sno in seen:
                continue
            try:
                seen[sno] = {
                    "sno": sno,
                    "sna": row.get("sna", ""),
                    "sarea": row.get("sarea", ""),
                    "lat": float(row["latitude"]),
                    "lon": float(row["longitude"]),
                }
            except (TypeError, ValueError):
                continue
    print(f"唯一站點: {len(seen)}")
    return list(seen.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations", help="youbike 快照 csv / csv.gz；省略則自動找最新本機快照")
    ap.add_argument("--refresh-mrt", action="store_true", help="強制重抓捷運站座標")
    args = ap.parse_args()

    mrt = load_mrt_stations(args.refresh_mrt)
    stations = load_stations(args.stations)

    with OUT_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sno", "sna", "sarea", "latitude", "longitude",
                    "dist_nearest_mrt_m", "nearest_mrt",
                    "n_mrt_within_300m", "n_mrt_within_500m"])
        for s in stations:
            best_d, best_name = float("inf"), ""
            n300 = n500 = 0
            for m in mrt:
                d = haversine_m(s["lat"], s["lon"], m["lat"], m["lon"])
                if d < best_d:
                    best_d, best_name = d, (m["name_en"] or m["name"])
                if d <= 300:
                    n300 += 1
                if d <= 500:
                    n500 += 1
            w.writerow([s["sno"], s["sna"], s["sarea"], s["lat"], s["lon"],
                        round(best_d, 1), best_name, n300, n500])
    print(f"完成 -> {OUT_CSV}  ({len(stations)} 站)")


if __name__ == "__main__":
    main()
