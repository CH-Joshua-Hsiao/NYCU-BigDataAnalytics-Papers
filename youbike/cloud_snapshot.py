"""
YouBike 2.0 + 天氣 單次快照收集器（給 GitHub Actions 雲端排程用）

- 抓一次台北市 YouBike 2.0 全站即時狀態，存成獨立的 gzip 檔
  (每個快照一個小檔，避免反覆改寫大檔讓 git 爆肥)
- 同時抓 Open-Meteo 台北 4 個代表點的即時天氣（免 API key）
- 時間一律用台北時間 (UTC+8)，因雲端 runner 預設是 UTC

輸出結構（--outdir 之下）：
  youbike/YYYY-MM-DD/HHMMSS.csv.gz
  weather/YYYY-MM-DD/HHMMSS.csv

本機測試： python cloud_snapshot.py --outdir ./_test_out
雲端由 .github/workflows/collect.yml 每 5 分鐘呼叫一次。
"""
import argparse
import csv
import datetime
import gzip
import io
import pathlib
import sys
import time

import requests

YOUBIKE_URL = "https://tcgbusfs.blob.core.windows.net/dotapp/youbike/v2/youbike_immediate.json"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

TAIPEI_TZ = datetime.timezone(datetime.timedelta(hours=8))

YOUBIKE_FIELDS = [
    "sno", "sna", "sarea", "Quantity",
    "available_rent_bikes", "available_return_bikes",
    "act", "infoTime", "latitude", "longitude",
]

# 台北市 4 個代表點（涵蓋北/東/中/西，降雨常常很局部，多點較有價值）
WEATHER_POINTS = [
    ("north",  "Beitou-Shilin",   25.12, 121.52),
    ("east",   "Neihu-Nangang",   25.06, 121.59),
    ("central","Xinyi-Daan",      25.03, 121.55),
    ("west",   "Wanhua-Zhongzheng", 25.03, 121.50),
]

WEATHER_VARS = [
    "temperature_2m", "relative_humidity_2m", "precipitation", "rain",
    "weather_code", "wind_speed_10m", "wind_direction_10m",
]


def now_tpe() -> datetime.datetime:
    return datetime.datetime.now(TAIPEI_TZ)


def fetch_json(url, params=None, retries: int = 3):
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"  fetch 失敗 ({i + 1}/{retries}) {url.split('//')[-1][:40]}: {e}", flush=True)
            time.sleep(5)
    print(f"  放棄: {last}", flush=True)
    return None


def write_youbike(outdir: pathlib.Path, pulled_at: datetime.datetime) -> int:
    data = fetch_json(YOUBIKE_URL)
    if not data:
        return 0
    day = pulled_at.date().isoformat()
    stamp = pulled_at.strftime("%H%M%S")
    out = outdir / "youbike" / day / f"{stamp}.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    iso = pulled_at.isoformat(timespec="seconds")
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["pulled_at"] + YOUBIKE_FIELDS)
    for s in data:
        w.writerow([iso] + [s.get(k) for k in YOUBIKE_FIELDS])
    with gzip.open(out, "wt", encoding="utf-8", newline="") as f:
        f.write(buf.getvalue())
    return len(data)


def write_weather(outdir: pathlib.Path, pulled_at: datetime.datetime) -> int:
    lats = ",".join(str(p[2]) for p in WEATHER_POINTS)
    lons = ",".join(str(p[3]) for p in WEATHER_POINTS)
    data = fetch_json(WEATHER_URL, params={
        "latitude": lats,
        "longitude": lons,
        "current": ",".join(WEATHER_VARS),
        "timezone": "Asia/Taipei",
    })
    if not data:
        return 0
    # 多地點時回傳 list；單一地點回傳 dict
    if isinstance(data, dict):
        data = [data]
    day = pulled_at.date().isoformat()
    stamp = pulled_at.strftime("%H%M%S")
    out = outdir / "weather" / day / f"{stamp}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    iso = pulled_at.isoformat(timespec="seconds")
    header = ["pulled_at", "point_id", "point_name", "req_lat", "req_lon", "obs_time"] + WEATHER_VARS
    n = 0
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for (pid, name, lat, lon), loc in zip(WEATHER_POINTS, data):
            cur = loc.get("current", {})
            w.writerow(
                [iso, pid, name, lat, lon, cur.get("time")]
                + [cur.get(k) for k in WEATHER_VARS]
            )
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=".", help="資料輸出根目錄")
    args = ap.parse_args()
    outdir = pathlib.Path(args.outdir)

    pulled_at = now_tpe()
    print(f"[{pulled_at.isoformat(timespec='seconds')}] 收集開始 -> {outdir}", flush=True)

    nb = write_youbike(outdir, pulled_at)
    print(f"  YouBike: {nb} 站", flush=True)
    nw = write_weather(outdir, pulled_at)
    print(f"  Weather: {nw} 點", flush=True)

    # 只要其中一樣有抓到就算成功（讓雲端 job 去 commit 有的部分）
    return 0 if (nb or nw) else 1


if __name__ == "__main__":
    sys.exit(main())
