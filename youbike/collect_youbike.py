"""
YouBike 2.0 台北市即時資訊 收集器
- 每 5 分鐘抓一次全站快照，存成固定時間格點的時間序列（適合做借還預測）
- 按日期分檔：data/youbike_YYYY-MM-DD.csv
- 具錯誤重試與心跳記錄 (collector.log)
執行：python collect_youbike.py
背景持續跑即可，重啟後會自動續寫當天檔案。
"""
import csv
import datetime
import pathlib
import sys
import time

import requests

# 共用天氣設定（與雲端 cloud_snapshot.py 同一組設定點，保持兩套一致）
from cloud_snapshot import (
    WEATHER_URL,
    WEATHER_POINTS,
    WEATHER_VARS,
    fetch_json,
)

URL = "https://tcgbusfs.blob.core.windows.net/dotapp/youbike/v2/youbike_immediate.json"
INTERVAL = 300  # 5 分鐘
DATA_DIR = pathlib.Path(__file__).parent / "data"
LOG_FILE = pathlib.Path(__file__).parent / "collector.log"

FIELDS = [
    "sno", "sna", "sarea", "Quantity",
    "available_rent_bikes", "available_return_bikes",
    "act", "infoTime", "latitude", "longitude",
]


def log(msg: str) -> None:
    line = f"{datetime.datetime.now().isoformat(timespec='seconds')}  {msg}"
    print(line, flush=True)
    try:
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def fetch(retries: int = 3):
    for i in range(retries):
        try:
            r = requests.get(URL, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            log(f"fetch 失敗 ({i + 1}/{retries}): {e}")
            time.sleep(5)
    return None


def store(stations) -> int:
    pulled_at = datetime.datetime.now().isoformat(timespec="seconds")
    day = datetime.date.today().isoformat()
    out = DATA_DIR / f"youbike_{day}.csv"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    with out.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["pulled_at"] + FIELDS)
        for s in stations:
            w.writerow([pulled_at] + [s.get(k) for k in FIELDS])
    return len(stations)


def store_weather() -> int:
    """抓 Open-Meteo 台北 4 點天氣，按日 append 到 data/weather_YYYY-MM-DD.csv。"""
    lats = ",".join(str(p[2]) for p in WEATHER_POINTS)
    lons = ",".join(str(p[3]) for p in WEATHER_POINTS)
    data = fetch_json(WEATHER_URL, params={
        "latitude": lats, "longitude": lons,
        "current": ",".join(WEATHER_VARS), "timezone": "Asia/Taipei",
    })
    if not data:
        return 0
    if isinstance(data, dict):
        data = [data]
    pulled_at = datetime.datetime.now().isoformat(timespec="seconds")
    day = datetime.date.today().isoformat()
    out = DATA_DIR / f"weather_{day}.csv"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    header = ["pulled_at", "point_id", "point_name", "req_lat", "req_lon", "obs_time"] + WEATHER_VARS
    with out.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(header)
        for (pid, name, lat, lon), loc in zip(WEATHER_POINTS, data):
            cur = loc.get("current", {})
            w.writerow([pulled_at, pid, name, lat, lon, cur.get("time")]
                       + [cur.get(k) for k in WEATHER_VARS])
    return len(data)


def main() -> None:
    log(f"收集器啟動，每 {INTERVAL // 60} 分鐘一筆 (含天氣)，輸出 -> {DATA_DIR}")
    while True:
        start = time.time()
        data = fetch()
        if data:
            try:
                n = store(data)
                log(f"已存 {n} 站快照")
            except OSError as e:
                log(f"寫檔失敗: {e}")
        else:
            log("本輪無資料，略過")
        try:
            nw = store_weather()
            log(f"已存天氣 {nw} 點" if nw else "本輪無天氣資料")
        except OSError as e:
            log(f"天氣寫檔失敗: {e}")
        # 扣掉抓取耗時，維持固定間隔
        time.sleep(max(1, INTERVAL - (time.time() - start)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("收集器手動停止")
        sys.exit(0)
