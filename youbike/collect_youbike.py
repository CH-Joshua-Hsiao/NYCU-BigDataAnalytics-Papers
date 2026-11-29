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


def main() -> None:
    log(f"收集器啟動，每 {INTERVAL // 60} 分鐘一筆，輸出 -> {DATA_DIR}")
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
        # 扣掉抓取耗時，維持固定間隔
        time.sleep(max(1, INTERVAL - (time.time() - start)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("收集器手動停止")
        sys.exit(0)
