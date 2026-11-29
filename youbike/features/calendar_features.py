"""
時間 / 假日特徵

兩種用法：
1) 建當年的「日期 -> 特徵」對照表（供之後 join）：
     python features/calendar_features.py --year 2026
   產出 features/calendar_2026.csv，欄位：
     date, dow(0=Mon), is_weekend, is_holiday(非工作日), is_workday, holiday_name

2) 直接把一份含 pulled_at 欄的 CSV 加上完整時間特徵：
     python features/calendar_features.py --join data/youbike_2026-11-30.csv --out joined.csv
   會額外加上：hour, hour_sin, hour_cos, is_morning_rush(7-9), is_evening_rush(17-19)

假日來源：ruyut/TaiwanCalendar（GitHub，免金鑰），isHoliday=非工作日(含週末)，
description 為國定假日名稱。會快取到 features/tw_calendar_YYYY.json。

也可當模組 import：build_calendar_table(year) / timestamp_features(dt, table)
"""
import argparse
import csv
import datetime
import json
import math
import pathlib
import sys

import requests

HERE = pathlib.Path(__file__).parent
CAL_URL = "https://raw.githubusercontent.com/ruyut/TaiwanCalendar/master/data/{year}.json"


def _raw_calendar(year: int):
    cache = HERE / f"tw_calendar_{year}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    r = requests.get(CAL_URL.format(year=year), timeout=30)
    r.raise_for_status()
    data = r.json()  # [{date:'YYYYMMDD', week, isHoliday, description}, ...]
    cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def build_calendar_table(year: int):
    """回傳 {datetime.date -> dict(dow,is_weekend,is_holiday,is_workday,holiday_name)}"""
    table = {}
    for d in _raw_calendar(year):
        dt = datetime.datetime.strptime(d["date"], "%Y%m%d").date()
        is_holiday = bool(d.get("isHoliday"))
        table[dt] = {
            "dow": dt.weekday(),
            "is_weekend": int(dt.weekday() >= 5),
            "is_holiday": int(is_holiday),      # 非工作日（含週末與國定假日補假）
            "is_workday": int(not is_holiday),
            "holiday_name": d.get("description") or "",
        }
    return table


def timestamp_features(dt: datetime.datetime, table) -> dict:
    base = table.get(dt.date())
    if base is None:  # 該年資料缺失時的保底
        base = {
            "dow": dt.weekday(),
            "is_weekend": int(dt.weekday() >= 5),
            "is_holiday": int(dt.weekday() >= 5),
            "is_workday": int(dt.weekday() < 5),
            "holiday_name": "",
        }
    hour = dt.hour + dt.minute / 60.0
    out = dict(base)
    out.update({
        "hour": dt.hour,
        "hour_sin": round(math.sin(2 * math.pi * hour / 24), 6),
        "hour_cos": round(math.cos(2 * math.pi * hour / 24), 6),
        "is_morning_rush": int(7 <= dt.hour < 9 and base["is_workday"]),
        "is_evening_rush": int(17 <= dt.hour < 19 and base["is_workday"]),
    })
    return out


def cmd_table(year: int):
    table = build_calendar_table(year)
    out = HERE / f"calendar_{year}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["date", "dow", "is_weekend", "is_holiday", "is_workday", "holiday_name"])
        for dt in sorted(table):
            r = table[dt]
            w.writerow([dt.isoformat(), r["dow"], r["is_weekend"],
                        r["is_holiday"], r["is_workday"], r["holiday_name"]])
    print(f"完成 -> {out}  ({len(table)} 天, 其中國定假日 "
          f"{sum(1 for r in table.values() if r['holiday_name'])} 天)")


def _parse_pulled_at(s: str):
    s = (s or "").strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.datetime.strptime(s[:25] if "+" in s else s, fmt)
        except ValueError:
            continue
    return None


def cmd_join(src: str, out_path: str):
    src_p = pathlib.Path(src)
    tables = {}
    with src_p.open(encoding="utf-8-sig") as fin, \
         open(out_path, "w", newline="", encoding="utf-8-sig") as fout:
        reader = csv.DictReader(fin)
        extra = ["dow", "is_weekend", "is_holiday", "is_workday", "holiday_name",
                 "hour", "hour_sin", "hour_cos", "is_morning_rush", "is_evening_rush"]
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames + extra)
        writer.writeheader()
        n = 0
        for row in reader:
            dt = _parse_pulled_at(row.get("pulled_at", ""))
            if dt is None:
                writer.writerow(row)
                continue
            y = dt.year
            if y not in tables:
                tables[y] = build_calendar_table(y)
            row.update(timestamp_features(dt, tables[y]))
            writer.writerow(row)
            n += 1
    print(f"完成 -> {out_path}  ({n} 列加上時間/假日特徵)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, help="建當年日期對照表")
    ap.add_argument("--join", help="對含 pulled_at 的 CSV 加時間特徵")
    ap.add_argument("--out", default="joined.csv", help="--join 的輸出檔")
    args = ap.parse_args()
    if args.join:
        cmd_join(args.join, args.out)
    elif args.year:
        cmd_table(args.year)
    else:
        ap.error("請給 --year 或 --join")


if __name__ == "__main__":
    main()
