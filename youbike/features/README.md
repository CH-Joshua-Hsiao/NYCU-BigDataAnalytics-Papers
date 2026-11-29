# 特徵工程腳本

對應策略裡「疊加額外資訊」的 C（地理/捷運）與 B（時間/假日）層。皆免金鑰、可重跑、有快取。

## 1. 捷運鄰近特徵（static，每站一列）
```bash
python features/mrt_distance.py                       # 自動找最新本機 youbike 快照
python features/mrt_distance.py --stations <csv/gz>   # 指定站點來源
python features/mrt_distance.py --refresh-mrt         # 強制重抓捷運座標
```
- 捷運站座標來自 OpenStreetMap Overpass（`station=subway`，大台北 bbox），快取於 `mrt_stations.csv`（Overpass 偶爾 502，腳本會多端點重試）。
- 產出 `station_mrt_features.csv`：`dist_nearest_mrt_m, nearest_mrt, n_mrt_within_300m, n_mrt_within_500m`。
- 用站號 `sno` join 回時間序列即可（站點位置固定）。

## 2. 時間 / 假日特徵（per-timestamp）
```bash
python features/calendar_features.py --year 2026                         # 建日期對照表 calendar_2026.csv
python features/calendar_features.py --join <youbike.csv> --out out.csv  # 直接加特徵
```
- 假日來源：`ruyut/TaiwanCalendar`（GitHub，免金鑰），`is_holiday` = 非工作日（含週末與國定補假），`holiday_name` 為國定假日名稱，快取 `tw_calendar_YYYY.json`。
- join 會加上：`dow, is_weekend, is_holiday, is_workday, holiday_name, hour, hour_sin, hour_cos, is_morning_rush, is_evening_rush`。
- 也可 `import`：`build_calendar_table(year)` 與 `timestamp_features(dt, table)`。

> 天氣（D 層）不在這裡——由收集器即時收（雲端 `cloud_snapshot.py` / 本機 `collect_youbike.py`），分析時用最近的 `obs_time` 併回。
> 產出的 `*.csv` / `*.json` 快取建議加進 `.gitignore`（或自行決定是否入庫）。
