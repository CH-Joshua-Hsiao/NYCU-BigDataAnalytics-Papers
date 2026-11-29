# data 分支（自動收集，請勿手動編輯）

此分支由 GitHub Actions workflow `collect.yml` 每 5 分鐘自動寫入，
請勿在此分支手動 commit（會與自動 push 衝突）。

## 結構
- `youbike/YYYY-MM-DD/HHMMSS.csv.gz` — 全站即時快照（gzip CSV）
- `weather/YYYY-MM-DD/HHMMSS.csv`    — 台北 4 點 Open-Meteo 即時天氣

時間皆為台北時間 (UTC+8)，實際抓取時刻以檔案內 `pulled_at` 欄為準。
分析時把某日所有快照 glob 起來 concat 即可。
