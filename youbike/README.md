# YouBike 2.0 台北市即時資料收集器

每 5 分鐘抓一次台北市 YouBike 2.0 全站即時狀態，存成固定時間格點的時間序列，
用於後續的借還需求預測。

## 資料來源
- 官方即時 API（每分鐘更新、免費、政府資料開放授權 v1.0）：
  `https://tcgbusfs.blob.core.windows.net/dotapp/youbike/v2/youbike_immediate.json`
- 這是「即時快照」，沒有歷史資料集，需自行定時抓取累積。

## 使用方式（桌機）
需求：Python 3.9+、`requests`

```bash
pip install requests
cd youbike
python collect_youbike.py
```

- 每 5 分鐘抓一筆，按日期存成 `data/youbike_YYYY-MM-DD.csv`。
- 心跳與錯誤記錄在 `collector.log`。
- 重啟後會自動續寫當天檔案；程式會自己補扣抓取耗時以維持固定間隔。
- 停止：`Ctrl+C`。

### 讓它長期常駐（建議）
桌機要連續收集好幾天，建議用 **Windows 工作排程器**設成開機自動執行，
或直接讓這支程式在一個常開的終端機 / screen 視窗裡跑。

## 輸出欄位
| 欄位 | 說明 |
|---|---|
| `pulled_at` | 本機抓取時間（固定 5 分鐘格點） |
| `sno` | 站點代號 |
| `sna` / `sarea` | 站名 / 行政區 |
| `Quantity` | 站點總車柱數 |
| `available_rent_bikes` | 可借車數（預測目標） |
| `available_return_bikes` | 可還空位數 |
| `act` | 營運狀態（1=正常） |
| `infoTime` | 官方資料時間戳 |
| `latitude` / `longitude` | 經緯度 |

> 收集到的 `data/` 與 `collector.log` 已在 `.gitignore` 排除，不會進版控。
> 每台機器各自收集自己的資料。
