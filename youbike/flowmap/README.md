# YouBike 台北站點車流互動地圖（flowmap）

一個**單頁、自帶資料**的互動地圖，把台北 YouBike 2.0 站點畫在真實街道底圖上，
結合「一天的車流動態」與「各站 +30 分鐘預測」，最後接到「借車 / 還車行程建議」。

> 線上版（Claude Artifact，私人）：
> https://claude.ai/artifact/5EwHgh2WRzDdxJKfoRfpyd

這份 README 讓**另一台電腦可以接手**：看懂結構、重跑資料、重新發佈。

---

## 1. 它能做什麼（5 個模式）

上方「模式列」切換：

| 模式 | 看什麼 | 資料 |
|---|---|---|
| **存量** | 每站可借車輛 ÷ 容量（紅=缺車 → 灰=平衡 → 藍=滿站），逐 15 分鐘播放 | 實際 |
| **車流** | 每站近 15 分鐘的淨進出（藍環=進車、紅環=出車） | 實際 |
| **流向** | 800m 網格的**推估流向場**（橙色箭頭，由變空區指向變滿區，重力模型） | 推估 |
| **區域** | 把站點切成區域節點看**區間流向**：`粗/中/細`＝車位加權分群(30/50/80)；`行政區`＝真實台北市 12 區界 | 推估 |
| **建議** | 點 **①出發(借車)** 與 **②終點(還車)** 兩點、各自框範圍，依 **+30 分預測**推薦最穩的站 | **預測** |

共同操作：▶ 播放、時間軸、滾輪縮放 / 拖曳平移 / 雙擊放大、右上 `+ − ⤢`、
街道底圖開關、搜尋站名、只看缺車/滿站。

### 重要的資料誠實說明
- **存量 / 車流 / 流向 / 區域**：用 **2025-12-09（週二）** 的實際資料。
- **建議（預測）**：用**保留測試日 2026-11-24（週二）** 的 LightGBM **out-of-sample** +30 分鐘預測
  （不是在訓練集上看答案，所以可信）。
- 兩者都是「週二 + 一天的時刻」，可對照，但**日期不同**。時間軸＝該時刻；預測描述該時刻 +30 分的到站狀況。
- 流向 / 區域的箭頭是**由站點存量變化推估的趨勢**，**不是真實騎乘 OD 軌跡**（資料沒有逐筆租借起訖）。
- 街道與行政區界 © OpenStreetMap 貢獻者（ODbL），頁面已標註。

---

## 2. 檔案結構

```
youbike/flowmap/
  index.html          # 完整的單頁應用（HTML/CSS/JS，canvas 繪圖，無框架）
  ubike_flow.json     # 存量/車流/流向/區域用：每站 15-min 可借車輛（2025-12-09）
  basemap.json        # 街道 + 河流幾何（OSM，簡化）
  nodes.json          # 車位加權分群節點（30/50/80 三種）
  districts.json      # 台北市 12 行政區界 + 各區彙總
  predict.json        # 建議用：每站 +30 分預測（2026-11-24，含 p_empty/p_full/pred_bikes）
  build/              # 從原始資料「重新產生」上面 5 個 JSON 的腳本
    01_build_flow.py
    02_build_basemap.py
    03_build_nodes.py
    04_build_districts.py
    05_build_predict.py
  README.md
```

`index.html` 啟動時 `fetch()` 這 5 個 JSON（同目錄相對路徑）。整頁不連任何外部圖磚，
所以可離線、可攜。

---

## 3. 在另一台電腦接手

### A. 只要「看 / 改外觀 / 重新發佈」——不需要原始資料
5 個 JSON 已經在 repo 裡，`git pull` 後即可：

**本機預覽**（必須用小型靜態伺服器，`file://` 直開會被瀏覽器擋住 fetch）：
```bash
cd youbike/flowmap
python -m http.server 8000
# 瀏覽器開 http://localhost:8000/
```

**重新發佈到 Claude Artifact**：請 Claude Code 把這個資料夾重新 publish
（index.html + 5 個 json），或在 claude.ai 的 artifact 頁面上傳更新。
改 `index.html` 就能調整外觀 / 行為，不必動資料。

### B. 要「換資料日期 / 更新到新資料」——需要原始資料
需要以下來源（**不在 git**，自行下載放好）：
- 隊友 processed 資料：`$YOUBIKE_DATA/processed_2026-12-11/data/processed/`
  （`bike_availability/<week>.parquet`、`bike_station.parquet`）
- 預測表：`$YOUBIKE_DATA/decision_table_h30.parquet`
  （由 `youbike/model/build_decision_table.py` 產生，見 `youbike/model/README.md`）

設定資料根目錄（預設 `C:/NYCU/youbike_data`）：
```bash
export YOUBIKE_DATA=/path/to/youbike_data      # Windows PowerShell: $env:YOUBIKE_DATA="C:/..."
```

重跑（有相依順序，02/04 需要網路連 OSM Overpass）：
```bash
cd youbike/flowmap
python build/01_build_flow.py      --day 2025-12-09 --week 2025-12-07_2025-12-13
python build/02_build_basemap.py                      # 道路/河流（OSM）
python build/03_build_nodes.py                        # 需要先有 ubike_flow.json
python build/04_build_districts.py                    # 需要 ubike_flow.json + 網路
python build/05_build_predict.py   --day 2026-11-24   # 需要 decision_table_h30.parquet
```
相依關係：`01 → 03、04`；`05` 獨立（讀 decision_table）；`02` 獨立。

---

## 4. 環境

Python 3.11，套件：
```
pandas, numpy, pyarrow, scikit-learn
```
（`02/04` 另用標準庫 `urllib` 連 OpenStreetMap Overpass API，無需金鑰。）

安裝：
```bash
pip install pandas numpy pyarrow scikit-learn
```

---

## 5. 設計重點（給要改程式的人）

- 投影：等距圓柱投影，經度乘 `cos(latMid)` 校正，依 canvas 等比縮放置中。
- 縮放平移：站點座標與底圖共用 `z`（倍率）+ `panX/panY`（平移）；
  站點標記大小固定、只有位置和底圖隨縮放。底圖用離屏 canvas 畫一次再貼上，動畫才順。
- 顏色：存量/區域用紅↔灰↔藍的 diverging；建議模式改用紅→黃→綠的「成功機率」色階。
- 流向/區域箭頭：重力模型 `w = Δ流入 · exp(-距離/λ)`（流向 λ=1.6km、區域 λ=2.4~3.5km），
  來源(變空)依權重指向鄰近匯(變滿)。
- 建議排序：範圍內、預測仍可用(≥1)者優先，再依成功機率高→距離近。

---

## 6. 可延伸

- 兩點之間畫行程主線、顯示直線距離 / 粗估騎乘時間。
- 終點預測時間依距離自動後推（更遠用更長的預測視界）。
- 若取得**真實逐筆租借 OD**，把「流向/區域」的推估換成真實流線。
- 把所有模式統一到同一天同資料（目前動畫與預測分屬兩個週二）。
