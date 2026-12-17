# NYCU 巨量資料分析（Big Data Analytics）

陽明交大巨量資料分析課程的作業與專題程式碼，分成兩個部分：

| 目錄 | 內容 | 說明 |
|---|---|---|
| [`youbike/`](youbike/) | **期末專題** — 台北 YouBike 站點可用性預測 + 調車決策 | 本學期主軸 |
| [`paper/`](paper/) | **論文報告** — 兩篇 2026 推薦系統論文的導讀與投影片 | 期中作業 |

---

## 期末專題：YouBike 站點預測與調車

> **題目**：預測台北市每個 YouBike 2.0 站點未來 +15 / +30 / +60 分鐘的
> **佔用率**與**會不會缺車**，並在上面疊一層「要不要調車（REFILL / OK / REMOVE）」的決策。

### 流程一覽

```
即時資料收集 → 特徵工程 → 建模表 → 方法比較 + ablation → 決策層 → 地圖視覺化
collect_* / cloud_*   features/   model/build_dataset   model/run_*      model/decision   app/ · flowmap/
```

### 子目錄

| 目錄 | 負責 | 重點 |
|---|---|---|
| [`youbike/`](youbike/README.md) | 即時資料收集器 | 每 5 分鐘抓全站快照（本機 + GitHub Actions 雲端，資料存 `data` 分支） |
| [`youbike/features/`](youbike/features/README.md) | 特徵工程 | 到最近捷運距離 / 500m 捷運站數、學校距離、行事曆（台灣假日、尖峰）|
| [`youbike/model/`](youbike/model/README.md) | **建模與方法比較** | persistence → seasonal → linear → **LightGBM** → **ST-GNN**；逐層疊加 + **LOO** ablation、**準確度 × 地點**、**GEO 增益 × 距離** |
| [`youbike/pipeline/`](youbike/pipeline/README.md) | 早期監督式管線 | 建模表與訓練的前身版本 |
| [`youbike/app/`](youbike/app/README.md) | Streamlit 地圖 | 缺車熱點圖、調車配對地圖 |
| [`youbike/flowmap/`](youbike/flowmap/README.md) | 互動流向地圖 | 借還流量 / 預測 / 兩點行程主線（純前端，可離線）|

### 主要結果（+30 分缺車預測，測試集約 410 萬列）

| 方法 | PR-AUC | 佔用率 RMSE |
|---|---|---|
| **LightGBM**（主力）| **0.821** | **0.1143** |
| ST-GNN（創新模型）| 0.818 | 0.1198 |
| persistence 慣性 | 0.720 | 0.1259 |
| seasonal 季節平均 | 0.350 | 0.2248 |

- **特徵分層 ablation**：temporal 是骨幹，**geo 是最有用的外加層**，weather 在單月 ≈ 0。
- **ST-GNN 與 LightGBM 幾乎打平但沒贏** —— 因為空間訊號已被工程化的地理特徵涵蓋（誠實呈現，不硬凹）。
- 進階分析（`YouBike-LOO-ablation.pptx`）：LOO 驗證、**越靠捷運越難預測**、**geo 在 volatile 的捷運出口削掉最多誤差**。

詳見 [`youbike/model/README.md`](youbike/model/README.md)。

### 投影片
| 檔案 | 說明 |
|---|---|
| `youbike/YouBike-Final-5min.pptx` | 5 分鐘期末報告（動機 / 資料 / 方法 / 結果 + backup 附錄）|
| `youbike/YouBike-LOO-ablation.pptx` | 進階分析 3 頁（LOO、準確度 × 地點、GEO 增益 × 距離）|

---

## 資料不進版控

- 收集到的即時資料、衍生特徵、建模表、CSV 結果都**不進 git**（見 `.gitignore`）。
- 隊友整理好的 `processed_2026-12-11.zip`（約 1.3 GB，一整年快照）也**不進 git**；
  在每台機器各自下載、解壓到一個固定位置（例：`C:/NYCU/youbike_data/`），
  腳本的資料路徑都是參數，指到你的位置即可。
- 詳細「在另一台電腦續跑」步驟見 [`youbike/model/README.md`](youbike/model/README.md) §10。

---

## 論文報告（期中）

兩篇 2026 推薦系統論文的中文導讀、詳解與自動產生的投影片，見 [`paper/README.md`](paper/README.md)：

- **Paper A** — LISRec（KDD '26）：用物品語意建捷徑圖，濾掉歷史點擊雜訊。
- **Paper B** — Stage-wise 新聞推薦（WWW '26）：用時段子圖 + LSTM/attention 建模興趣演變。
