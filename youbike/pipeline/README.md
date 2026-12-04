# 訓練管線（骨架）

三步：收集的快照 → 對齊面板（含特徵）→ 監督式樣本 → baseline + LightGBM 消融。

> 資料還在累積中，現在跑只是驗證管線能通；累積幾天後 horizon 才有意義。

## 前置
```bash
pip install pandas numpy scikit-learn lightgbm pyarrow   # 都已驗證可用
python features/mrt_distance.py          # 先產生 station_mrt_features.csv (C 層)
```
雲端資料先取回：`git fetch origin data && git worktree add ../ybdata data`

## 三步
```bash
# 1) 組裝對齊面板（youbike + 捷運 + 假日 + 天氣）
python pipeline/dataset.py --data-dir ../ybdata --out pipeline/panel.parquet
#    （用本機資料就 --data-dir data）

# 2) 建監督式樣本：lags 回看 60 分鐘、預測 +30 分鐘
python pipeline/make_supervised.py --panel pipeline/panel.parquet \
       --horizon 6 --lags 12 --out pipeline/supervised.parquet

# 3) 訓練 + 消融（輸出 pipeline/results.csv）
python pipeline/train.py --supervised pipeline/supervised.parquet --test-frac 0.25
```

## 特徵群（消融逐層加入）
| 群 | 內容 |
|---|---|
| A 歷史 | occ 當前值、occ_lag_1..L、滾動平均、變化率 |
| B 時間 | hour_sin/cos、dow、週末、假日、尖峰 |
| C 地理/捷運 | lat/lon、容量、到最近捷運距離、500m 內捷運數 |
| D 天氣 | 溫度、降雨、濕度、風速（指派最近天氣點） |
| E 鄰居 | k 最近站當下 occ 平均 |

## 目標與指標
- 回歸目標：t+horizon 的占用率 `occ`（= 可借車 / 總車柱）；指標 `MAE_occ`、`RMSE_occ`、換算車輛數 `MAE_bikes`。
- 調車決策（主軸，助教建議）：看未來 h 格「窗內最小值」會不會觸底 →
  - `y_need_refill` 會缺車（可借車觸 0）→ 需補車
  - `y_need_remove` 會爆滿（可還柱觸 0）→ 需收車
  - `y_rebalance_class` 0=OK / 1=REFILL / 2=REMOVE；severity：`y_future_min_rent`、`y_future_min_dock`
  - 指標：各類 F1（聚焦稀有但重要的 REFILL/REMOVE）、PR-AUC；「從哪邊調」= REMOVE 源站就近配對 REFILL 匯站。
  - ⚠ 此為 **proxy 標籤**（用自己收的未來真實狀態推得），非官方實際調度紀錄；VRP 最佳路徑不在範圍。
- 切分：嚴格**時間切分**（前段訓練、後段測試，不洗牌）。

## 下一步（骨架 → 完整）
- [ ] `train.py` 加調車需求分類評估（各類 F1，REFILL/REMOVE 為主）
- [ ] 多 horizon（+15/30/60）各跑一輪，比較表
- [ ] 分情境評估：捷運旁 vs 非、尖峰 vs 離峰、雨天 vs 晴天
- [ ] 進階模型：ST-GNN / TFT 接到同一評估介面
- [x] Streamlit 地圖 demo（缺車風險）骨架 → `app/stockout_map.py`（即時版；predict_risk() 是接真模型的接口）

> `panel.parquet` / `supervised.parquet` / `results.csv` 等產出已在 `.gitignore` 排除。
