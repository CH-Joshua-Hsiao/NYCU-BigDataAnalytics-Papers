# 缺車風險地圖 demo（骨架）

即時版的「哪些站快沒車 / 快爆滿」地圖，當作期末成果的互動展示。

## 跑起來
```bash
pip install streamlit pydeck pandas numpy requests
python features/mrt_distance.py          # （可選）先產生捷運特徵，地圖才有捷運篩選
streamlit run app/stockout_map.py
```
瀏覽器會開 `localhost:8501`。資料每 60 秒快取一次（`@st.cache_data(ttl=60)`）。

## 這個骨架做了什麼
1. 直接抓 YouBike 2.0 全站即時狀態（**不需**累積資料，隨開隨跑）。
2. 併上 C 層捷運靜態特徵（`features/station_mrt_features.csv`，有就併，用於「捷運 500m 內」篩選）。
3. `predict_risk()` 以**當下占用率的透明規則**算每站風險：
   - `occ = 可借車 / 總車柱`
   - `risk_empty = (0.15 − occ)/0.15`（occ 越低越可能沒車）
   - `risk_full  = (occ − 0.85)/0.15`（occ 越高越可能爆滿）
   - `risk = max(兩者)`，地圖以綠→黃→紅上色。
4. 側欄可依風險類型、風險門檻、站容量、行政區、捷運鄰近篩選；右側列出風險最高的站。

## 接上真模型（唯一要改的地方）
把 `predict_risk(df)` 換成：載入訓練好的模型（`pipeline/train.py` 產出的），
對每站預測 **t+horizon 的 `occ`**，再據此算 `risk_empty / risk_full`（即未來缺車/爆滿機率）。
函式的輸入（站點 df）與輸出欄位（`risk_empty, risk_full, risk`）不變，介面其餘部分都不用動。
