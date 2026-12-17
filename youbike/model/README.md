# YouBike 站點預測 — 模型與方法比較(模組說明)

本資料夾 (`youbike/model/`) 是「台北 YouBike 站點可用性預測 / 調車決策」的**建模與方法比較**程式碼。
這份 README 說明:**我做了什麼、為什麼這樣做、每支程式負責什麼、跑出來的結果、以及結論與下一步**。

> 建立日期:2026-12-15。執行環境:Windows 11 + RTX 3090 (24GB)、Python 3.11、
> lightgbm 4.7、torch 2.7+cu128、torch_geometric 2.6、pandas 2.2、scikit-learn 1.6。

---

## 1. 這次要解決的問題

把「預測」當引擎,上面疊一層「調車決策」:

- **核心預測**:每個站點未來 +15 / +30 / +60 分鐘的 **佔用率 occupancy ratio**
  (= `AvailableRentBikes / BikesCapacity`,0=空、1=滿)。
- **實務指標(頭條)**:未來這段時間內會不會 **缺車(empty,借不到車)**。
  這就是調車最關心的「要不要補車」的觸發訊號。
- **調車標籤(3 類)**:REFILL(快空了→補車)/ OK / REMOVE(快滿了→載走),
  由上面的預測延伸出來(見 §4)。

重點目標是做一個**公平、可重現的方法比較**:從最笨的基準,一路比到 LightGBM,再到 GNN,
回答「**哪個方法好、為什麼**」。

---

## 2. 資料來源(重要:改用隊友的資料)

這次**不是**用我們自己雲端/本機收集的那幾天資料,而是用隊友整理好的
`processed_2026-12-11.zip`:

- 一整年、**2025-11-30 ~ 2026-11-29**,共 2.97 億列、1826 個站。
- **2026-08-31 起是每分鐘一筆**(更早是約 5 分鐘)。
- 已經幫我們接好很多「額外資訊層」:每站到最近捷運出口距離、500m 內捷運站數、
  最近學校距離、最近氣象站、對應的天氣預報格點等。
- 解壓到一個**不會被清掉**的位置(不是暫存資料夾、也不進 git):
  `C:/NYCU/youbike_data/processed_2026-12-11/`

為了讓模型可以在合理記憶體/時間內跑完,也為了聚焦在「每分鐘高密度」的時段,
**這次比較只用 2026 年 11 月(4 週)**當實驗區間。整套程式可以換日期區間直接擴展到整年。

---

## 3. 資料前處理 Pipeline — `build_dataset.py`

把原始**不規則**的 TDX 快照,整理成模型能吃的**規則表格**。流程:

1. **讀取 + 分箱**:逐週讀入需要的欄位,把 `SrcUpdateTime` 無條件捨去到 **5 分鐘格點**,
   同一格點只留**最後一筆**(代表該時刻的狀態)。
2. **補成規則面板**:每個站補成連續的 5 分鐘時間軸,用前值填補
   (`ffill`,**最多補 30 分鐘**,避免把長時間斷線的洞「假裝」填滿)。
3. **接站點版本(容量 + 地理)**:站點的容量/座標會隨時間變動,所以用 `merge_asof`
   依「日期」接到當天有效的那個版本,算出 `occupancy_ratio`。
4. **接天氣**:每站對應最近的 CODiS 氣象站,取「**已結束的上一個整點**」的觀測
   (氣溫、濕度、累積雨量),符合「在時刻 t 只能用 t 之前已知的資料」。
5. **時間特徵**:一天內時刻的 sin/cos、星期幾、是否週末。
6. **落後 / 滾動特徵**:佔用率的 lag(0/5/10/15/30/60 分)、滾動平均與標準差(30/60 分)。
7. **多視野目標**(見 §4)。

輸出:`C:/NYCU/youbike_data/model_table_2026-11.parquet`(**約 1524 萬列、46 欄**,float32)。

執行(約 1 分鐘):
```bash
cd youbike/model
python build_dataset.py \
  --data-root C:/NYCU/youbike_data/processed_2026-12-11 \
  --weeks 2026-11-01_2026-11-07 2026-11-08_2026-11-14 2026-11-15_2026-11-21 \
          2026-11-22_2026-11-28 2026-11-29_2026-11-29 \
  --out C:/NYCU/youbike_data/model_table_2026-11.parquet
```

### 特徵分層(給 ablation 用)
| 層 | 欄位 |
|---|---|
| **temporal 時序** | `occ_lag0/5/10/15/30/60`、`occ_rollmean30/60`、`occ_rollstd30/60` |
| **calendar 行事曆** | `tod_sin`、`tod_cos`、`dow`、`is_weekend` |
| **geo 地理/靜態** | `BikesCapacity`、`PositionLat/Lon`、`mrt_distance_m`、`mrt_stations_500m`、`school_distance_m` |
| **weather 天氣** | 氣溫、相對濕度、累積雨量 |

---

## 4. 目標變數與「調車標籤」

對每個視野 h(15/30/60 分,對應 k = h/5 個格點):

- `y_occ_{h}`:t+h 時的佔用率(**回歸**目標)。
- `y_rent_{h}`:t+h 時的可借車數。
- **前向視窗最小值**(這是調車標籤的關鍵):
  - `y_fwdmin_rent_{h}` = (t, t+h] 之間**可借車數的最小值** → `<=0` 代表這段期間會 **缺車(REFILL)**。
  - `y_fwdmin_dock_{h}` = (t, t+h] 之間**可還車位的最小值** → `<=0` 代表會 **滿站(REMOVE)**。

用「視窗最小值」而不是「t+h 當下的值」,是因為調車要的是「**未來這段時間內會不會出事**」,
這樣警報會在真正缺車/滿站**提前約 h 分鐘**響起,才有時間調度。

> 注意:每個站在資料**最尾端**那段,未來視窗不完整。訓練/評估時會用 `y_fwdmin` 是否為 NaN
> 來**遮罩掉這些列**,避免把「看不到未來」誤標成「不會缺車」。

---

## 5. 切分方式(嚴格、不洗牌)

時間序列**絕不可以隨機洗牌**(會偷看未來)。採用**時間切分**:

- 訓練:`t < 2026-11-22`(11-01 ~ 11-21,約 21 天)
- 測試:`t >= 2026-11-22`(11-22 ~ 11-29,約 8 天)
- 測試集約 **410 萬列**;缺車比例約 11%(+30 分視野),是個**不平衡**問題。

---

## 6. 比較了哪些方法 — `run_compare.py` / `run_gnn.py`

由笨到強分層:

1. **persistence 慣性**:直接拿「現在的佔用率」當預測;缺車分數用「1 − 現在佔用率」。
2. **seasonal-mean 季節平均**:用訓練集算「(站 × 星期 × 時段)」的歷史平均佔用率 / 歷史缺車率。
3. **linear 線性**:Ridge(回歸)/ LogisticRegression(分類,`class_weight=balanced`)。
4. **LightGBM**(主力):梯度提升樹;分類用 `scale_pos_weight` 處理不平衡;並做**特徵分層 ablation**。
5. **ST-GNN 時空圖神經網路**(創新模型,見 §8)。

所有方法都在**同一個測試集、同一組指標**上評估,數字可直接比較。

指標:
- 回歸:**MAE、RMSE**(越低越好)。
- 分類(缺車):**ROC-AUC、PR-AUC、最佳 F1**(越高越好)。不平衡問題下 **PR-AUC 最具代表性**。

執行:
```bash
python run_compare.py --table C:/NYCU/youbike_data/model_table_2026-11.parquet --horizon 30
python run_gnn.py     --table C:/NYCU/youbike_data/model_table_2026-11.parquet --horizon 30 --epochs 12
python summarize.py   # 產生彙總表 + compare_methods.png
```

---

## 7. 結果

### 缺車預測 PR-AUC(越高越好)/ F1
| 方法 | +15 | +30 | +60 | F1 (15/30/60) |
|---|---|---|---|---|
| **LightGBM** | **0.841** | **0.821** | **0.800** | 0.766 / 0.735 / 0.706 |
| **ST-GNN** | 0.840 | 0.818 | 0.794 | 0.765 / 0.734 / 0.701 |
| persistence 慣性 | 0.739 | 0.720 | 0.691 | 0.742 / 0.670 / 0.616 |
| linear 線性 | 0.680 | 0.648 | 0.612 | 0.701 / 0.666 / 0.632 |
| seasonal 季節平均 | 0.333 | 0.350 | 0.384 | 0.383 / 0.409 / 0.446 |

### 佔用率回歸 RMSE(越低越好,+30 分)
| persistence | seasonal | linear | **LightGBM** | ST-GNN |
|---|---|---|---|---|
| 0.1259 | 0.2248 | 0.1221 | **0.1143** | 0.1198 |

### Ablation(LightGBM 逐層加特徵,+30 分缺車 PR-AUC / F1)
| 特徵層 | PR-AUC | F1 |
|---|---|---|
| temporal | 0.802 | 0.726 |
| + calendar | 0.803 | 0.729 |
| **+ geo** | **0.821** | **0.736** |
| + weather | 0.821 | 0.735 |

彙總圖:`youbike/model/compare_methods.png`。
CSV:`C:/NYCU/youbike_data/cmp_{reg,clf,ablation}_h{15,30,60}.csv`。

> §7 的 ablation 是**逐層疊加**(cumulative):每個變體都從頭重訓,特徵由少到多。
> 下面 §7.1 用**逐層拿掉**(leave-one-out)從另一個角度驗證,結論一致但更細緻。

---

## 7.1 進階 ablation:Leave-One-Out — `run_loo.py`

逐層疊加會受「加入順序」影響(先加的層會先把共享訊號吃掉)。**LOO** 改成:
先訓練**完整模型**,再**一次拿掉一整層**重訓,看少了它掉多少 → **與順序無關**。

| 拿掉的層 | PR-AUC | 相對完整模型 |
|---|---|---|
| (完整,23 特徵) | **0.8206** | — |
| − temporal | 0.463 | **−0.358(骨幹,模型崩潰)** |
| − geo | 0.804 | −0.0163 |
| − calendar | 0.810 | −0.0105 |
| − weather | 0.821 | +0.0008(雜訊,拿掉反而略升) |

**兩種方法一致**:temporal 是骨幹、geo 是最有用的外加層、weather ≈ 0(可直接拿掉)。
**LOO 多揭露一件事**:calendar 其實帶 **~+0.011**,逐層疊加因為把它排在 temporal 後面、
訊號重疊而低估成 +0.001。

```bash
python run_loo.py --table C:/NYCU/youbike_data/model_table_2026-11.parquet --horizon 30 \
    --out C:/NYCU/youbike_data/cmp_loo_h30.csv
```

> 投影片:`youbike/YouBike-LOO-ablation.pptx`(第 1 頁)。

---

## 7.2 準確度 × 地點 — `run_geo_breakdown.py`

既然 geo 幫助最大,就把測試集**按地理條件切片**看準在哪、難在哪
(用**不受盛行率影響**的 ROC-AUC 與佔用率 RMSE 當公平指標)。

依「到最近捷運的距離」(+30 分,完整模型):

| 距離 | ROC-AUC | 佔用率 RMSE | 缺車率 |
|---|---|---|---|
| ≤150 m(出口旁) | 0.955 | 0.122 | 16.4% |
| 150–400 m | 0.964 | 0.116 | 10.9% |
| 400–800 m | 0.966 | 0.115 | 10.4% |
| >800 m(較遠) | **0.974** | **0.103** | 7.3% |

- **越靠捷運越難預測**:車流翻動大 → ROC 下降、RMSE 上升。
- **最難**:三線以上的轉乘大站(PR 0.785 / ROC 0.958)。**最好量**:大容量站(>40 柱,RMSE 0.048 vs 小站 0.094)。
- ⚠️ **PR-AUC 在出口旁反而最高(0.84)純粹是因為那裡缺車更頻繁(16% vs 7%)**,跨地點比較要看 ROC-AUC + RMSE。

```bash
python run_geo_breakdown.py --table C:/NYCU/youbike_data/model_table_2026-11.parquet --horizon 30 \
    --out C:/NYCU/youbike_data/geo_breakdown_h30.csv
```

> 投影片:`youbike/YouBike-LOO-ablation.pptx`(第 2 頁)。

---

## 7.3 GEO 增益 × 距離:化解矛盾 — `run_geo_lift.py`

矛盾:**遠離捷運反而比較好預測,但 geo 又帶來最大準確度提升?** 把「**沒有 geo**
(temporal+calendar+weather)」與「**完整**」兩個模型逐桶相減:

| 距離 | ROC 沒geo→有geo | 佔用率 RMSE 降幅 |
|---|---|---|
| ≤150 m(出口) | 0.950 → 0.955(**+0.0051**) | **−5.5%** |
| 150–400 m | 0.959 → 0.964(+0.0044) | −2.7% |
| 400–800 m | 0.962 → 0.966(+0.0045) | −3.0% |
| >800 m(遠) | 0.969 → 0.974(+0.0047) | −2.8% |
| 全體 | 0.961 → 0.966(+0.0046) | −3.3% |

**不矛盾,是兩個不同問題**:(1)**難度**由車流變異決定——遠站就算沒有 geo
(ROC 0.950→0.969)本來就較易;(2)**geo 的邊際價值**是「在各地疊加一層準確度,並在
最 volatile 的捷運出口削掉最多誤差(−5.5%)」。機制:`lat/lon + capacity + mrt_distance`
給每個站一個**指紋**與正確的容量尺度,在需求越獨特的站越有用。

```bash
python run_geo_lift.py --table C:/NYCU/youbike_data/model_table_2026-11.parquet --horizon 30 \
    --out C:/NYCU/youbike_data/geo_lift_h30.csv
```

> 投影片:`youbike/YouBike-LOO-ablation.pptx`(第 3 頁)。

---

## 8. GNN 設計與結果

**架構**(`run_gnn.py` 的 `STGNN`):

- **圖**:節點 = 站點;邊 = 用站點座標算 haversine 距離取 **8 近鄰(k-NN)**,
  以高斯核依距離加權(靜態圖,全時段共用)。
- **節點輸入**:最近 **60 分鐘(12 步)佔用率序列** + 靜態/地理特徵 + 時刻特徵。
- **時間編碼**:每個節點用 **GRU** 把 12 步序列壓成向量。
- **空間傳遞**:**2 層 GraphSAGE** 讓鄰近站點互相傳遞訊息(含殘差)。
- **兩個輸出頭**:佔用率(回歸)、缺車(分類),多工一起訓練。
- 在 **RTX 3090** 上訓練,約 **15 秒/epoch**,12 epoch 就收斂。

**結果:GNN 跟 LightGBM 幾乎打平,但沒有贏。** 三個視野都是「LightGBM 些微領先、GNN 緊追」。

**為什麼 GNN 沒贏(這是很好的報告論點,不是失敗):**
1. 「向鄰居借資訊」的空間訊號,**其實已經被 geo 特徵涵蓋**(到捷運距離、座標),
   而 LightGBM 本來就吃這些 → ablation 也顯示 geo 是主要加分來源。
2. 在 15~60 分這種**短視野**,一個站**自己最近的狀態**就已經很會預測了,鄰居幫助有限。
3. GNN 通常在**長視野、歷史稀疏、新站冷啟動**時才明顯勝出;我特地測了 +60,差距依然沒有拉開。

---

## 9. 結論與建議

- **主力用 LightGBM**:最快、數字最好、有特徵重要度可解釋;**ablation 表**當作核心證據
  (證明「疊加額外資訊層」有幫助,特別是地理層)。
- **GNN 當創新模型**,並**誠實呈現**這個發現:*「調好的梯度樹能與時空 GNN 打平,因為空間訊號
  已經包含在工程化的地理特徵裡」* — 這比硬凹 GNN 贏更有說服力、也更成熟。
- 要在報告強調的重點:
  - ML 對比 naive 的**優勢會隨視野拉長而變大**(F1 差距:+15 分 +0.024 → +60 分 +0.090)。
  - **天氣在單一個月幾乎沒貢獻**,預期跨季節/下雨事件才會顯現(值得說明,不是 bug)。
  - **注意**:樹模型的特徵重要度會**高估高基數的經緯度**(其實是在記住「哪個站」)。

### 已知限制
- 只用了 11 月 4 週;天氣與季節效果需要更長區間才公平。
- 調車標籤是**我們自己事後觀測的缺車**推出來的 **proxy**,不是官方真實調度紀錄。
- 氣象只用了氣溫/濕度/雨量三項;C0 測站部分欄位本來就沒有。

### 下一步(可選)
1. 把最佳模型接上 **REFILL/OK/REMOVE 決策層 + 最近供給配對**,畫在 Streamlit 地圖上。
2. GNN 加碼:更長視野、可學習的邊、放更多週/跨季節資料,給空間結構與天氣公平機會。
3. 整理成英文投影片頁(期末繳交 ≤15 頁)。

---

## 10. 檔案清單

| 檔案 | 功能 |
|---|---|
| `build_dataset.py` | 原始快照 → 5 分鐘面板 + 特徵 + 多視野目標,輸出建模表 |
| `run_compare.py` | persistence / seasonal / linear / LightGBM + 逐層疊加 ablation,輸出比較表與 CSV |
| `run_loo.py` | Leave-one-out ablation(逐層拿掉,§7.1) |
| `run_geo_breakdown.py` | 準確度 × 地點(捷運距離 / 密度 / 容量切片,§7.2) |
| `run_geo_lift.py` | GEO 增益 × 距離(沒geo vs 完整,§7.3) |
| `run_gnn.py` | 時空 GNN(GRU + GraphSAGE),同切分同指標評估 |
| `build_decision_table.py` | 由最佳模型產生 REFILL/OK/REMOVE 調車決策表(給 Streamlit app) |
| `summarize.py` | 彙總各視野結果 + 產生 `compare_methods.png` |
| `compare_methods.png` | 投影片用比較圖(排名 + 跨視野趨勢) |
| `README.md` | 本文件 |

### 投影片(在 `youbike/`)
| 檔案 | 說明 |
|---|---|
| `YouBike-Final-5min.pptx` | 5 分鐘期末報告(動機 / 資料 / 方法 / 結果 + backup 附錄) |
| `YouBike-LOO-ablation.pptx` | 進階分析 3 頁:LOO、準確度×地點、GEO 增益×距離(§7.1–7.3) |

> 建模表與 CSV 放在 `C:/NYCU/youbike_data/`(檔案大,**不進 git**)。

### 在另一台電腦續跑
程式碼在 git、**資料不在**。到新機器後:

1. 下載並解壓隊友的 `processed_2026-12-11.zip` 到某個資料夾(例:`D:/youbike_data/processed_2026-12-11`)。
2. 所有腳本的資料路徑都是**參數**,直接指到你的位置即可,例如:
   ```bash
   python build_dataset.py --data-root D:/youbike_data/processed_2026-12-11 \
       --weeks 2026-11-01_2026-11-07 ... --out D:/youbike_data/model_table_2026-11.parquet
   python run_compare.py --table D:/youbike_data/model_table_2026-11.parquet --horizon 30
   python run_gnn.py     --table D:/youbike_data/model_table_2026-11.parquet --horizon 30
   python build_decision_table.py --table D:/youbike_data/model_table_2026-11.parquet \
       --data-root D:/youbike_data/processed_2026-12-11 --out D:/youbike_data/decision_table_h30.parquet
   ```
3. Streamlit app 讀 `YOUBIKE_DATA` 環境變數(預設 `C:/NYCU/youbike_data`):
   ```bash
   set YOUBIKE_DATA=D:/youbike_data        # PowerShell: $env:YOUBIKE_DATA="D:/youbike_data"
   streamlit run youbike/app/rebalance_map.py
   ```
4. 需要的套件:`pandas pyarrow numpy scikit-learn lightgbm torch torch_geometric streamlit pydeck joblib`
   (GNN 要 CUDA 版 torch 才會用到 GPU;沒有 GPU 也能跑,只是慢)。
