"""
訓練與評估骨架：baseline + LightGBM + 消融研究。

流程：
  1) 時間切分（前段訓練、後段測試，絕不隨機洗牌）
  2) Baselines：Persistence（維持現值）、Historical average（同站×星期×小時均值）
  3) LightGBM 消融：A → +B → +C → +D → +E 逐層加特徵
  4) 指標：占用率 MAE/RMSE、換算車輛數 MAE、缺車(stockout) F1

用法：
  python pipeline/train.py --supervised pipeline/supervised.parquet --test-frac 0.25
輸出：pipeline/results.csv（消融表，直接貼進報告）
"""
import argparse
import pathlib

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, f1_score

from make_supervised import build_supervised  # noqa: F401  (方便直接從面板建樣本)

HERE = pathlib.Path(__file__).parent
ABLATION = ["A_history", "B_calendar", "C_geo_mrt", "D_weather", "E_neighbors"]


def time_split(df, test_frac):
    cut = df["time_bin"].quantile(1 - test_frac)
    train = df[df["time_bin"] <= cut]
    test = df[df["time_bin"] > cut]
    return train, test, cut


def _metrics(name, y_occ, pred_occ, quantity, y_empty):
    pred_occ = np.clip(pred_occ, 0, 1)
    mae = mean_absolute_error(y_occ, pred_occ)
    rmse = mean_squared_error(y_occ, pred_occ) ** 0.5
    mae_bikes = mean_absolute_error(y_occ * quantity, pred_occ * quantity)
    pred_empty = ((pred_occ * quantity).round() <= 0).astype(int)
    f1 = f1_score(y_empty.astype(int), pred_empty, zero_division=0)
    return {"model": name, "MAE_occ": round(mae, 4), "RMSE_occ": round(rmse, 4),
            "MAE_bikes": round(mae_bikes, 3), "stockout_F1": round(f1, 3)}


def infer_group_cols(sup):
    # 以欄名還原每個特徵群（與 make_supervised 對齊）
    from make_supervised import CAL_COLS, GEO_COLS, WX_COLS
    hist = [c for c in sup.columns if c == "occ" or c.startswith("occ_")]
    return {
        "A_history": hist,
        "B_calendar": [c for c in CAL_COLS if c in sup],
        "C_geo_mrt": [c for c in GEO_COLS if c in sup],
        "D_weather": [c for c in WX_COLS if c in sup],
        "E_neighbors": [c for c in ["neighbor_mean_occ"] if c in sup],
    }


def run(sup: pd.DataFrame, test_frac=0.25):
    if len(sup) < 50:
        print(f"⚠ 樣本太少（{len(sup)} 列），資料累積幾天後再跑。先確認管線能跑通即可。")
    train, test, cut = time_split(sup, test_frac)
    print(f"切分點 time_bin={cut} | 訓練 {len(train):,} / 測試 {len(test):,}")
    if len(train) == 0 or len(test) == 0:
        print("⚠ 訓練或測試為空，無法評估（資料時間跨度還不夠）。管線已跑通。")
        return pd.DataFrame()

    q = test["Quantity"].to_numpy()
    yocc = test["y_occ"].to_numpy()
    yempty = test["y_is_empty"].to_numpy()
    rows = []

    # --- Baseline 1: persistence（預測 = 當前 occ）---
    rows.append(_metrics("baseline:persistence", yocc, test["occ"].to_numpy(), q, yempty))

    # --- Baseline 2: historical average（同站 × 星期 × 小時 均值）---
    train = train.assign(_hr=train["time_bin"].dt.hour, _dow=train["time_bin"].dt.dayofweek)
    test = test.assign(_hr=test["time_bin"].dt.hour, _dow=test["time_bin"].dt.dayofweek)
    ha = train.groupby(["sno", "_dow", "_hr"])["y_occ"].mean().rename("ha_pred")
    pred = test.merge(ha, on=["sno", "_dow", "_hr"], how="left")["ha_pred"]
    pred = pred.fillna(train["y_occ"].mean()).to_numpy()
    rows.append(_metrics("baseline:hist_avg", yocc, pred, q, yempty))

    # --- LightGBM 消融 ---
    try:
        import lightgbm as lgb
    except Exception:
        print("（未安裝 lightgbm，略過 ML 消融：pip install lightgbm）")
        return pd.DataFrame(rows)

    groups = infer_group_cols(sup)
    used = []
    for gname in ABLATION:
        cols = groups.get(gname, [])
        if not cols:
            continue
        used += cols
        Xtr = train[used].to_numpy(dtype=float)
        Xte = test[used].to_numpy(dtype=float)
        ytr = train["y_occ"].to_numpy(dtype=float)
        model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05,
                                  num_leaves=31, subsample=0.8,
                                  colsample_bytree=0.8, random_state=0, n_jobs=-1)
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        label = "LGBM:" + "+".join(g[0] for g in ABLATION[:ABLATION.index(gname) + 1]
                                   if groups.get(g))
        rows.append(_metrics(label, yocc, pred, q, yempty))

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--supervised", default=str(HERE / "supervised.parquet"))
    ap.add_argument("--panel", default=None, help="改由面板即時建樣本")
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--lags", type=int, default=12)
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--out", default=str(HERE / "results.csv"))
    a = ap.parse_args()

    if a.panel:
        sup, _ = build_supervised(pd.read_parquet(a.panel), a.horizon, a.lags)
    else:
        sup = pd.read_parquet(a.supervised)
    sup["time_bin"] = pd.to_datetime(sup["time_bin"])

    res = run(sup, a.test_frac)
    if not res.empty:
        pd.set_option("display.width", 160)
        print("\n=== 消融結果（越低越好；stockout_F1 越高越好）===")
        print(res.to_string(index=False))
        res.to_csv(a.out, index=False)
        print(f"\n已存 -> {a.out}")


if __name__ == "__main__":
    main()
