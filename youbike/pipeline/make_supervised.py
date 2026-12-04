"""
監督式樣本建構：從對齊面板做出 (X, y) 的學習表。

對每站的時間序列：
  - A 歷史：occ 當前值、occ_lag_1..L、滾動平均、變化率
  - E 鄰居：k 個最近站當下 occ 的平均（在地借還潮流）
  - 目標：t + horizon 的 occ（換算回車輛數、是否缺車/滿站）
  - 調車決策標籤：未來 h 格內會不會觸底 → 要不要調車、往哪個方向
      y_need_refill  未來會缺車（可借車觸 0）→ 需補車
      y_need_remove  未來會爆滿（可還柱觸 0）→ 需收車
      y_rebalance_class  0=OK / 1=REFILL（補）/ 2=REMOVE（收）
    ※ 這是用「自己收的未來真實狀態」推出的 proxy 標籤，非官方實際調度紀錄。

用法：
  python pipeline/make_supervised.py --panel pipeline/panel.parquet \
      --horizon 6 --lags 12 --out pipeline/supervised.parquet
  # horizon 6 格 = +30 分鐘；lags 12 格 = 回看 60 分鐘

也可 import：build_supervised(panel_df, horizon, lags, k) -> df, FEATURE_GROUPS
"""
import argparse
import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent

CAL_COLS = ["hour_sin", "hour_cos", "dow", "is_weekend", "is_holiday",
            "is_workday", "is_morning_rush", "is_evening_rush"]
GEO_COLS = ["latitude", "longitude", "Quantity",
            "dist_nearest_mrt_m", "n_mrt_within_300m", "n_mrt_within_500m"]
WX_COLS = ["temperature_2m", "relative_humidity_2m", "precipitation",
           "rain", "wind_speed_10m"]


def _neighbor_mean_occ(panel: pd.DataFrame, k: int) -> pd.Series:
    """每個 (time_bin, sno) 的 k 最近站 occ 平均。回傳對齊 panel.index 的 Series。"""
    from sklearn.neighbors import NearestNeighbors
    coords = (panel.dropna(subset=["latitude", "longitude"])
                   .groupby("sno")[["latitude", "longitude"]].first())
    snos = coords.index.to_numpy()
    if len(snos) <= 1:
        return pd.Series(np.nan, index=panel.index)
    kk = min(k + 1, len(snos))
    nn = NearestNeighbors(n_neighbors=kk).fit(coords.values)
    _, idx = nn.kneighbors(coords.values)      # 第 0 個是自己
    neigh = {snos[i]: snos[idx[i][1:]] for i in range(len(snos))}

    piv = panel.pivot_table(index="time_bin", columns="sno", values="occ")
    col_pos = {s: j for j, s in enumerate(piv.columns)}
    M = piv.to_numpy(dtype=float)              # T x S
    out = np.full(M.shape, np.nan)
    for s in piv.columns:
        cols = [col_pos[n] for n in neigh.get(s, []) if n in col_pos]
        if cols:
            with np.errstate(invalid="ignore"):
                out[:, col_pos[s]] = np.nanmean(M[:, cols], axis=1)
    nm = pd.DataFrame(out, index=piv.index, columns=piv.columns)
    nm = nm.reset_index().melt(id_vars="time_bin", var_name="sno",
                               value_name="neighbor_mean_occ")
    merged = panel[["time_bin", "sno"]].merge(nm, on=["time_bin", "sno"], how="left")
    return merged["neighbor_mean_occ"].to_numpy()


def _fwd_window_min(s: pd.Series, h: int) -> pd.Series:
    """每個位置 i -> min(s[i+1 .. i+h])：未來 h 格（不含當下）的最小值。"""
    a = s.shift(-1)                                   # a[i] = s[i+1]
    return a[::-1].rolling(h, min_periods=1).min()[::-1]


def build_supervised(panel: pd.DataFrame, horizon=6, lags=12, k=5):
    df = panel.sort_values(["sno", "time_bin"]).copy()
    g = df.groupby("sno", sort=False)

    # A 歷史
    hist_cols = ["occ"]
    for l in range(1, lags + 1):
        df[f"occ_lag_{l}"] = g["occ"].shift(l)
        hist_cols.append(f"occ_lag_{l}")
    df["occ_roll_mean_3"] = g["occ"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["occ_roll_mean_12"] = g["occ"].transform(lambda s: s.rolling(12, min_periods=1).mean())
    df["occ_change_1"] = df["occ"] - df["occ_lag_1"]
    hist_cols += ["occ_roll_mean_3", "occ_roll_mean_12", "occ_change_1"]

    # E 鄰居
    df["neighbor_mean_occ"] = _neighbor_mean_occ(df, k)

    # 目標（t + horizon）
    df["y_occ"] = g["occ"].shift(-horizon)
    df["y_rent_bikes"] = (df["y_occ"] * df["Quantity"]).round()
    df["y_is_empty"] = (df["y_rent_bikes"] <= 0).astype("float")      # 缺車分類標籤
    df["y_is_full"] = (df["y_occ"] >= 0.999).astype("float")          # 滿站

    # ---- 調車決策標籤：看未來 h 格「窗內最小值」會不會觸底 ----
    #   用窗內最小值（而非只看 t+h 單點）才抓得到短暫缺車/爆滿。
    REFILL_AT = 0   # 可借車 <= 此 -> 會缺車（需補車）
    REMOVE_AT = 0   # 可還柱 <= 此 -> 會爆滿（需收車）
    df["y_future_min_rent"] = g["available_rent_bikes"].transform(
        lambda s: _fwd_window_min(s, horizon))
    if "available_return_bikes" in df:
        df["y_future_min_dock"] = g["available_return_bikes"].transform(
            lambda s: _fwd_window_min(s, horizon))
    else:
        df["y_future_min_dock"] = np.nan
    df["y_need_refill"] = (df["y_future_min_rent"] <= REFILL_AT).astype("float")
    df["y_need_remove"] = (df["y_future_min_dock"] <= REMOVE_AT).astype("float")
    # 3 類：0=OK, 1=REFILL（會缺車，需補）, 2=REMOVE（會爆滿，需收）
    #   兩者同時成立（短窗內先空後滿，少見）時，以「缺車」優先（對使用者最痛）。
    df["y_rebalance_class"] = np.where(
        df["y_need_refill"] > 0, 1,
        np.where(df["y_need_remove"] > 0, 2, 0)).astype("float")

    feature_groups = {
        "A_history": hist_cols,
        "B_calendar": [c for c in CAL_COLS if c in df],
        "C_geo_mrt": [c for c in GEO_COLS if c in df],
        "D_weather": [c for c in WX_COLS if c in df],
        "E_neighbors": ["neighbor_mean_occ"],
    }
    all_feats = [c for cols in feature_groups.values() for c in cols]

    keep = ["sno", "time_bin", "Quantity",
            "available_rent_bikes", "available_return_bikes",
            "y_occ", "y_rent_bikes", "y_is_empty", "y_is_full",
            "y_future_min_rent", "y_future_min_dock",
            "y_need_refill", "y_need_remove", "y_rebalance_class"] + all_feats
    keep = [c for c in dict.fromkeys(keep) if c in df.columns]   # 去重保序、濾掉缺欄
    out = df[keep].dropna(subset=["y_occ", "occ"]).reset_index(drop=True)
    return out, feature_groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default=str(HERE / "panel.parquet"))
    ap.add_argument("--horizon", type=int, default=6, help="預測未來幾個 5 分鐘格 (6=+30min)")
    ap.add_argument("--lags", type=int, default=12)
    ap.add_argument("--k", type=int, default=5, help="鄰居數")
    ap.add_argument("--out", default=str(HERE / "supervised.parquet"))
    a = ap.parse_args()
    panel = pd.read_parquet(a.panel)
    sup, groups = build_supervised(panel, a.horizon, a.lags, a.k)
    sup.to_parquet(a.out, index=False)
    print(f"監督式樣本: {len(sup):,} 列, 特徵群: "
          + ", ".join(f"{g}={len(c)}" for g, c in groups.items()))
    if len(sup) and "y_rebalance_class" in sup:
        vc = sup["y_rebalance_class"].value_counts().to_dict()
        n = len(sup)
        print(f"  調車標籤 (horizon={a.horizon}): OK={int(vc.get(0,0)):,} "
              f"/ REFILL={int(vc.get(1,0)):,} / REMOVE={int(vc.get(2,0)):,} "
              f"(需調車佔 {100*(n-vc.get(0,0))/n:.1f}%)")
    if len(sup) == 0:
        print("⚠ 樣本為 0：目前累積的時間格還太少（lags+horizon 會吃掉前後資料），"
              "等資料多幾天再跑，或先用較小的 --lags/--horizon 試跑。")
    print(f"已存 -> {a.out}")


if __name__ == "__main__":
    main()
