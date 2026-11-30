"""
缺車/爆滿風險地圖 — Streamlit demo（骨架）

一眼看出「現在哪些站快沒車 / 快爆滿」，並示範之後把預測模型接進來的位置。

現況（骨架）：
  - 直接抓 YouBike 2.0 全站即時狀態（免累積資料，隨開隨跑）
  - 併上 C 層捷運靜態特徵（features/station_mrt_features.csv，有才併）
  - 以「透明的當下規則」算每站風險分數 —— 見 predict_risk()
之後（接真模型）：
  - predict_risk() 換成：用 pipeline 的 supervised 樣本 + 訓練好的模型，
    預測 t+horizon 的 occ，再據此算風險（空站/滿站機率）。介面不變，換函式即可。

執行：
  pip install streamlit pydeck pandas numpy requests
  streamlit run youbike/app/stockout_map.py
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import streamlit as st

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent                      # youbike/
sys.path.insert(0, str(ROOT))
from cloud_snapshot import YOUBIKE_URL, YOUBIKE_FIELDS, fetch_json  # noqa: E402

MRT_CSV = ROOT / "features" / "station_mrt_features.csv"

# 風險門檻（占用率 occ = 可借車 / 總車柱）
THR_LOW = 0.15    # occ 低於此 -> 有「沒車可借」風險
THR_HIGH = 0.85   # occ 高於此 -> 有「沒柱可還（爆滿）」風險

# 風險色階：安全(綠) -> 注意(黃) -> 高風險(紅)
RISK_STOPS = [(0.0, (14, 124, 134)), (0.5, (245, 179, 1)), (1.0, (200, 42, 42))]


# ----------------------------------------------------------------------------
# 資料
# ----------------------------------------------------------------------------
@st.cache_data(ttl=60)
def load_live() -> pd.DataFrame:
    """抓一次即時全站狀態，回傳整理好的 DataFrame。"""
    data = fetch_json(YOUBIKE_URL)
    if not data:
        return pd.DataFrame()
    df = pd.DataFrame(data)[YOUBIKE_FIELDS].copy()
    for c in ["Quantity", "available_rent_bikes", "available_return_bikes",
              "latitude", "longitude"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df["Quantity"] > 0].dropna(subset=["latitude", "longitude"])
    df["occ"] = (df["available_rent_bikes"] / df["Quantity"]).clip(0, 1)

    if MRT_CSV.exists():
        mrt = pd.read_csv(MRT_CSV, usecols=["sno", "dist_nearest_mrt_m",
                                            "n_mrt_within_300m", "n_mrt_within_500m"])
        df["sno"] = df["sno"].astype(str)
        mrt["sno"] = mrt["sno"].astype(str)
        df = df.merge(mrt, on="sno", how="left")
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------
# 風險模型（★ 之後把真模型接在這裡；介面：吃站點 df -> 加 risk 欄位）
# ----------------------------------------------------------------------------
def predict_risk(df: pd.DataFrame) -> pd.DataFrame:
    """
    回傳含三欄的 df：
      risk_empty  未來快沒車的風險 0..1
      risk_full   未來快爆滿的風險 0..1
      risk        兩者取大（地圖上色用）

    目前：以「當下 occ」的透明規則估計（occ 越低越可能空、越高越可能滿）。
    之後：改成預測 t+horizon 的 occ（pipeline/train 出來的模型），風險即機率。
    """
    occ = df["occ"].to_numpy()
    risk_empty = np.clip((THR_LOW - occ) / THR_LOW, 0, 1)
    risk_full = np.clip((occ - THR_HIGH) / (1 - THR_HIGH), 0, 1)
    out = df.copy()
    out["risk_empty"] = risk_empty
    out["risk_full"] = risk_full
    out["risk"] = np.maximum(risk_empty, risk_full)
    return out


def risk_color(r: float):
    for (x0, c0), (x1, c1) in zip(RISK_STOPS, RISK_STOPS[1:]):
        if r <= x1:
            t = 0 if x1 == x0 else (r - x0) / (x1 - x0)
            return [int(a + (b - a) * t) for a, b in zip(c0, c1)]
    return list(RISK_STOPS[-1][1])


# ----------------------------------------------------------------------------
# 介面
# ----------------------------------------------------------------------------
st.set_page_config(page_title="YouBike 缺車風險地圖", layout="wide")
st.title("🚲 YouBike 缺車／爆滿風險地圖")
st.caption("即時快照上的風險示範。風險分數目前用當下占用率的透明規則估計；"
           "接上預測模型後，分數即為未來時刻缺車/爆滿的機率。")

df = load_live()
if df.empty:
    st.error("抓不到即時資料（YouBike API 無回應）。稍後再試，或檢查網路。")
    st.stop()

df = predict_risk(df)

# ---- 側邊：篩選 ----
with st.sidebar:
    st.header("篩選")
    mode = st.radio("風險類型", ["綜合（空或滿）", "缺車（沒車可借）", "爆滿（沒柱可還）"])
    risk_col = {"綜合（空或滿）": "risk", "缺車（沒車可借）": "risk_empty",
                "爆滿（沒柱可還）": "risk_full"}[mode]
    thr = st.slider("只顯示風險 ≥", 0.0, 1.0, 0.5, 0.05)
    min_cap = st.slider("最小站容量（車柱數）", 0, int(df["Quantity"].max()), 0, 5)
    areas = sorted(df["sarea"].dropna().unique())
    pick_areas = st.multiselect("行政區（空=全部）", areas, [])
    mrt_only = False
    if "n_mrt_within_500m" in df:
        mrt_only = st.checkbox("只看捷運站 500m 內", False)

view = df[df["Quantity"] >= min_cap].copy()
if pick_areas:
    view = view[view["sarea"].isin(pick_areas)]
if mrt_only and "n_mrt_within_500m" in view:
    view = view[view["n_mrt_within_500m"].fillna(0) > 0]
shown = view[view[risk_col] >= thr].copy()

# ---- 上排統計 ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("站點數（篩選後）", f"{len(view):,}")
c2.metric("高風險站 ≥0.5", f"{int((view[risk_col] >= 0.5).sum()):,}")
c3.metric("已空站 (0 可借)", f"{int((view['available_rent_bikes'] <= 0).sum()):,}")
c4.metric("已滿站 (0 可還)", f"{int((view['available_return_bikes'] <= 0).sum()):,}")

# ---- 地圖 ----
shown["color"] = shown[risk_col].apply(risk_color)
shown["radius"] = 40 + shown["Quantity"] * 2.5
left, right = st.columns([3, 2])

with left:
    st.subheader(f"地圖（{len(shown)} 站，依 {mode} 上色）")
    try:
        import pydeck as pdk
        layer = pdk.Layer(
            "ScatterplotLayer", data=shown,
            get_position="[longitude, latitude]",
            get_fill_color="color", get_radius="radius",
            radius_min_pixels=3, radius_max_pixels=30,
            pickable=True, opacity=0.8,
        )
        tooltip = {"html": "<b>{sna}</b><br/>可借 {available_rent_bikes} / 柱 {Quantity}"
                           "<br/>風險 {" + risk_col + "}",
                   "style": {"backgroundColor": "#10263B", "color": "white"}}
        mid_lat = shown["latitude"].median() if len(shown) else 25.05
        mid_lon = shown["longitude"].median() if len(shown) else 121.54
        st.pydeck_chart(pdk.Deck(
            layers=[layer],
            initial_view_state=pdk.ViewState(latitude=mid_lat, longitude=mid_lon,
                                             zoom=11, pitch=0),
            tooltip=tooltip, map_style=None,
        ))
    except Exception as e:  # noqa: BLE001
        st.info(f"pydeck 不可用（{e}），改用簡易地圖（無法依風險上色）。")
        st.map(shown.rename(columns={"latitude": "lat", "longitude": "lon"})[["lat", "lon"]])

with right:
    st.subheader("風險最高的站")
    cols = ["sna", "sarea", "available_rent_bikes", "Quantity", "occ", risk_col]
    if "dist_nearest_mrt_m" in shown:
        cols.append("dist_nearest_mrt_m")
    top = shown.sort_values(risk_col, ascending=False)[cols].head(25).reset_index(drop=True)
    st.dataframe(top, use_container_width=True, hide_index=True)

st.caption("★ 要接真模型：改 predict_risk() —— 用 pipeline 的 supervised 樣本 + 訓練好的模型，"
           "預測 t+horizon 的 occ，風險即未來缺車/爆滿機率。其餘介面不動。")
