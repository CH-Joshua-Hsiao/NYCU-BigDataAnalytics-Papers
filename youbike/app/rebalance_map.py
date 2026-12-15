"""
YouBike 調車決策地圖 (decision layer demo)

把訓練好的預測模型輸出，變成「要從哪個站搬幾台車到哪個站」的調車計畫，畫在地圖上：
  紅點 = REFILL（預測快沒車，要補車 / sink）
  藍點 = REMOVE（預測快爆滿，要載走 / source）
  箭頭 = 建議的調度（藍→紅，寬度 = 車數），用「最近供給配對」(非 VRP)

資料來源：youbike/model/build_decision_table.py 產生的 decision_table_h30.parquet
          （在 Nov 2026 測試期上，用 LightGBM 預測好的每站機率 + 實際未來標籤）

執行：
  streamlit run youbike/app/rebalance_map.py
"""
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import streamlit as st

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "model"))
from decision import assign_classes, match_nearest  # noqa: E402

# Data lives OUTSIDE the repo (big, not version-controlled). Point YOUBIKE_DATA at
# wherever you downloaded / rebuilt it on this machine; defaults to C:/NYCU/youbike_data.
DATA_DIR = pathlib.Path(os.environ.get("YOUBIKE_DATA", "C:/NYCU/youbike_data"))
TABLE = DATA_DIR / "decision_table_h30.parquet"
COL = {"REFILL": [214, 48, 49], "REMOVE": [37, 125, 224], "OK": [176, 176, 176]}


@st.cache_data(show_spinner=True)
def load():
    df = pd.read_parquet(TABLE)
    t = pd.to_datetime(df["t"])
    if t.dt.tz is None:
        t = t.dt.tz_localize("UTC")
    df["t_tpe"] = t.dt.tz_convert("Asia/Taipei")
    return df


st.set_page_config(page_title="YouBike 調車決策地圖", layout="wide")
st.title("🚲➡️ YouBike 調車決策地圖")
st.caption("預測(引擎) → 決策(本頁)。每站用訓練好的 LightGBM 預測未來 30 分鐘缺車/爆滿機率，"
           "分成 REFILL / OK / REMOVE，再用「最近供給配對」排出調度建議。"
           "資料為 2026-11 測試期回放（held-out，非訓練資料）。")

if not TABLE.exists():
    st.error(f"找不到 {TABLE}。請先執行 "
             "`python youbike/model/build_decision_table.py ...` 產生評分表。")
    st.stop()

df = load()
stamps = df[["t", "t_tpe"]].drop_duplicates().sort_values("t_tpe")
labels = stamps["t_tpe"].dt.strftime("%m-%d %a %H:%M").tolist()
raw = stamps["t"].tolist()

with st.sidebar:
    st.header("時間")
    i = st.select_slider("選擇時刻（台北時間，每 5 分鐘）",
                         options=list(range(len(labels))),
                         value=min(len(labels) - 1, len(labels) * 4 // 5),
                         format_func=lambda k: labels[k])
    st.header("決策門檻")
    thr_r = st.slider("REFILL 門檻 P(缺車)≥", 0.1, 0.9, 0.5, 0.05)
    thr_f = st.slider("REMOVE 門檻 P(爆滿)≥", 0.1, 0.9, 0.5, 0.05)
    buffer = st.slider("安全緩衝（台）", 1, 10, 3, 1,
                       help="補到至少這麼多車 / 留到至少這麼多空柱")
    st.header("配對")
    radius = st.slider("配對半徑 (m)", 300, 3000, 1500, 100)
    max_trip = st.slider("單條調度上限（台）", 1, 40, 20, 1)
    show_truth = st.checkbox("顯示實際結果（驗證預測準不準）", True)
    only_action = st.checkbox("地圖只顯示 REFILL / REMOVE", False)

snap = df[df["t"] == raw[i]].copy()
cl = assign_classes(snap, thr_refill=thr_r, thr_remove=thr_f, buffer=buffer)
matches = match_nearest(cl, radius_m=radius, max_per_trip=max_trip)

n_refill = int((cl["rebal_class"] == "REFILL").sum())
n_remove = int((cl["rebal_class"] == "REMOVE").sum())
moved = int(matches["qty"].sum()) if len(matches) else 0
served = matches["dst_uid"].nunique() if len(matches) else 0

st.subheader(f"🕒 {labels[i]}　預測未來 +30 分鐘的調車計畫")
c = st.columns(6)
c[0].metric("REFILL 缺車站", n_refill)
c[1].metric("REMOVE 爆滿站", n_remove)
c[2].metric("調度條數", len(matches))
c[3].metric("調度車數", moved)
c[4].metric("缺車站被服務", f"{served}/{n_refill}" if n_refill else "0")
c[5].metric("中位移動距離", f"{int(matches['dist_m'].median())} m" if len(matches) else "—")

left, right = st.columns([3, 2])
with left:
    plot = cl if not only_action else cl[cl["rebal_class"] != "OK"]
    plot = plot.copy()
    plot["color"] = plot["rebal_class"].map(COL)
    plot["radius"] = 30 + plot["cap"] * 2.2
    import pydeck as pdk
    dots = pdk.Layer("ScatterplotLayer", data=plot,
                     get_position="[lon, lat]", get_fill_color="color",
                     get_radius="radius", radius_min_pixels=2, radius_max_pixels=28,
                     pickable=True, opacity=0.75)
    layers = [dots]
    if len(matches):
        m = matches.copy()
        m["w"] = 2 + m["qty"]
        arcs = pdk.Layer("ArcLayer", data=m,
                         get_source_position="[src_lon, src_lat]",
                         get_target_position="[dst_lon, dst_lat]",
                         get_source_color=[37, 125, 224],
                         get_target_color=[214, 48, 49],
                         get_width="w", width_min_pixels=1, pickable=True)
        layers.append(arcs)
    tip = {"html": "<b>{name}</b><br/>類別 {rebal_class}<br/>"
                   "P(缺車) {p_empty} ・ P(爆滿) {p_full}<br/>"
                   "現在可借 {rent_now} / 容量 {cap}",
           "style": {"backgroundColor": "#10263B", "color": "white"}}
    st.pydeck_chart(pdk.Deck(layers=layers,
                    initial_view_state=pdk.ViewState(latitude=25.05, longitude=121.54,
                                                     zoom=11.2, pitch=45),
                    tooltip=tip, map_style=None))
    st.caption("藍點=REMOVE(供給) ・ 紅點=REFILL(需求) ・ 箭頭=建議調度(藍→紅，越粗車越多)")

with right:
    st.subheader("🚚 調度建議")
    if len(matches):
        tbl = matches[["src_name", "dst_name", "qty", "dist_m"]].rename(
            columns={"src_name": "從(供給)", "dst_name": "到(需求)",
                     "qty": "車數", "dist_m": "距離m"})
        st.dataframe(tbl, use_container_width=True, hide_index=True, height=300)
    else:
        st.info("此門檻/半徑下沒有可配對的調度。")

    if show_truth:
        st.subheader("✅ 預測 vs 實際（這一刻）")
        rf = cl[cl["rebal_class"] == "REFILL"]
        rm = cl[cl["rebal_class"] == "REMOVE"]
        prec_r = rf["y_empty"].mean() if len(rf) else np.nan
        rec_r = (cl.loc[cl["y_empty"] == 1, "rebal_class"] == "REFILL").mean() \
            if (cl["y_empty"] == 1).any() else np.nan
        prec_f = rm["y_full"].mean() if len(rm) else np.nan
        a, b = st.columns(2)
        a.metric("REFILL 命中率(precision)",
                 f"{prec_r*100:.0f}%" if prec_r == prec_r else "—",
                 help="被標 REFILL 的站，實際在 30 分內真的缺車的比例")
        b.metric("REFILL 抓到率(recall)",
                 f"{rec_r*100:.0f}%" if rec_r == rec_r else "—",
                 help="實際會缺車的站，被標成 REFILL 的比例")
        st.metric("REMOVE 命中率(precision)",
                  f"{prec_f*100:.0f}%" if prec_f == prec_f else "—")

st.caption("★ 限制：調車標籤是用我們自己事後觀測的缺車/爆滿推出的 proxy，非官方調度紀錄；"
           "配對為簡化的最近供給法，未做車隊路線最佳化(VRP)。")
