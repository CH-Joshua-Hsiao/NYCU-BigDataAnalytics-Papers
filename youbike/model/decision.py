"""
Decision layer on top of the forecasts: turn per-station predictions into a
rebalancing plan (REFILL / OK / REMOVE) and match surplus -> deficit.

Pure logic, no Streamlit. Used by youbike/app/rebalance_map.py and for CLI tests.

assign_classes(df, ...)  adds: rebal_class, pred_bikes, need, surplus
match_nearest(df, ...)   returns a matches DataFrame (src -> dst, qty, distance)

Matching is deliberately SIMPLE (greedy nearest surplus), NOT vehicle routing
(VRP) — stated as a limitation in the report.
"""
import numpy as np
import pandas as pd

R_EARTH = 6371000.0


def haversine_m(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    dlat = (lat2 - lat1) * p
    dlon = (lon2 - lon1) * p
    a = (np.sin(dlat / 2) ** 2 +
         np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin(dlon / 2) ** 2)
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


def assign_classes(df, thr_refill=0.5, thr_remove=0.5, buffer=3):
    """Classify each station for the horizon and size the deficit/surplus.

    buffer = how many units we want to keep on the scarce side
             (>= `buffer` bikes for a sink; >= `buffer` free docks for a source).
    """
    out = df.copy()
    pred_bikes = np.clip(out["pred_occ"], 0, 1) * out["cap"]
    pred_docks = out["cap"] - pred_bikes
    out["pred_bikes"] = pred_bikes

    refill = out["p_empty"] >= thr_refill
    remove = out["p_full"] >= thr_remove
    both = refill & remove
    # if both fire, keep the more confident side
    refill = refill & (~both | (out["p_empty"] >= out["p_full"]))
    remove = remove & (~both | (out["p_full"] > out["p_empty"]))

    cls = np.where(refill, "REFILL", np.where(remove, "REMOVE", "OK"))
    out["rebal_class"] = cls
    out["need"] = np.where(refill,
                           np.clip(np.round(buffer - pred_bikes), 1, out["cap"]), 0)
    out["surplus"] = np.where(remove,
                              np.clip(np.round(buffer - pred_docks), 1, out["cap"]), 0)
    out["need"] = out["need"].astype(int)
    out["surplus"] = out["surplus"].astype(int)
    return out


def match_nearest(df, radius_m=1500, max_per_trip=20):
    """Greedy: each deficit (sink) pulls bikes from the nearest surplus (source)
    stations within radius, most-urgent sinks first. A sink may draw from several
    sources; a source may serve several sinks until its surplus runs out."""
    sinks = df[df["rebal_class"] == "REFILL"].sort_values("p_empty", ascending=False)
    src = df[df["rebal_class"] == "REMOVE"].copy().reset_index(drop=True)
    if sinks.empty or src.empty:
        return pd.DataFrame(columns=["src_uid", "dst_uid", "src_name", "dst_name",
                                     "qty", "dist_m", "src_lat", "src_lon",
                                     "dst_lat", "dst_lon"])
    s_lat = src["lat"].to_numpy(); s_lon = src["lon"].to_numpy()
    s_rem = src["surplus"].to_numpy().astype(float)
    matches = []
    for _, sk in sinks.iterrows():
        need = int(sk["need"])
        if need <= 0:
            continue
        d = haversine_m(sk["lat"], sk["lon"], s_lat, s_lon)
        order = np.argsort(d)
        for j in order:
            if need <= 0:
                break
            if d[j] > radius_m or s_rem[j] <= 0:
                continue
            qty = int(min(need, s_rem[j], max_per_trip))
            if qty <= 0:
                continue
            matches.append({
                "src_uid": src.at[j, "StationUID"], "dst_uid": sk["StationUID"],
                "src_name": src.at[j, "name"], "dst_name": sk["name"],
                "qty": qty, "dist_m": round(float(d[j])),
                "src_lat": float(s_lat[j]), "src_lon": float(s_lon[j]),
                "dst_lat": float(sk["lat"]), "dst_lon": float(sk["lon"]),
            })
            s_rem[j] -= qty
            need -= qty
    return pd.DataFrame(matches)


if __name__ == "__main__":  # quick self-test on the scored table
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else \
        "C:/NYCU/youbike_data/decision_table_h30.parquet"
    df = pd.read_parquet(path)
    ts = sorted(df["t"].unique())
    # pick a busy evening timestamp
    t = [x for x in ts if pd.Timestamp(x).hour == 18][len(ts)//50 if False else 0]
    snap = df[df["t"] == t]
    cl = assign_classes(snap, thr_refill=0.5, thr_remove=0.5, buffer=3)
    print(f"timestamp {pd.Timestamp(t)}")
    print(cl["rebal_class"].value_counts().to_string())
    m = match_nearest(cl, radius_m=1500, max_per_trip=20)
    print(f"\nmatches: {len(m)}  bikes moved: {int(m['qty'].sum()) if len(m) else 0}")
    if len(m):
        print(f"median trip distance: {int(m['dist_m'].median())} m")
        print(m.head(8)[["src_name", "dst_name", "qty", "dist_m"]].to_string(index=False))
        sinks = (cl["rebal_class"] == "REFILL").sum()
        served = m["dst_uid"].nunique()
        print(f"\nsinks {sinks}, served by a source {served} "
              f"({served/max(1,sinks)*100:.0f}%)")
