#!/usr/bin/env python
"""
03_build_nodes.py  ->  nodes.json

Capacity-weighted KMeans clustering of stations into region "nodes" at three
granularities (30 / 50 / 80). Dense/high-capacity downtown gets finer nodes,
sparse outskirts coarser. Used by the map's 區域 mode (粗/中/細).

Reads youbike/flowmap/ubike_flow.json (so station order/ids stay aligned).

Usage:  python 03_build_nodes.py
Output: youbike/flowmap/nodes.json
"""
import json, math, pathlib, numpy as np
from sklearn.cluster import KMeans

HERE = pathlib.Path(__file__).resolve().parents[1]
d = json.load(open(HERE / "ubike_flow.json", encoding="utf-8"))
S = d["stations"]; B = len(d["labels"])
bikes = np.array(d["bikes"], dtype=np.int32)
lon = np.array([s["lon"] for s in S]); lat = np.array([s["lat"] for s in S])
cap = np.array([s["cap"] for s in S], dtype=float)
kx = math.cos(float(lat.mean()) * math.pi / 180)
X = np.column_stack([lon * kx * 111.32, lat * 111.32])   # km

def build(K):
    lab = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X, sample_weight=cap).labels_
    nodes, nb = [], []
    for c in range(K):
        mm = lab == c; w = cap[mm]; ws = w.sum()
        nodes.append({"lon": round(float((lon[mm] * w).sum() / ws), 5),
                      "lat": round(float((lat[mm] * w).sum() / ws), 5),
                      "cap": int(ws), "n": int(mm.sum())})
        nb.append(bikes[mm].sum(axis=0).astype(int).tolist())
    return {"nodes": nodes, "bikes": nb}

out = {"kx": round(kx, 5), "presets": {str(K): build(K) for K in (30, 50, 80)}}
p = HERE / "nodes.json"
json.dump(out, open(p, "w", encoding="utf-8"), separators=(",", ":"))
print(f"wrote {p}  presets=30/50/80  KB={round(p.stat().st_size/1024,1)}")
