#!/usr/bin/env python
"""
04_build_districts.py  ->  districts.json

Real Taipei administrative districts (行政區, OSM admin_level=7) as region nodes.
Fetches boundaries from Overpass, stitches the many boundary ways into closed
rings, assigns each station to its containing district by point-in-polygon,
and aggregates per-district capacity + per-bin bikes. Used by 區域 -> 行政區.

Data © OpenStreetMap contributors (ODbL).

Reads youbike/flowmap/ubike_flow.json. Needs internet.

Usage:  python 04_build_districts.py
Output: youbike/flowmap/districts.json
"""
import json, math, pathlib, urllib.request, urllib.parse, numpy as np

OVERPASS = "https://overpass-api.de/api/interpreter"
QUERY = """
[out:json][timeout:120];
rel["boundary"="administrative"]["admin_level"="7"](24.94,121.44,25.22,121.67);
out geom;
"""
HERE = pathlib.Path(__file__).resolve().parents[1]

def fetch():
    data = urllib.parse.urlencode({"data": QUERY}).encode()
    req = urllib.request.Request(OVERPASS, data=data,
                                 headers={"User-Agent": "youbike-map-build/1.0"})
    with urllib.request.urlopen(req, timeout=150) as r:
        return json.load(r)

def stitch(ways):
    segs = [w for w in ways if len(w) >= 2]; rings = []
    while segs:
        ring = list(segs.pop(0))
        while ring[0] != ring[-1] and segs:
            tail, head, hit = ring[-1], ring[0], False
            for i, s in enumerate(segs):
                if s[0] == tail: ring += s[1:]; segs.pop(i); hit = True; break
                if s[-1] == tail: ring += s[-2::-1]; segs.pop(i); hit = True; break
                if s[-1] == head: ring = s[:-1] + ring; segs.pop(i); hit = True; break
                if s[0] == head: ring = s[:0:-1] + ring; segs.pop(i); hit = True; break
            if not hit: break
        rings.append(ring)
    return rings

def dp(pts, eps):
    if len(pts) < 3: return pts
    a, b = pts[0], pts[-1]; dmax, idx = 0, 0
    for i in range(1, len(pts) - 1):
        p = pts[i]; dx, dy = b[0]-a[0], b[1]-a[1]
        if dx == 0 and dy == 0: dd = math.hypot(p[0]-a[0], p[1]-a[1])
        else:
            t = max(0, min(1, ((p[0]-a[0])*dx+(p[1]-a[1])*dy)/(dx*dx+dy*dy)))
            dd = math.hypot(p[0]-(a[0]+t*dx), p[1]-(a[1]+t*dy))
        if dd > dmax: dmax, idx = dd, i
    return dp(pts[:idx+1], eps)[:-1] + dp(pts[idx:], eps) if dmax > eps else [a, b]

def inring(x, y, ring):
    c = False
    for i in range(len(ring)-1):
        x1, y1 = ring[i]; x2, y2 = ring[i+1]
        if ((y1 > y) != (y2 > y)) and (x < (x2-x1)*(y-y1)/(y2-y1)+x1): c = not c
    return c

admin = fetch()
districts = []
for r in admin["elements"]:
    if r["type"] != "relation": continue
    t = r.get("tags", {})
    ways = [[(round(g["lon"], 6), round(g["lat"], 6)) for g in m["geometry"]]
            for m in r.get("members", [])
            if m.get("type") == "way" and m.get("role") == "outer" and "geometry" in m]
    rings = [ri for ri in stitch(ways) if len(ri) >= 4 and ri[0] == ri[-1]]
    if rings:
        districts.append({"name": t.get("name"), "en": t.get("name:en"), "rings": rings})

d = json.load(open(HERE / "ubike_flow.json", encoding="utf-8"))
S = d["stations"]; N = len(S); bikes = np.array(d["bikes"])
lat = np.array([s["lat"] for s in S]); lon = np.array([s["lon"] for s in S])
cap = np.array([s["cap"] for s in S], dtype=float)
kx = math.cos(float(lat.mean()) * math.pi / 180)

for dd in districts:
    xs = [p[0] for ri in dd["rings"] for p in ri]; ys = [p[1] for ri in dd["rings"] for p in ri]
    dd["bb"] = (min(xs), min(ys), max(xs), max(ys))
    dd["cent"] = (sum(xs)/len(xs), sum(ys)/len(ys))

assign = np.full(N, -1)
for i in range(N):
    x, y = lon[i], lat[i]
    for di, dd in enumerate(districts):
        bb = dd["bb"]
        if bb[0] <= x <= bb[2] and bb[1] <= y <= bb[3] and any(inring(x, y, ri) for ri in dd["rings"]):
            assign[i] = di; break
cents = [dd["cent"] for dd in districts]
for i in np.where(assign < 0)[0]:           # nearest-centroid fallback
    best, bd = -1, 1e9
    for di, (cx, cy) in enumerate(cents):
        v = ((lon[i]-cx)*kx)**2 + (lat[i]-cy)**2
        if v < bd: bd, best = v, di
    assign[i] = best

out = {"kx": round(kx, 5), "districts": [], "bikes": []}
for di in sorted(set(assign.tolist())):
    mm = assign == di; w = cap[mm]; ws = w.sum(); dd = districts[di]
    rings = [[[round(p[0], 5), round(p[1], 5)] for p in dp(ri, 0.00035)] for ri in dd["rings"]]
    out["districts"].append({"name": dd["name"], "en": dd["en"],
        "lon": round(float((lon[mm]*w).sum()/ws), 5), "lat": round(float((lat[mm]*w).sum()/ws), 5),
        "cap": int(ws), "n": int(mm.sum()), "rings": rings})
    out["bikes"].append(bikes[mm].sum(axis=0).astype(int).tolist())

p = HERE / "districts.json"
json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(f"wrote {p}  districts={len(out['districts'])} KB={round(p.stat().st_size/1024,1)}")
