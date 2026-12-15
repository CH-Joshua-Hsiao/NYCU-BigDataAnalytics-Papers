#!/usr/bin/env python
"""
02_build_basemap.py  ->  basemap.json

Real Taipei street + river geometry for the map background. Fetched live from
the OpenStreetMap Overpass API (no API key), simplified, and packed small.
Data © OpenStreetMap contributors (ODbL) -- attribution is shown in the page.

Usage:
  python 02_build_basemap.py
Output:
  youbike/flowmap/basemap.json
Note: needs internet. If Overpass is busy, re-run or try a mirror by editing
      OVERPASS below.
"""
import json, math, pathlib, urllib.request, urllib.parse

OVERPASS = "https://overpass-api.de/api/interpreter"
BBOX = "24.965,121.455,25.155,121.635"   # S,W,N,E -- Taipei City
OUT = pathlib.Path(__file__).resolve().parents[1] / "basemap.json"

QUERY = f"""
[out:json][timeout:120];
(
  way["highway"~"^(motorway|trunk|primary|secondary)$"]({BBOX});
  way["waterway"="river"]({BBOX});
  way["natural"="water"]({BBOX});
);
out geom;
"""

def fetch():
    data = urllib.parse.urlencode({"data": QUERY}).encode()
    req = urllib.request.Request(OVERPASS, data=data,
                                 headers={"User-Agent": "youbike-map-build/1.0"})
    with urllib.request.urlopen(req, timeout=150) as r:
        return json.load(r)

def perp(p, a, b):
    (x, y), (x1, y1), (x2, y2) = p, a, b
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return math.hypot(x - x1, y - y1)
    t = max(0, min(1, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)))
    return math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))

def dp(pts, eps):
    if len(pts) < 3:
        return pts
    dmax, idx = 0, 0
    for i in range(1, len(pts) - 1):
        d = perp(pts[i], pts[0], pts[-1])
        if d > dmax:
            dmax, idx = d, i
    if dmax > eps:
        return dp(pts[:idx + 1], eps)[:-1] + dp(pts[idx:], eps)
    return [pts[0], pts[-1]]

EPS = 0.00009  # ~9 m
raw = fetch()
roads = {"major": [], "primary": [], "secondary": []}
rivers, water = [], []
for e in raw["elements"]:
    if e.get("type") != "way":
        continue
    g = [[round(p["lon"], 5), round(p["lat"], 5)] for p in e.get("geometry", [])]
    if len(g) < 2:
        continue
    t = e.get("tags", {})
    hw, ww, nat = t.get("highway"), t.get("waterway"), t.get("natural")
    if hw in ("motorway", "trunk"):
        roads["major"].append(dp(g, EPS))
    elif hw == "primary":
        roads["primary"].append(dp(g, EPS))
    elif hw == "secondary":
        roads["secondary"].append(dp(g, EPS))
    elif ww == "river":
        rivers.append(dp(g, EPS))
    elif nat == "water":
        lo = [p[0] for p in g]; la = [p[1] for p in g]
        if max(max(lo) - min(lo), max(la) - min(la)) > 0.003:   # keep large only
            water.append(dp(g, EPS * 0.6))

out = {"bbox": [24.965, 121.455, 25.155, 121.635],
       "roads": roads, "rivers": rivers, "water": water, "coast": []}
OUT.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
print(f"wrote {OUT}  roads={sum(len(v) for v in roads.values())} "
      f"rivers={len(rivers)} water={len(water)} KB={round(OUT.stat().st_size/1024,1)}")
