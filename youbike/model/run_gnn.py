"""
Spatio-temporal GNN for YouBike, compared on the SAME split/metrics as run_compare.py.

Graph : nodes = stations; edges = k-NN by haversine distance (static), gaussian-weighted.
Input : per node, a W-step occupancy window (last 60 min) + static/geo + time-of-day.
Model : GRU temporal encoder (per node) -> 2x GraphSAGE (spatial) -> 2 heads
        (occupancy regression, empty-within-h classification).
Eval  : occ MAE/RMSE ; empty ROC-AUC / PR-AUC / best-F1  (test t >= cutoff).
"""
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (mean_absolute_error, roc_auc_score,
                             average_precision_score, precision_recall_curve)
from torch_geometric.nn import SAGEConv

GRID_MIN = 5


def haversine(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p = np.pi / 180
    dlat = (lat2 - lat1) * p
    dlon = (lon2 - lon1) * p
    a = (np.sin(dlat / 2) ** 2 +
         np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin(dlon / 2) ** 2)
    return 2 * R * np.arcsin(np.sqrt(a))


def knn_graph(lat, lon, k=8):
    N = len(lat)
    D = haversine(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    np.fill_diagonal(D, np.inf)
    nn_idx = np.argsort(D, axis=1)[:, :k]
    src = np.repeat(np.arange(N), k)
    dst = nn_idx.reshape(-1)
    d = D[src, dst]
    sigma = np.median(d) + 1e-6
    w = np.exp(-(d ** 2) / (2 * sigma ** 2))
    # symmetrize
    ei = np.stack([np.concatenate([src, dst]), np.concatenate([dst, src])])
    ew = np.concatenate([w, w]).astype("float32")
    return torch.tensor(ei, dtype=torch.long), torch.tensor(ew)


class STGNN(nn.Module):
    def __init__(self, n_static, hid=64, gru_hid=48):
        super().__init__()
        self.gru = nn.GRU(1, gru_hid, batch_first=True)
        self.enc = nn.Sequential(nn.Linear(gru_hid + n_static, hid), nn.ReLU())
        self.g1 = SAGEConv(hid, hid)
        self.g2 = SAGEConv(hid, hid)
        self.reg = nn.Linear(hid, 1)
        self.clf = nn.Linear(hid, 1)

    def forward(self, win, static, edge_index):
        # win: [B,N,W] ; static: [N,S]
        B, N, W = win.shape
        _, hT = self.gru(win.reshape(B * N, W, 1))        # [1, B*N, gru_hid]
        hT = hT.squeeze(0).reshape(B, N, -1)
        st = static.unsqueeze(0).expand(B, -1, -1)
        h = self.enc(torch.cat([hT, st], dim=-1))          # [B,N,hid]
        outs_r, outs_c = [], []
        for b in range(B):                                 # static graph, loop batch
            x = F.relu(self.g1(h[b], edge_index))
            x = F.relu(self.g2(x, edge_index)) + h[b]
            outs_r.append(self.reg(x))
            outs_c.append(self.clf(x))
        return torch.stack(outs_r).squeeze(-1), torch.stack(outs_c).squeeze(-1)


def build_tensors(table, horizon, window):
    df = pd.read_parquet(table, columns=["t", "StationUID", "occ", "rent",
        "BikesCapacity", "PositionLat", "PositionLon", "mrt_distance_m",
        "mrt_stations_500m", "school_distance_m"])
    stations = np.sort(df["StationUID"].unique())
    times = df["t"].drop_duplicates().sort_values().reset_index(drop=True)
    sidx = {s: i for i, s in enumerate(stations)}
    tidx = {t: i for i, t in enumerate(times)}
    N, T = len(stations), len(times)
    occ = np.full((T, N), np.nan, "float32")
    rent = np.full((T, N), np.nan, "float32")
    occ[df["t"].map(tidx).values, df["StationUID"].map(sidx).values] = df["occ"].values
    rent[df["t"].map(tidx).values, df["StationUID"].map(sidx).values] = df["rent"].values
    stat = df.groupby("StationUID", observed=True)[["BikesCapacity", "PositionLat",
        "PositionLon", "mrt_distance_m", "mrt_stations_500m",
        "school_distance_m"]].median().reindex(stations)
    lat = stat["PositionLat"].values.astype("float64")
    lon = stat["PositionLon"].values.astype("float64")
    S = stat.values.astype("float32")
    S = (S - np.nanmean(S, 0)) / (np.nanstd(S, 0) + 1e-6)
    S = np.nan_to_num(S)
    return stations, times, occ, rent, lat, lon, S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--window", type=int, default=12)       # steps (60 min)
    ap.add_argument("--cutoff", default="2026-11-22")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    k_steps = args.horizon // GRID_MIN
    W = args.window

    print("building tensors ...")
    stations, times, occ, rent, lat, lon, S = build_tensors(args.table, args.horizon, W)
    T, N = occ.shape
    print(f"  T={T} N={N}")
    edge_index, _ = knn_graph(lat, lon, args.k)
    edge_index = edge_index.to(dev)
    static = torch.tensor(S, device=dev)

    occ_mask = ~np.isnan(occ)
    occ_fill = np.nan_to_num(occ)                            # for inputs
    # future-min rent over (t, t+k] for empty label
    future_empty = np.zeros((T, N), "float32")
    future_valid = np.zeros((T, N), bool)
    with np.errstate(invalid="ignore"):
        for t in range(T - k_steps):
            win_rent = rent[t + 1:t + 1 + k_steps]
            future_valid[t] = (~np.isnan(win_rent)).all(0) & occ_mask[t]
            future_empty[t] = (np.nanmin(np.where(np.isnan(win_rent), np.inf, win_rent), 0) <= 0)
    occ_target_valid = np.zeros((T, N), bool)
    occ_target = np.zeros((T, N), "float32")
    occ_target[:T - k_steps] = occ_fill[k_steps:]
    occ_target_valid[:T - k_steps] = occ_mask[k_steps:] & occ_mask[:T - k_steps]

    cutoff_ts = pd.Timestamp(args.cutoff, tz="Asia/Taipei")
    cutoff_i = int((times < cutoff_ts).sum())
    valid_t = [t for t in range(W, T - k_steps)]
    tr_t = [t for t in valid_t if t < cutoff_i]
    te_t = [t for t in valid_t if t >= cutoff_i]
    print(f"  train times {len(tr_t)}  test times {len(te_t)}  cutoff idx {cutoff_i}")

    occ_fill_t = torch.tensor(occ_fill, device=dev)
    occ_tgt_t = torch.tensor(occ_target, device=dev)
    occ_tgt_v = torch.tensor(occ_target_valid, device=dev)
    emp_t = torch.tensor(future_empty, device=dev)
    emp_v = torch.tensor(future_valid, device=dev)
    pos = future_empty[np.array(tr_t)][future_valid[np.array(tr_t)]].mean()
    pos_w = torch.tensor((1 - pos) / max(pos, 1e-4), device=dev)
    print(f"  train empty-rate {pos*100:.1f}%  pos_weight {float(pos_w):.1f}")

    def make_batch(ts):
        win = torch.stack([occ_fill_t[t - W + 1:t + 1].T for t in ts])  # [B,N,W]
        return win

    model = STGNN(n_static=S.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w, reduction="none")

    for ep in range(args.epochs):
        model.train()
        np.random.shuffle(tr_t)
        tot = 0.0
        for i in range(0, len(tr_t), args.batch):
            ts = tr_t[i:i + args.batch]
            win = make_batch(ts)
            pr, pc = model(win, static, edge_index)
            idx = torch.tensor(ts, device=dev)
            yr, vr = occ_tgt_t[idx], occ_tgt_v[idx]
            yc, vc = emp_t[idx], emp_v[idx]
            lr = (F.l1_loss(pr, yr, reduction="none") * vr).sum() / vr.sum().clamp(min=1)
            lc = (bce(pc, yc) * vc).sum() / vc.sum().clamp(min=1)
            loss = lr + lc
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        print(f"  epoch {ep+1}/{args.epochs}  loss {tot/max(1,len(tr_t)//args.batch):.4f}")

    # ---- evaluate on test ----
    model.eval()
    PR, YR, VR, PC, YC, VC = [], [], [], [], [], []
    with torch.no_grad():
        for i in range(0, len(te_t), args.batch):
            ts = te_t[i:i + args.batch]
            win = make_batch(ts)
            pr, pc = model(win, static, edge_index)
            idx = torch.tensor(ts, device=dev)
            PR.append(pr.cpu()); YR.append(occ_tgt_t[idx].cpu()); VR.append(occ_tgt_v[idx].cpu())
            PC.append(torch.sigmoid(pc).cpu()); YC.append(emp_t[idx].cpu()); VC.append(emp_v[idx].cpu())
    PR, YR, VR = [torch.cat(x).numpy().reshape(-1) for x in (PR, YR, VR)]
    PC, YC, VC = [torch.cat(x).numpy().reshape(-1) for x in (PC, YC, VC)]
    mr = VR.astype(bool); mc = VC.astype(bool)
    occ_pred = np.clip(PR[mr], 0, 1); occ_true = YR[mr]
    mae = mean_absolute_error(occ_true, occ_pred)
    rmse = float(np.sqrt(np.mean((occ_true - occ_pred) ** 2)))
    y, s = YC[mc], PC[mc]
    p, r, thr = precision_recall_curve(y, s)
    f1 = 2 * p * r / (p + r + 1e-12)
    print("\n### ST-GNN (GraphSAGE) on test +%dm" % args.horizon)
    print(f"  REGRESSION  occ   MAE {mae:.4f}  RMSE {rmse:.4f}  (n={mr.sum():,})")
    print(f"  EMPTY clf   ROC_AUC {roc_auc_score(y, s):.4f}  "
          f"PR_AUC {average_precision_score(y, s):.4f}  "
          f"best_F1 {np.nanmax(f1):.4f}  pos_rate {y.mean():.4f}  (n={mc.sum():,})")


if __name__ == "__main__":
    main()
