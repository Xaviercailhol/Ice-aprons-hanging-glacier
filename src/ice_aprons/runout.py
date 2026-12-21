"""Tour Ronde: runout of the rockfall debris and ablation of the ice aprons in the runout zone (Sect. 4.4 and 5).

1. Sources: rockfall scars (scar_id of the M3C2 core points) of which at least 80 % of the points are sure rock at
   the first date and whose median slope exceeds 60 deg. The other scars (debris gully, uncertain rock) form the
   'channel' and are not propagated.
2. Runout: multiple-flow routing (Holmgren 1994, weights tan(beta)^p, p = 6) on the LiDAR HD 2022 DEM at 1 m,
   stopped by an energy line of travel angle alpha = 28 deg: the mass stops when the energy line, starting at the
   source cell and lowered by tan(alpha) per metre travelled, falls below the ground. Each scar is routed alone;
   T = volume of debris (m3) that passes through each cell, summed over the scars.
3. Ablation: for each period, the ice core points (outside the changed rock) take the T of their cell; the runout
   zone is T >= 5 m3. Comparisons: medians inside / outside; difference stratified by 20 m of elevation and 10 deg
   of slope (or distance to the rock edge); regression on 5 m blocks of the front view (X, Z):
   dh ~ zone + elevation + slope + northness + eastness + PISR (+ distance to the rock edge), with a bootstrap on
   25 m tiles for the 95 % interval; profile of dh with the distance to the zone; dose-response; and a temporal
   control: the zone of 2023-2026 applied to 2022-2023, before the large rockfalls.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .sites import find_pair, read_pair
from .topo import read_raster

try:
    from numba import njit
except ImportError:          # pure Python fallback (about 100 times slower)
    def njit(**_):
        return lambda f: f

SITE = "tour_ronde_north_face"
PERIODS = ["tls_2022-08-24__tls_2023-09-30", "tls_2023-09-30__tls_2026-09-05"]
ROCK_SHARE, SOURCE_SLOPE = 0.8, 60.0
WINDOW = (1002900.0, 1003550.0, 6534450.0, 6535450.0)      # x0, x1, y0, y1 of the computation (Lambert-93)
ALPHA, EXPONENT, T_MIN = 28.0, 6.0, 5.0
BLOCK, TILE, NBOOT = 5.0, 25.0, 1000


@njit(cache=True)
def route(z, src, alpha, p):
    """Mass routing from the cells of `src` (m3) on the DEM z (1 m cells). Returns T (m3 passing through each
    cell) and the deposit."""
    ny, nx = z.shape
    m = src.copy()
    E = np.where(src > 0, z, -1e9) * 1.0           # elevation of the energy line carried by the mass
    T = np.zeros_like(z)
    dep = np.zeros_like(z)
    order = np.argsort(-z.ravel())
    ta = np.tan(np.radians(alpha))
    di = (-1, -1, -1, 0, 0, 1, 1, 1)
    dj = (-1, 0, 1, -1, 1, -1, 0, 1)
    w = np.zeros(8)
    d = np.zeros(8)
    for k in order:
        i = k // nx
        j = k % nx
        if m[i, j] <= 0:
            continue
        T[i, j] += m[i, j]
        if E[i, j] < z[i, j] or i == 0 or j == 0 or i == ny - 1 or j == nx - 1:
            dep[i, j] += m[i, j]
            continue
        s = 0.0
        for n in range(8):
            ii = i + di[n]
            jj = j + dj[n]
            d[n] = np.sqrt(di[n] ** 2 + dj[n] ** 2)
            dz = z[i, j] - z[ii, jj]
            w[n] = (dz / d[n]) ** p if dz > 0 else 0.0
            s += w[n]
        if s == 0:
            dep[i, j] += m[i, j]
            continue
        for n in range(8):
            if w[n] == 0:
                continue
            ii = i + di[n]
            jj = j + dj[n]
            q = m[i, j] * w[n] / s
            e = E[i, j] - d[n] * ta
            E[ii, jj] = (E[ii, jj] * m[ii, jj] + e * q) / (m[ii, jj] + q) if m[ii, jj] > 0 else e
            m[ii, jj] += q
    return T, dep


def load_grids(data: Path) -> dict:
    """DEM, PISR on the 1 m grid of the dataset, cut to WINDOW."""
    x0w, x1w, y0w, y1w = WINDOW
    out = {}
    for k, f in (("dem", "tour_ronde_dem_lidarhd2022_1m.tif"), ("pisr", "tour_ronde_pisr_annual_mean_Wm2_1m.tif")):
        a, tr = read_raster(Path(data) / SITE / "processed" / "grids_1m" / f)
        j0, j1 = int(round(x0w - tr.c)), int(round(x1w - tr.c))
        i0, i1 = int(round(tr.f - y1w)), int(round(tr.f - y0w))
        out[k] = a[i0:i1, j0:j1].astype(float)
    return out


def cells(xyz):
    return np.floor(WINDOW[3] - xyz[:, 1]).astype(int), np.floor(xyz[:, 0] - WINDOW[0]).astype(int)


def sources(d):
    lab = d["scar_id"]
    src, channel = [], []
    for i in np.unique(lab[lab > 0]):
        m = lab == i
        r = dict(id=int(i), n=int(m.sum()), volume_m3=float(d["dh"][m].sum()), rock=float((d["class1"][m] == 2).mean()),
                 slope=float(np.median(d["slope_deg"][m])), z_min=float(d["xyz"][m, 2].min()),
                 z_max=float(d["xyz"][m, 2].max()), x=float(d["xyz"][m, 0].mean()), y=float(d["xyz"][m, 1].mean()))
        (src if r["rock"] >= ROCK_SHARE and r["slope"] >= SOURCE_SLOPE else channel).append(r)
    return sorted(src, key=lambda r: r["volume_m3"]), sorted(channel, key=lambda r: r["volume_m3"])


def route_period(d, dem, src, alpha=ALPHA, p=EXPONENT):
    ii, jj = cells(d["xyz"])
    ny, nx = dem.shape
    T, dep = np.zeros((ny, nx)), np.zeros((ny, nx))
    for r in src:
        m = (d["scar_id"] == r["id"]) & (ii >= 0) & (ii < ny) & (jj >= 0) & (jj < nx)
        s = np.zeros((ny, nx))
        np.add.at(s, (ii[m], jj[m]), -d["dh"][m])          # m3 per cell (core points 1 m apart)
        t, dp = route(dem, s, alpha, p)
        T += t
        dep += dp
    return T, dep


# ---------------------------------------------------------------- ablation in the runout zone
def ice_points(d, G, T):
    g = d["ice"] & ~d["changed_rock"]
    xyz = d["xyz"][g]
    ii, jj = cells(xyz)
    zone_dist = ndimage.distance_transform_edt(T < T_MIN)          # m, horizontal distance to the zone
    e = np.radians(d["aspect_deg"][g].astype(float))
    body = d["apron_id"] > 0
    not_ice = np.isfinite(d["dh"]) & ~d["ice"] & ~body               # rock and uncertain around the aprons
    return dict(xyz=xyz, dh=d["dh"][g], T=T[ii, jj], dzone=zone_dist[ii, jj], pisr=G["pisr"][ii, jj],
                slope=d["slope_deg"][g].astype(float), north=np.cos(e), east=np.sin(e),
                dedge=cKDTree(d["xyz"][not_ice]).query(xyz)[0])


def blocks(P):
    k = np.floor(P["xyz"][:, 0] / BLOCK).astype(int) * 100000 + np.floor(P["xyz"][:, 2] / BLOCK).astype(int)
    _, inv, n = np.unique(k, return_inverse=True, return_counts=True)
    ok = n >= 5
    mean = lambda v: (np.bincount(inv, v) / n)[ok]
    B = {c: mean(P[c]) for c in ("dh", "slope", "north", "east", "pisr", "T", "dedge")}
    B["x"], B["z"] = mean(P["xyz"][:, 0]), mean(P["xyz"][:, 2])
    B["zone"] = (mean((P["T"] >= T_MIN).astype(float)) >= 0.5).astype(float)
    return B


def regression(B, rng, edge=False):
    cols = ["zone", "z", "slope", "north", "east", "pisr"] + (["dedge"] if edge else [])
    X = np.c_[np.ones(len(B["dh"])), np.column_stack([(B[c] - B[c].mean()) / (B[c].std() if c != "zone" else 1) for c in cols])]
    beta = np.linalg.lstsq(X, B["dh"], rcond=None)[0]
    tiles = (np.floor(B["x"] / TILE) * 1000 + np.floor(B["z"] / TILE)).astype(int)
    ut = np.unique(tiles)
    boot = []
    for _ in range(NBOOT):
        idx = np.concatenate([np.where(tiles == t)[0] for t in rng.choice(ut, len(ut))])
        boot.append(np.linalg.lstsq(X[idx], B["dh"][idx], rcond=None)[0][1])
    r2 = 1 - np.sum((B["dh"] - X @ beta) ** 2) / np.sum((B["dh"] - B["dh"].mean()) ** 2)
    return {"zone_effect_m": float(beta[1]), "CI95_m": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "std_coefficients": dict(zip(cols[1:], map(float, beta[2:]))), "R2": float(r2), "n_blocks": int(len(B["dh"])),
            "n_blocks_in_zone": int(B["zone"].sum())}


def stratified(P, edge=False):
    zone = P["T"] >= T_MIN
    kz = np.floor(P["xyz"][:, 2] / 20)
    kp = np.digitize(P["dedge"], [5, 15, 30]) if edge else np.floor(P["slope"] / 10)
    diffs, weights = [], []
    for a in np.unique(kz):
        for b in np.unique(kp):
            m = (kz == a) & (kp == b)
            if (m & zone).sum() >= 20 and (m & ~zone).sum() >= 20:
                diffs.append(np.median(P["dh"][m & zone]) - np.median(P["dh"][m & ~zone]))
                weights.append((m & zone).sum())
    return {"weighted_difference_m": float(np.average(diffs, weights=weights)) if diffs else None, "n_strata": len(diffs),
            "share_of_strata_more_negative": float(np.mean(np.array(diffs) < 0)) if diffs else None}


def analyse(P, rng):
    zone = P["T"] >= T_MIN
    profile = {}
    for a, b in [(0, 0), (0.01, 10), (10, 25), (25, 50), (50, 100), (100, 200)]:
        m = (P["dzone"] > a) & (P["dzone"] <= b) if b else zone
        if m.sum() >= 30:
            profile[f"{a:g}-{b:g} m" if b else "in the zone"] = [float(np.median(P["dh"][m])), int(m.sum())]
    dose = {}
    for a, b in [(T_MIN, 50), (50, 500), (500, 1e9)]:
        m = (P["T"] >= a) & (P["T"] < b)
        if m.sum() >= 30:
            dose[f"T {a:g}-{b:g} m3"] = [float(np.median(P["dh"][m])), int(m.sum())]
    B = blocks(P)
    return {"n_points": int(len(P["dh"])), "zone_area_m2": int(zone.sum()),
            "dh_median_in_zone_m": float(np.median(P["dh"][zone])) if zone.any() else None,
            "dh_median_outside_m": float(np.median(P["dh"][~zone])), "volume_in_zone_m3": float(P["dh"][zone].sum()),
            "stratified": stratified(P), "stratified_edge": stratified(P, True), "distance_profile": profile,
            "dose_response": dose, "block_regression": regression(B, rng), "block_regression_edge": regression(B, rng, True)}


def run(data: Path, out: Path) -> dict:
    out = Path(out) / SITE
    out.mkdir(parents=True, exist_ok=True)
    G = load_grids(data)
    D = {p: read_pair(data, find_pair(SITE, *p.split("__"))) for p in PERIODS}
    src_out, Ts = {"alpha_deg": ALPHA, "exponent": EXPONENT, "periods": {}}, {}
    for p, d in D.items():
        src, channel = sources(d)
        T, dep = route_period(d, G["dem"], src)
        Ts[p] = T
        np.savez_compressed(out / f"runout_{p}.npz", T=T, deposit=dep, x0=WINDOW[0], y1=WINDOW[3])
        src_out["periods"][p] = {"sources": src, "channel": channel, "volume_sources_m3": sum(r["volume_m3"] for r in src),
                                 "volume_channel_m3": sum(r["volume_m3"] for r in channel)}
        print(f"{p}: {len(src)} sources, {src_out['periods'][p]['volume_sources_m3']:,.0f} m3; channel {len(channel)}, "
              f"{src_out['periods'][p]['volume_channel_m3']:,.0f} m3", flush=True)
    json.dump(src_out, open(out / "runout_sources.json", "w"), indent=1)
    rng = np.random.default_rng(1)
    res = {"T_min_m3": T_MIN}
    for p in PERIODS:
        res[p] = analyse(ice_points(D[p], G, Ts[p]), rng)
    res["control_zone_2023_2026_on_2022_2023"] = analyse(ice_points(D[PERIODS[0]], G, Ts[PERIODS[1]]), rng)
    json.dump(res, open(out / "runout_ablation.json", "w"), indent=1)
    for k, v in res.items():
        if isinstance(v, dict):
            r, re_ = v["block_regression"], v["block_regression_edge"]
            print(f"{k}: zone {v['zone_area_m2']} m2, median dh in zone {v['dh_median_in_zone_m']:+.2f} m, outside "
                  f"{v['dh_median_outside_m']:+.2f} m; block regression {r['zone_effect_m']:+.2f} m "
                  f"[{r['CI95_m'][0]:+.2f}, {r['CI95_m'][1]:+.2f}], with the distance to the rock edge "
                  f"{re_['zone_effect_m']:+.2f} m [{re_['CI95_m'][0]:+.2f}, {re_['CI95_m'][1]:+.2f}]", flush=True)
    return res
