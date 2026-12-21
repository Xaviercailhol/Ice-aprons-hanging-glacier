"""Correlations between the surface change of the ice and its exposure (PISR, slope, aspect).

For each pair, the variables are read at the Lambert-93 position of each ice core point. Because neighbouring
core points are not independent (spatial autocorrelation inflates the significance), the statistics are given at
three scales:
* point by point: Pearson r and R2, Spearman rho;
* means of dh in 50 classes of the variable (classes of more than 1000 points; the method of earlier studies, kept
  for comparison: it removes the scatter and gives high R2);
* means on 10 m blocks in plan, with a multiple regression (PISR, slope, cos and sin of the aspect) that separates
  the effects of variables that are correlated with each other.

At the Linceul, the two summers measured (07/2022 -> 09/2023 and 06/2026 -> 09/2026) are also tested against the
stable rock around the glacier (its dh should not follow PISR), with the smooth deformation of the rock removed,
and over 10/2025 -> 09/2026 without the UAV survey of June 2026 (`linceul_summers`).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, stats

from .sites import LINCEUL_ORIGIN, SITES, find_pair, read_pair
from .topo import covariates, dh_grid, plan_blocks, sample

N_CLASSES, N_MIN = 50, 1000
BLOCK = 10.0
LINCEUL_BOUNDS = {"PISR": (170, 280), "slope": (35, 70), "aspect": (280, 360)}


def by_classes(x, y, lo, hi):
    """Means of y in N_CLASSES classes of x between lo and hi (classes of more than N_MIN points) and the R2 of
    the regression of these means on the class centres."""
    edges = np.linspace(lo, hi, N_CLASSES + 1)
    d = np.digitize(x, edges)
    c = 0.5 * (edges[:-1] + edges[1:])
    mu = np.array([y[d == i].mean() if (d == i).sum() > N_MIN else np.nan for i in range(1, N_CLASSES + 1)])
    v = np.isfinite(mu)
    if v.sum() < 3:
        return c[v], mu[v], np.nan
    return c[v], mu[v], stats.linregress(c[v], mu[v]).rvalue ** 2


def pair_correlations(data: Path, site: str, pair, cov=None, tr=None) -> dict:
    if cov is None:
        cov, tr = covariates(data, site)
    d = read_pair(data, pair)
    xyz, dh = d["xyz"][d["ice"]], d["dh"][d["ice"]]
    v = sample({k: cov[k] for k in ("PISR", "slope", "aspect")}, tr, xyz[:, 0], xyz[:, 1])
    ok = np.all([np.isfinite(a) for a in v.values()], axis=0) & np.isfinite(dh)
    xyz, dh, v = xyz[ok], dh[ok], {k: a[ok] for k, a in v.items()}
    row = {"site": site, "date1": pair.d1, "date2": pair.d2, "n_points": int(ok.sum()),
           "dh_median_m": float(np.median(dh)), "dh_mean_m": float(dh.mean())}
    for k, x in v.items():
        lo, hi = LINCEUL_BOUNDS[k] if site == "linceul_grandes_jorasses" else np.percentile(x, [2, 98])
        r = stats.pearsonr(x, dh)[0]
        m = (x >= lo) & (x <= hi)
        row.update({f"{k}_R2_points": r * r, f"{k}_r_points": r, f"{k}_rho_spearman": stats.spearmanr(x, dh)[0],
                    f"{k}_R2_classes": by_classes(x[m], dh[m], lo, hi)[2]})
    e = np.radians(v["aspect"])
    bdh, bp, bs, bc, bsn = plan_blocks(xyz[:, :2], dh, v["PISR"], v["slope"], np.cos(e), np.sin(e), block=BLOCK)
    rb, pb = stats.pearsonr(bp, bdh)
    X = np.c_[np.ones_like(bp), (bp - bp.mean()) / bp.std(), (bs - bs.mean()) / bs.std(), bc, bsn]
    coef, *_ = np.linalg.lstsq(X, bdh, rcond=None)
    row.update({"n_blocks": len(bdh), "PISR_r_blocks": rb, "PISR_R2_blocks": rb * rb, "PISR_p_blocks": pb,
                "R2_multiple_blocks": 1 - np.sum((bdh - X @ coef) ** 2) / np.sum((bdh - bdh.mean()) ** 2),
                "coef_PISR_m_per_sigma": coef[1], "coef_slope_m_per_sigma": coef[2]})
    return row


# ---------------------------------------------------------------- Linceul: the two summers and their controls
ROCK_MARGIN = 40.0     # m around the glacier (front view) for the control rock
TREND_STEP = 5.0       # m, grid of the rock residuals
TREND_SIGMA = 25.0     # m, smoothing of the deformation surface
SUMMER_PAIRS = [("lhd_2022", "riegl_10_09_2023"), ("16_06_2026", "riegl_05_09_2026"), ("drone_11_10_2025", "16_06_2026")]


def _pisr(a, tr, x, y):
    v = sample({"p": a}, tr, x, y)["p"]
    v[v <= 0] = np.nan
    return v


def pisr_stats(x, y, xy) -> dict:
    r = stats.pearsonr(x, y)[0]
    m = (x >= 170) & (x <= 280)
    _, _, r2c = by_classes(x[m], y[m], 170, 280)
    bdh, bp = plan_blocks(xy, y, x, block=BLOCK)
    rb, pb = stats.pearsonr(bp, bdh)
    return {"n": len(x), "r": r, "R2": r * r, "rho": stats.spearmanr(x, y)[0], "R2_classes": r2c,
            "n_blocks": len(bdh), "R2_blocks": rb * rb, "r_blocks": rb, "p_blocks": pb, "rho_blocks": stats.spearmanr(bp, bdh)[0],
            "dh_per_10W_m": stats.linregress(bp, bdh).slope * 10}


def smooth_trend(Ur, Vr, dr, U, V):
    """Smooth surface of the rock residuals (normalised Gaussian convolution) at the glacier points."""
    u0, v0 = min(Ur.min(), U.min()), min(Vr.min(), V.min())
    iu, iv = ((Ur - u0) / TREND_STEP).astype(int), ((Vr - v0) / TREND_STEP).astype(int)
    shape = (max(iu.max(), int((U.max() - u0) / TREND_STEP)) + 1, max(iv.max(), int((V.max() - v0) / TREND_STEP)) + 1)
    s, n = np.zeros(shape), np.zeros(shape)
    np.add.at(s, (iu, iv), dr)
    np.add.at(n, (iu, iv), 1)
    w = (n > 0).astype(float)
    sg = TREND_SIGMA / TREND_STEP
    t = ndimage.gaussian_filter(np.where(n > 0, s / np.maximum(n, 1), 0) * w, sg) / np.maximum(ndimage.gaussian_filter(w, sg), 1e-6)
    return t[((U - u0) / TREND_STEP).astype(int), ((V - v0) / TREND_STEP).astype(int)]


def linceul_summers(data: Path) -> list[dict]:
    site = "linceul_grandes_jorasses"
    cov, tr = covariates(data, site)
    P = cov["PISR"]
    frame = json.load(open(Path(data) / site / "processed" / "m3c2" / "glacier_frame.json"))
    c, u, v = (np.array(frame[k]) for k in ("centre_local", "u", "v"))
    rows, grids = [], {}
    for d1, d2 in SUMMER_PAIRS:
        d = read_pair(data, find_pair(site, d1, d2))
        x, y = d["xyz"][:, 0], d["xyz"][:, 1]
        loc = d["xyz"] - LINCEUL_ORIGIN
        U, V = (loc - c) @ u, (loc - c) @ v
        g = d["ice"]
        rock = (np.isfinite(d["dh"]) & (d["class1"] == 2) & (d["class2"] == 2) & (d["classification"] == 0)
                & (U > U[g].min() - ROCK_MARGIN) & (U < U[g].max() + ROCK_MARGIN)
                & (V > V[g].min() - ROCK_MARGIN) & (V < V[g].max() + ROCK_MARGIN))
        pg, pr = _pisr(P, tr, x[g], y[g]), _pisr(P, tr, x[rock], y[rock])
        og, orr = np.isfinite(pg), np.isfinite(pr)
        dh, dr = d["dh"][g][og], d["dh"][rock][orr]
        xyg = np.c_[x[g], y[g]][og]
        t = smooth_trend(U[rock][orr], V[rock][orr], dr, U[g][og], V[g][og])
        label = f"{d1} -> {d2}"
        for what, s in (("ice", pisr_stats(pg[og], dh, xyg)),
                        ("stable rock (control)", pisr_stats(pr[orr], dr, np.c_[x[rock], y[rock]][orr])),
                        ("ice, rock deformation removed", pisr_stats(pg[og], dh - t, xyg))):
            rows.append({"period": label, "data": what, **s})
        grids[(d1, d2)] = dh_grid(d["xyz"][g, :2], d["dh"][g])
    # 10/2025 -> 09/2026 without the UAV survey of June 2026: sum of the 1 m dh grids of the two pairs
    (z1, x1, y1), (z2, x2, y2) = grids[SUMMER_PAIRS[2]], grids[SUMMER_PAIRS[1]]
    l1, c1 = np.nonzero(np.isfinite(z1))
    xc, yc = x1 + c1 + 0.5, y1 - l1 - 0.5
    c2, l2 = np.floor(xc - x2).astype(int), np.floor(y2 - yc).astype(int)
    ok = (l2 >= 0) & (l2 < z2.shape[0]) & (c2 >= 0) & (c2 < z2.shape[1])
    s = np.full(len(xc), np.nan)
    s[ok] = z1[l1[ok], c1[ok]] + z2[l2[ok], c2[ok]]
    p = _pisr(P, tr, xc, yc)
    m = np.isfinite(s) & np.isfinite(p)
    rows.append({"period": "drone_11_10_2025 -> riegl_05_09_2026 (sum)", "data": "ice, without the UAV of 06/2026",
                 **pisr_stats(p[m], s[m], np.c_[xc, yc][m])})
    return rows


def run(data: Path, out: Path, sites=None):
    out.mkdir(parents=True, exist_ok=True)
    for site in sites or ("linceul_grandes_jorasses", "mallory_aiguille_du_midi"):
        if not (Path(data) / site).exists() or site not in ("linceul_grandes_jorasses", "mallory_aiguille_du_midi"):
            continue
        cov, tr = covariates(data, site)
        rows = []
        for pair in SITES[site]["pairs"]:
            r = pair_correlations(data, site, pair, cov, tr)
            rows.append(r)
            print(f"{site} {pair.name}: rho(dh, PISR) {r['PISR_rho_spearman']:+.2f}, blocks R2 {r['PISR_R2_blocks']:.2f}", flush=True)
        _write(out / f"correlations_{site}.csv", rows)
        if site == "linceul_grandes_jorasses":
            rows = linceul_summers(data)
            _write(out / "correlations_linceul_summers_2022-2023_2026.csv", rows)
            for r in rows:
                print(f"  {r['period']:44s} {r['data']:32s} rho {r['rho']:+.2f} (10 m blocks {r['rho_blocks']:+.2f})  {r['dh_per_10W_m'] * 100:+.1f} cm per 10 W m-2")


def _write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
