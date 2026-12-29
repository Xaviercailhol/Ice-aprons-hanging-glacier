"""Lliboutry (1974) variance model of the surface changes: what repeats from one period to the next.

    dh(i, t) = alpha_i + beta_t + eps(i, t)

alpha_i: effect of block i, common to all periods (the spatial pattern that repeats);
beta_t: effect of period t, the same for all blocks; eps: residual (what does not repeat).
Only the blocks present at all periods are used (balanced design: estimates are simple means, two-way ANOVA
without replication). Outputs: share of the spatial variance that repeats, var(alpha) / (var(alpha) + var(eps)),
the F test of the spatial effect (optimistic: neighbouring blocks are autocorrelated), and the Spearman
correlations of alpha with PISR, slope and northness (plus partial correlations and a multiple regression).

Two block layouts, as in the paper:
* 'plan' (Linceul, Mallory: gentle ice faces, 35-50 deg): blocks of 10 or 20 m in plan, means of the 1 m dh
  grids of the ice; covariates from the DEM and PISR rasters.
* 'front' (Tour Ronde, Triangle du Tacul: walls of 50-70 deg facing north): blocks of 5 m in the front view
  (X, Z), means of the core points; covariates from the local normals of the core points and the PISR grid;
  periods scaled by their spatial standard deviation (different durations).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

from .sites import SITES, find_pair, read_pair
from .topo import covariates, dh_grid, read_raster, sample

# ---------------------------------------------------------------- periods of each analysis
LINCEUL_PERIODS = {
    "lhd_2022__riegl_10_09_2023": "07/2022-09/2023", "riegl_10_09_2023__drone_10_11_2024": "09/2023-11/2024",
    "drone_10_11_2024__riegl_04_2025": "11/2024-04/2025", "riegl_04_2025__drone_11_10_2025": "04/2025-10/2025",
    "drone_11_10_2025__16_06_2026": "10/2025-06/2026", "16_06_2026__riegl_05_09_2026": "06/2026-09/2026"}
LINCEUL_SETS = [  # name, periods, scaled
    ("etes", ["lhd_2022__riegl_10_09_2023", "riegl_04_2025__drone_11_10_2025", "16_06_2026__riegl_05_09_2026"], False),
    ("toutes", list(LINCEUL_PERIODS), False),
    ("etes_reduits", ["lhd_2022__riegl_10_09_2023", "riegl_04_2025__drone_11_10_2025", "16_06_2026__riegl_05_09_2026"], True),
    ("etes_sans_2025", ["lhd_2022__riegl_10_09_2023", "16_06_2026__riegl_05_09_2026"], False)]
LINCEUL_GRID = (1009239.0, 6537975.0, 274, 252)          # common 1 m extent of the dh grids (x0, y1, nx, ny)

MALLORY_PERIODS = {
    "lhd_2022__drone_04_2024": "07/2022-04/2024", "drone_04_2024__drone_09_2024": "04/2024-09/2024",
    "drone_09_2024__drone_04_2025": "09/2024-04/2025", "drone_04_2025__drone_08_2025": "04/2025-08/2025",
    "drone_08_2025__lidar_09_2026": "08/2025-09/2026", "drone_09_2024__drone_08_2025": "09/2024-08/2025"}
_SUCC = ["lhd_2022__drone_04_2024", "drone_04_2024__drone_09_2024", "drone_09_2024__drone_04_2025",
         "drone_04_2025__drone_08_2025", "drone_08_2025__lidar_09_2026"]
_SUMMERS = ["drone_04_2024__drone_09_2024", "drone_04_2025__drone_08_2025"]
_YEARS = ["drone_09_2024__drone_08_2025", "drone_08_2025__lidar_09_2026"]
MALLORY_SETS = [("etes", _SUMMERS, False), ("toutes", _SUCC, False), ("etes_reduits", _SUMMERS, True),
                ("annees", _YEARS, False), ("annees_reduites", _YEARS, True)]

FRONT_SETS = {
    "tour_ronde_north_face": {"tls": ["tls_2022-08-24__tls_2023-09-30", "tls_2023-09-30__tls_2026-09-05"],
                              "3p": ["lhd_2022-07-16__tls_2022-08-24", "tls_2022-08-24__tls_2023-09-30",
                                     "tls_2023-09-30__tls_2026-09-05"]},
    "triangle_du_tacul": {"tls": ["lhd_2022-07-17__tls_2022-08-29", "tls_2022-08-29__tls_2023-09"]}}
FRONT_BLOCK, FRONT_MIN_POINTS = 5.0, 8
MIN_FILL = 0.5      # plan blocks: share of valid 1 m cells


# ---------------------------------------------------------------- the model
def decompose(D):
    """D: blocks x periods, no missing value."""
    m = D.mean()
    alpha = D.mean(axis=1) - m
    beta = D.mean(axis=0) - m
    eps = D - m - alpha[:, None] - beta[None, :]
    n, p = D.shape
    ss_a = p * (alpha ** 2).sum()
    ms_a, ms_e = ss_a / (n - 1), (eps ** 2).sum() / ((n - 1) * (p - 1))
    F = ms_a / ms_e
    var_a = max((ms_a - ms_e) / p, 0.0)          # ANOVA estimator of var(alpha)
    return dict(alpha=alpha, beta=beta, eps=eps, F=F, p_F=stats.f.sf(F, n - 1, (n - 1) * (p - 1)),
                var_alpha=var_a, var_eps=ms_e, repeated_share=var_a / (var_a + ms_e))


def partial_spearman(y, x, zs):
    ry, rx = stats.rankdata(y), stats.rankdata(x)
    Z = np.c_[np.ones(len(y)), *[stats.rankdata(z) for z in zs]]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    return stats.pearsonr(ex, ey)


# ---------------------------------------------------------------- plan blocks (Linceul, Mallory)
class PlanGrid:
    def __init__(self, x0, y1, nx, ny):
        self.x0, self.y1, self.nx, self.ny = x0, y1, nx, ny

    def place(self, a, ax0, ay1):
        """Put a 1 m grid whose upper-left corner is (ax0, ay1) on the common grid."""
        out = np.full((self.ny, self.nx), np.nan)
        c0, l0 = int(round(ax0 - self.x0)), int(round(self.y1 - ay1))
        h, w = min(a.shape[0], self.ny - l0), min(a.shape[1], self.nx - c0)
        out[l0:l0 + h, c0:c0 + w] = a[:h, :w]
        return out

    def blocks(self, a, b):
        ny, nx = self.ny // b, self.nx // b
        a = a[:ny * b, :nx * b].reshape(ny, b, nx, b)
        n = np.isfinite(a).sum(axis=(1, 3))
        with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            m = np.nanmean(a, axis=(1, 3))
        m[n < MIN_FILL * b * b] = np.nan
        return m.ravel()

    def centres(self):
        return np.meshgrid(self.x0 + 0.5 + np.arange(self.nx), self.y1 - 0.5 - np.arange(self.ny))


def ice_dh_grids(data, site, periods):
    """1 m dh grid of the ice of each period, built from the core points (same as the dataset's rasters)."""
    out = {}
    for p in periods:
        d1, d2 = p.split("__")
        d = read_pair(data, find_pair(site, d1, d2))
        m = d.get("outline", d["ice"])      # Mallory: outline here, glacier body applied to the grid (body_only)
        out[p] = dh_grid(d["xyz"][m, :2], d["dh"][m])
    return out


def plan_analysis(data: Path, site: str, out: Path, body_only=False) -> list[dict]:
    if site == "linceul_grandes_jorasses":
        names, sets = LINCEUL_PERIODS, LINCEUL_SETS
    else:
        names, sets = MALLORY_PERIODS, MALLORY_SETS
    grids = ice_dh_grids(data, site, names)
    if site == "linceul_grandes_jorasses":
        G = PlanGrid(*LINCEUL_GRID)
    else:     # common extent of all the dh grids
        x0 = min(g[1] for g in grids.values())
        y1 = max(g[2] for g in grids.values())
        G = PlanGrid(x0, y1, int(round(max(g[1] + g[0].shape[1] for g in grids.values()) - x0)),
                     int(round(y1 - min(g[2] - g[0].shape[0] for g in grids.values()))))
    placed = {p: G.place(*g) for p, g in grids.items()}
    X, Y = G.centres()
    if body_only:       # Mallory: glacier body outlined without dh (processed/glacier_body_mask_0.5m.tif)
        mask, trm = read_raster(Path(data) / site / "processed" / "glacier_body_mask_0.5m.tif")
        inside = sample({"m": mask}, trm, X.ravel(), Y.ravel())["m"].reshape(X.shape) == 1
        placed = {p: np.where(inside, a, np.nan) for p, a in placed.items()}
    cov, tr = covariates(data, site)
    rows = []
    for b in (10, 20):
        v = sample({k: cov[k] for k in ("PISR", "slope", "aspect")}, tr, X.ravel(), Y.ravel())
        e = np.radians(v["aspect"]).reshape(X.shape)
        V = np.column_stack([G.blocks(v["PISR"].reshape(X.shape), b), G.blocks(v["slope"].reshape(X.shape), b),
                             G.blocks(np.cos(e), b), G.blocks(np.sin(e), b)])
        for name, periods, scaled in sets:
            D = np.column_stack([G.blocks(placed[p], b) for p in periods])
            ok = np.all(np.isfinite(D), axis=1) & np.all(np.isfinite(V), axis=1)
            Dk, Vk = D[ok], V[ok]
            if scaled:
                Dk = (Dk - Dk.mean(axis=0)) / Dk.std(axis=0)
            rows.append(_row(name, b, periods, names, Dk, Vk))
    return rows


def _row(name, b, periods, names, D, V):
    r = decompose(D)
    a = r["alpha"]
    row = {"set": name, "block_m": b, "n_blocks": len(a), "n_periods": len(periods), "F_alpha": r["F"],
           "p_F": r["p_F"], "repeated_share": r["repeated_share"], "sd_alpha": np.sqrt(r["var_alpha"]),
           "sd_eps": np.sqrt(r["var_eps"])}
    for j, p in enumerate(periods):
        row[f"beta_{names[p]}"] = r["beta"][j]
    for j in range(len(periods)):
        for k in range(j + 1, len(periods)):
            row[f"rho_{names[periods[j]]}_vs_{names[periods[k]]}"] = stats.spearmanr(D[:, j], D[:, k])[0]
    labels = ("PISR", "slope", "north", "east")
    for i, k in enumerate(labels):
        others = [V[:, j] for j in range(4) if j != i]
        rho, p = stats.spearmanr(V[:, i], a)
        rp, pp = partial_spearman(a, V[:, i], others)
        row.update({f"{k}_rho": rho, f"{k}_p": p, f"{k}_rho_partial": rp, f"{k}_p_partial": pp})
    Z = (V - V.mean(axis=0)) / V.std(axis=0)
    A = np.c_[np.ones(len(a)), Z]
    coef, *_ = np.linalg.lstsq(A, a, rcond=None)
    row["R2_multiple_alpha"] = 1 - ((a - A @ coef) ** 2).sum() / ((a - a.mean()) ** 2).sum()
    for i, k in enumerate(labels):
        row[f"coef_{k}_per_sigma"] = coef[i + 1]
    return row


# ---------------------------------------------------------------- front-view blocks (Tour Ronde, Triangle du Tacul)
def front_analysis(data: Path, site: str, pairs: list[str]) -> dict:
    pisr, tr = read_raster(Path(data) / site / "processed" / "grids_1m" /
                           {"tour_ronde_north_face": "tour_ronde_pisr_annual_mean_Wm2_1m.tif",
                            "triangle_du_tacul": "triangle_pisr_annual_mean_Wm2_1m.tif"}[site])
    D = [read_pair(data, find_pair(site, *p.split("__"))) for p in pairs]
    X0 = min(d["xyz"][:, 0].min() for d in D)
    Z0 = min(d["xyz"][:, 2].min() for d in D)
    key = lambda x: np.floor((x[:, 0] - X0) / FRONT_BLOCK).astype(int) * 100000 + np.floor((x[:, 2] - Z0) / FRONT_BLOCK).astype(int)
    tables = []
    for d in D:
        ok = np.isfinite(d["dh"])
        x, k = d["xyz"], key(d["xyz"])
        t = {}
        for name, m in (("all", ok), ("ice", d["ice"])):
            u, inv, n = np.unique(k[m], return_inverse=True, return_counts=True)
            mean = np.bincount(inv, d["dh"][m]) / n
            t[name] = dict(zip(u[n >= FRONT_MIN_POINTS], mean[n >= FRONT_MIN_POINTS]))
        u, inv = np.unique(k[ok], return_inverse=True)
        t["scar"] = dict(zip(u, np.bincount(inv, (d["scar_id"][ok] > 0).astype(float)) > 0))
        cnt = np.bincount(inv)
        asp = np.radians(d["aspect_deg"][ok].astype(float))
        t["cov"] = {nm: dict(zip(u, np.bincount(inv, v) / cnt)) for nm, v in
                    (("x", x[ok, 0]), ("y", x[ok, 1]), ("z", x[ok, 2]), ("slope", d["slope_deg"][ok].astype(float)),
                     ("north", np.cos(asp)), ("east", np.sin(asp)))}
        tables.append(t)
    pisr_at = lambda xb, yb: sample({"p": pisr}, tr, xb, yb)["p"]
    res = {}
    for name, no_scar in (("all", False), ("all", True)):
        common = set.intersection(*[set(t[name]) for t in tables])
        scarred = {b for b in common if any(t["scar"].get(b, False) for t in tables)}
        if no_scar:
            common -= scarred
        b = np.array(sorted(common))
        Y = np.array([[t[name][k] for k in b] for t in tables]).T
        res[f"{name}{'_without_scars' if no_scar else ''}"] = _front_stats(Y, b, tables, pisr_at, scarred, no_scar)
    b = np.array(sorted(set.intersection(*[set(t["ice"]) for t in tables])))
    if len(b) > 10:
        Y = np.array([[t["ice"][k] for k in b] for t in tables]).T
        Yr = Y / Y.std(0)
        alpha = Yr.mean(1) - Yr.mean()
        eps = Yr - Yr.mean() - alpha[:, None] - (Yr.mean(0) - Yr.mean())[None, :]
        nb, nt = Yr.shape
        share = alpha.var(ddof=1) / (alpha.var(ddof=1) + (eps ** 2).sum() / ((nb - 1) * (nt - 1)))
        c0 = tables[0]["cov"]
        xb, yb = (np.array([c0[v][k] for k in b]) for v in ("x", "y"))
        cv = {"PISR": pisr_at(xb, yb), "slope": np.array([c0["slope"][k] for k in b]),
              "north": np.array([c0["north"][k] for k in b])}
        res["ice"] = {"n_blocks": int(nb), "repeated_share": float(share),
                      "spearman": {k: [float(x) for x in stats.spearmanr(alpha, v)] for k, v in cv.items()},
                      "mean_dh_per_period_m": [float(v) for v in Y.mean(0)]}
    return res


def _front_stats(Y, b, tables, pisr_at, scarred, no_scar):
    Yr = Y / Y.std(0)                                   # periods scaled (different durations)
    alpha = Yr.mean(1) - Yr.mean()
    eps = Yr - Yr.mean() - alpha[:, None] - (Yr.mean(0) - Yr.mean())[None, :]
    nb, nt = Yr.shape
    ms_e = (eps ** 2).sum() / ((nb - 1) * (nt - 1))
    share = alpha.var(ddof=1) / (alpha.var(ddof=1) + ms_e)
    F = nt * alpha.var(ddof=1) / ms_e
    c0 = tables[0]["cov"]
    xb, yb, zb = (np.array([c0[v][k] for k in b]) for v in ("x", "y", "z"))
    cv = {"PISR": pisr_at(xb, yb), "slope": np.array([c0["slope"][k] for k in b]),
          "north": np.array([c0["north"][k] for k in b]), "east": np.array([c0["east"][k] for k in b]), "elevation": zb}
    Z = np.column_stack([(v - v.mean()) / v.std() for v in (cv["PISR"], cv["slope"], cv["north"], cv["east"])])
    A = np.column_stack([np.ones(nb), Z])
    coef, *_ = np.linalg.lstsq(A, alpha, rcond=None)
    others = [cv["slope"], cv["north"], cv["east"]]
    top = np.argsort(alpha)[:max(1, nb // 20)]
    return {"n_blocks": int(nb), "n_periods": int(nt), "scar_blocks_removed": int(len(scarred)) if no_scar else 0,
            "share_of_scar_blocks_in_the_5pc_most_negative": float(np.mean([b[i] in scarred for i in top])),
            "repeated_share": float(share), "F": float(F), "p_F": float(stats.f.sf(F, nb - 1, (nb - 1) * (nt - 1))),
            "spearman": {k: [float(x) for x in stats.spearmanr(alpha, v)] for k, v in cv.items()},
            "partial_spearman_PISR": [float(x) for x in partial_spearman(alpha, cv["PISR"], others)],
            "R2_multiple": float(1 - ((alpha - A @ coef) ** 2).sum() / ((alpha - alpha.mean()) ** 2).sum()),
            "coef_PISR_slope_north_east": [float(c) for c in coef[1:]]}


# ---------------------------------------------------------------- all sites
def run(data: Path, out: Path, sites=None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for site in sites or SITES:
        if not (Path(data) / site).exists():
            continue
        if site in ("linceul_grandes_jorasses", "mallory_aiguille_du_midi"):
            variants = [("", False)] + ([("_glacier_body", True)] if site == "mallory_aiguille_du_midi" else [])
            for suffix, body in variants:
                rows = plan_analysis(data, site, out, body_only=body)
                keys = list(dict.fromkeys(k for r in rows for k in r))
                with open(out / f"lliboutry_{site}{suffix}.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=keys)
                    w.writeheader()
                    w.writerows(rows)
                for r in rows:
                    print(f"{site}{suffix} {r['set']:16s} {r['block_m']:2d} m: {r['n_blocks']:4d} blocks, repeated share "
                          f"{r['repeated_share']:.2f}, rho(alpha, PISR) {r['PISR_rho']:+.2f}", flush=True)
                results[site + suffix] = rows
        else:
            for name, pairs in FRONT_SETS[site].items():
                r = front_analysis(data, site, pairs)
                json.dump(r, open(out / f"lliboutry_{site}_{name}.json", "w"), indent=1)
                g = r.get("ice", {})
                print(f"{site} {name}: ice {g.get('n_blocks')} blocks, repeated share {g.get('repeated_share', np.nan):.2f}, "
                      f"rho(alpha, PISR) {g.get('spearman', {}).get('PISR', [np.nan])[0]:+.2f}", flush=True)
                results[f"{site}_{name}"] = r
    return results
