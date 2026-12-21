"""Topographic variables (PISR, slope, aspect, elevation) and the grids and blocks used by the statistics.

PISR (potential incoming solar radiation, mean annual clear-sky irradiance on the inclined surface, W m-2) is read
from the rasters of the dataset (processed/pisr/ or processed/grids_1m/); the model that computed them is in
ice_aprons.pisr. Slope and aspect come from the LiDAR HD DEM smoothed over SMOOTHING m (Linceul, Mallory) or from
the local normals of the core points (Tour Ronde, Triangle du Tacul: their walls are too steep for a 2.5D DEM).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

SMOOTHING = 2.0       # m, smoothing of the DEM before slope and aspect

PISR_FILES = {
    "linceul_grandes_jorasses": ("processed/pisr/pisr_annual_mean_Wm2_0.5m.tif", "processed/pisr/dem_lidarhd2022_0.5m.tif"),
    "mallory_aiguille_du_midi": ("processed/pisr/pisr_annual_mean_Wm2.tif", "processed/pisr/dem_lidarhd2022_0.5m.tif"),
    "tour_ronde_north_face": ("processed/grids_1m/tour_ronde_pisr_annual_mean_Wm2_1m.tif", "processed/grids_1m/tour_ronde_dem_lidarhd2022_1m.tif"),
    "triangle_du_tacul": ("processed/grids_1m/triangle_pisr_annual_mean_Wm2_1m.tif", "processed/grids_1m/triangle_dem_lidarhd2022_1m.tif"),
}


def read_raster(path):
    with rasterio.open(path) as r:
        a = r.read(1).astype(float)
        if r.nodata is not None:
            a[a == r.nodata] = np.nan
        a[a <= -9000] = np.nan
        return a, r.transform


def covariates(data: Path, site: str):
    """PISR, slope (deg), aspect (deg, 0 = north, clockwise, direction of steepest descent) and elevation on the
    grid of the DEM, and its transform. PISR and DEM are on the same grid."""
    fp, fd = (Path(data) / site / f for f in PISR_FILES[site])
    pisr, tr = read_raster(fp)
    z, trz = read_raster(fd)
    assert trz == tr and z.shape == pisr.shape, "PISR and DEM must share the same grid"
    step = tr.a
    zs = ndimage.uniform_filter(np.nan_to_num(z, nan=np.nanmean(z)), size=int(round(SMOOTHING / step)) + 1)
    dzdy, dzdx = np.gradient(zs, -tr.e, tr.a)       # rows go south
    dzdy = -dzdy
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    aspect = (np.degrees(np.arctan2(-dzdx, -dzdy)) + 360) % 360
    return {"PISR": pisr, "slope": slope, "aspect": aspect, "elevation": z}, tr


def sample(rasters: dict, tr, x, y) -> dict:
    """Value of the cell containing each (x, y); NaN outside."""
    col = np.floor((x - tr.c) / tr.a).astype(int)
    row = np.floor((y - tr.f) / tr.e).astype(int)
    h, w = next(iter(rasters.values())).shape
    ok = (row >= 0) & (row < h) & (col >= 0) & (col < w)
    out = {}
    for k, a in rasters.items():
        v = np.full(len(x), np.nan)
        v[ok] = a[row[ok], col[ok]]
        out[k] = v
    return out


def plan_blocks(xy, *values, block=10.0, min_fill=0.3):
    """Means of `values` on square blocks of `block` m in plan (Lambert-93); blocks with fewer points than
    min_fill x block^2 are dropped (core points are 1 m apart)."""
    k = np.floor(xy / block).astype(np.int64)
    key = k[:, 0] * 1_000_000 + k[:, 1]
    _, inv, n = np.unique(key, return_inverse=True, return_counts=True)
    keep = n[inv] >= min_fill * block * block
    _, inv2 = np.unique(key[keep], return_inverse=True)
    return [np.bincount(inv2, weights=v[keep]) / np.bincount(inv2) for v in values]


def dh_grid(xy, dh, step=1.0):
    """Mean dh of the points of each cell of `step` m (Lambert-93), as (array with NaN, x0, y1): the 1 m dh
    rasters of the dataset (processed/dh_grids_1m, processed/m3c2_rasters)."""
    x0, y1 = np.floor(xy[:, 0].min()), np.ceil(xy[:, 1].max())
    col = np.floor((xy[:, 0] - x0) / step).astype(int)
    row = np.floor((y1 - xy[:, 1]) / step).astype(int)
    s = np.zeros((row.max() + 1, col.max() + 1))
    n = np.zeros_like(s)
    np.add.at(s, (row, col), dh)
    np.add.at(n, (row, col), 1)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan), x0, y1


def write_grid(path, a, x0, y1, step=1.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype="float32",
                       crs="EPSG:2154", nodata=-9999, compress="deflate",
                       transform=rasterio.transform.from_origin(x0, y1, step, step)) as w:
        w.write(np.where(np.isfinite(a), a, -9999).astype(np.float32), 1)
