"""MNT GeoTIFF à partir des points LiDAR HD (classes 1 à 6, moyenne des Z par cellule, trous bouchés par
convolution normalisée), plus un ombrage multidirectionnel.
usage : mnt_lhd.py <sortie_mnt.tif> <x0> <y0> <x1> <y1> <pas_m> <points LHD .npz>..."""
import sys
import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy import ndimage

out = sys.argv[1]; X0, Y0, X1, Y1, r = map(float, sys.argv[2:7])
nx, ny = int(round((X1 - X0) / r)), int(round((Y1 - Y0) / r))
s = np.zeros(nx * ny); n = np.zeros(nx * ny)
for f in sys.argv[7:]:
    d = np.load(f); p = d["xyz"][np.isin(d["Classification"], [1, 2, 3, 4, 5, 6])]
    i = ((Y1 - p[:, 1]) / r).astype(int); j = ((p[:, 0] - X0) / r).astype(int)
    ok = (i >= 0) & (i < ny) & (j >= 0) & (j < nx); k = i[ok] * nx + j[ok]
    s += np.bincount(k, p[ok, 2], nx * ny); n += np.bincount(k, None, nx * ny)
g = np.where(n > 0, s / np.maximum(n, 1), np.nan).reshape(ny, nx)
trous = np.isnan(g); print(f"cellules vides avant comblement : {trous.mean() * 100:.1f} %")
v = np.where(trous, 0, g); w = (~trous).astype(float); gf = g.copy()
for sig in (1, 2, 4, 8, 16):
    a = ndimage.gaussian_filter(v, sig); b = ndimage.gaussian_filter(w, sig)
    m = np.isnan(gf) & (b > 1e-3); gf[m] = a[m] / b[m]
    if not np.isnan(gf).any(): break
prof = dict(driver="GTiff", height=ny, width=nx, count=1, dtype="float32", crs="EPSG:2154",
            transform=from_origin(X0, Y1, r, r), nodata=-9999, compress="deflate")
with rasterio.open(out, "w", **prof) as o:
    o.write(np.where(np.isnan(gf), -9999, gf).astype(np.float32), 1)
    o.update_tags(source="IGN LiDAR HD, classes 1-6", methode=f"moyenne des Z par cellule de {r} m, trous bouches",
                  altitudes="NGF-IGN69")
gy, gx = np.gradient(gf, r); pente = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy); e = np.radians(45)
hs = np.mean([np.clip(np.sin(e) * np.cos(pente) + np.cos(e) * np.sin(pente) * np.cos(np.radians(az) - asp), 0, 1) * wgt
              for az, wgt in ((225, .5), (270, 1), (315, 1.5), (360, 1))], 0) / 1.0
hs = hs / np.nanpercentile(hs, 99.5)
prof.update(dtype="uint8", nodata=0)
with rasterio.open(out.replace(".tif", "_ombrage.tif"), "w", **prof) as o:
    o.write(np.clip(1 + hs * 254, 1, 255).astype(np.uint8), 1)
print(f"ok {out} : {nx} x {ny} cellules de {r} m, Z {np.nanmin(gf):.1f}-{np.nanmax(gf):.1f} m")
