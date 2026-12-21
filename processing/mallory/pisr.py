r"""PISR (rayonnement solaire potentiel) du Mallory : méthode de l'utilisateur et méthode corrigée du Linceul.

Les deux méthodes utilisent les mêmes fonctions : horizon.py (Dozier) et dem_products.py (REDRESS),
identiques dans linceul_propre/02_pisr_pente_correlations et dans depots/these-mallory (importées ici
depuis le Linceul), et le même MNT (MNT_ADM.tif de l'utilisateur, LiDAR HD 0,5 m, dalle 1001_6539).

  1. « notebook »  : réplique de PISR_final_save.ipynb (Mallory), erreurs comprises : horizon en degrés
                     comparé à un angle en radians, horizon lu dans la mauvaise direction (miroir nord-sud),
                     skyview en radians, mois 1 à 11, jours 1 à 27, 6 à 17 h UTC, Ld = 100, relief limité à la
                     dalle de 1 km. Sert à vérifier que l'on reproduit PISR_ADM_L93.tif.
  2. « corrige_local » : les quatre erreurs corrigées comme au Linceul (verif_pisr/calcul_pisr_corrige.py),
                     toute l'année (un jour sur deux, toutes les heures, la nuit compte 0), Ld = 25, relief
                     limité à la dalle.
  3. « final »     : méthode finale du Linceul (verif_pisr/calcul_pisr_grand_mnt.py) : comme 2, avec en plus
                     les horizons du relief lointain calculés sur une mosaïque LiDAR HD à 2 m (X 997–1006 km,
                     Y 6532–6542 km : Mont Blanc du Tacul, Mont Blanc), combinés aux horizons locaux (maximum).

Usage : python pisr.py      -> resultats/pisr/PISR_<variante>.tif, comparaison_pisr.json, figures/pisr_*.png
"""
import datetime
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import rasterio.errors
from rasterio.enums import Resampling
from pysolar.solar import get_altitude, get_azimuth

from commun import DEPOT, FIG, RES, THESE, ecrire_json, glacier_polygone
from horizon import dozier_horizon            # noqa: E402  (linceul_propre/02_pisr_pente_correlations)
from dem_products import horneslope, skyview  # noqa: E402

LAT, LON, E0, TAU, LT, PAS, RES_LOIN = 45.87, 6.99, 1361, 0.25, 50, 10, 2.0
MNT = DEPOT / "mnt" / "MNT_ADM.tif"
PISR_UTILISATEUR = DEPOT / "PISR_ADM_L93.tif"
DALLES = THESE / "travail_en_cours" / "ign" / "lhd" / "telechargement"
LOIN_X, LOIN_Y = (997, 1006), (6532, 6542)     # km, emprise de la mosaïque du relief lointain
SORTIE = RES / "pisr"


def mosaique_2m():
    nx, ny = (LOIN_X[1] - LOIN_X[0]) * 500, (LOIN_Y[1] - LOIN_Y[0]) * 500
    big = np.zeros((ny, nx))
    n = 0
    for xk in range(*LOIN_X):
        for yk in range(LOIN_Y[0] + 1, LOIN_Y[1] + 1):      # nom de dalle = coin nord-ouest (km)
            f = DALLES / f"LHD_FXX_{xk:04d}_{yk:04d}_MNT_O_0M50_LAMB93_IGN69.tif"
            if not f.exists():
                continue
            try:
                s = rasterio.open(f)
                a = s.read(1, out_shape=(500, 500), resampling=Resampling.average).astype(float)
            except rasterio.errors.RasterioError as e:
                print(f"  dalle illisible, ignorée : {f.name} ({e})", flush=True)
                continue
            with s:
                a[a <= -9000] = 0
                c0 = int(round((s.bounds.left - LOIN_X[0] * 1000) / RES_LOIN))
                l0 = int(round((LOIN_Y[1] * 1000 - s.bounds.top) / RES_LOIN))
            big[max(l0, 0):l0 + 500, max(c0, 0):c0 + 500] = a[max(-l0, 0):, max(-c0, 0):][:ny - max(l0, 0), :nx - max(c0, 0)]
            n += 1
    tb = rasterio.transform.from_origin(LOIN_X[0] * 1000, LOIN_Y[1] * 1000, RES_LOIN, RES_LOIN)
    print(f"mosaïque 2 m : {n} dalles, {big.shape}, z max {big.max():.0f} m", flush=True)
    return big, tb


def _une_direction(args):
    """Horizons avant et arrière d'une direction (processus séparé), échantillonnés sur (lb, cb) si donnés."""
    dem, res, d, lb, cb = args
    Eh, _ = dozier_horizon(dem, res, np.radians(d))
    if lb is None:
        return d, Eh[0].astype(np.float32), Eh[1].astype(np.float32)
    return d, Eh[0][np.ix_(lb, cb)].astype(np.float32), Eh[1][np.ix_(lb, cb)].astype(np.float32)


def horizons_paralleles(dem, res, lb=None, cb=None, workers=9):
    from concurrent.futures import ProcessPoolExecutor
    t = time.time(); out = {}
    with ProcessPoolExecutor(workers) as ex:
        for d, a, b in ex.map(_une_direction, [(dem, res, d, lb, cb) for d in range(0, 180, PAS)]):
            out[d] = (a, b)
            print(f"  horizon {d}° ({time.time()-t:.0f} s)", flush=True)
    dirs = sorted(out)
    return np.concatenate([np.stack([out[d][0] for d in dirs]), np.stack([out[d][1] for d in dirs])])


def horizons(dem, res, cache):
    if cache.exists():
        return np.load(cache)["h"]
    h = horizons_paralleles(dem, res)
    np.savez_compressed(cache, h=h)
    return h


def horizons_lointains(dem, tr, cache):
    if cache.exists():
        return np.load(cache)["h"]
    big, tb = mosaique_2m()
    X = tr.c + tr.a * (np.arange(dem.shape[1]) + .5)
    Y = tr.f + tr.e * (np.arange(dem.shape[0]) + .5)
    cb = np.floor((X - tb.c) / tb.a).astype(int)
    lb = np.floor((Y - tb.f) / tb.e).astype(int)
    h = horizons_paralleles(big, RES_LOIN, lb, cb, workers=6)
    np.savez_compressed(cache, h=h)
    return h


def pisr(dem, slope, aspect, hz, variante):
    lab = np.concatenate([np.arange(0, 180, PAS), 180 + np.arange(0, 180, PAS)])
    az_reel = np.where(lab < 180, 180 - lab, 540 - lab) % 360
    if variante == "notebook":
        vd, ct = skyview(hz, slope, aspect)                       # erreur 3 : radians
        LD = 100
        instants = [datetime.datetime(2024, m, j, h, tzinfo=datetime.timezone.utc)
                    for m in range(1, 12) for j in range(1, 28) for h in range(6, 18)]
    else:
        vd, ct = skyview(hz, np.degrees(slope), np.degrees(aspect))
        LD = 25
        instants = [datetime.datetime(2024, 1, 1, h, tzinfo=datetime.timezone.utc) + datetime.timedelta(days=k)
                    for k in range(0, 366, 2) for h in range(24)]
    fond = np.pi * LD * vd + np.pi * ct * LT
    somme = np.zeros_like(dem)
    direct_s = np.zeros_like(dem)
    t = time.time()
    for i, ti in enumerate(instants):
        alt, az = get_altitude(LAT, LON, ti), get_azimuth(LAT, LON, ti)
        th, ph = np.radians(90 - alt), np.radians(az)
        if variante != "notebook" and alt <= 0:
            continue                                          # nuit : 0
        cs = np.maximum(np.cos(th) * np.cos(slope) + np.sin(th) * np.sin(slope) * np.cos(ph - aspect), 0)
        if variante == "notebook":
            H = hz[int(ph * 180 / np.pi // PAS)]              # erreurs 1 et 2 : degrés, mauvaise direction
        else:
            H = np.radians(hz[int(np.argmin(np.abs((az_reel - az + 180) % 360 - 180)))])
        ombre = th > (np.pi / 2 - H)
        direct = E0 * np.exp(-TAU / np.cos(th)) * cs * (~ombre) * (cs > 0)
        somme += direct + fond
        direct_s += direct
        if i % 1000 == 0:
            print(f"  {variante} : {i}/{len(instants)} ({time.time()-t:.0f} s)", flush=True)
    return somme / len(instants), direct_s / len(instants), vd


def ecrire(a, profil, nom):
    p = dict(profil); p.update(dtype="float32", count=1, nodata=None, crs="EPSG:2154", compress="deflate")
    with rasterio.open(SORTIE / nom, "w", **p) as d:
        d.write(a.astype("float32"), 1)


def comparer(rasters, tr):
    """Statistiques sur le glacier (contour) et différences entre variantes."""
    import shapely
    g = glacier_polygone()
    h, w = next(iter(rasters.values())).shape
    X = tr.c + tr.a * (np.arange(w) + .5)
    Y = tr.f + tr.e * (np.arange(h) + .5)
    XX, YY = np.meshgrid(X, Y)
    m = shapely.contains_xy(g, XX, YY)
    out = {"n_pixels_glacier": int(m.sum())}
    ref = rasters["utilisateur"][m]
    for k, a in rasters.items():
        v = a[m]
        out[k] = {"moyenne": float(np.nanmean(v)), "mediane": float(np.nanmedian(v)), "p05": float(np.nanpercentile(v, 5)),
                  "p95": float(np.nanpercentile(v, 95)),
                  "r_avec_utilisateur": float(np.corrcoef(v, ref)[0, 1]),
                  "rho_avec_utilisateur": float(__import__("scipy.stats", fromlist=["x"]).spearmanr(v, ref)[0]),
                  "ecart_moyen_a_utilisateur": float(np.nanmean(v - ref)),
                  "ecart_abs_max_a_utilisateur": float(np.nanmax(np.abs(v - ref)))}
    return out, m


def figure(rasters, m, tr, chemin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ii, jj = np.nonzero(m)
    sl = (slice(ii.min() - 40, ii.max() + 40), slice(jj.min() - 40, jj.max() + 40))
    ext = (tr.c + sl[1].start * tr.a, tr.c + sl[1].stop * tr.a, tr.f + sl[0].stop * tr.e, tr.f + sl[0].start * tr.e)
    fig, ax = plt.subplots(1, len(rasters) + 1, figsize=(5 * (len(rasters) + 1), 7))
    for a, (k, r) in zip(ax, rasters.items()):
        im = a.imshow(r[sl], extent=ext, cmap="inferno", vmin=0, vmax=400)
        a.contour(m[sl].astype(float), [0.5], colors="c", extent=(ext[0], ext[1], ext[3], ext[2]), linewidths=0.8)
        a.set_title(k)
        plt.colorbar(im, ax=a, shrink=0.6, label="W m⁻²")
    d = rasters["final"] - rasters["utilisateur"]
    im = ax[-1].imshow(d[sl], extent=ext, cmap="RdBu_r", vmin=-150, vmax=150)
    ax[-1].contour(m[sl].astype(float), [0.5], colors="k", extent=(ext[0], ext[1], ext[3], ext[2]), linewidths=0.8)
    ax[-1].set_title("final − utilisateur")
    plt.colorbar(im, ax=ax[-1], shrink=0.6, label="W m⁻²")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("PISR annuel moyen du Mallory (contour du glacier en cyan)")
    fig.tight_layout()
    fig.savefig(chemin, dpi=110)


if __name__ == "__main__":
    SORTIE.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    with rasterio.open(MNT) as s:
        dem = s.read(1).astype(float); tr = s.transform; res = s.res[0]; profil = s.profile
    slope, aspect = horneslope(dem, [res])
    hz_local = horizons(dem, res, SORTIE / "horizons_locaux.npz")
    variantes = sys.argv[1:] or ["notebook", "corrige_local", "final"]
    for v in variantes:
        if (SORTIE / f"PISR_{v}.tif").exists():
            continue
        hz = hz_local
        if v == "final":
            hz = np.maximum(hz_local, horizons_lointains(dem, tr, SORTIE / "horizons_lointains.npz"))
        p, dr, vd = pisr(dem, slope, aspect, hz, v)
        ecrire(p, profil, f"PISR_{v}.tif")
        ecrire(dr, profil, f"PISR_{v}_direct.tif")
        print(f"{v} : PISR {np.nanmin(p):.0f}–{np.nanmax(p):.0f} W m-2", flush=True)
    R = {"utilisateur": rasterio.open(PISR_UTILISATEUR).read(1).astype(float)}
    for v in ["notebook", "corrige_local", "final"]:
        if (SORTIE / f"PISR_{v}.tif").exists():
            R[v] = rasterio.open(SORTIE / f"PISR_{v}.tif").read(1).astype(float)
    stats, m = comparer(R, tr)
    ecrire_json(stats, SORTIE / "comparaison_pisr.json")
    for k, s in stats.items():
        print(k, s)
    if "final" in R:
        figure(R, m, tr, FIG / "pisr_comparaison.png")
