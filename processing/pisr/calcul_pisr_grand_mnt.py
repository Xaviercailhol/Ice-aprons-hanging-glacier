r"""PISR corrigé avec le relief lointain : horizons calculés sur jorassesLHD.tif (5 x 6 km, LiDAR HD,
ré-échantillonné à 2 m), combinés (maximum par direction) avec les horizons locaux à 0,5 m de MNT_linceul.tif.
Le versant italien manque dans jorassesLHD.tif (valeurs 0) : il est plus bas que l'arête vue du Linceul,
il ne crée donc pas d'horizon. Relief au-delà de l'emprise (Mont Blanc, à ~10 km) : non pris en compte.
La moyenne annuelle porte sur toutes les heures (la nuit vaut 0).
Usage : ..\..\.venv\Scripts\python.exe calcul_pisr_grand_mnt.py"""
import datetime, sys, time
from pathlib import Path
import numpy as np, rasterio
from rasterio.enums import Resampling
from pysolar.solar import get_altitude, get_azimuth
ICI = Path(__file__).resolve().parent; sys.path.insert(0, str(ICI.parent))
from horizon import dozier_horizon            # noqa: E402
from dem_products import horneslope, skyview  # noqa: E402
LAT, LON, E0, TAU, LD, LT, PAS, RES_LOIN = 45.87, 6.99, 1361, 0.25, 25, 50, 10, 2.0
# LD passé de 100 à 25 W m-2 sr-1 (13/12/2026) : avec 100, pi*LD = 314 W m-2 de diffus par ciel clair, trop fort ;
# ancienne version : PISR_corrige_grand_mnt_Ld100.tif et ../PISR_linceul_corrige_L93_Ld100.tif

with rasterio.open(ICI.parent / "mnt" / "MNT_linceul.tif") as s:
    dem = s.read(1).astype(float); tr = s.transform; res = s.res[0]; profil = s.profile
slope, aspect = horneslope(dem, [res])
hz_local = np.load(ICI / "horizons.npz")["h"]

cache = ICI / "horizons_grand_mnt.npz"
if cache.exists():
    hz_loin = np.load(cache)["h"]
else:
    with rasterio.open(ICI.parent / "mnt" / "jorassesLHD.tif") as s:
        f = s.res[0] / RES_LOIN
        big = s.read(1, out_shape=(int(s.height * f), int(s.width * f)), resampling=Resampling.average).astype(float)
        tb = s.transform * s.transform.scale(s.width / big.shape[1], s.height / big.shape[0])
    big[big <= 0] = 0.0
    # pixels de la grille fine (centres) dans la grille à 2 m
    X = tr.c + tr.a * (np.arange(dem.shape[1]) + .5); Y = tr.f + tr.e * (np.arange(dem.shape[0]) + .5)
    cb = np.floor((X - tb.c) / tb.a).astype(int); lb = np.floor((Y - tb.f) / tb.e).astype(int)
    t = time.time(); av, ar = [], []
    for d in range(0, 180, PAS):
        Eh, _ = dozier_horizon(big, RES_LOIN, np.radians(d))
        av.append(Eh[0][np.ix_(lb, cb)].astype(np.float32)); ar.append(Eh[1][np.ix_(lb, cb)].astype(np.float32))
        print(d, f"{time.time()-t:.0f} s", flush=True)
    hz_loin = np.concatenate([np.stack(av), np.stack(ar)])
    np.savez_compressed(cache, h=hz_loin)
hz = np.maximum(hz_local, hz_loin)
print("horizon moyen (°) local", np.nanmean(hz_local).round(2), "lointain", np.nanmean(hz_loin).round(2),
      "combiné", np.nanmean(hz).round(2))

lab = np.concatenate([np.arange(0, 180, PAS), 180 + np.arange(0, 180, PAS)])
az_reel = np.where(lab < 180, 180 - lab, 540 - lab) % 360
vd, ct = skyview(hz, np.degrees(slope), np.degrees(aspect))
fond = np.pi * LD * vd + np.pi * ct * LT
somme = np.zeros_like(dem); n = 0
for k in range(0, 366, 2):
    j = datetime.date(2024, 1, 1) + datetime.timedelta(days=k)
    for h in range(24):
        t = datetime.datetime(j.year, j.month, j.day, h, tzinfo=datetime.timezone.utc)
        alt, az = get_altitude(LAT, LON, t), get_azimuth(LAT, LON, t); n += 1
        if alt <= 0:
            continue          # nuit : ni direct, ni diffus, ni terrain (compte pour 0 dans la moyenne annuelle)
        th, ph = np.radians(90 - alt), np.radians(az)
        cs = np.maximum(np.cos(th)*np.cos(slope) + np.sin(th)*np.sin(slope)*np.cos(ph - aspect), 0)
        H = np.radians(hz[int(np.argmin(np.abs((az_reel - az + 180) % 360 - 180)))])
        somme += E0*np.exp(-TAU/np.cos(th))*cs*~(th > np.pi/2 - H) + fond
p = dict(profil); p.update(dtype="float32", count=1, nodata=None)
with rasterio.open(ICI / "PISR_corrige_grand_mnt.tif", "w", **p) as d:
    d.write((somme / n).astype("float32"), 1)
print("fini")
