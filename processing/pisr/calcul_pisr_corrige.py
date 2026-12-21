r"""Recalcul du PISR annuel du Linceul, en reproduisant le notebook PISR_final.ipynb puis en corrigeant
ses erreurs, pour mesurer leur effet.

Erreurs corrigées (voir tests_synthetiques.py) :
  1. l'horizon (en degrés) était comparé à l'angle zénithal du soleil (en radians) : ombre presque partout ;
  2. l'horizon lu pour le soleil n'était pas celui de sa direction (miroir nord-sud : soleil au sud -> horizon nord) ;
  3. skyview reçoit pente et exposition en radians alors qu'il attend des degrés (erreur du dépôt REDRESS) ;
  4. le mois de décembre et les jours 28 à 31 manquaient ; seules les heures 6 à 17 UTC étaient comptées.

Usage : ..\..\.venv\Scripts\python.exe calcul_pisr_corrige.py
"""
import datetime, sys, time
from pathlib import Path
import numpy as np
import rasterio
from pysolar.solar import get_altitude, get_azimuth

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI.parent))
from horizon import dozier_horizon            # noqa: E402
from dem_products import horneslope, skyview  # noqa: E402

LAT, LON, E0, TAU, LD, LT = 45.87, 6.99, 1361, 0.25, 100, 50
PAS = 10                                       # degrés entre deux directions d'horizon

with rasterio.open(ICI.parent / "mnt" / "MNT_linceul.tif") as src:
    dem = src.read(1).astype(float); tr = src.transform; res = src.res[0]; profil = src.profile
slope, aspect = horneslope(dem, [res])          # radians

cache = ICI / "horizons.npz"
if cache.exists():
    hz = np.load(cache)["h"]
else:
    t = time.time(); av, ar = [], []
    for d in range(0, 180, PAS):
        Eh, _ = dozier_horizon(dem, res, np.radians(d))
        av.append(Eh[0]); ar.append(Eh[1]); print(d, f"{time.time()-t:.0f} s", flush=True)
    hz = np.concatenate([np.stack(av), np.stack(ar)]).astype(np.float32)   # même ordre que le notebook
    np.savez_compressed(cache, h=hz)
N = hz.shape[0]
# direction réelle de chaque horizon stocké (test 1) : avant phi -> 180 - phi ; arrière phi -> 360 - phi
labels = np.concatenate([np.arange(0, 180, PAS), 180 + np.arange(0, 180, PAS)])
az_reel = np.where(labels < 180, 180 - labels, 540 - labels) % 360

def indice_correct(az):
    return int(np.argmin(np.abs((az_reel - az + 180) % 360 - 180)))

def pisr(corrige, dates, heures):
    if corrige:
        vd, ct = skyview(hz, np.degrees(slope), np.degrees(aspect))
    else:
        vd, ct = skyview(hz, slope, aspect)
    fond = np.pi * LD * vd + np.pi * ct * LT
    somme = np.zeros_like(dem); n = 0; dirs = np.zeros_like(dem)
    for jour in dates:
        for h in heures:
            t = datetime.datetime(jour.year, jour.month, jour.day, h, 0, 0, tzinfo=datetime.timezone.utc)
            alt = get_altitude(LAT, LON, t); az = get_azimuth(LAT, LON, t)
            n += 1
            if corrige and alt <= 0:
                somme += fond; continue
            th = np.radians(90 - alt); ph = np.radians(az)
            cs = np.maximum(np.cos(th) * np.cos(slope) + np.sin(th) * np.sin(slope) * np.cos(ph - aspect), 0)
            if corrige:
                H = np.radians(hz[indice_correct(az)])
            else:
                H = hz[int(np.degrees(ph) // PAS)]
            ombre = th > (np.pi / 2 - H)
            direct = E0 * np.exp(-TAU / np.cos(th)) * cs * (~ombre) * (cs > 0)
            somme += direct + fond; dirs += direct
    return somme / n, dirs / n, vd

def ecrire(a, nom):
    p = dict(profil); p.update(dtype="float32", count=1, nodata=None)
    with rasterio.open(ICI / nom, "w", **p) as d:
        d.write(a.astype("float32"), 1)

# 1) réplique du notebook : mois 1 à 11, jours 1 à 27, 6 à 17 h UTC, toutes les erreurs
dates_nb = [datetime.date(2024, m, j) for m in range(1, 12) for j in range(1, 28)]
p0, d0, vd0 = pisr(False, dates_nb, range(6, 18))
ecrire(p0, "PISR_replique_notebook.tif")
# 2) corrigé : toute l'année 2024 (un jour sur deux), toutes les heures, soleil au-dessus de l'horizon
dates_ok = [datetime.date(2024, 1, 1) + datetime.timedelta(days=k) for k in range(0, 366, 2)]
p1, d1, vd1 = pisr(True, dates_ok, range(24))
ecrire(p1, "PISR_corrige.tif"); ecrire(d1, "PISR_corrige_direct.tif")
# 3) corrigé sur les heures de l'article (6 h -- 18 h), pour séparer l'effet des heures
p2, _, _ = pisr(True, dates_ok, range(6, 18))
ecrire(p2, "PISR_corrige_6h_18h.tif")
np.savez_compressed(ICI / "composantes.npz", d0=d0.astype("f4"), vd0=vd0.astype("f4"), vd1=vd1.astype("f4"))
print("fini")
