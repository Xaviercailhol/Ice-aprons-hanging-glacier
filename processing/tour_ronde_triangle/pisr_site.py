"""PISR annuel (même modèle que verif_pisr/calcul_pisr_grand_mnt.py du Linceul) sur un MNT LiDAR HD à 1 m
construit à partir des points (classes 1 à 6, moyenne par cellule, trous comblés).
usage : pisr_site.py <sortie.npz> <x0> <y0> <x1> <y1> <lat> <lon> <npz LHD>..."""
import os as _os  # roots of the input data: set them with environment variables or edit here
THESIS_ROOT = _os.environ.get("THESIS_ROOT", "path/to/thesis_folder")
WORK_DIR = _os.environ.get("WORK_DIR", "path/to/intermediate_files")
import sys, datetime, time
import numpy as np
from scipy import ndimage
sys.path.insert(0, THESIS_ROOT + r"\linceul_propre\02_pisr_pente_correlations")
from horizon import dozier_horizon
from dem_products import horneslope, skyview
from pysolar.solar import get_altitude, get_azimuth
out = sys.argv[1]; x0, y0, x1, y1, LAT, LON = map(float, sys.argv[2:8]); R = 1.0
E0, TAU, LD, LT, PAS = 1361, 0.25, 25, 50, 10
nx, ny = int((x1-x0)/R), int((y1-y0)/R)
s = np.zeros(nx*ny); n = np.zeros(nx*ny)
for f in sys.argv[8:]:
    d = np.load(f); p = d['xyz'][np.isin(d['Classification'], [1,2,3,4,5,6])]
    i = ((p[:,0]-x0)//R).astype(int); j = ((y1-p[:,1])//R).astype(int); m = (i>=0)&(i<nx)&(j>=0)&(j<ny); k = j[m]*nx+i[m]
    s += np.bincount(k, p[m,2], nx*ny); n += np.bincount(k, None, nx*ny)
dem = np.where(n > 0, s/np.maximum(n, 1), np.nan).reshape(ny, nx)        # ligne 0 = nord
vide = ~np.isfinite(dem); print('trous', vide.mean())
idx = ndimage.distance_transform_edt(vide, return_distances=False, return_indices=True); dem = dem[tuple(idx)]
slope, aspect = horneslope(dem, [R])
t = time.time(); av, ar = [], []
for dd in range(0, 180, PAS):
    Eh, _ = dozier_horizon(dem, R, np.radians(dd)); av.append(Eh[0].astype(np.float32)); ar.append(Eh[1].astype(np.float32))
    print(dd, f'{time.time()-t:.0f} s', flush=True)
hz = np.concatenate([np.stack(av), np.stack(ar)]); del av, ar
lab = np.concatenate([np.arange(0, 180, PAS), 180 + np.arange(0, 180, PAS)])
az_reel = np.where(lab < 180, 180 - lab, 540 - lab) % 360
vd, ct = skyview(hz, np.degrees(slope), np.degrees(aspect))
fond = np.pi*LD*vd + np.pi*ct*LT
somme = np.zeros_like(dem); k = 0
for jd in range(0, 366, 2):
    j = datetime.date(2024, 1, 1) + datetime.timedelta(days=jd)
    for h in range(24):
        tt = datetime.datetime(j.year, j.month, j.day, h, tzinfo=datetime.timezone.utc)
        alt, az = get_altitude(LAT, LON, tt), get_azimuth(LAT, LON, tt); k += 1
        if alt <= 0: continue
        th, ph = np.radians(90-alt), np.radians(az)
        cs = np.maximum(np.cos(th)*np.cos(slope) + np.sin(th)*np.sin(slope)*np.cos(ph-aspect), 0)
        H = np.radians(hz[int(np.argmin(np.abs((az_reel - az + 180) % 360 - 180)))])
        somme += E0*np.exp(-TAU/np.cos(th))*cs*~(th > np.pi/2 - H) + fond
np.savez_compressed(out, pisr=(somme/k).astype(np.float32), dem=dem.astype(np.float32), pente=np.degrees(slope).astype(np.float32),
                    expo=np.degrees(aspect).astype(np.float32), x0=x0, y1=y1, R=R)
print('fini', out)
