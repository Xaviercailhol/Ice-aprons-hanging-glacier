"""Corrélations dh – topographie sur le glacier du Mallory, méthode du Linceul
(linceul_propre/02_pisr_pente_correlations/correlations_m3c2.py : fonctions importées).

Différences avec les notebooks de l'utilisateur (scatter_*_2025.ipynb) :
  - chaque variable est lue aux coordonnées Lambert-93 de chaque point M3C2 (pas de comparaison pixel à
    pixel de deux rasters qui n'ont pas la même grille) ;
  - dh = M3C2 de la chaîne (calage avec échelle libre), sur le contour du glacier, sans filtre sur dh ;
  - R² point par point, rho de Spearman, R² sur 50 classes (méthode du chapitre), et test sur des blocs
    de 10 m (les points voisins ne sont pas indépendants) avec régression multiple sur les blocs.

Variables : PISR (méthode finale du Linceul, resultats/pisr/PISR_final.tif, et PISR de l'utilisateur
PISR_ADM_L93.tif), pente, exposition et altitude du MNT LiDAR HD 2022 (MNT_ADM.tif, lissé sur 2 m),
épaisseur de glace GPR (Mallory_depths_DEM.tif), altitude et pente du lit (Mallory_bedrock_interpolated_DEM.tif).

Puis décomposition de Lliboutry (linceul_propre/.../lliboutry_m3c2.py, importé, constantes remplacées) sur
les périodes successives du Mallory.

Usage : python correlations.py -> resultats/correlations/chaine.csv, lliboutry.csv, figures/correlations_*.png
"""
import csv
import json

import laspy
import numpy as np
import rasterio
from scipy import ndimage, stats

from commun import DEPOT, FIG, MALLORY, NOMS, RES, ecrire_json
import correlations_m3c2 as C      # linceul_propre/02_pisr_pente_correlations
import lliboutry_m3c2 as L

PAIRES = [("lhd_2022", "drone_08_2025"), ("lhd_2022", "drone_04_2024"), ("drone_04_2024", "drone_09_2024"),
          ("drone_09_2024", "drone_04_2025"), ("drone_04_2025", "drone_08_2025"),
          ("drone_08_2025", "lidar_09_2026"), ("lhd_2022", "lidar_09_2026")]
MNT = DEPOT / "mnt" / "MNT_ADM.tif"
PISR_FINAL = RES / "pisr" / "PISR_final.tif"
PISR_UTIL = DEPOT / "PISR_ADM_L93.tif"
GPR_EP = MALLORY / "gpr" / "Mallory_depths_DEM.tif"
GPR_LIT = MALLORY / "gpr" / "Mallory_bedrock_interpolated_DEM.tif"
SORTIE = RES / "correlations"
# « python correlations.py corps » : mêmes calculs, restreints au corps du glacier détouré sans le dh (corps_glacier.py)
import sys as _sys
CORPS = len(_sys.argv) > 1 and _sys.argv[1] == "corps"
if CORPS:
    SORTIE = RES / "correlations_corps"
    with rasterio.open(RES / "corps" / "corps_glacier.tif") as _r:
        MASQUE_CORPS, T_CORPS = _r.read(1) == 1, _r.transform


def dans_corps(x, y):
    c = np.floor((x - T_CORPS.c) / T_CORPS.a).astype(int)
    l = np.floor((y - T_CORPS.f) / T_CORPS.e).astype(int)
    ok = (c >= 0) & (c < MASQUE_CORPS.shape[1]) & (l >= 0) & (l < MASQUE_CORPS.shape[0])
    out = np.zeros(len(x), bool)
    out[ok] = MASQUE_CORPS[l[ok], c[ok]]
    return out


def lire(f):
    with rasterio.open(f) as r:
        a = r.read(1).astype(float)
        if r.nodata is not None:
            a[a == r.nodata] = np.nan
        a[a <= -9000] = np.nan
        return a, r.transform


def covariables():
    """Rasters sur la grille du MNT (0,5 m) : PISR final, PISR utilisateur, pente, exposition, altitude."""
    C.PISR, C.MNT = PISR_FINAL, MNT
    cov, tr = C.covariables()          # PISR, pente, exposition (MNT lissé sur 2 m)
    cov["PISR_utilisateur"] = lire(PISR_UTIL)[0]
    cov["altitude"] = lire(MNT)[0]
    return cov, tr


def covariables_lit():
    """Épaisseur GPR, altitude et pente du lit (pente calculée sur le lit lissé sur 2 m), chacune avec sa grille."""
    ep, tre = lire(GPR_EP)
    lit, trl = lire(GPR_LIT)
    pas = abs(trl.a), abs(trl.e)
    z = np.where(np.isfinite(lit), lit, np.nanmean(lit))
    zl = ndimage.uniform_filter(z, size=(int(round(2 / pas[1])) + 1, int(round(2 / pas[0])) + 1))
    gy, gx = np.gradient(zl, pas[1], pas[0])
    pente_lit = np.degrees(np.arctan(np.hypot(gx, gy)))
    pente_lit[~np.isfinite(lit)] = np.nan
    return {"epaisseur_GPR": (ep, tre), "altitude_lit": (lit, trl), "pente_lit": (pente_lit, trl)}


def echant(a, tr, x, y):
    return C.echantillonner({"v": a}, tr, x, y)["v"]


def dh_glacier(d1, d2):
    las = laspy.read(RES / "m3c2" / f"{d1}__{d2}" / "m3c2.laz")
    m = (np.asarray(las.glacier) == 1) & np.isfinite(np.asarray(las.distance_m3c2))
    if CORPS:
        m &= dans_corps(np.asarray(las.x), np.asarray(las.y))
    return np.c_[las.x, las.y][m], np.asarray(las.distance_m3c2, float)[m]


def analyser(d1, d2, cov, tr, lit):
    xy, dh = dh_glacier(d1, d2)
    V = {k: echant(a, tr, xy[:, 0], xy[:, 1]) for k, a in cov.items()}
    for k, (a, t) in lit.items():
        V[k] = echant(a, t, xy[:, 0], xy[:, 1])
    ligne = {"date1": d1, "date2": d2, "n_points": len(dh), "dh_moyen_m": float(dh.mean())}
    fig, ax = __import__("matplotlib.pyplot", fromlist=["x"]).subplots(2, 4, figsize=(22, 10))
    for a, (k, x) in zip(ax.ravel(), V.items()):
        ok = np.isfinite(x) & np.isfinite(dh)
        if ok.sum() < 500:
            continue
        xx, yy = x[ok], dh[ok]
        lo, hi = np.percentile(xx, [2, 98])
        r = stats.pearsonr(xx, yy)[0]
        rho = stats.spearmanr(xx, yy)[0]
        f = stats.linregress(xx, yy)
        dans = (xx >= lo) & (xx <= hi)
        cb, mb, r2c = C.par_classes(xx[dans], yy[dans], lo, hi)
        bdh, bx = C.blocs(xy[ok], yy, xx)
        rb, pb = stats.pearsonr(bx, bdh)
        ligne.update({f"{k}_n": int(ok.sum()), f"{k}_r": r, f"{k}_R2": r * r, f"{k}_rho": rho,
                      f"{k}_pente": f.slope, f"{k}_R2_classes": r2c, f"{k}_n_blocs": len(bdh),
                      f"{k}_R2_blocs": rb * rb, f"{k}_r_blocs": rb, f"{k}_p_blocs": pb})
        a.hexbin(xx, yy, gridsize=100, cmap="OrRd", mincnt=1, extent=(lo, hi, -6, 3))
        a.plot(cb, mb, "o-", color="k", ms=3)
        a.plot([lo, hi], [f.intercept + f.slope * lo, f.intercept + f.slope * hi], color="tab:blue", lw=2)
        a.set_xlim(lo, hi); a.set_ylim(-6, 3)
        a.set_title(f"{k} : R² pts {r*r:.2f}, rho {rho:+.2f}, classes {r2c:.2f}, blocs {rb*rb:.2f}", fontsize=9)
    # régression multiple sur blocs de 10 m : PISR final, pente, exposition (cos, sin), altitude
    ok = np.all([np.isfinite(V[k]) for k in ("PISR", "pente", "exposition", "altitude")], axis=0)
    e = np.radians(V["exposition"][ok])
    b = C.blocs(xy[ok], dh[ok], V["PISR"][ok], V["pente"][ok], np.cos(e), np.sin(e), V["altitude"][ok])
    X = np.c_[np.ones_like(b[0]), *[(v - v.mean()) / v.std() for v in (b[1], b[2], b[5])], b[3], b[4]]
    coef, *_ = np.linalg.lstsq(X, b[0], rcond=None)
    ligne["R2_multiple_blocs"] = 1 - np.sum((b[0] - X @ coef) ** 2) / np.sum((b[0] - b[0].mean()) ** 2)
    ligne.update({"coef_PISR_m_par_sigma": coef[1], "coef_pente_m_par_sigma": coef[2], "coef_altitude_m_par_sigma": coef[3]})
    fig.suptitle(f"Mallory, {NOMS[d1]} → {NOMS[d2]} : {len(dh):,} points ; R² multiple (blocs 10 m) "
                 f"{ligne['R2_multiple_blocs']:.2f}")
    fig.tight_layout()
    fig.savefig(FIG / f"correlations{'_corps' if CORPS else ''}_{d1}__{d2}.png", dpi=100)
    print(f"{d1} -> {d2} : " + ", ".join(f"{k} R² {ligne.get(k+'_R2', np.nan):.3f}/blocs {ligne.get(k+'_R2_blocs', np.nan):.2f}"
                                          for k in V), flush=True)
    return ligne


# ------------------------------------------------------------------ Lliboutry
PERIODES = {"lhd_2022__drone_04_2024": "07/2022-04/2024", "drone_04_2024__drone_09_2024": "04/2024-09/2024",
            "drone_09_2024__drone_04_2025": "09/2024-04/2025", "drone_04_2025__drone_08_2025": "04/2025-08/2025",
            "drone_08_2025__lidar_09_2026": "08/2025-09/2026",
            "drone_09_2024__drone_08_2025": "09/2024-08/2025"}
SUCCESSIVES = ["lhd_2022__drone_04_2024", "drone_04_2024__drone_09_2024", "drone_09_2024__drone_04_2025",
               "drone_04_2025__drone_08_2025", "drone_08_2025__lidar_09_2026"]     # sans recouvrement
ANNEES = ["drone_09_2024__drone_08_2025", "drone_08_2025__lidar_09_2026"]       # deux années hydrologiques
ETES = ["drone_04_2024__drone_09_2024", "drone_04_2025__drone_08_2025"]


def lliboutry():
    L.DH = RES / "m3c2"
    L.SORTIE = SORTIE / "lliboutry"
    L.SORTIE.mkdir(parents=True, exist_ok=True)
    L.PERIODES = PERIODES
    # emprise commune à 1 m : englobe tous les rasters dh
    bornes = []
    for p in PERIODES:
        with rasterio.open(RES / "m3c2" / f"dh_{p}.tif") as r:
            bornes.append(r.bounds)
    L.X0 = min(b.left for b in bornes)
    L.Y1 = max(b.top for b in bornes)
    L.NX = int(round(max(b.right for b in bornes) - L.X0))
    L.NY = int(round(L.Y1 - min(b.bottom for b in bornes)))
    L.covariables = lambda: (lambda c: (c[0], c[1]))(covariables())
    if CORPS and not getattr(L, "_grille_corps", False):
        grille0 = L.grille
        xs = L.X0 + 0.5 + np.arange(L.NX); ys = L.Y1 - 0.5 - np.arange(L.NY)
        XX, YY = np.meshgrid(xs, ys)
        mc = dans_corps(XX.ravel(), YY.ravel()).reshape(L.NY, L.NX)
        L.grille = lambda f: np.where(mc, grille0(f), np.nan)
        L._grille_corps = True
    lignes = []
    for b in (10, 20):
        cov = L.covariables_blocs(b)
        for nom, periodes, red in (("etes", ETES, False), ("toutes", SUCCESSIVES, False), ("etes_reduits", ETES, True),
                                   ("annees", ANNEES, False), ("annees_reduites", ANNEES, True)):
            ligne, D, V, res = L.analyser(nom, periodes, b, cov, red)
            lignes.append(ligne)
            L.figure(D, V, res, periodes, nom, b, red)
            print(f"Lliboutry {nom} {b} m : {ligne['n_blocs']} blocs, part répétée {ligne['part_spatiale_repetee']:.2f}, "
                  f"F {ligne['F_alpha']:.2f} (p {ligne['p_F']:.1e}), PISR rho {ligne['PISR_rho']:+.2f} "
                  f"(partiel {ligne['PISR_rho_partiel']:+.2f}), pente rho {ligne['pente_rho']:+.2f}, "
                  f"R² multiple {ligne['R2_multiple_alpha']:.2f}", flush=True)
    cles = list(dict.fromkeys(k for l in lignes for k in l))
    with open(SORTIE / "lliboutry.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cles)
        w.writeheader(); w.writerows(lignes)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    SORTIE.mkdir(parents=True, exist_ok=True)
    C.BLOC = 10.0
    cov, tr = covariables()
    lit = covariables_lit()
    lignes = [analyser(a, b, cov, tr, lit) for a, b in PAIRES if (RES / "m3c2" / f"{a}__{b}" / "m3c2.laz").exists()]
    cles = list(dict.fromkeys(k for l in lignes for k in l))
    with open(SORTIE / "chaine.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cles)
        w.writeheader(); w.writerows(lignes)
    lliboutry()
