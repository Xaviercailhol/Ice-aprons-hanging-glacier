"""M3C2 entre les dates du Mallory, avec la chaîne du Linceul (m3c2_auto/m3c2_cloudcompy.py, importé
tel quel et lancé dans l'environnement CloudComPy).

Pour une paire (date1 -> date2) :
 1. nuages : voxels de 20 cm (donnees/<date>_vox20.las) ramenés dans le repère du LiDAR HD par notre
    matrice (resultats/calage/<date>__emprise/) ; le LiDAR HD est la référence ;
 2. points de calcul : nuage de la date 1 sous-échantillonné à PAS_COEUR m, sur le glacier et un anneau
    de ANNEAU m autour (roche, pour mesurer l'erreur de calage) ;
 3. M3C2 CloudComPy : normale à NORMALE m orientée vers +Z (pentes de 40° en moyenne, toutes
    orientations : +Y du Linceul ne convient pas aux replats), cylindre de PROJECTION m, profondeur
    PROFONDEUR m. Distance + = épaississement ;
 4. seuil (Lague et al. 2013) : LoD95 = 1,96 (sqrt(σ1²/n1 + σ2²/n2) + reg), reg = hypot(médiane, NMAD)
    du M3C2 sur la roche stable de la paire (hors du glacier + 15 m, roche sûre du classifieur dans les
    deux dates si possible) ;
 5. bilan sur le glacier (contour glacier_position.shp ∪ emprise du 18/08/2025) : dh moyen, médian,
    volume (dh × surface : 1 m² en plan / cos pente, pente
    de l'ACP locale), part significative ; raster de dh à 1 m (Lambert-93).

Usage : python m3c2.py [d1 d2]           (sans argument : toutes les paires de PAIRES)
Sorties : resultats/m3c2/<d1>__<d2>/ (m3c2.laz, bilan.json, carte.png), resultats/m3c2/dh_<d1>__<d2>.tif,
resultats/m3c2/bilan_paires.csv
"""
import json
import sys
import time

import laspy
import numpy as np
import rasterio
from scipy.spatial import cKDTree

from commun import (A, DATES, DONNEES, M3C2_DIR, NOMS, ORIGINE, RES, dans_poly, ecrire_json,
                    glacier_polygone, lancer_cloudcompy)
from caler import appliquer_global

PAS_COEUR = 1.0
NORMALE = 6.0
PROJECTION = 2.0
PROFONDEUR = 15.0
ANNEAU = 60.0
MARGE_ROCHE = 15.0
MODE_CALAGE = "emprise"
PAIRES = [
    ("lhd_2022", "drone_04_2024"), ("drone_04_2024", "drone_09_2024"), ("drone_09_2024", "drone_04_2025"),
    ("drone_04_2025", "drone_08_2025"),
    ("lhd_2022", "drone_09_2024"), ("lhd_2022", "drone_04_2025"), ("lhd_2022", "drone_08_2025"),
    ("drone_04_2024", "drone_08_2025"), ("drone_09_2024", "drone_08_2025"),     # paires de l'utilisateur
    ("drone_08_2025", "lidar_09_2026"), ("lhd_2022", "lidar_09_2026"), ("drone_09_2024", "lidar_09_2026"),
]
SORTIE = RES / "m3c2"


def matrice(date, mode=MODE_CALAGE):
    if date == "lhd_2022":
        return np.eye(4)
    j = json.loads((RES / "calage" / f"{date}__{mode}" / "journal.json").read_text(encoding="utf-8"))
    return np.array(j["matrice_lambert93"])


def nuage(date, mode=MODE_CALAGE):
    """Voxels (Lambert-93, repère du LiDAR HD) et classe glace/roche du classifieur (même transformation)."""
    G = matrice(date, mode)
    las = laspy.read(DONNEES / f"{date}_vox20.las")
    xyz = appliquer_global(G, np.c_[las.x, las.y, las.z])
    c = laspy.read(DONNEES / "classes" / f"{date}_classe.laz")
    xc = appliquer_global(G, np.c_[c.x, c.y, c.z])
    return xyz, xc, np.asarray(c.classification)


def voxel_representant(xyz, pas):
    ijk = np.floor((xyz - xyz.min(0)) / pas).astype(np.int64)
    _, idx = np.unique(np.ravel_multi_index(ijk.T, ijk.max(0) + 1), return_index=True)
    return np.sort(idx)


def nmad(x):
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m)))


def lancer(n1, n2, coeur, dossier):
    for nom, a in (("nuage1", n1), ("nuage2", n2), ("coeur", coeur)):
        A.ecrire_las(a - ORIGINE, dossier / f"{nom}_local.las")
    p = {"nuage1": str(dossier / "nuage1_local.las"), "nuage2": str(dossier / "nuage2_local.las"),
         "coeur": str(dossier / "coeur_local.las"), "fichier_param": str(dossier / "m3c2_parametres.txt"),
         "sortie": str(dossier / "m3c2_brut.npz"),
         "parametres": {"NormalScale": NORMALE, "NormalMode": 0, "NormalUseCorePoints": False,
                        "NormalPreferedOri": 4, "SearchScale": PROJECTION, "SearchDepth": PROFONDEUR,
                        "SubsampleEnabled": False, "RegistrationErrorEnabled": False,
                        "UseMedian": False, "UseMinPoints4Stat": True, "MinPoints4Stat": 5,
                        "UseOriginalCloud": False, "ExportStdDevInfo": True, "PositiveSearchOnly": False}}
    fp = dossier / "m3c2_entree.json"
    fp.write_text(json.dumps(p, indent=1), encoding="utf-8")
    lancer_cloudcompy(M3C2_DIR / "m3c2_cloudcompy.py", fp)
    for nom in ("nuage1", "nuage2", "coeur"):
        (dossier / f"{nom}_local.las").unlink()
    r = dict(np.load(dossier / "m3c2_brut.npz"))
    r["xyz"] = r["xyz"].astype(float) + ORIGINE
    return r


def normale_z(nuage, pts, k=200):
    """|composante verticale| de la normale locale (ACP sur les k voxels de 20 cm les plus proches, ~3 m)."""
    arbre = cKDTree(nuage)
    nz = np.empty(len(pts))
    for i in range(0, len(pts), 100_000):
        _, idx = arbre.query(pts[i:i + 100_000], k=k, workers=-1)
        v = nuage[idx] - nuage[idx].mean(1, keepdims=True)
        _, vec = np.linalg.eigh(np.einsum("nki,nkj->nij", v, v))
        nz[i:i + 100_000] = np.abs(vec[:, 2, 0])
    return nz


def volume(xyz, dh, nz, pas=1.0):
    """Volume = somme sur les cellules de 1 m en plan de (dh moyen selon la normale / cos pente moyen) ;
    surface vraie = somme des 1 / cos pente ; surface en plan = nombre de cellules."""
    k = np.floor(xyz[:, 0] / pas).astype(np.int64) * 10_000_000 + np.floor(xyz[:, 1] / pas).astype(np.int64)
    _, inv, n = np.unique(k, return_inverse=True, return_counts=True)
    d = np.bincount(inv, dh) / n
    c = np.clip(np.bincount(inv, nz) / n, 0.2, 1.0)
    return float(np.sum(d / c) * pas * pas), float(np.sum(1 / c) * pas * pas), float(len(n) * pas * pas)


def raster_dh(xy, dh, chemin, pas=1.0):
    x0, y1 = np.floor(xy[:, 0].min()), np.ceil(xy[:, 1].max())
    col = np.floor((xy[:, 0] - x0) / pas).astype(int)
    lig = np.floor((y1 - xy[:, 1]) / pas).astype(int)
    s = np.zeros((lig.max() + 1, col.max() + 1)); n = np.zeros_like(s)
    np.add.at(s, (lig, col), dh); np.add.at(n, (lig, col), 1)
    a = np.where(n > 0, s / np.maximum(n, 1), -9999).astype(np.float32)
    with rasterio.open(chemin, "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype="float32",
                       crs="EPSG:2154", nodata=-9999, compress="deflate",
                       transform=rasterio.transform.from_origin(x0, y1, pas, pas)) as w:
        w.write(a, 1)


def comparer(d1, d2):
    t0 = time.time()
    dossier = SORTIE / f"{d1}__{d2}"
    dossier.mkdir(parents=True, exist_ok=True)
    glacier = glacier_polygone()
    zone = glacier.buffer(ANNEAU)
    gm = glacier.buffer(MARGE_ROCHE)
    x1, xc1, c1 = nuage(d1)
    x2, xc2, c2 = nuage(d2)
    # emprise de calcul : le glacier et un anneau autour (dans les deux nuages, avec une marge pour le cylindre)
    z1, z2 = zone.buffer(10), zone.buffer(10)
    x1, x2 = x1[dans_poly(z1, x1)], x2[dans_poly(z2, x2)]
    coeur = x1[voxel_representant(x1, PAS_COEUR)]
    coeur = coeur[dans_poly(zone, coeur)]
    print(f"== {d1} -> {d2} : {len(x1):,} / {len(x2):,} voxels, {len(coeur):,} points de calcul", flush=True)
    r = lancer(x1, x2, coeur, dossier)
    dist = r["M3C2_distance"].astype(float)
    xyz = r["xyz"]
    n1, n2 = r["Npoints_cloud1"].astype(float), r["Npoints_cloud2"].astype(float)
    s1, s2 = r["STD_cloud1"].astype(float), r["STD_cloud2"].astype(float)
    nz = normale_z(x1, xyz)
    ok = np.isfinite(dist)
    gl = dans_poly(glacier, xyz)
    hors = ~dans_poly(gm, xyz)
    # roche sûre du classifieur dans les deux dates (voxel le plus proche à moins de 0,5 m)
    def classe(xc, c):
        d, i = cKDTree(xc).query(xyz, k=1, distance_upper_bound=0.5, workers=-1)
        k = np.full(len(xyz), -1)
        k[np.isfinite(d)] = c[i[np.isfinite(d)]]
        return k
    k1, k2 = classe(xc1, c1), classe(xc2, c2)
    roche_cl = ok & hors & (k1 == 2) & (k2 == 2)
    roche_emp = ok & hors
    roche = roche_cl if roche_cl.sum() > 2000 else roche_emp
    reg = float(np.hypot(np.median(dist[roche]), nmad(dist[roche])))
    lod = 1.96 * (np.sqrt(s1 ** 2 / np.maximum(n1, 1) + s2 ** 2 / np.maximum(n2, 1)) + reg)
    signif = ok & (np.abs(dist) > lod)
    g = ok & gl
    vol, surf, surf_plan = volume(xyz[g], dist[g], nz[g])
    bilan = {
        "date1": d1, "date2": d2, "points_calcul": int(len(dist)), "points_definis": int(ok.sum()),
        "parametres": {"pas_coeur_m": PAS_COEUR, "normale_m": NORMALE, "projection_m": PROJECTION,
                       "profondeur_m": PROFONDEUR, "orientation": "+Z", "calage": MODE_CALAGE},
        "roche_stable": {"definition": "classifieur + emprise" if roche is roche_cl else "emprise seule",
                         "n": int(roche.sum()), "mediane_m": float(np.median(dist[roche])), "nmad_m": nmad(dist[roche]),
                         "n_emprise_seule": int(roche_emp.sum()), "mediane_emprise_seule_m": float(np.median(dist[roche_emp])),
                         "nmad_emprise_seule_m": nmad(dist[roche_emp]), "reg_m": reg},
        "lod95_median_m": float(np.median(lod[ok])),
        "glacier": {"n": int(g.sum()), "couverture": float(g.sum() / max(gl.sum(), 1)),
                    "dh_moyen_m": float(dist[g].mean()), "dh_median_m": float(np.median(dist[g])),
                    "dh_p05_m": float(np.percentile(dist[g], 5)), "dh_p95_m": float(np.percentile(dist[g], 95)),
                    "part_significative": float(signif[g].mean()),
                    "dh_moyen_significatif_seul_m": float(np.mean(np.where(signif[g], dist[g], 0))),
                    "volume_m3": vol, "surface_m2": surf, "surface_plan_m2": surf_plan},
    }
    ecrire_json(bilan, dossier / "bilan.json")
    h = laspy.LasHeader(point_format=6, version="1.4")
    h.offsets, h.scales = ORIGINE, [0.001] * 3
    for nom in ("distance_m3c2", "lod95", "normale_z"):
        h.add_extra_dim(laspy.ExtraBytesParams(name=nom, type=np.float32))
    for nom in ("significatif", "glacier", "classe_1", "classe_2", "roche_stable"):
        h.add_extra_dim(laspy.ExtraBytesParams(name=nom, type=np.int8))
    out = laspy.LasData(h)
    out.x, out.y, out.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    out.distance_m3c2, out.lod95, out.normale_z = dist.astype(np.float32), lod.astype(np.float32), nz.astype(np.float32)
    out.significatif, out.glacier = signif.astype(np.int8), gl.astype(np.int8)
    out.classe_1, out.classe_2, out.roche_stable = k1.astype(np.int8), k2.astype(np.int8), roche.astype(np.int8)
    out.write(dossier / "m3c2.laz")
    raster_dh(xyz[g][:, :2], dist[g], SORTIE / f"dh_{d1}__{d2}.tif")
    figure(xyz, dist, ok, gl, signif, roche, bilan, glacier, dossier / "carte.png")
    b = bilan["glacier"]
    print(f"  roche stable ({bilan['roche_stable']['definition']}) : médiane {bilan['roche_stable']['mediane_m']*100:+.1f} cm, "
          f"NMAD {bilan['roche_stable']['nmad_m']*100:.1f} cm -> reg {reg*100:.1f} cm ; LoD95 médian {bilan['lod95_median_m']*100:.0f} cm",
          flush=True)
    print(f"  glacier : dh moyen {b['dh_moyen_m']:+.2f} m, médian {b['dh_median_m']:+.2f} m, {b['part_significative']:.0%} "
          f"significatif, volume {b['volume_m3']:+,.0f} m³, couverture {b['couverture']:.0%} ({time.time()-t0:.0f} s)", flush=True)
    return bilan


def figure(xyz, dist, ok, gl, signif, roche, bilan, glacier, chemin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(21, 9))
    m = ok
    sc = ax[0].scatter(xyz[m, 0], xyz[m, 1], c=dist[m], cmap="RdBu", vmin=-4, vmax=4, s=0.4, rasterized=True)
    plt.colorbar(sc, ax=ax[0], label="M3C2 (m), + = épaississement", shrink=0.7)
    ax[0].set_title("M3C2 (glacier et anneau de roche)")
    m = ok & ~signif
    ax[1].scatter(xyz[m, 0], xyz[m, 1], c="#d0d0d0", s=0.4, rasterized=True)
    m = ok & signif
    ax[1].scatter(xyz[m, 0], xyz[m, 1], c=dist[m], cmap="RdBu", vmin=-4, vmax=4, s=0.4, rasterized=True)
    ax[1].set_title("Changement significatif (gris : sous LoD95)")
    for a in ax[:2]:
        x, y = glacier.exterior.xy if hasattr(glacier, "exterior") else glacier.geoms[0].exterior.xy
        a.plot(x, y, "k-", lw=0.8)
        a.set_aspect("equal")
    bins = np.linspace(-6, 4, 201)
    ax[2].hist(dist[ok & gl], bins, histtype="step", lw=1.5, density=True, label="glacier")
    ax[2].hist(dist[roche], bins, histtype="step", lw=1.5, density=True, label="roche stable")
    ax[2].axvline(bilan["glacier"]["dh_moyen_m"], color="C0", ls="--", label="moyenne glacier")
    ax[2].legend()
    ax[2].set_xlabel("M3C2 (m)")
    g = bilan["glacier"]
    fig.suptitle(f"{NOMS[bilan['date1']]} → {NOMS[bilan['date2']]} : glacier dh moyen {g['dh_moyen_m']:+.2f} m, "
                 f"médian {g['dh_median_m']:+.2f} m ; roche NMAD {bilan['roche_stable']['nmad_m']*100:.0f} cm ; "
                 f"LoD95 médian {bilan['lod95_median_m']*100:.0f} cm")
    fig.tight_layout()
    fig.savefig(chemin, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    SORTIE.mkdir(parents=True, exist_ok=True)
    paires = [tuple(sys.argv[1:3])] if len(sys.argv) >= 3 else PAIRES
    for a, b in paires:
        comparer(a, b)
    lignes = ["date1;date2;dh_moyen_m;dh_median_m;part_significative;volume_m3;surface_m2;couverture;lod95_median_m;"
              "reg_m;roche_mediane_m;roche_nmad_m"]
    for f in sorted(SORTIE.glob("*__*/bilan.json")):
        b = json.loads(f.read_text(encoding="utf-8"))
        g, r = b["glacier"], b["roche_stable"]
        lignes.append(f"{b['date1']};{b['date2']};{g['dh_moyen_m']:.3f};{g['dh_median_m']:.3f};{g['part_significative']:.3f};"
                      f"{g['volume_m3']:.0f};{g['surface_m2']:.0f};{g['couverture']:.3f};{b['lod95_median_m']:.3f};"
                      f"{r['reg_m']:.3f};{r['mediane_m']:.3f};{r['nmad_m']:.3f}")
    (SORTIE / "bilan_paires.csv").write_text("\n".join(lignes), encoding="utf-8")
