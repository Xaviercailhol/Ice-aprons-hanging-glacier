"""Calage grossier d'un nuage mal pré-aligné (lidar du 03/09/2026) avant l'ICP de caler.py.

Le pré-alignement de l'utilisateur laisse des écarts de plusieurs dizaines de mètres (dz de −93 à −1 m sur le
glacier) : trop pour l'ICP. On cherche, par MNT à 4 m, la rotation autour de z (autour du centre du nuage) et la
translation horizontale qui minimisent la dispersion (NMAD) de l'écart de z au MNT LiDAR HD, la translation
verticale étant la médiane de cet écart. Grille grossière (8 m, 2°) puis fine (4 m, 0,25°).
Le nuage entier (56 M points, tout le versant) est lu par morceaux ; le MNT de référence est la mosaïque LiDAR HD
à 2 m de pisr.py, moyennée à 4 m.

Usage : python caler_grossier.py lidar_09_2026
Sortie : resultats/calage/<date>__grossier/ (matrice_lambert93.txt, grossier.json, mnt_ecart.png)
Le nuage voxelisé de la date est ensuite réécrit dans le repère grossier : donnees/<date>_vox20.las
(l'ancien est gardé en <date>_vox20_preali.las).
"""
import sys

import laspy
import numpy as np

from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from commun import BOITE, DATES, DONNEES, FIG, RES, ecrire_json
import pisr
import preparer_nuages as P

PAS = 4.0


def mnt_nuage(chemin, pas):
    """Min de z par cellule (sol sous la végétation et le bruit haut) puis on garde le 10e centile via min."""
    cles, zs = [], []
    x0 = y0 = None
    with laspy.open(chemin) as f:
        h = f.header
        x0, y0 = np.floor(h.mins[0] / pas) * pas, np.floor(h.mins[1] / pas) * pas
        for p in f.chunk_iterator(5_000_000):
            x, y, z = np.asarray(p.x), np.asarray(p.y), np.asarray(p.z)
            k = np.floor((x - x0) / pas).astype(np.int64) * 1_000_000 + np.floor((y - y0) / pas).astype(np.int64)
            o = np.lexsort((z, k))
            k, z = k[o], z[o]
            u, i = np.unique(k, return_index=True)
            cles.append(u); zs.append(z[i])                      # min par cellule et par morceau
    k = np.concatenate(cles); z = np.concatenate(zs)
    o = np.lexsort((z, k)); k, z = k[o], z[o]
    u, i = np.unique(k, return_index=True)
    ix, iy = u // 1_000_000, u % 1_000_000
    return np.c_[x0 + (ix + 0.5) * pas, y0 + (iy + 0.5) * pas, z[i]]


def ref_interp(big, tb):
    from scipy.ndimage import map_coordinates
    def f(x, y):
        c = (x - tb.c) / tb.a - 0.5
        l = (y - tb.f) / tb.e - 0.5
        return map_coordinates(big, [l, c], order=1, cval=np.nan)
    return f


def nmad(a):
    return 1.4826 * np.median(np.abs(a - np.median(a)))


def transformer(p, q, centre):
    """p = (rx, ry, rz en degrés, tx, ty, tz) ; rotation autour de centre."""
    return Rot.from_rotvec(np.radians(p[:3])).apply(q - centre) + centre + p[3:]


def matrice(p, centre):
    R = Rot.from_rotvec(np.radians(p[:3])).as_matrix()
    G = np.eye(4)
    G[:3, :3] = R
    G[:3, 3] = centre - R @ centre + p[3:]
    return G


def ajuster(pts, zref, rng):
    """Moindres carrés robustes (soft L1, seuil 100 puis 20 puis 5 m) de l'écart de z au MNT LiDAR HD, sur
    6 paramètres. Départ : basculement tiré du plan des écarts, plusieurs rotations autour de z."""
    centre = pts.mean(0)
    q = pts[rng.choice(len(pts), min(15_000, len(pts)), replace=False)]
    res = lambda p, q: np.nan_to_num((lambda t: t[:, 2] - zref(t[:, 0], t[:, 1]))(transformer(p, q, centre)), nan=200.0)
    d = pts[:, 2] - zref(pts[:, 0], pts[:, 1])
    m = np.isfinite(d)
    co = np.linalg.lstsq(np.c_[pts[m, :2] - centre[:2], np.ones(m.sum())], d[m], rcond=None)[0]
    essais = []
    for lacet in np.arange(-30, 31, 10):
        p = np.array([np.degrees(co[1]), -np.degrees(co[0]), lacet, 0, 0, -co[2]])
        for seuil in (100.0, 20.0, 5.0):
            p = least_squares(res, p, args=(q,), loss="soft_l1", f_scale=seuil, x_scale=[1, 1, 1, 10, 10, 10]).x
        essais.append((nmad(res(p, q)), lacet, p))
        print(f"  départ lacet {lacet:+d}° -> rotations {np.round(p[:3], 3)}°, translation {np.round(p[3:], 2)} m, "
              f"NMAD {essais[-1][0]:.2f} m", flush=True)
    s, _, p = min(essais, key=lambda e: e[0])
    return p, centre, s, co, essais


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    date = sys.argv[1]
    dossier = RES / "calage" / f"{date}__grossier"
    dossier.mkdir(parents=True, exist_ok=True)
    pts = mnt_nuage(DATES[date]["brut"], PAS)
    print(f"MNT du nuage à {PAS} m : {len(pts):,} cellules", flush=True)
    big, tb = pisr.mosaique_2m()
    big[big <= 0] = np.nan
    zref = ref_interp(big, tb)
    rng = np.random.default_rng(0)
    d0 = pts[:, 2] - zref(pts[:, 0], pts[:, 1])
    s0 = nmad(d0[np.isfinite(d0)])
    print(f"pré-alignement : NMAD de l'écart de z au LiDAR HD {s0:.1f} m, médiane {np.nanmedian(d0):+.1f} m", flush=True)
    p, centre, s, co, essais = ajuster(pts, zref, rng)
    G = matrice(p, centre)
    q = pts @ G[:3, :3].T + G[:3, 3]
    d1 = q[:, 2] - zref(q[:, 0], q[:, 1])
    print(f"calage grossier : NMAD {nmad(d1[np.isfinite(d1)]):.2f} m (tout le MNT du nuage), rotation "
          f"{np.degrees(np.linalg.norm(np.radians(p[:3]))):.2f}°", flush=True)
    np.savetxt(dossier / "matrice_lambert93.txt", G, fmt="%.10f",
               header=f"{date} : calage grossier par MNT à {PAS} m (avant ICP), à appliquer au pré-alignement de l'utilisateur")
    ecrire_json({"date": date, "nuage": str(DATES[date]["brut"]), "pas_mnt_m": PAS, "centre_rotation": centre.tolist(),
                 "pre_alignement": {"nmad_m": s0, "dz_median_m": float(np.nanmedian(d0)),
                                    "plan_des_ecarts_pente_x": co[0], "plan_des_ecarts_pente_y": co[1]},
                 "solution": {"rotvec_deg": p[:3].tolist(), "translation_m": p[3:].tolist(),
                              "nmad_m": float(nmad(d1[np.isfinite(d1)]))},
                 "essais": [{"lacet_depart_deg": float(l), "nmad_m": float(n), "param": pp.tolist()} for n, l, pp in essais],
                 "matrice_lambert93": G.tolist()}, dossier / "grossier.json")
    # nuage voxelisé de la date réécrit dans le repère grossier (l'ancien est gardé)
    v = DONNEES / f"{date}_vox20.las"
    vp = DONNEES / f"{date}_vox20_preali.las"
    if not vp.exists():
        v.rename(vp)
    # le nuage entier est relu, transformé, puis découpé sur l'emprise de travail (le pré-alignement plaçait
    # une autre partie du versant dans la boîte)
    morceaux = []
    with laspy.open(DATES[date]["brut"]) as f:
        for p in f.chunk_iterator(5_000_000):
            x = np.c_[p.x, p.y, p.z] @ G[:3, :3].T + G[:3, 3]
            m = (x[:, 0] > BOITE[0]) & (x[:, 0] < BOITE[2]) & (x[:, 1] > BOITE[1]) & (x[:, 1] < BOITE[3])
            morceaux.append(x[m])
    xyz = P.voxel(np.vstack(morceaux), P.VOXEL)
    P.ecrire(xyz, v)
    print(f"{v.name} réécrit dans le repère grossier : {len(xyz):,} voxels, z {xyz[:, 2].min():.0f}–{xyz[:, 2].max():.0f} m", flush=True)
    # figure : écart de z avant / après
    fig, ax = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)
    for k, (titre, M) in enumerate((("pré-alignement de l'utilisateur", np.eye(4)), ("calage grossier", G))):
        q = pts @ M[:3, :3].T + M[:3, 3]
        d = q[:, 2] - zref(q[:, 0], q[:, 1])
        im = ax[k].scatter(q[:, 0], q[:, 1], c=d, s=1, cmap="RdBu_r", vmin=-20, vmax=20)
        ax[k].set_title(f"{titre} : z − LiDAR HD (NMAD {nmad(d[np.isfinite(d)]):.1f} m)")
        ax[k].add_patch(plt.Rectangle(BOITE[:2], BOITE[2] - BOITE[0], BOITE[3] - BOITE[1], fill=False))
        ax[k].set_aspect("equal")
    fig.colorbar(im, ax=ax, label="m")
    fig.savefig(dossier / "mnt_ecart.png", dpi=90)
