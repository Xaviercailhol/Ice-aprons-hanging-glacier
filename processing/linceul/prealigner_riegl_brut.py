"""
Alignement grossier automatique d'un scan Riegl brut (repère du scanner) sur un Riegl déjà en Lambert-93,
puis découpe autour du Linceul. L'alignement fin est fait ensuite par aligner_sur_lhd.py.

Méthode : le scanner Riegl est à niveau (inclinomètres) ; il reste le lacet et la translation.
Pour chaque lacet (pas de 2°, puis 0,25°), les deux nuages (voxels de VOXEL m) sont rastérisés
(altitude max par cellule de 4 m) et leurs gradients X/Y comparés par corrélation croisée normalisée
(FFT) : le pic donne la translation XY, la médiane des écarts d'altitude la translation Z. Puis ICP
point-à-plan Open3D de 8 m à 0,5 m. (Un premier essai FPFH + RANSAC avait échoué : 1 % de recouvrement.) La cible est le scan Riegl complet du 09/10/2023 (position de la Leschaux, déjà en
Lambert-93), ramené dans le repère du LiDAR HD par la matrice de riegl_10_09_2023.

Environnement : Open3D n'existe pas pour Python 3.14 -> ..\\..\\.venv_recalage (Python 3.12).
Usage (depuis ce dossier) :
    ..\\..\\.venv_recalage\\Scripts\\python.exe prealigner_riegl_brut.py <scan_brut.las> <sortie.las> [matrice.txt]
Si la recherche automatique échoue (scan non nivelé ou position trop différente : cas du 05/09/2026),
donner en 3e argument la matrice grossière obtenue dans CloudCompare (4 paires de points, brut ->
Lambert-93) ; l'ICP Open3D l'affine, puis aligner_sur_lhd.py fait l'alignement fin.
Sorties : <sortie.las> (nuage découpé, tous attributs gardés) et <sortie>_prealignement.txt (matrice).
"""
import sys
import time
from pathlib import Path

import laspy
import numpy as np
import open3d as o3d

ICI = Path(__file__).resolve().parent
THESE = ICI.parents[2]
CIBLE = THESE / "travail_en_cours" / "cloudcompare" / "grande_jorasses" / "nuages bruts" / \
    "20231009_leschaux_pos1_1 - Cloud.registered.registered.registered.registered.registered.registered.registered.las"
MATRICE_CIBLE = ICI / "resultats" / "riegl_10_09_2023__sur__lhd_2022" / "matrice_locale.txt"
DECOUPE = ICI.parent / "nuages_linceul" / "linceul_riegl_10_09_2023.las"   # emprise de la découpe finale
ORIGINE = np.array([1009000.0, 6537000.0, 3000.0])
VOXEL = 2.0
BOITE_CIBLE = 1500.0   # m autour du Linceul pour la cible
MARGE_DECOUPE = 20.0   # m ajoutés autour de l'emprise du Riegl 2023 découpé


def lire_voxels(chemin, voxel, centre=None, demi=None):
    pts = []
    with laspy.open(chemin) as f:
        for ch in f.chunk_iterator(10_000_000):
            x = np.c_[ch.x, ch.y, ch.z]
            if centre is not None:
                x = x[np.all(np.abs(x[:, :2] - centre[:2]) < demi, axis=1)]
            p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(x - (ORIGINE if centre is not None else 0)))
            pts.append(np.asarray(p.voxel_down_sample(voxel).points))
    p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack(pts)))
    return p.voxel_down_sample(voxel)


def raster_gradients(xyz, x0, y0, nx, ny, cell):
    """Altitude maximale par cellule, puis gradients X et Y (indépendants d'un décalage vertical)."""
    i = np.floor((xyz[:, 0] - x0) / cell).astype(int)
    j = np.floor((xyz[:, 1] - y0) / cell).astype(int)
    m = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    z = np.full((ny, nx), -np.inf)
    np.maximum.at(z, (j[m], i[m]), xyz[m, 2])
    ok = np.isfinite(z)
    zf = np.where(ok, z, 0.0)
    gy, gx = np.gradient(zf, cell)
    valide = ok & np.roll(ok, 1, 0) & np.roll(ok, -1, 0) & np.roll(ok, 1, 1) & np.roll(ok, -1, 1)
    gx, gy = np.where(valide, gx, 0.0), np.where(valide, gy, 0.0)
    return np.clip(gx, -5, 5), np.clip(gy, -5, 5), valide.astype(float), np.where(ok, z, np.nan)


def ncc_fft(a_list, ma, b_list, mb):
    """Corrélation croisée normalisée masquée (somme sur les canaux) pour tous les décalages entiers."""
    from numpy.fft import rfft2, irfft2
    sh = (ma.shape[0] + mb.shape[0], ma.shape[1] + mb.shape[1])
    F = lambda x: rfft2(x, sh)
    Fma, Fmb = F(ma), F(mb[::-1, ::-1])
    num = sum(irfft2(F(a) * F(b[::-1, ::-1]), sh) for a, b in zip(a_list, b_list))
    ea = sum(irfft2(F(a * a) * Fmb, sh) for a in a_list)
    eb = sum(irfft2(Fma * F((b * b)[::-1, ::-1]), sh) for b in b_list)
    recouvre = irfft2(Fma * Fmb, sh)
    score = num / np.sqrt(np.maximum(ea * eb, 1e-9))
    score[recouvre < 0.15 * min(ma.sum(), mb.sum())] = -1
    return score, recouvre


def recherche_lacet(src, tgt, cell=4.0):
    """Le scanner étant à niveau, cherche le lacet (rotation autour de Z) et la translation XY par
    corrélation des gradients d'altitude, puis Z par la médiane des écarts d'altitude."""
    x0, y0 = tgt[:, 0].min(), tgt[:, 1].min()
    nx, ny = int(np.ptp(tgt[:, 0]) / cell) + 1, int(np.ptp(tgt[:, 1]) / cell) + 1
    tx, ty, tm, tz = raster_gradients(tgt, x0, y0, nx, ny, cell)
    R = max(np.linalg.norm(src[:, :2], axis=1).max(), 1)
    ns = int(2 * R / cell) + 1

    def essai(lacet):
        c, s_ = np.cos(np.radians(lacet)), np.sin(np.radians(lacet))
        p = src @ np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]).T
        sx, sy, sm, sz = raster_gradients(p, -R, -R, ns, ns, cell)
        sc, rec = ncc_fft([tx, ty], tm, [sx, sy], sm)
        k = np.unravel_index(np.argmax(sc), sc.shape)
        return sc[k], k, p, sz

    resultats = [(essai(l)[0], l) for l in np.arange(0, 360, 2.0)]
    meilleur = max(resultats)
    second = max(r for r in resultats if abs(((r[1] - meilleur[1] + 180) % 360) - 180) > 10)
    print(f"lacet : meilleur {meilleur[1]:.0f}° (score {meilleur[0]:.3f}), meilleur concurrent "
          f"{second[1]:.0f}° (score {second[0]:.3f})", flush=True)
    fin = max((essai(l)[0], l) for l in np.arange(meilleur[1] - 2, meilleur[1] + 2.01, 0.25))
    score, k, p, sz = essai(fin[1])
    # décalage du pic -> translation : cellule source (j, i) va en cellule cible (j + dj, i + di)
    dj, di = k[0] - (ns - 1), k[1] - (ns - 1)
    t_xy = np.array([x0 - (-R) + di * cell, y0 - (-R) + dj * cell])
    # écart vertical : médiane sur les cellules communes
    q = p + np.r_[t_xy, 0]
    _, _, _, szq = raster_gradients(q, x0, y0, nx, ny, cell)
    dz = np.nanmedian(tz - szq)
    c, s_ = np.cos(np.radians(fin[1])), np.sin(np.radians(fin[1]))
    T = np.eye(4)
    T[:3, :3] = [[c, -s_, 0], [s_, c, 0], [0, 0, 1]]
    T[:3, 3] = [t_xy[0], t_xy[1], dz]
    print(f"lacet affiné {fin[1]:.2f}° (score {score:.3f}) ; translation {np.round(T[:3, 3], 1)} m", flush=True)
    return T


def preparer(p):
    p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL * 3, max_nn=30))
    f = o3d.pipelines.registration.compute_fpfh_feature(
        p, o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL * 8, max_nn=100))
    return f


def main(entree, sortie, matrice=None):
    t0 = time.time()
    with laspy.open(DECOUPE) as f:
        bmin, bmax = np.array(f.header.mins), np.array(f.header.maxs)
    centre = (bmin + bmax) / 2
    cible = lire_voxels(CIBLE, VOXEL, centre, BOITE_CIBLE)
    cible.transform(np.loadtxt(MATRICE_CIBLE, comments="#"))       # repère du LiDAR HD (local)
    source = lire_voxels(entree, VOXEL)
    c_src = np.asarray(source.points).mean(0)
    source.translate(-c_src)                                        # coordonnées raisonnables
    print(f"cible {len(cible.points):,} pts ; source {len(source.points):,} pts ({time.time()-t0:.0f} s)", flush=True)

    if matrice:
        # matrice grossière donnée (CloudCompare, « Align (point pairs picking) ») : brut -> Lambert-93
        G0 = np.array([[float(v) for v in l.split()] for l in Path(matrice).read_text().splitlines()
                       if len(l.split()) == 4 and not l.lstrip().startswith("#")][:4])
        T = np.eye(4)
        T[:3, :3] = G0[:3, :3]
        T[:3, 3] = G0[:3, :3] @ c_src + G0[:3, 3] - ORIGINE
        print(f"matrice grossière lue : {matrice}", flush=True)
    else:
        T = recherche_lacet(np.asarray(source.points), np.asarray(cible.points))
    reg = o3d.pipelines.registration
    for p in (source, cible):
        p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL * 3, max_nn=30))
    for d in (VOXEL * 4, VOXEL * 2, VOXEL, VOXEL / 4):
        r = reg.registration_icp(source, cible, d, T, reg.TransformationEstimationPointToPlane(),
                                 reg.ICPConvergenceCriteria(max_iteration=100))
        T = r.transformation
        print(f"ICP {d:.1f} m : recouvrement {r.fitness:.3f}, RMSE {r.inlier_rmse:.3f} m", flush=True)

    # matrice complète : brut -> repère local du LiDAR HD -> Lambert-93
    C = np.eye(4); C[:3, 3] = -c_src
    M_local = T @ C
    G = M_local.copy(); G[:3, 3] = M_local[:3, 3] + ORIGINE
    R = G[:3, :3]
    print(f"rotation {np.degrees(np.arccos(np.clip((np.trace(R)-1)/2, -1, 1))):.2f}° ; "
          f"inclinaison de l'axe Z du scanner {np.degrees(np.arccos(R[2, 2])):.2f}°", flush=True)
    np.savetxt(Path(sortie).with_name(Path(sortie).stem + "_prealignement.txt"), G, fmt="%.10f",
               header=f"{Path(entree).name} (repère scanner) -> Lambert-93 / IGN69, alignement grossier "
                      f"(recherche du lacet par corrélation des gradients d'altitude + ICP Open3D), recouvrement {r.fitness:.3f}, RMSE {r.inlier_rmse:.3f} m")

    # découpe et écriture du nuage complet transformé (tous attributs)
    lo, hi = bmin - MARGE_DECOUPE, bmax + MARGE_DECOUPE
    with laspy.open(entree) as f:
        h = laspy.LasHeader(point_format=f.header.point_format, version=f.header.version)
        h.offsets, h.scales = ORIGINE, f.header.scales
        for v in f.header.vlrs:
            if v.record_id not in (34735, 34736, 34737, 2112):   # pas l'ancien système de coordonnées
                h.vlrs.append(v)
        n = 0
        with laspy.open(sortie, mode="w", header=h) as w:
            for ch in f.chunk_iterator(5_000_000):
                p = np.c_[ch.x, ch.y, ch.z] @ R.T + G[:3, 3]
                m = np.all((p >= lo) & (p <= hi), axis=1)
                if not m.any():
                    continue
                out = laspy.ScaleAwarePointRecord.zeros(int(m.sum()), header=h)
                for dim in ch.point_format.dimension_names:
                    if dim not in ("X", "Y", "Z"):
                        out[dim] = ch[dim][m]
                out.x, out.y, out.z = p[m, 0], p[m, 1], p[m, 2]
                w.write_points(out)
                n += int(m.sum())
    print(f"écrit : {sortie} ({n:,} points dans l'emprise du Linceul) ({time.time()-t0:.0f} s)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
