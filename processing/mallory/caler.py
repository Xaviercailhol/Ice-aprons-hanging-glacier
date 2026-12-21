"""Calage des nuages drone du Mallory sur le LiDAR HD 2022 avec la chaîne du Linceul
(linceul_propre/01_surface_m3c2/alignement/aligner_sur_lhd.py, importé) :
ICP CloudComPy point-à-plan contre un maillage du LiDAR HD, échelle libre (drones SfM sans points
d'appui), rejet itératif à 3 × NMAD (plancher 15 cm), 25 % de la roche, en blocs de 20 m, réservée au contrôle.

Repris de travail_en_cours/elmer/modele_3d/front_2025/aligner_mallory_2025.py (18/08/2025), généralisé :
- pré-alignement vertical : médiane des écarts de z sur une grille de 5 m (exports Metashape décalés) ;
- roche, deux définitions :
    « emprise »   : points à plus de MARGE m du glacier (glacier_position.shp ∪ emprise du nuage détouré
                    du 18/08/2025) ; c'est la définition préférée ;
    « classif »   : la même, restreinte à la roche sûre du classifieur glace/roche du Linceul, dans la date
                    et dans le LiDAR HD (écarte la neige hors du glacier) ;
- normales de la référence orientées vers le haut et le nord (vers les points de vue du drone et de
  l'avion), et non vers +Y seul comme au Linceul : la zone contient des pentes de toutes orientations ;
- comparaison avec le calage manuel de l'utilisateur (matrice tirée de l'historique des transformations
  du .bin CloudCompare, voir lire_bins.py) : déplacement entre les deux solutions sur le glacier et sur
  la roche, et contrôle du calage manuel sur les mêmes blocs de roche que le nôtre.

Usage : python caler.py [date ...] [--mode emprise|classif]
Sorties : resultats/calage/<date>__<mode>/ (matrices, journal.json, residus.png, comparaison_manuel.json)
"""
import argparse
import json
import time

import laspy
import numpy as np
import pandas as pd

from commun import A, DATES, DONNEES, ORIGINE, RES, dans_poly, ecrire_json, glacier_polygone

MARGE = 15.0
N_MAX = 1_500_000
DIST_MAX = [20.0, 5.0, 2.0, 1.0]
VUE = np.array([0.0, 0.6, 0.8])     # orientation des normales : vers le haut et le nord


def lire_xyz(chemin, classe=None):
    las = laspy.read(chemin)
    xyz = np.c_[las.x, las.y, las.z]
    if classe is not None:
        return xyz, np.asarray(las.classification)
    return xyz


def normales(xyz):
    arbre, n = A.normales(xyz)
    n *= np.sign(n @ VUE + 1e-9)[:, None]
    return arbre, n


def pre_dz(ref, dat, pas=5.0):
    k = lambda a: np.floor((a[:, 0] - ORIGINE[0]) / pas).astype(np.int64) * 100_000 + \
        np.floor((a[:, 1] - ORIGINE[1]) / pas).astype(np.int64)
    zr = pd.Series(ref[:, 2]).groupby(k(ref)).median()
    zd = pd.Series(dat[:, 2]).groupby(k(dat)).median()
    d = (zr - zd).dropna()
    return float(d.median()), int(len(d))


def roche_de(nom, mode, glacier_marge, rng):
    """Roche (coordonnées d'origine du nuage, Lambert-93) selon le mode."""
    if mode == "classif":
        xyz, cl = lire_xyz(DONNEES / "classes" / f"{nom}_classe.laz", classe=True)
        xyz = xyz[cl == 2]
    else:
        xyz = lire_xyz(DONNEES / f"{nom}_vox20.las")
    return xyz


def matrice_grossiere(date):
    """Matrice du calage grossier par MNT (caler_grossier.py), identité s'il n'y en a pas."""
    f = RES / "calage" / f"{date}__grossier" / "grossier.json"
    return np.array(json.loads(f.read_text(encoding="utf-8"))["matrice_lambert93"]) if f.exists() else np.eye(4)


def matrice_manuelle(date):
    """Matrice Lambert-93 du calage manuel (historique des transformations du .bin), ou None."""
    if DATES[date].get("manuel_identite"):
        # le nuage préparé est dans le repère du calage grossier : le pré-alignement de l'utilisateur
        # s'y exprime par l'inverse de la matrice grossière
        return np.linalg.inv(matrice_grossiere(date)), {"nom": f"pré-alignement de l'utilisateur ({DATES[date]['brut'].name})"}
    f = DONNEES / "bins" / f"manuel_{date}.npz"
    if not f.exists():
        return None, None
    inv = json.loads(str(np.load(f)["inventaire"]))
    c = max(inv, key=lambda i: i["n"])
    if c["historique"] is None:
        return None, c
    H = np.array(c["historique"])
    s = np.array(c["decalage"])
    G = H.copy()
    G[:3, 3] = H[:3, :3] @ s + H[:3, 3] - s       # p' = R (p + s) + t - s
    return G, c


def appliquer_global(G, xyz):
    """Matrice Lambert-93 appliquée en restant centré sur ORIGINE (précision)."""
    return (xyz - ORIGINE) @ G[:3, :3].T + (G[:3, :3] @ ORIGINE + G[:3, 3] - ORIGINE) + ORIGINE


def preparer(date, mode):
    """Roche de la référence et de la date (repère local), normales, blocs de contrôle : déterministe."""
    rng = np.random.default_rng(0)
    glacier = glacier_polygone()
    gm = glacier.buffer(MARGE)
    ref_tout = lire_xyz(DONNEES / "lhd_2022_vox20.las")
    dat_tout = lire_xyz(DONNEES / f"{date}_vox20.las")
    dz, ncell = pre_dz(ref_tout, dat_tout)
    print(f"[{date} / {mode}] pré-alignement vertical {dz:+.2f} m ({ncell} cellules de 5 m)", flush=True)

    ref = roche_de("lhd_2022", mode, gm, rng)
    dat = roche_de(date, mode, gm, rng)
    ref = ref[~dans_poly(gm, ref)]
    dat = dat[~dans_poly(gm, dat)]
    if len(dat) > N_MAX:
        dat = dat[rng.choice(len(dat), N_MAX, replace=False)]
    if len(ref) > 3 * N_MAX:
        ref = ref[rng.choice(len(ref), 3 * N_MAX, replace=False)]
    ref = ref - ORIGINE
    dat = dat - ORIGINE
    print(f"  roche : LiDAR HD {len(ref):,} pts, {date} {len(dat):,} pts", flush=True)
    arbre, n_ref = normales(ref)
    bloc = np.floor(dat[:, 0] / A.BLOC).astype(np.int64) * 10_000 + np.floor(dat[:, 1] / A.BLOC).astype(np.int64)
    ub = np.unique(bloc)
    blocs_ctrl = rng.choice(ub, int(round(A.PART_CONTROLE * len(ub))), replace=False)
    controle = np.isin(bloc, blocs_ctrl)
    return dict(ref=ref, dat=dat, arbre=arbre, n_ref=n_ref, controle=controle, dz=dz, ncell=ncell, ub=ub,
                blocs_ctrl=blocs_ctrl, dat_tout=dat_tout, glacier=glacier, gm=gm, rng=rng)


def caler(date, mode):
    t0 = time.time()
    dossier = RES / "calage" / f"{date}__{mode}"
    dossier.mkdir(parents=True, exist_ok=True)
    P = preparer(date, mode)
    ref, dat, arbre, n_ref, controle, dz = P["ref"], P["dat"], P["arbre"], P["n_ref"], P["controle"], P["dz"]
    ub, blocs_ctrl = P["ub"], P["blocs_ctrl"]
    ref_las = dossier / "ref_roche_local.las"
    A.ecrire_las(ref, ref_las)
    M = np.eye(4)
    M[2, 3] = dz
    journal = {"date": date, "mode_roche": mode, "marge_glacier_m": MARGE, "reference": "LiDAR HD 2022 (dalles 1001_6539, 1001_6540, sans classes 7 et 18)",
               "echelle_libre": DATES[date].get("echelle", True), "pre_dz_m": dz, "origine_locale": ORIGINE.tolist(),
               "param_icp": A.PARAM_ICP, "bloc_m": A.BLOC, "n_roche_ref": len(ref), "n_roche_date": len(dat),
               "n_blocs": len(ub), "n_blocs_controle": len(blocs_ctrl), "tours": []}
    d0, de0 = A.distances(arbre, ref, n_ref, A.appliquer_matrice(M, dat[controle]))
    journal["controle_avant_icp"] = A.stats(d0[de0 < DIST_MAX[0]])
    for tour in range(DATES[date].get("tours_max", A.TOURS_MAX)):
        cal = A.appliquer_matrice(M, dat[~controle])
        d, de = A.distances(arbre, ref, n_ref, cal)
        garde = de < DIST_MAX[min(tour, len(DIST_MAX) - 1)]
        if tour > 0:
            s = A.stats(d[garde])
            garde &= np.abs(d - s["mediane"]) < max(A.K_NMAD * s["nmad"], A.PLANCHER)
        data_las = dossier / f"calage_tour{tour}.las"
        A.ecrire_las(cal[garde], data_las)
        r = A.lancer_icp(ref_las, data_las, dossier, tour, DATES[date].get("echelle", True))
        data_las.unlink()
        Mt = np.array(r["matrice"])
        M = Mt @ M
        dep = float(np.linalg.norm(A.appliquer_matrice(Mt, cal[garde]) - cal[garde], axis=1).max())
        ech, ang = A.decomposer(Mt)
        dc, dec = A.distances(arbre, ref, n_ref, A.appliquer_matrice(M, dat[controle]))
        sc = A.stats(dc[dec < 1.0])
        journal["tours"].append({"tour": tour, "points_calage": int(garde.sum()), "rms_icp": r["rms"],
                                 "increment_deplacement_max_m": dep, "increment_rotation_deg": ang,
                                 "increment_echelle": ech, "controle": sc})
        print(f"  tour {tour} : {garde.sum():,} pts, RMS {r['rms']:.3f} m, incrément {dep:.3f} m / {ang:.4f}° / "
              f"échelle {ech:.5f} ; contrôle : médiane {sc['mediane']*100:+.1f} cm, NMAD {sc['nmad']*100:.1f} cm "
              f"({time.time()-t0:.0f} s)", flush=True)
        if tour >= len(DIST_MAX) - 1 and dep < 0.01:
            break

    dc, dec = A.distances(arbre, ref, n_ref, A.appliquer_matrice(M, dat[controle]))
    dk, dek = A.distances(arbre, ref, n_ref, A.appliquer_matrice(M, dat[~controle]))
    journal["controle_final"] = A.stats(dc[dec < 1.0])
    journal["calage_final"] = A.stats(dk[dek < 1.0])
    journal["part_controle_recouverte"] = float(np.mean(dec < 1.0))
    G = A.global_depuis_local(M)
    ech, ang = A.decomposer(M)
    journal.update(matrice_locale=M.tolist(), matrice_lambert93=G.tolist(), rotation_totale_deg=ang,
                   echelle_totale=ech, translation_lambert93_au_centre=(appliquer_global(G, ORIGINE[None])[0] - ORIGINE).tolist())
    A.ecrire_matrice(G, dossier / "matrice_lambert93.txt",
                     f"{date} -> LiDAR HD 2022, Lambert-93 / IGN69 (CloudCompare : Edit > Apply transformation)")
    Gg = matrice_grossiere(date)
    if not np.allclose(Gg, np.eye(4)):
        Gt = G @ Gg
        journal["matrice_grossiere_lambert93"] = Gg.tolist()
        journal["matrice_depuis_nuage_brut_lambert93"] = Gt.tolist()
        A.ecrire_matrice(Gt, dossier / "matrice_depuis_nuage_brut_lambert93.txt",
                         f"{DATES[date]['brut'].name} -> LiDAR HD 2022 (calage grossier puis ICP), Lambert-93 / IGN69 "
                         "(CloudCompare : Edit > Apply transformation)")
    A.ecrire_matrice(M, dossier / "matrice_locale.txt", f"{date} -> LiDAR HD 2022, origine {ORIGINE.tolist()}")
    pts = A.appliquer_matrice(M, dat)
    d_t, de_t = A.distances(arbre, ref, n_ref, pts)
    journal["reference"] = "LiDAR HD 2022"
    A.figure(pts, d_t, de_t, controle, journal, dossier / "residus.png")

    ecrire_json(journal, dossier / "journal.json")
    comparer_manuel(date, mode, P)
    c = journal["controle_final"]
    print(f"  contrôle final : médiane {c['mediane']*100:+.1f} cm, NMAD {c['nmad']*100:.1f} cm ; rotation {ang:.3f}°, "
          f"échelle {ech:.5f} ({time.time()-t0:.0f} s)", flush=True)
    return journal


def comparer_manuel(date, mode, P=None):
    """Compare notre calage (journal.json) au calage manuel de l'utilisateur (historique du .bin)."""
    dossier = RES / "calage" / f"{date}__{mode}"
    journal = json.loads((dossier / "journal.json").read_text(encoding="utf-8"))
    P = P or preparer(date, mode)
    ref, dat, arbre, n_ref, controle = P["ref"], P["dat"], P["arbre"], P["n_ref"], P["controle"]
    dat_tout, glacier, gm = P["dat_tout"], P["glacier"], P["gm"]
    rng = np.random.default_rng(1)
    G = np.array(journal["matrice_lambert93"])
    Gm, info = matrice_manuelle(date)
    if Gm is not None:
        comp = {"matrice_manuelle_lambert93": Gm.tolist(), "nuage_bin": info["nom"][:200],
                "echelle_manuelle": A.decomposer(Gm)[0], "rotation_manuelle_deg": A.decomposer(Gm)[1]}
        # contrôle du calage manuel sur les mêmes blocs de roche
        pm = appliquer_global(Gm, dat[controle] + ORIGINE) - ORIGINE
        dm, dem = A.distances(arbre, ref, n_ref, pm)
        comp["controle_manuel_memes_blocs"] = A.stats(dm[dem < 1.0])
        comp["controle_manuel_part_recouverte"] = float(np.mean(dem < 1.0))
        # roche proche du glacier (anneau de 15 à 60 m), là où le calage manuel a été fait :
        # tous les points de roche (calage et contrôle), coupure à 2 m pour ne pas tronquer le calage manuel
        anneau = dans_poly(glacier.buffer(60.0), dat + ORIGINE)
        for nom_s, Gs in (("chaine", G), ("manuel", Gm)):
            pa = appliquer_global(Gs, dat[anneau] + ORIGINE) - ORIGINE
            da, dea = A.distances(arbre, ref, n_ref, pa)
            comp[f"roche_anneau_60m_{nom_s}"] = dict(A.stats(da[dea < 2.0]), part_a_moins_de_2m=float(np.mean(dea < 2.0)))
        pm_all = appliquer_global(Gm, dat + ORIGINE) - ORIGINE
        dma, dema = A.distances(arbre, ref, n_ref, pm_all)
        comp["roche_toute_manuel"] = A.stats(dma[dema < 1.0])
        # écart entre les deux solutions, sur un échantillon du nuage entier
        e = dat_tout[rng.choice(len(dat_tout), min(2_000_000, len(dat_tout)), replace=False)]
        p_nous = appliquer_global(G, e)
        p_man = appliquer_global(Gm, e)
        dv = p_man - p_nous
        gl = dans_poly(glacier, p_nous)
        ro = ~dans_poly(gm, p_nous)
        for nom, m in (("glacier", gl), ("roche", ro)):
            n3 = np.linalg.norm(dv[m], axis=1)
            comp[f"ecart_{nom}"] = {"n": int(m.sum()), "dz_median_m": float(np.median(dv[m, 2])),
                                   "dz_p05_m": float(np.percentile(dv[m, 2], 5)), "dz_p95_m": float(np.percentile(dv[m, 2], 95)),
                                   "dx_median_m": float(np.median(dv[m, 0])), "dy_median_m": float(np.median(dv[m, 1])),
                                   "d3_median_m": float(np.median(n3)), "d3_max_m": float(n3.max())}
        # écart selon la normale à la surface (LiDAR HD le plus proche) sur le glacier : ce qui compte pour le M3C2
        _, ivois = arbre.query(p_nous[gl] - ORIGINE, k=1, workers=-1)
        dn = np.einsum("ij,ij->i", dv[gl], n_ref[ivois])
        comp["ecart_glacier"]["dn_median_m"] = float(np.median(dn))
        comp["ecart_glacier"]["dn_p05_m"] = float(np.percentile(dn, 5))
        comp["ecart_glacier"]["dn_p95_m"] = float(np.percentile(dn, 95))
        journal["comparaison_manuel"] = comp
        c1, c2 = journal["controle_final"], comp["controle_manuel_memes_blocs"]
        a1, a2 = comp["roche_anneau_60m_chaine"], comp["roche_anneau_60m_manuel"]
        print(f"  roche à moins de 60 m du glacier : chaîne {a1['mediane']*100:+.1f} / {a1['nmad']*100:.1f} cm "
              f"({a1['part_a_moins_de_2m']:.0%} à < 2 m) ; manuel {a2['mediane']*100:+.1f} / {a2['nmad']*100:.1f} cm "
              f"({a2['part_a_moins_de_2m']:.0%})", flush=True)
        print(f"  manuel : contrôle médiane {c2['mediane']*100:+.1f} cm, NMAD {c2['nmad']*100:.1f} cm "
              f"(chaîne : {c1['mediane']*100:+.1f} / {c1['nmad']*100:.1f}) ; écart des solutions sur le glacier "
              f"dz médian {comp['ecart_glacier']['dz_median_m']*100:+.1f} cm, dn médian {np.median(dn)*100:+.1f} cm",
              flush=True)
    ecrire_json(journal, dossier / "journal.json")
    return journal


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dates", nargs="*")
    ap.add_argument("--mode", default="emprise", choices=["emprise", "classif"])
    ap.add_argument("--comparer", action="store_true", help="refaire seulement la comparaison au calage manuel")
    a = ap.parse_args()
    for d in a.dates or [k for k in DATES if k != "lhd_2022"]:
        (comparer_manuel if a.comparer else caler)(d, a.mode)
