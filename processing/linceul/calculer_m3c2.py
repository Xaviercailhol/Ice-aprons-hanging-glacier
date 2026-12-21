"""
M3C2 entre deux dates du Linceul, sur les nuages alignés et classés, avec résolution de l'« incertain »
par le changement et suivi de la surface du glacier.

Pour une paire (date1 -> date2) :
 1. nuages classés (voxels 20 cm, ../classification/classes/) ramenés dans le repère du LiDAR HD par
    leurs matrices (../alignement/resultats/) ;
 2. points de calcul (« core points ») : nuage de la date 1 sous-échantillonné à PAS_COEUR m, sur toute
    la zone (glacier et roche autour) ;
 3. M3C2 CloudComPy : normale à NORMALE m orientée vers l'extérieur de la paroi (+Y), cylindre de
    PROJECTION m de diamètre, profondeur PROFONDEUR m. Distance + = la surface avance vers l'extérieur
    (épaississement, accumulation) ;
 4. seuil de détection (Lague et al. 2013) : LoD95 = 1,96 (sqrt(σ1²/n1 + σ2²/n2) + reg), où reg est
    mesuré sur la roche sûre et stable de la paire (NMAD du M3C2 sur la roche des deux dates) ;
 5. classe finale de chaque point de calcul :
      glace          : classée glace (proba >= 0,5) dans l'une des deux dates ;
      glace (chgt)   : incertaine, avec un changement significatif (|d| > LoD95) ;
      roche          : roche sûre ou incertaine, sans changement significatif ;
      roche changée  : roche sûre avec un changement significatif (neige résiduelle, éboulement…) :
                       exclue du bilan du glacier et signalée ;
 6. bilan : dh médian et moyen sur la glace, part significative, volume (dh × surface), surface de
    glace de chaque date (cellules de 1 m sur le plan moyen de la paroi) ;
 7. sorties dans resultats/<date1>__<date2>/ : points de calcul (LAZ, Lambert-93) avec distance, LoD,
    classes ; bilan.json ; cartes.png. Plus resultats/bilan_paires.csv pour toutes les paires.

Usage (depuis ce dossier) :
    ..\\..\\.venv\\Scripts\\python.exe calculer_m3c2.py                       (paires par défaut)
    ..\\..\\.venv\\Scripts\\python.exe calculer_m3c2.py riegl_10_09_2023 riegl_05_09_2026
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import laspy
import numpy as np
from scipy.spatial import cKDTree

ICI = Path(__file__).resolve().parent
VOLET = ICI.parent
sys.path.insert(0, str(VOLET / "alignement"))
import aligner_sur_lhd as AL   # noqa: E402  (configuration des nuages, repère local, CloudComPy)

ORIGINE = AL.ORIGINE
PAS_COEUR = 1.0       # m, espacement des points de calcul
NORMALE = 6.0         # m, échelle des normales (≈ 5,96 m des M3C2 de l'article)
PROJECTION = 2.0      # m, diamètre du cylindre de projection (comme dans l'article)
PROFONDEUR = 15.0     # m, demi-longueur du cylindre (changements maximaux attendus)
SEUIL_GLACE = 0.5
PAIRES = [
    ("lhd_2022", "riegl_10_09_2023"),
    ("riegl_10_09_2023", "riegl_04_2025"),
    ("riegl_04_2025", "riegl_05_09_2026"),
    ("riegl_10_09_2023", "riegl_05_09_2026"),   # septembre -> septembre : bilan le moins sensible à la neige
    ("lhd_2022", "riegl_05_09_2026"),
    # paires successives avec les drones (échelle corrigée par l'ICP, mais déformation de bord ±15 cm)
    ("riegl_10_09_2023", "drone_10_11_2024"),
    ("drone_10_11_2024", "riegl_04_2025"),
    ("riegl_04_2025", "drone_11_10_2025"),
    ("drone_11_10_2025", "16_06_2026"),
    ("16_06_2026", "riegl_05_09_2026"),
]
# succession chronologique : chaque date comparée à la précédente (figures_chrono.py)
CHRONO = ["lhd_2022", "riegl_10_09_2023", "drone_10_11_2024", "riegl_04_2025", "drone_11_10_2025", "16_06_2026", "riegl_05_09_2026"]
CLASSES = {0: "roche", 1: "glace", 2: "glace (changement)", 3: "roche changée"}


def nuage_dans_lhd(nom):
    """Voxels classés d'un nuage (toutes classes) dans le repère local du LiDAR HD."""
    cfg = AL.NUAGES[nom]
    las = laspy.read(cfg["classe"])
    xyz = np.c_[las.x, las.y, las.z] - ORIGINE
    if cfg["reference"] is not None:
        fm = AL.dossier_resultat(nom, cfg["reference"]) / "matrice_locale.txt"
        if not fm.exists():
            raise RuntimeError(f"{nom} n'est pas aligné : lancer d'abord ../alignement/aligner_sur_lhd.py {nom}")
        xyz = AL.appliquer_matrice(np.loadtxt(fm, comments="#"), xyz)
    return xyz, np.asarray(las.classification), np.asarray(las.proba_glace)


def voxel_representant(xyz, pas):
    """Indices d'un point par voxel (le premier rencontré)."""
    ijk = np.floor((xyz - xyz.min(0)) / pas).astype(np.int64)
    _, idx = np.unique(np.ravel_multi_index(ijk.T, ijk.max(0) + 1), return_index=True)
    return np.sort(idx)


def lancer_m3c2(n1, n2, coeur, dossier):
    for nom, a in (("nuage1", n1), ("nuage2", n2), ("coeur", coeur)):
        AL.ecrire_las(a, dossier / f"{nom}_local.las")
    p = {"nuage1": str(dossier / "nuage1_local.las"), "nuage2": str(dossier / "nuage2_local.las"),
         "coeur": str(dossier / "coeur_local.las"), "fichier_param": str(dossier / "m3c2_parametres.txt"),
         "sortie": str(dossier / "m3c2_brut.npz"),
         "parametres": {"NormalScale": NORMALE, "NormalMode": 0, "NormalUseCorePoints": False,
                        "NormalPreferedOri": 2, "SearchScale": PROJECTION, "SearchDepth": PROFONDEUR,
                        "SubsampleEnabled": False, "RegistrationErrorEnabled": False,
                        "UseMedian": False, "UseMinPoints4Stat": True, "MinPoints4Stat": 5,
                        "UseOriginalCloud": False, "ExportStdDevInfo": True, "PositiveSearchOnly": False}}
    fp = dossier / "m3c2_entree.json"
    fp.write_text(json.dumps(p, indent=1), encoding="utf-8")
    env = dict(os.environ)
    cc = AL.CLOUDCOMPY_ROOT / "CloudCompare"
    env["PYTHONPATH"] = f"{cc};{AL.CLOUDCOMPY_ROOT / 'doc' / 'PythonAPI_test'}"
    env["PATH"] = f"{cc};{cc / 'plugins'};{env['PATH']}"
    r = subprocess.run([str(AL.CLOUDCOMPY_ROOT / "cloudcompy_env" / "Scripts" / "python.exe"),
                        str(ICI / "m3c2_cloudcompy.py"), str(fp)], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"échec M3C2 :\n{r.stdout}\n{r.stderr}")
    for nom in ("nuage1", "nuage2", "coeur"):
        (dossier / f"{nom}_local.las").unlink()
    return dict(np.load(dossier / "m3c2_brut.npz"))


def plan_paroi(xyz):
    """Repère du plan moyen de la paroi : u (horizontal le long de la face), v (dans la pente), n (normale)."""
    c = xyz.mean(0)
    _, vec = np.linalg.eigh(np.cov((xyz - c).T))
    n = vec[:, 0] * np.sign(vec[1, 0] + 1e-9)
    u = np.cross([0, 0, 1.0], n); u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return c, u, v, n


def surface_m2(xyz, repere, pas=1.0):
    """Surface couverte : cellules de pas m occupées sur le plan moyen de la paroi."""
    c, u, v, _ = repere
    q = np.c_[(xyz - c) @ u, (xyz - c) @ v]
    return float(len(np.unique(np.floor(q / pas).astype(np.int64), axis=0)) * pas * pas)


def classes_au_coeur(coeur, xyz, classe, proba):
    """Classe et proba du voxel le plus proche (à moins de 0,5 m) ; sinon pas de donnée (-1)."""
    d, i = cKDTree(xyz).query(coeur, k=1, distance_upper_bound=0.5, workers=-1)
    ok = np.isfinite(d)
    cl = np.full(len(coeur), -1, np.int16)
    pr = np.full(len(coeur), np.nan)
    cl[ok], pr[ok] = classe[i[ok]], proba[i[ok]]
    return cl, pr


def nmad(x):
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m)))


def comparer(d1, d2):
    t0 = time.time()
    dossier = ICI / "resultats" / f"{d1}__{d2}"
    dossier.mkdir(parents=True, exist_ok=True)
    x1, c1, p1 = nuage_dans_lhd(d1)
    x2, c2, p2 = nuage_dans_lhd(d2)
    coeur = x1[voxel_representant(x1, PAS_COEUR)]
    print(f"== {d1} -> {d2} : {len(x1):,} / {len(x2):,} voxels, {len(coeur):,} points de calcul", flush=True)

    r = lancer_m3c2(x1, x2, coeur, dossier)
    dist = r["M3C2_distance"].astype(float)
    xyz = r["xyz"].astype(float)
    n1, n2 = r["Npoints_cloud1"].astype(float), r["Npoints_cloud2"].astype(float)
    s1, s2 = r["STD_cloud1"].astype(float), r["STD_cloud2"].astype(float)
    print(f"  M3C2 calculé ({time.time()-t0:.0f} s) ; distance définie pour {np.isfinite(dist).mean():.0%} des points",
          flush=True)

    k1, q1 = classes_au_coeur(xyz, x1, c1, p1)
    k2, q2 = classes_au_coeur(xyz, x2, c2, p2)
    ok = np.isfinite(dist)

    # erreur d'alignement relative : M3C2 sur la roche sûre des deux dates
    roche_sure = ok & (k1 == 2) & (k2 == 2)
    reg = float(np.hypot(np.median(dist[roche_sure]), nmad(dist[roche_sure])))
    lod = 1.96 * (np.sqrt(s1 ** 2 / np.maximum(n1, 1) + s2 ** 2 / np.maximum(n2, 1)) + reg)
    signif = ok & (np.abs(dist) > lod)

    glace_cl = (np.nan_to_num(q1) >= SEUIL_GLACE) | (np.nan_to_num(q2) >= SEUIL_GLACE) | (k1 == 1) | (k2 == 1)
    incertain = ~glace_cl & ~((k1 == 2) & (k2 == 2))
    finale = np.zeros(len(dist), np.uint8)                  # roche
    finale[glace_cl] = 1
    finale[incertain & signif] = 2
    finale[roche_sure & signif] = 3
    glace = ok & np.isin(finale, [1, 2])

    repere = plan_paroi(xyz[ok])
    aire_point = 1.0 / np.maximum(np.abs(np.einsum("ij,j->i", np.c_[r.get("Nx", np.zeros(len(xyz))),
                                                                   r.get("Ny", np.zeros(len(xyz))),
                                                                   r.get("Nz", np.zeros(len(xyz)))],
                                                    repere[3])), 0.3) if "Nx" in r else np.ones(len(xyz))
    # surfaces de glace de chaque date, sur son propre nuage, dans l'emprise commune aux deux dates
    # (cellules de 1 m sur le plan moyen de la paroi) ; l'incertain d'une date compte comme glace
    # si le point de calcul le plus proche a changé significativement
    arbre_c = cKDTree(xyz)
    def cellules(x, cl):
        c, u, v, _ = repere
        q = np.floor(np.c_[(x - c) @ u, (x - c) @ v]).astype(np.int64)
        cle = q[:, 0] * 1_000_000 + q[:, 1]
        _, i = arbre_c.query(x, k=1, workers=-1)
        est_glace = (cl == 1) | ((cl == 3) & signif[i])
        return set(np.unique(cle)), set(np.unique(cle[est_glace]))
    tout1, gl1 = cellules(x1, c1)
    tout2, gl2 = cellules(x2, c2)
    commun = tout1 & tout2
    gl1, gl2 = gl1 & commun, gl2 & commun
    bilan = {
        "date1": d1, "date2": d2, "points_calcul": int(len(dist)), "points_definis": int(ok.sum()),
        "parametres": {"pas_coeur_m": PAS_COEUR, "normale_m": NORMALE, "projection_m": PROJECTION,
                       "profondeur_m": PROFONDEUR, "orientation": "+Y (vers l'extérieur de la face nord)"},
        "roche_sure_stable": {"n": int(roche_sure.sum()), "mediane_m": float(np.median(dist[roche_sure])),
                              "nmad_m": nmad(dist[roche_sure]), "erreur_alignement_reg_m": reg},
        "lod95_median_m": float(np.median(lod[ok])),
        "glace": {"n": int(glace.sum()), "dh_median_m": float(np.median(dist[glace])),
                  "dh_moyen_m": float(np.mean(dist[glace])),
                  "part_significative": float(signif[glace].mean()),
                  "dh_moyen_significatif_seul_m": float(np.mean(np.where(signif[glace], dist[glace], 0))),
                  "volume_m3": float(np.sum(dist[glace] * PAS_COEUR ** 2 * aire_point[glace])),
                  "volume_significatif_m3": float(np.sum(np.where(signif, dist, 0)[glace] * PAS_COEUR ** 2
                                                         * aire_point[glace]))},
        "roche_changee": {"n": int((finale == 3).sum()),
                          "part_positive": float(np.mean(dist[finale == 3] > 0)) if (finale == 3).any() else None,
                          "dh_median_m": float(np.median(dist[finale == 3])) if (finale == 3).any() else None},
        "incertain_resolu": {"glace": int((incertain & signif & ok).sum()), "roche": int((incertain & ~signif & ok).sum())},
        "surface_glace_m2": {d1: float(len(gl1)), d2: float(len(gl2))},
        "surface_glace_detail_m2": {"emprise_commune": float(len(commun)), "glace_aux_deux_dates": float(len(gl1 & gl2)),
                                    "glace_perdue": float(len(gl1 - gl2)), "glace_gagnee": float(len(gl2 - gl1))},
    }
    (dossier / "bilan.json").write_text(json.dumps(bilan, indent=1, ensure_ascii=False), encoding="utf-8")

    # points de calcul en Lambert-93
    h = laspy.LasHeader(point_format=6, version="1.4")
    h.offsets, h.scales = ORIGINE, [0.001] * 3
    for nom in ("distance_m3c2", "lod95", "proba_glace_1", "proba_glace_2"):
        h.add_extra_dim(laspy.ExtraBytesParams(name=nom, type=np.float32))
    for nom in ("significatif", "classe_1", "classe_2"):
        h.add_extra_dim(laspy.ExtraBytesParams(name=nom, type=np.int8))
    out = laspy.LasData(h)
    g = xyz + ORIGINE
    out.x, out.y, out.z = g[:, 0], g[:, 1], g[:, 2]
    out.classification = finale
    out.distance_m3c2, out.lod95 = dist.astype(np.float32), lod.astype(np.float32)
    out.proba_glace_1, out.proba_glace_2 = q1.astype(np.float32), q2.astype(np.float32)
    out.significatif, out.classe_1, out.classe_2 = signif.astype(np.int8), k1.astype(np.int8), k2.astype(np.int8)
    out.write(dossier / f"m3c2_{d1}__{d2}.laz")
    figure(xyz, dist, signif, finale, ok, repere, bilan, dossier / "cartes.png")
    g_ = bilan["glace"]
    print(f"  roche stable : médiane {bilan['roche_sure_stable']['mediane_m']*100:+.1f} cm, NMAD "
          f"{bilan['roche_sure_stable']['nmad_m']*100:.1f} cm -> reg {reg*100:.1f} cm ; LoD95 médian "
          f"{bilan['lod95_median_m']*100:.0f} cm", flush=True)
    print(f"  glace : dh médian {g_['dh_median_m']:+.2f} m, moyen {g_['dh_moyen_m']:+.2f} m, "
          f"{g_['part_significative']:.0%} significatif, volume {g_['volume_m3']:+,.0f} m³ ; surface "
          f"{bilan['surface_glace_m2'][d1]:,.0f} -> {bilan['surface_glace_m2'][d2]:,.0f} m² ; roche changée "
          f"{bilan['roche_changee']['n']:,} pts ({time.time()-t0:.0f} s)", flush=True)
    return bilan


def figure(xyz, dist, signif, finale, ok, repere, bilan, chemin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    c, u, v, _ = repere
    U, V = (xyz - c) @ u, (xyz - c) @ v
    fig, ax = plt.subplots(1, 3, figsize=(24, 9), sharex=True, sharey=True)
    m = ok & ~signif
    ax[0].scatter(U[m], V[m], c="#d0d0d0", s=0.3, rasterized=True)
    m = ok & signif
    sc = ax[0].scatter(U[m], V[m], c=dist[m], cmap="RdBu", vmin=-3, vmax=3, s=0.3, rasterized=True)
    plt.colorbar(sc, ax=ax[0], label="M3C2 (m) ; gris = sous le seuil LoD95", shrink=0.7)
    ax[0].set_title("Changement significatif (rouge = perte, bleu = gain)")
    ax[1].scatter(U[ok], V[ok], c=finale[ok], s=0.3, vmin=0, vmax=3, rasterized=True,
                  cmap=ListedColormap(["#8c6d4f", "#4fa3e0", "#9fd3ff", "#e8590c"]))
    ax[1].set_title("Brun roche, bleu glace, bleu clair incertain → glace (changement), orange roche changée")
    for a in ax[:2]:
        a.set_aspect("equal")
        a.set_xlabel("le long de la face (m)")
    ax[0].set_ylabel("dans la pente (m)")
    ax[2].remove()
    a3 = fig.add_subplot(1, 3, 3)
    bins = np.linspace(-4, 4, 161)
    for k, coul in [(0, "#8c6d4f"), (1, "#4fa3e0"), (2, "#9fd3ff"), (3, "#e8590c")]:
        mm = ok & (finale == k)
        if mm.any():
            a3.hist(dist[mm], bins, histtype="step", lw=1.5, color=coul, density=True,
                    label=f"{CLASSES[k]} ({mm.sum():,})")
    a3.axvspan(-bilan["lod95_median_m"], bilan["lod95_median_m"], color="0.9", zorder=0, label="± LoD95 médian")
    a3.legend(fontsize=8)
    a3.set_xlabel("M3C2 (m)")
    g = bilan["glace"]
    fig.suptitle(f"{bilan['date1']} → {bilan['date2']} : glace dh médian {g['dh_median_m']:+.2f} m, "
                 f"volume {g['volume_m3']:+,.0f} m³ ; LoD95 médian {bilan['lod95_median_m']*100:.0f} cm")
    fig.tight_layout()
    fig.savefig(chemin, dpi=110)


if __name__ == "__main__":
    paires = [tuple(sys.argv[1:3])] if len(sys.argv) >= 3 else PAIRES
    bilans = []
    for a, b in paires:
        try:
            bilans.append(comparer(a, b))
        except RuntimeError as e:
            print(f"!! {a} -> {b} : {e}", flush=True)
    if bilans:
        # tableau de toutes les paires déjà calculées (pas seulement celles de cet appel)
        bilans = [json.loads(f.read_text(encoding="utf-8"))
                  for f in sorted((ICI / "resultats").glob("*__*/bilan.json"))]
        lignes = ["date1;date2;dh_median_m;dh_moyen_m;part_significative;volume_m3;surface1_m2;surface2_m2;"
                  "lod95_median_m;reg_m;roche_changee_n"]
        for b in bilans:
            s = b["surface_glace_m2"]
            lignes.append(f"{b['date1']};{b['date2']};{b['glace']['dh_median_m']:.3f};{b['glace']['dh_moyen_m']:.3f};"
                          f"{b['glace']['part_significative']:.3f};{b['glace']['volume_m3']:.0f};{s[b['date1']]:.0f};"
                          f"{s[b['date2']]:.0f};{b['lod95_median_m']:.3f};{b['roche_sure_stable']['erreur_alignement_reg_m']:.3f};"
                          f"{b['roche_changee']['n']}")
        (ICI / "resultats").mkdir(exist_ok=True)
        (ICI / "resultats" / "bilan_paires.csv").write_text("\n".join(lignes), encoding="utf-8")
