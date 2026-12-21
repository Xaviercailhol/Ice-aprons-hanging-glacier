"""
Alignement d'une date sur le LiDAR HD 2022 (référence géoréférencée) par ICP sur la roche stable.

Chaîne :
 1. roche sûre de la référence et de la date (classification glace / roche, classe 2 :
    voir ../classification/classifier_roche.py ; lancée ici si le fichier classé manque) ;
 2. passage dans un repère local (ORIGINE soustraite) : CloudCompare travaille en float32 ;
 3. pré-alignement grossier : translation des centres de gravité sur l'emprise XY commune ;
 4. partage de la roche de la date en blocs de BLOC m : 75 % pour le calage, 25 % pour le contrôle
    (jamais vus par l'ICP) ;
 5. boucle : distances point-à-plan au LiDAR HD -> rejet des points aberrants (neige, éboulements,
    zones non recouvertes) -> ICP CloudComPy contre un maillage du LiDAR HD -> composition des matrices ;
 6. validation sur les blocs de contrôle : biais (médiane), dispersion (NMAD), carte des résidus ;
 7. sorties dans resultats/<date>/ : matrices (repère local et Lambert-93, format CloudCompare),
    journal.json, résidus, figure ; option --appliquer : nuage complet transformé.

Usage (depuis ce dossier, avec le .venv de la copie) :
    ..\\..\\.venv\\Scripts\\python.exe aligner_sur_lhd.py 16_06_2026
    ..\\..\\.venv\\Scripts\\python.exe aligner_sur_lhd.py riegl_10_09_2023        (Riegl -> LiDAR HD)
    ..\\..\\.venv\\Scripts\\python.exe aligner_sur_lhd.py 16_06_2026 --reference riegl_04_2025 --appliquer
L'ICP lui-même tourne dans l'environnement CloudComPy (CLOUDCOMPY_ROOT, voir plus bas).
"""
import os as _os  # roots of the input data: set them with environment variables or edit here
THESIS_ROOT = _os.environ.get("THESIS_ROOT", "path/to/thesis_folder")
WORK_DIR = _os.environ.get("WORK_DIR", "path/to/intermediate_files")
import argparse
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
sys.path.insert(0, str(VOLET / "classification"))

# --------------------------------------------------------------------------- configuration
CLOUDCOMPY_ROOT = Path(os.environ.get(
    "CLOUDCOMPY_ROOT", THESIS_ROOT + r"\travail_en_cours\cloudcompare\CloudCompy312"))
ORIGINE = np.array([1009000.0, 6537000.0, 3000.0])     # repère local (Lambert-93 / IGN69)
# Chaque nuage : fichier complet, fichier classé (glace / roche), facteur d'échelle libre ou non,
# référence sur laquelle on l'aligne, et pré-alignement :
#   "aucun"   : le nuage est déjà à peu près géoréférencé (alignement manuel dans CloudCompare) ;
#   "z"       : translation verticale seule (écart des centres de gravité sur l'emprise XY commune) ;
#               pour les exports Metashape bruts, ~110–130 m trop bas (altitude DJI) ;
#   "centres" : translation complète des centres de gravité (moins sûr : 24 m d'erreur en X sur le 16/06/2026).
# La base est le LiDAR HD 2022 (géoréférencé, "reference": None). Les autres références doivent
# avoir été alignées avant : leur roche est ramenée dans le repère du LiDAR HD par leur propre matrice,
# si bien que toutes les matrices écrites amènent directement le nuage dans le repère du LiDAR HD.
NUAGES = {
    "lhd_2022": {"nuage": VOLET / "nuages_linceul" / "linceul_LHD_2022.laz",
                 "classe": VOLET / "classification" / "classes" / "lhd_2022_classe.laz", "reference": None},
    "riegl_10_09_2023": {"nuage": VOLET / "nuages_linceul" / "linceul_riegl_10_09_2023.las",
                         "classe": VOLET / "classification" / "classes" / "riegl_10_09_2023_classe.laz",
                         "echelle": False, "reference": "lhd_2022", "pre": "aucun"},
    "riegl_04_2025": {"nuage": VOLET / "nuages_linceul" / "linceul_riegl_04_2025.las",
                      "classe": VOLET / "classification" / "classes" / "riegl_04_2025_classe.laz",
                      "echelle": False, "reference": "lhd_2022", "pre": "aucun"},
    # scan brut (repère du scanner) pré-aligné par prealigner_riegl_brut.py, puis découpé
    "riegl_05_09_2026": {"nuage": VOLET / "nuages_linceul" / "linceul_riegl_05_09_2026.las",
                         "classe": VOLET / "classification" / "classes" / "riegl_05_09_2026_classe.laz",
                         "echelle": False, "reference": "lhd_2022", "pre": "aucun"},
    # drone déjà calé à la main (fichier « _aligne ») : l'ICP avec échelle reprend depuis cette position
    "drone_11_10_2025": {"nuage": VOLET / "nuages_linceul" / "linceul_11_10_25_aligne.las",
                         "classe": VOLET / "classification" / "classes" / "drone_11_10_2025_classe.laz",
                         "echelle": True, "reference": "riegl_10_09_2023", "pre": "aucun"},
    # drone du 10/11/2024 : export Metashape complet (travail_en_cours/photogrammetrie/jorasses_nov-2024),
    # découpé et allégé (1 point sur 3), décalé d'environ 40 m et à l'échelle 0,984 : pré-aligné par une
    # similitude Open3D (linceul_drone_10_11_2024_prealignement.txt) avant l'ICP avec échelle
    "drone_10_11_2024": {"nuage": VOLET / "nuages_linceul" / "linceul_drone_10_11_2024_prealigne.las",
                         "classe": VOLET / "classification" / "classes" / "drone_10_11_2024_classe.laz",
                         "echelle": True, "reference": "riegl_10_09_2023", "pre": "aucun"},
    "16_06_2026": {"nuage": VOLET / "nuages_linceul" / "16_06_26_linceul.las",
                   "classe": VOLET / "classification" / "classes" / "16_06_26_classe.laz",
                   "echelle": True, "reference": "riegl_10_09_2023", "pre": "z"},
}
# "echelle": True libère le facteur d'échelle (similitude à 7 paramètres). Indispensable pour les nuages
# drone (SfM Metashape sans points de contrôle) : sur le Linceul, leur échelle est fausse de 1 à 1,6 %
# (3 à 5 m sur 300 m de paroi) et un ICP rigide plafonne à 40–80 cm de dispersion. À laisser à False
# pour les LiDAR (Riegl : échelle trouvée 0,999, dispersion 9–11 cm en rigide face au LiDAR HD).
# Référence des drones : le Riegl de septembre 2023 (fin d'été, peu de neige ; dispersion 9 cm face au
# LiDAR HD ; dense sur la paroi et vu sous un angle proche de celui du drone).
BLOC = 20.0              # m, blocs calage / contrôle
PART_CONTROLE = 0.25
DIST_MAX = [10.0, 3.0, 1.5, 1.0]   # m, distance max au LiDAR HD pour garder un point, par tour
K_NMAD = 3.0             # rejet des points à plus de K_NMAD × NMAD de la médiane
PLANCHER = 0.15          # m, seuil de rejet minimal
TOURS_MAX = 8
PARAM_ICP = {"modele": "maillage", "arete_max": 2.5, "rms_min": 1e-6, "iter_max": 100,
             "echantillon": 500_000, "retirer_lointains": False, "recouvrement": 0.95}


# --------------------------------------------------------------------------- outils
def roche(classe_laz):
    las = laspy.read(classe_laz)
    m = np.asarray(las.classification) == 2
    return np.c_[las.x, las.y, las.z][m] - ORIGINE


def ecrire_las(xyz, chemin, champs=None):
    h = laspy.LasHeader(point_format=0, version="1.2")
    h.offsets, h.scales = [0, 0, 0], [0.0001, 0.0001, 0.0001]
    for nom in (champs or {}):
        h.add_extra_dim(laspy.ExtraBytesParams(name=nom, type=np.float32))
    las = laspy.LasData(h)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    for nom, val in (champs or {}).items():
        setattr(las, nom, val.astype(np.float32))
    las.write(chemin)


def appliquer_matrice(M, xyz):
    return xyz @ M[:3, :3].T + M[:3, 3]


def normales(xyz, k=15):
    """Normales locales (ACP sur k voisins), orientées vers le nord et le haut (face nord, vers l'extérieur)."""
    arbre = cKDTree(xyz)
    n = np.empty_like(xyz)
    for i in range(0, len(xyz), 500_000):
        _, idx = arbre.query(xyz[i:i + 500_000], k=k, workers=-1)
        v = xyz[idx] - xyz[idx].mean(1, keepdims=True)
        _, vec = np.linalg.eigh(np.einsum("nki,nkj->nij", v, v))
        n[i:i + 500_000] = vec[:, :, 0]
    n *= np.sign(n @ np.array([0.0, 1.0, 0.5]))[:, None]
    return arbre, n


def distances(arbre, ref, n_ref, xyz):
    """Distance signée point-à-plan au plus proche point de la référence (+ = devant la paroi) et distance euclidienne."""
    de, i = arbre.query(xyz, k=1, workers=-1)
    return np.einsum("ij,ij->i", xyz - ref[i], n_ref[i]), de


def stats(d):
    med = float(np.median(d))
    return {"n": int(len(d)), "mediane": med, "nmad": float(1.4826 * np.median(np.abs(d - med))),
            "moyenne": float(d.mean()), "ecart_type": float(d.std()), "rmse": float(np.sqrt(np.mean(d ** 2))),
            "p05": float(np.percentile(d, 5)), "p95": float(np.percentile(d, 95))}


def decomposer(M):
    """Facteur d'échelle et angle de rotation (degrés) d'une similitude 4×4."""
    s = float(np.cbrt(np.linalg.det(M[:3, :3])))
    ang = float(np.degrees(np.arccos(np.clip((np.trace(M[:3, :3] / s) - 1) / 2, -1, 1))))
    return s, ang


def lancer_icp(ref_las, data_las, dossier, tour, echelle):
    p = dict(PARAM_ICP, echelle=echelle, ref=str(ref_las), data=str(data_las), sortie=str(dossier / f"icp_tour{tour}.json"))
    fp = dossier / f"icp_tour{tour}_param.json"
    fp.write_text(json.dumps(p, indent=1), encoding="utf-8")
    env = dict(os.environ)
    cc = CLOUDCOMPY_ROOT / "CloudCompare"
    env["PYTHONPATH"] = f"{cc};{CLOUDCOMPY_ROOT / 'doc' / 'PythonAPI_test'}"
    env["PATH"] = f"{cc};{cc / 'plugins'};{env['PATH']}"
    r = subprocess.run([str(CLOUDCOMPY_ROOT / "cloudcompy_env" / "Scripts" / "python.exe"),
                        str(ICI / "icp_cloudcompy.py"), str(fp)], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"échec de l'ICP CloudComPy :\n{r.stdout}\n{r.stderr}")
    return json.loads(Path(p["sortie"]).read_text(encoding="utf-8"))


def global_depuis_local(M):
    """Matrice en Lambert-93 : p' = R (p - O) + t + O."""
    G = M.copy()
    G[:3, 3] = M[:3, 3] + ORIGINE - M[:3, :3] @ ORIGINE
    return G


def ecrire_matrice(M, chemin, entete):
    with open(chemin, "w", encoding="utf-8") as f:
        f.write(f"# {entete}\n")
        for ligne in M:
            f.write(" ".join(f"{v:.10f}" for v in ligne) + "\n")


# --------------------------------------------------------------------------- chaîne
def dossier_resultat(nom, reference):
    return ICI / "resultats" / f"{nom}__sur__{reference}"


def roche_dans_lhd(nom):
    """Roche sûre d'un nuage, ramenée dans le repère du LiDAR HD (par sa matrice si ce n'est pas la base)."""
    cfg = NUAGES[nom]
    if not cfg["classe"].exists():
        from classifier_roche import appliquer as classer
        cfg["classe"].parent.mkdir(exist_ok=True)
        classer(cfg["nuage"], cfg["classe"])
    xyz = roche(cfg["classe"])
    if cfg["reference"] is None:
        return xyz
    fm = dossier_resultat(nom, cfg["reference"]) / "matrice_locale.txt"
    if not fm.exists():
        raise RuntimeError(f"{nom} n'est pas encore aligné : lancer d'abord « aligner_sur_lhd.py {nom} »")
    return appliquer_matrice(np.loadtxt(fm, comments="#"), xyz)


def aligner(date, reference=None, appliquer=False):
    t0 = time.time()
    cfg = NUAGES[date]
    reference = reference or cfg["reference"]
    dossier = dossier_resultat(date, reference)
    dossier.mkdir(parents=True, exist_ok=True)

    ref = roche_dans_lhd(reference)
    if not cfg["classe"].exists():
        from classifier_roche import appliquer as classer
        classer(cfg["nuage"], cfg["classe"])
    dat = roche(cfg["classe"])
    print(f"roche sûre : référence {reference} {len(ref):,} pts ; {date} {len(dat):,} pts", flush=True)
    arbre, n_ref = normales(ref)
    ref_las = dossier / "ref_roche_local.las"
    ecrire_las(ref, ref_las)

    # pré-alignement : centres de gravité sur l'emprise XY commune
    lo = np.maximum(ref[:, :2].min(0), dat[:, :2].min(0))
    hi = np.minimum(ref[:, :2].max(0), dat[:, :2].max(0))
    dans = lambda a: np.all((a[:, :2] >= lo) & (a[:, :2] <= hi), axis=1)
    M = np.eye(4)
    if cfg.get("pre", "aucun") != "aucun":
        dc = ref[dans(ref)].mean(0) - dat[dans(dat)].mean(0)
        M[:3, 3] = dc if cfg["pre"] == "centres" else [0, 0, dc[2]]
    print(f"pré-alignement ({cfg.get('pre', 'aucun')}) : translation {np.round(M[:3, 3], 2)} m", flush=True)

    # blocs calage / contrôle (plan X–Z, la face étant raide)
    rng = np.random.default_rng(0)
    bloc = np.floor(dat[:, 0] / BLOC).astype(np.int64) * 10_000 + np.floor(dat[:, 2] / BLOC).astype(np.int64)
    ub = np.unique(bloc)
    ctrl_blocs = rng.choice(ub, int(round(PART_CONTROLE * len(ub))), replace=False)
    controle = np.isin(bloc, ctrl_blocs)
    print(f"blocs de {BLOC:g} m : {len(ub)} dont {len(ctrl_blocs)} de contrôle "
          f"({controle.mean():.0%} des points)", flush=True)

    journal = {"date": date, "reference": reference, "echelle_libre": cfg.get("echelle", False), "nuage": str(cfg["nuage"].name),
               "origine_locale": ORIGINE.tolist(), "param_icp": PARAM_ICP, "bloc_m": BLOC,
               "pre_alignement": M[:3, 3].tolist(), "tours": []}
    d0, de0 = distances(arbre, ref, n_ref, appliquer_matrice(M, dat[controle]))
    journal["controle_avant_icp"] = stats(d0[de0 < DIST_MAX[0]])

    for tour in range(TOURS_MAX):
        cal = appliquer_matrice(M, dat[~controle])
        d, de = distances(arbre, ref, n_ref, cal)
        garde = de < DIST_MAX[min(tour, len(DIST_MAX) - 1)]
        if tour > 0:
            s = stats(d[garde])
            garde &= np.abs(d - s["mediane"]) < max(K_NMAD * s["nmad"], PLANCHER)
        data_las = dossier / f"calage_tour{tour}.las"
        ecrire_las(cal[garde], data_las)
        r = lancer_icp(ref_las, data_las, dossier, tour, cfg.get("echelle", False))
        data_las.unlink()
        Mt = np.array(r["matrice"])
        M = Mt @ M
        dep = float(np.linalg.norm(appliquer_matrice(Mt, cal[garde]) - cal[garde], axis=1).max())  # déplacement max
        ech, ang = decomposer(Mt)
        dc, dec = distances(arbre, ref, n_ref, appliquer_matrice(M, dat[controle]))
        sc = stats(dc[dec < 1.0])
        journal["tours"].append({"tour": tour, "points_calage": int(garde.sum()), "rms_icp": r["rms"],
                                 "increment_deplacement_max_m": dep, "increment_rotation_deg": ang,
                                 "increment_echelle": ech,
                                 "controle": sc})
        print(f"tour {tour} : {garde.sum():,} pts de calage, RMS ICP {r['rms']:.3f} m, incrément "
              f"{dep:.3f} m max / {ang:.4f}° / échelle {ech:.5f} ; contrôle : médiane {sc['mediane']*100:+.1f} cm, "
              f"NMAD {sc['nmad']*100:.1f} cm ({time.time()-t0:.0f} s)", flush=True)
        if tour >= len(DIST_MAX) - 1 and dep < 0.01:
            break

    # validation finale
    dc, dec = distances(arbre, ref, n_ref, appliquer_matrice(M, dat[controle]))
    dk, dek = distances(arbre, ref, n_ref, appliquer_matrice(M, dat[~controle]))
    journal["controle_final"] = stats(dc[dec < 1.0])
    journal["calage_final"] = stats(dk[dek < 1.0])
    journal["part_controle_recouverte"] = float(np.mean(dec < 1.0))
    G = global_depuis_local(M)
    journal["matrice_locale"] = M.tolist()
    journal["matrice_lambert93"] = G.tolist()
    ech, ang = decomposer(M)
    journal["rotation_totale_deg"] = ang
    journal["echelle_totale"] = ech
    ecrire_matrice(M, dossier / "matrice_locale.txt", f"{date} -> repère du LiDAR HD 2022 (calé sur {reference}), repère local (origine {ORIGINE.tolist()})")
    ecrire_matrice(G, dossier / "matrice_lambert93.txt", f"{date} -> repère du LiDAR HD 2022 (calé sur {reference}), Lambert-93 / IGN69 (à coller dans CloudCompare : Edit > Apply transformation)")
    (dossier / "journal.json").write_text(json.dumps(journal, indent=1, ensure_ascii=False), encoding="utf-8")
    pts = appliquer_matrice(M, dat)
    d_tous, de_tous = distances(arbre, ref, n_ref, pts)
    ecrire_las(pts, dossier / "residus_roche_local.las",
               {"distance": np.where(de_tous < 1.0, d_tous, np.nan), "controle": controle.astype(float)})
    figure(pts, d_tous, de_tous, controle, journal, dossier / "residus.png")
    print(f"contrôle final : médiane {journal['controle_final']['mediane']*100:+.1f} cm, NMAD "
          f"{journal['controle_final']['nmad']*100:.1f} cm, RMSE {journal['controle_final']['rmse']*100:.1f} cm ; "
          f"rotation totale {ang:.3f}°, échelle {ech:.5f} ; résultats dans {dossier}", flush=True)

    if appliquer:
        transformer_nuage(cfg["nuage"], G, VOLET / "nuages_linceul" / f"{cfg['nuage'].stem}_aligne_lhd.las")


def transformer_nuage(entree, G, sortie):
    """Applique la matrice Lambert-93 au nuage complet, par morceaux, en gardant tous les attributs."""
    with laspy.open(entree) as f:
        h = f.header
        with laspy.open(sortie, mode="w", header=h) as w:
            for ch in f.chunk_iterator(5_000_000):
                xyz = np.c_[ch.x, ch.y, ch.z]
                # centrer avant la rotation pour garder la précision
                p = (xyz - ORIGINE) @ G[:3, :3].T + (G[:3, :3] @ ORIGINE + G[:3, 3])
                ch.x, ch.y, ch.z = p[:, 0], p[:, 1], p[:, 2]
                w.write_points(ch)
    print(f"nuage complet aligné : {sortie}")


def figure(pts, d, de, controle, journal, chemin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ok = de < 1.0
    o = np.argsort(pts[:, 1])[::-1]
    o = o[ok[o]]
    fig = plt.figure(figsize=(20, 9))
    a1 = fig.add_subplot(1, 3, (1, 2))
    sc = a1.scatter(pts[o, 0] + ORIGINE[0], pts[o, 2] + ORIGINE[2], c=d[o], s=0.05, cmap="RdBu_r",
                    vmin=-0.5, vmax=0.5, rasterized=True)
    plt.colorbar(sc, ax=a1, label=f"distance à {journal['reference']} (m), + = devant la paroi")
    a1.set_aspect("equal")
    a1.set_xlabel("X Lambert-93 (m)")
    a1.set_ylabel("Altitude (m)")
    a1.set_title("Résidus sur la roche sûre après alignement (vue de face)")
    a2 = fig.add_subplot(1, 3, 3)
    bins = np.linspace(-1, 1, 201)
    a2.hist(d[ok & ~controle], bins, alpha=0.6, density=True, label="calage")
    a2.hist(d[ok & controle], bins, alpha=0.6, density=True, label="contrôle (non vu par l'ICP)")
    c = journal["controle_final"]
    a2.set_title(f"contrôle : médiane {c['mediane']*100:+.1f} cm, NMAD {c['nmad']*100:.1f} cm")
    a2.set_xlabel("distance (m)")
    a2.legend()
    fig.suptitle(f"{journal['date']} calé sur {journal['reference']} (repère LiDAR HD 2022) — rotation {journal['rotation_totale_deg']:.3f}°, "
                 f"échelle {journal['echelle_totale']:.5f}")
    fig.tight_layout()
    fig.savefig(chemin, dpi=120)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("date", choices=[n for n in NUAGES if NUAGES[n]["reference"]])
    ap.add_argument("--reference", choices=list(NUAGES), help="remplace la référence par défaut du nuage")
    ap.add_argument("--appliquer", action="store_true", help="écrire aussi le nuage complet aligné")
    a = ap.parse_args()
    aligner(a.date, a.reference, a.appliquer)
