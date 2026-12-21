"""Configuration commune de l'analyse de surface du Mallory (chaîne du Linceul).

Importe le code du Linceul (linceul_propre/01_surface_m3c2/alignement/aligner_sur_lhd.py) sans le
modifier : seul le repère local (ORIGINE) est changé, dans le module importé.
"""
import os as _os  # roots of the input data: set them with environment variables or edit here
THESIS_ROOT = _os.environ.get("THESIS_ROOT", "path/to/thesis_folder")
WORK_DIR = _os.environ.get("WORK_DIR", "path/to/intermediate_files")
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

THESE = Path(THESIS_ROOT + r"")
LINCEUL = THESE / "linceul_propre"
ALIGN = LINCEUL / "01_surface_m3c2" / "alignement"
M3C2_DIR = LINCEUL / "01_surface_m3c2" / "m3c2_auto"
CLASSIF = LINCEUL / "01_surface_m3c2" / "classification"
PISR_DIR = LINCEUL / "02_pisr_pente_correlations"
for p in (ALIGN, M3C2_DIR, CLASSIF, PISR_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import aligner_sur_lhd as A  # noqa: E402

ORIGINE = np.array([1001000.0, 6538000.0, 3000.0])     # repère local du Mallory
A.ORIGINE = ORIGINE

ICI = Path(__file__).resolve().parent
RACINE = ICI.parent
RES = RACINE / "resultats"
FIG = RACINE / "figures"
DONNEES = RACINE / "donnees"          # nuages préparés (allégés), échantillons des .bin
MALLORY = THESE / "terrain" / "aiguille du midi" / "mallory"
SIG = MALLORY / "lIDAR ET sig"
CC_MALLORY = THESE / "travail_en_cours" / "cloudcompare" / "Mallory"
BRUTS = CC_MALLORY / "nuages bruts"
TRAITES = CC_MALLORY / "nuages_traites"
DEPOT = THESE / "depots" / "these-mallory" / "01_pisr_pente_correlations"
FRONT = THESE / "travail_en_cours" / "elmer" / "modele_3d" / "front_2025"   # lecture seule
CONTOUR = SIG / "glacier_position.shp"
EMPRISE = FRONT / "emprise_2025.wkt"
LHD_DALLES = [SIG / "Nuage point IGN" / f for f in ("LHD_FXX_1001_6539_PTS_C_LAMB93_IGN69.copc.laz",
                                                    "LHD_FXX_1001_6540_PTS_C_LAMB93_IGN69.copc.laz")]
BOITE = (1001100.0, 6538300.0, 1001750.0, 6538950.0)   # emprise de travail (Lambert-93)

# levés (article, tableau 2) ; le nom de fichier du premier porte « 12-04-24 », l'article dit 16/04/2024
DATES = {
    "lhd_2022": {"nom": "LiDAR HD 07/2022", "brut": None},
    "drone_04_2024": {"nom": "Drone 16/04/2024", "brut": BRUTS / "12-04-24 mallory FN.las",
                      "manuel": TRAITES / "12-04-24 mallory FN aligné.bin"},
    "drone_09_2024": {"nom": "Drone 18/09/2024", "brut": BRUTS / "mallory-18-09-24.las",
                      "manuel": TRAITES / "18-09-24 mallory FN aligné.bin"},
    "drone_04_2025": {"nom": "Drone 25/04/2025", "brut": BRUTS / "photogram-25-04-25.las",
                      "manuel": TRAITES / "photogram-25-04-25.bin"},
    "drone_08_2025": {"nom": "Drone 18/08/2025", "brut": BRUTS / "mallory_18_08_25.las",
                      "manuel": TRAITES / "18-08-25 Mallory glacier.bin"},
    # lidar (RIEGL : champs Amplitude, Reflectance, Deviation) : pas d'échelle libre ; le « calage manuel »
    # est le pré-alignement de l'utilisateur, déjà en Lambert-93 (matrice identité)
    "lidar_09_2026": {"nom": "Lidar 03/09/2026", "brut": BRUTS / "03-09-2026_pre_aligne.las",
                      "manuel_identite": True, "echelle": False, "tours_max": 25},
}
CHRONO = list(DATES)
NOMS = {k: v["nom"] for k, v in DATES.items()}

CC_PY = A.CLOUDCOMPY_ROOT / "cloudcompy_env" / "Scripts" / "python.exe"


def env_cloudcompy():
    env = dict(os.environ)
    cc = A.CLOUDCOMPY_ROOT / "CloudCompare"
    env["PYTHONPATH"] = f"{cc};{A.CLOUDCOMPY_ROOT / 'doc' / 'PythonAPI_test'}"
    env["PATH"] = f"{cc};{cc / 'plugins'};{env['PATH']}"
    return env


def lancer_cloudcompy(script, *args):
    r = subprocess.run([str(CC_PY), str(script), *map(str, args)], env=env_cloudcompy(),
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"échec CloudComPy {script} :\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r.stdout


def glacier_polygone(marge=0.0):
    """Contour du glacier : glacier_position.shp ∪ emprise du nuage glacier détouré du 18/08/2025."""
    import geopandas as gpd
    import shapely
    g = gpd.read_file(CONTOUR).to_crs(2154).geometry.union_all()
    if EMPRISE.exists():
        g = g.union(shapely.from_wkt(EMPRISE.read_text()))
    return g.buffer(marge) if marge else g


def dans_poly(poly, xy):
    import shapely
    return shapely.contains_xy(poly, xy[:, 0], xy[:, 1])


def ecrire_json(obj, chemin):
    Path(chemin).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
