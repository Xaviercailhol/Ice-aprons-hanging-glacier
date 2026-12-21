"""
Module ICP, exécuté dans l'environnement CloudComPy (Python 3.12), appelé par aligner_sur_lhd.py.

Entrées (repère local, coordonnées < quelques km, donc sans décalage global CloudCompare) :
    argv[1] : fichier JSON de paramètres, écrit par le pilote
Le JSON contient : ref (nuage de référence .las, roche du LiDAR HD), data (roche de calage de la date
à aligner, .las), sortie (JSON de résultat), et les paramètres de l'ICP.

Sortie : JSON avec la matrice 4×4 (ligne par ligne, qui amène data sur ref), le RMS et le nombre de points.

Remarques vérifiées sur un cas synthétique (transformation connue) :
- cc.ICP ne modifie pas le nuage `data` ; transMat.data() est rangé colonne par colonne -> transposer.
- Contre un maillage (useC2MSignedDistances) l'ICP est point-à-plan : RMS = bruit (5 cm),
  alors que contre un nuage peu dense il reste biaisé par l'espacement des points (50 cm).
"""
import json
import sys

import numpy as np
import cloudComPy as cc

cc.initCC()
p = json.load(open(sys.argv[1], encoding="utf-8"))

ref = cc.loadPointCloud(p["ref"], cc.CC_SHIFT_MODE.NO_GLOBAL_SHIFT)
data = cc.loadPointCloud(p["data"], cc.CC_SHIFT_MODE.NO_GLOBAL_SHIFT)
if ref is None or data is None:
    raise RuntimeError("chargement impossible")

if p["modele"] == "maillage":
    modele = cc.ccMesh.triangulate(ref, cc.TRIANGULATION_TYPES.DELAUNAY_2D_BEST_LS_PLANE, False,
                                   p["arete_max"])
    if modele is None:
        raise RuntimeError("triangulation impossible")
    options = {"useC2MSignedDistances": True}
else:
    modele, options = ref, {}

res = cc.ICP(data, modele,
             minRMSDecrease=p["rms_min"],
             maxIterationCount=p["iter_max"],
             randomSamplingLimit=p["echantillon"],
             removeFarthestPoints=p["retirer_lointains"],
             method=cc.CONVERGENCE_TYPE.MAX_ERROR_CONVERGENCE,
             adjustScale=p["echelle"],
             finalOverlapRatio=p["recouvrement"],
             **options)
M = np.array(res.transMat.data(), dtype=float).reshape(4, 4).T
json.dump({"matrice": M.tolist(), "rms": res.finalRMS, "n_points": res.finalPointCount, "echelle": res.finalScale,
           "n_triangles": modele.size() if p["modele"] == "maillage" else None},
          open(p["sortie"], "w", encoding="utf-8"), indent=1)
print(f"ICP : RMS = {res.finalRMS:.4f} m sur {res.finalPointCount} points")
