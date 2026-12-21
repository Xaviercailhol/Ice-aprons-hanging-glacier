"""
Module M3C2, exécuté dans l'environnement CloudComPy (Python 3.12), appelé par calculer_m3c2.py.
argv[1] : JSON avec nuage1, nuage2, coeur (points de calcul), parametres (dict des clés du fichier
M3C2 de CloudCompare), fichier_param, sortie (.npz). Coordonnées en repère local (pas de décalage global).
"""
import json
import sys

import numpy as np
import cloudComPy as cc
import cloudComPy.M3C2 as m3c2

cc.initCC()
p = json.load(open(sys.argv[1], encoding="utf-8"))
nuages = [cc.loadPointCloud(p[k], cc.CC_SHIFT_MODE.NO_GLOBAL_SHIFT) for k in ("nuage1", "nuage2", "coeur")]
if any(n is None for n in nuages):
    raise RuntimeError("chargement impossible")

# fichier de paramètres : valeurs devinées par CloudCompare, puis remplacées par les nôtres
m3c2.M3C2guessParamsToFile(nuages, p["fichier_param"], False)
lignes = open(p["fichier_param"], encoding="utf-8").read().splitlines()
vals = {k: (str(v).lower() if isinstance(v, bool) else str(v)) for k, v in p["parametres"].items()}
lignes = [f"{l.split('=')[0]}={vals[l.split('=')[0]]}" if "=" in l and l.split("=")[0] in vals else l
          for l in lignes]
open(p["fichier_param"], "w", encoding="utf-8").write("\n".join(lignes) + "\n")

res = m3c2.computeM3C2(nuages, p["fichier_param"])
if res is None:
    raise RuntimeError("échec du calcul M3C2")
champs = {res.getScalarField(i).getName(): res.getScalarField(i).toNpArrayCopy()
          for i in range(res.getNumberOfScalarFields())}
np.savez_compressed(p["sortie"], xyz=res.toNpArrayCopy(),
                    **{k.replace(" ", "_"): v for k, v in champs.items()})
print(f"M3C2 : {res.size()} points de calcul, champs {list(champs)}")
