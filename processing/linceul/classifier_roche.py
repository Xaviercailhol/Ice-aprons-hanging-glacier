"""
Classification glace / roche transférable d'une date à l'autre (descripteurs géométriques seuls).

Deux commandes (depuis ce dossier) :

  1) Apprendre et mesurer le transfert, à partir des essais déjà calculés
     (essais/<cas>_voxels.npz, produits par essai_classification.py) :
         ..\\..\\.venv\\Scripts\\python.exe classifier_roche.py apprendre
     -> essais/transfert.csv  (apprentissage sur un nuage, test sur un autre ; et « tous sauf un »)
     -> modele_glace_roche.joblib (appris sur tous les nuages détourés)

  2) Classer un nuage quelconque (sans détourage) :
         ..\\..\\.venv\\Scripts\\python.exe classifier_roche.py appliquer <nuage.las> <sortie.laz>
     La sortie est le nuage sous-échantillonné (voxels de 20 cm) avec :
       - proba_glace : probabilité lissée (moyenne sur LISSAGE m) ;
       - classification : 2 = roche sûre (proba < SEUIL_ROCHE et à plus de MARGE_GLACE m de toute glace),
                          1 = glace (proba >= 0,5), 3 = incertain.
     C'est la roche sûre qui sert ensuite à l'ICP.

Pourquoi la géométrie seule : la couleur n'existe que pour les drones et le Riegl 2023, et l'intensité
du LiDAR HD ne sépare pas glace et roche (précision 0,53). La densité locale (rayon_k) est exclue car
elle dépend du capteur et non de la surface.
"""
import sys
import time
from itertools import permutations
from pathlib import Path

import joblib
import laspy
import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from essai_classification import ECHELLES, K, VOXEL, descripteurs_geom, voxeliser

ICI = Path(__file__).resolve().parent
ESSAIS = ICI / "essais"
MODELE = ICI / "modele_glace_roche.joblib"
CAS = ["drone_11_10_2025", "lhd_2022", "riegl_10_09_2023", "riegl_04_2025"]
N_PAR_NUAGE = 300_000
SEUIL_ROCHE = 0.10    # proba de glace maximale pour la roche sûre
MARGE_GLACE = 5.0     # m, distance minimale à la glace prédite
LISSAGE = 1.0         # m, rayon du lissage de la probabilité


def colonnes_geom(noms):
    return [i for i, n in enumerate(noms) if not n.startswith("rayon_k")
            and n.split("_")[0] in {"linearite", "planeite", "sphericite", "omnivariance", "chgt",
                                    "rugosite", "verticalite", "dist"}]


def charger(cas, rng):
    d = np.load(ESSAIS / f"{cas}_voxels.npz")
    noms = list(d["noms"])
    cols = colonnes_geom(noms)
    X, y = d["X"][:, cols], d["etiquette"]
    sel = rng.choice(len(y), min(N_PAR_NUAGE, len(y)), replace=False)
    return X[sel], y[sel], [noms[i] for i in cols]


def foret():
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1,
                                  class_weight="balanced", random_state=0)


def apprendre():
    rng = np.random.default_rng(0)
    cas = [c for c in CAS if (ESSAIS / f"{c}_voxels.npz").exists()]
    data = {c: charger(c, rng) for c in cas}
    noms = data[cas[0]][2]
    lignes = ["apprentissage;test;precision_equilibree;rappel_roche;rappel_glace"]

    def evalue(app, test, Xa, ya, Xt, yt):
        p = foret().fit(Xa, ya).predict(Xt)
        cm = confusion_matrix(yt, p, normalize="true")
        ba = balanced_accuracy_score(yt, p)
        lignes.append(f"{app};{test};{ba:.3f};{cm[0,0]:.3f};{cm[1,1]:.3f}")
        print(f"  {app:45s} -> {test:18s} précision équilibrée {ba:.3f}  roche {cm[0,0]:.3f}  glace {cm[1,1]:.3f}",
              flush=True)

    print("Un nuage -> un autre :")
    for a, b in permutations(cas, 2):
        evalue(a, b, data[a][0], data[a][1], data[b][0], data[b][1])
    print("Tous sauf un -> celui-là :")
    for b in cas:
        autres = [c for c in cas if c != b]
        evalue("+".join(autres), b, np.vstack([data[c][0] for c in autres]),
               np.concatenate([data[c][1] for c in autres]), data[b][0], data[b][1])
    (ESSAIS / "transfert.csv").write_text("\n".join(lignes), encoding="utf-8")

    rf = foret().fit(np.vstack([data[c][0] for c in cas]), np.concatenate([data[c][1] for c in cas]))
    joblib.dump({"modele": rf, "noms": noms, "cas": cas, "voxel": VOXEL, "echelles": ECHELLES, "k": K}, MODELE)
    print(f"Modèle commun appris sur {cas} -> {MODELE.name}")


def lisser(xyz, val, taille):
    """Moyenne de val dans des cubes de côté taille (deux grilles décalées d'un demi-pas, moyennées)."""
    res = np.zeros(len(val))
    for decal in (0.0, taille / 2):
        ijk = np.floor((xyz - xyz.min(0) + decal) / taille).astype(np.int64)
        _, inv, nb = np.unique(np.ravel_multi_index(ijk.T, ijk.max(0) + 1), return_inverse=True, return_counts=True)
        inv = inv.ravel()
        res += np.bincount(inv, val)[inv] / nb[inv]
    return res / 2


def appliquer(entree, sortie):
    t0 = time.time()
    m = joblib.load(MODELE)
    las = laspy.read(entree)
    xyz = np.c_[las.x, las.y, las.z]
    print(f"{Path(entree).name} : {len(xyz):,} points ({time.time()-t0:.0f} s)", flush=True)
    vx = voxeliser(xyz, VOXEL)[0]
    del xyz, las
    print(f"voxels {VOXEL} m : {len(vx):,} ({time.time()-t0:.0f} s)", flush=True)
    feats, noms = [], []
    for r in ECHELLES:
        support = voxeliser(vx, r / 3)[0] if r / 3 > VOXEL else vx
        f = descripteurs_geom(vx, support, K)
        feats.append(f)
        noms += [f"{n}_{r:g}m" for n in ["linearite", "planeite", "sphericite", "omnivariance", "chgt_courbure",
                                         "rugosite", "verticalite", "dist_plan", "rayon_k"]]
        print(f"  échelle {r} m ({time.time()-t0:.0f} s)", flush=True)
    X = np.hstack(feats).astype(np.float32)
    X = X[:, [noms.index(n) for n in m["noms"]]]
    proba = np.concatenate([m["modele"].predict_proba(X[i:i + 1_000_000])[:, 1]
                            for i in range(0, len(X), 1_000_000)])
    del X, feats
    lisse = lisser(vx, proba, LISSAGE)
    glace = lisse >= 0.5
    dist = cKDTree(vx[glace]).query(vx, k=1, distance_upper_bound=MARGE_GLACE + 1, workers=-1)[0] \
        if glace.any() else np.full(len(vx), np.inf)
    classe = np.full(len(vx), 3, np.uint8)
    classe[glace] = 1
    classe[(lisse < SEUIL_ROCHE) & (dist > MARGE_GLACE)] = 2
    print(f"glace {np.mean(classe==1):.1%} ; roche sûre {np.mean(classe==2):.1%} ; incertain {np.mean(classe==3):.1%} "
          f"({time.time()-t0:.0f} s)", flush=True)

    h = laspy.LasHeader(point_format=6, version="1.4")
    h.offsets = np.floor(vx.min(0) / 1000) * 1000
    h.scales = [0.001, 0.001, 0.001]
    h.add_extra_dim(laspy.ExtraBytesParams(name="proba_glace", type=np.float32))
    out = laspy.LasData(h)
    out.x, out.y, out.z = vx[:, 0], vx[:, 1], vx[:, 2]
    out.classification = classe
    out.proba_glace = lisse.astype(np.float32)
    out.write(sortie)
    print(f"écrit : {sortie} ({time.time()-t0:.0f} s)")

    # figure de contrôle, vue de face (X–Z)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    o = np.argsort(vx[:, 1])[::-1]
    o = o[np.random.default_rng(0).random(len(o)) < min(1, 4e6 / len(o))]
    fig, ax = plt.subplots(1, 2, figsize=(18, 9), sharex=True, sharey=True)
    ax[0].scatter(vx[o, 0], vx[o, 2], c=lisse[o], s=0.05, cmap="viridis", vmin=0, vmax=1, rasterized=True)
    ax[0].set_title("Probabilité de glace (lissée)")
    ax[1].scatter(vx[o, 0], vx[o, 2], c=classe[o], s=0.05, vmin=1, vmax=3, rasterized=True,
                  cmap=ListedColormap(["#4fa3e0", "#8c6d4f", "#d9d9d9"]))
    ax[1].set_title("Bleu = glace, brun = roche sûre (pour l'ICP), gris = incertain")
    for a in ax:
        a.set_aspect("equal")
        a.set_xlabel("X Lambert-93 (m)")
    ax[0].set_ylabel("Altitude (m)")
    fig.suptitle(Path(entree).name)
    fig.tight_layout()
    fig.savefig(Path(sortie).with_suffix(".png"), dpi=120)


if __name__ == "__main__":
    if sys.argv[1] == "apprendre":
        apprendre()
    elif sys.argv[1] == "appliquer":
        appliquer(sys.argv[2], sys.argv[3])
