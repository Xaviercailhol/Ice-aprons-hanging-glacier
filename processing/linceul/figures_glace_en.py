"""English-label copy of figures_glace.py (data paper figures).

Figures et bilan du M3C2 limités au corps du glacier, à partir des sorties de calculer_m3c2.py
(resultats/<d1>__<d2>/m3c2_*.laz et bilan.json).

Corps du glacier : points de glace (classes finales 1 « glace » et 2 « incertain -> glace par changement »)
situés dans l'enveloppe des découpages manuels du glacier (nuages_linceul/linceul_glace_*.las, ramenés dans
le repère du LiDAR HD, réunis, trous bouchés et élargis de MARGE_DECOUPAGE m). Le découpage donne la
limite du glacier ; la classification et le M3C2 l'affinent (roche à l'intérieur, recul du bord). La
glace des parois raides hors de l'enveloppe est exclue. Sans découpage : plus grande zone de glace continue.
Surface de chaque date : cellules du corps où la date voit de la glace (classée glace, proba >= 0,5, ou
incertaine avec un changement significatif). Les points de calcul viennent de la date 1 : une glace
nouvelle hors de l'emprise de la date 1 n'est pas comptée.

Pour chaque paire : resultats/<d1>__<d2>/glace.png
  a) dh M3C2 sur le corps du glacier (échelle continue), contour des plaques exclues en gris ;
  b) seulement le changement significatif (|dh| > LoD95), le reste en gris ;
  c) histogramme du dh sur le glacier, avec médiane, moyenne et ± LoD95 médian.
Et pour toutes les paires : resultats/glace_synthese.png (dh, volume, surface) et resultats/glace_bilan.csv.

Usage (depuis ce dossier) :
    ..\\..\\.venv\\Scripts\\python.exe figures_glace.py
"""
import json
import sys
from pathlib import Path

import laspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
from scipy import ndimage          # noqa: E402

from calculer_m3c2 import ORIGINE, PAIRES, plan_paroi   # noqa: E402

ICI = Path(__file__).resolve().parent
RES = ICI / "resultats"
ECHELLE = 2.0     # m, bornes de la palette de couleurs (±)
FERMETURE = 3     # m, trous et échancrures refermés avant de chercher la zone continue
SEUIL_GLACE = 0.5
MARGE_DECOUPAGE = 3.0   # m, élargissement de l'enveloppe des découpages manuels
NUAGES_DIR = ICI.parent / "nuages_linceul"
# découpages manuels du glacier (même repère que le nuage complet de chaque date)
DECOUPAGES = {"lhd_2022": "linceul_glace_LHD_2022.las", "riegl_10_09_2023": "linceul_glace_10_09_2023.las",
              "drone_10_11_2024": "linceul glace 10-11-2024 non aligne.las",
              "riegl_04_2025": "linceul_glace_04_2025.las", "drone_11_10_2025": "linceul_glace_11_10_2025.las"}
NOMS = {"lhd_2022": "LiDAR HD 07/2022", "riegl_10_09_2023": "Riegl 09/2023",
        "riegl_04_2025": "Riegl 04/2025", "riegl_05_09_2026": "Riegl 09/2026",
        "drone_10_11_2024": "UAV 11/2024", "drone_11_10_2025": "UAV 10/2025", "16_06_2026": "UAV 06/2026"}


def corps_glacier(U, V, glace):
    """Masque (par point) de la plus grande zone de glace continue sur la grille de 1 m."""
    iu, iv = np.floor(U - U.min()).astype(int), np.floor(V - V.min()).astype(int)
    img = np.zeros((iu.max() + 1, iv.max() + 1), bool)
    img[iu[glace], iv[glace]] = True
    ferme = ndimage.binary_closing(img, np.ones((3, 3)), iterations=FERMETURE, border_value=0) | img
    lab, n = ndimage.label(ferme, np.ones((3, 3)))
    taille = np.bincount(lab.ravel()); taille[0] = 0
    return (lab[iu, iv] == taille.argmax()), iu, iv


def cle(U, V):
    """Identifiant de la cellule de 1 m (U, V) sur le plan du glacier."""
    return (np.floor(U).astype(np.int64) + 50_000) * 200_000 + (np.floor(V).astype(np.int64) + 50_000)


def masque_decoupage(R):
    """Cellules (clés) de l'enveloppe des découpages manuels du glacier, dans le repère R."""
    import sys
    sys.path.insert(0, str(ICI.parent / "alignement"))
    import aligner_sur_lhd as AL
    dispo = []
    for d, f in DECOUPAGES.items():
        cfg = AL.NUAGES.get(d)
        if cfg and (cfg["reference"] is None
                    or (AL.dossier_resultat(d, cfg["reference"]) / "matrice_locale.txt").exists()):
            dispo.append(d)
    cache = RES / "masque_decoupage.npz"
    if cache.exists():
        z = np.load(cache)
        if list(z["dates"]) == dispo:
            return z["cles"]
    c, u, v, _ = R
    cles = []
    for d in dispo:
        las = laspy.read(NUAGES_DIR / DECOUPAGES[d])
        xyz = np.c_[las.x, las.y, las.z][:: max(1, len(las.x) // 3_000_000)] - ORIGINE
        if d == "drone_10_11_2024":      # découpage dans le repère brut : pré-alignement d'abord
            M = np.loadtxt(NUAGES_DIR / "linceul_drone_10_11_2024_prealignement.txt")
            xyz = xyz @ M[:3, :3].T + M[:3, 3]
        cfg = AL.NUAGES[d]
        if cfg["reference"] is not None:
            xyz = AL.appliquer_matrice(np.loadtxt(AL.dossier_resultat(d, cfg["reference"]) / "matrice_locale.txt",
                                                  comments="#"), xyz)
        cles.append(np.unique(cle((xyz - c) @ u, (xyz - c) @ v)))
        print(f"  découpage {d} : {len(cles[-1]):,} m²", flush=True)
    k = np.unique(np.concatenate(cles))
    i, j = k // 200_000, k % 200_000
    i0, j0 = i.min() - 20, j.min() - 20
    img = np.zeros((i.max() - i0 + 21, j.max() - j0 + 21), bool)
    img[i - i0, j - j0] = True
    img = ndimage.binary_closing(img, np.ones((3, 3)), iterations=2)
    img = ndimage.binary_fill_holes(img)
    img = ndimage.binary_dilation(img, np.ones((3, 3)), iterations=int(round(MARGE_DECOUPAGE)))
    ii, jj = np.nonzero(img)
    k = (ii + i0) * 200_000 + (jj + j0)
    np.savez(cache, cles=k, dates=np.array(dispo))
    print(f"  enveloppe des découpages ({', '.join(dispo)}) : {len(k):,} m²", flush=True)
    return k


def repere_glacier():
    """Repère « de face » du glacier : plan moyen du corps du glacier (et non de toute la paroi).

    u horizontal le long du glacier (vers la droite pour un observateur face à la paroi nord), v dans la
    pente du glacier (vers le haut), n normale vers l'extérieur. Calculé une fois sur la première paire
    chronologique, puis gardé dans resultats/repere_glacier.json pour que toutes les figures se superposent.
    """
    f = RES / "repere_glacier.json"
    if f.exists():
        r = json.loads(f.read_text(encoding="utf-8"))
        return tuple(np.array(r[k]) for k in ("c", "u", "v", "n"))
    from calculer_m3c2 import CHRONO
    d1, d2 = CHRONO[0], CHRONO[1]
    las = laspy.read(RES / f"{d1}__{d2}" / f"m3c2_{d1}__{d2}.laz")
    xyz = np.c_[las.x, las.y, las.z] - ORIGINE
    ok = np.isfinite(np.asarray(las.distance_m3c2, float))
    c, u, v, _ = plan_paroi(xyz[ok])
    glace = ok & np.isin(np.asarray(las.classification), [1, 2])
    corps, _, _ = corps_glacier((xyz - c) @ u, (xyz - c) @ v, glace)
    R = plan_paroi(xyz[glace & corps])
    f.write_text(json.dumps({k: list(map(float, x)) for k, x in zip("cuvn", R)}, indent=1), encoding="utf-8")
    return R


def fond_relief(d1, d2, R):
    """Relief ombré de la paroi (points de calcul de la paire, cellules de 2 m) pour le fond des cartes."""
    from matplotlib.colors import LightSource
    las = laspy.read(RES / f"{d1}__{d2}" / f"m3c2_{d1}__{d2}.laz")
    xyz = np.c_[las.x, las.y, las.z] - ORIGINE
    c, u, v, n = R
    U, V, W = (xyz - c) @ u, (xyz - c) @ v, (xyz - c) @ n
    pas = 2.0
    i, j = np.floor((V - V.min()) / pas).astype(int), np.floor((U - U.min()) / pas).astype(int)
    som = np.zeros((i.max() + 1, j.max() + 1)); cpt = np.zeros_like(som)
    np.add.at(som, (i, j), W); np.add.at(cpt, (i, j), 1)
    img = np.where(cpt > 0, som / np.maximum(cpt, 1), np.nan)
    vide = np.isnan(img)
    if vide.any():   # bouche les trous pour l'ombrage, puis les remet en transparent
        _, idx = ndimage.distance_transform_edt(vide, return_indices=True)
        img = img[tuple(idx)]
    ombre = LightSource(azdeg=315, altdeg=35).hillshade(img, vert_exag=2, dx=pas, dy=pas)
    ombre = np.where(vide, np.nan, ombre)
    etendue = (U.min(), U.min() + pas * img.shape[1], V.min(), V.min() + pas * img.shape[0])
    return ombre, etendue


def habiller(a, R, fond=None, altitude=True):
    """Fond ombré, aspect 1:1, axes « de face » et altitude à droite."""
    if fond is not None:
        a.imshow(fond[0], extent=fond[1], origin="lower", cmap="gray", vmin=0, vmax=1, alpha=0.75,
                 zorder=0, interpolation="bilinear")
    a.set_aspect("equal")
    a.set_xlabel("along the glacier, horizontal (m)")
    a.grid(alpha=0.25)
    if altitude:
        c, _, v, _ = R
        z0, vz = ORIGINE[2] + c[2], v[2]
        sec = a.secondary_yaxis("right", functions=(lambda y: z0 + y * vz, lambda z: (z - z0) / vz))
        sec.set_ylabel("elevation (m)")


def lire(d1, d2, repere=None):
    las = laspy.read(RES / f"{d1}__{d2}" / f"m3c2_{d1}__{d2}.laz")
    xyz = np.c_[las.x, las.y, las.z] - ORIGINE
    dist = np.asarray(las.distance_m3c2, float)
    ok = np.isfinite(dist)
    c, u, v, _ = repere if repere is not None else repere_glacier()   # par défaut : vue de face du glacier
    U, V = (xyz - c) @ u, (xyz - c) @ v
    glace = ok & np.isin(np.asarray(las.classification), [1, 2])
    sig = np.asarray(las.significatif, bool)
    _, iu, iv = corps_glacier(U, V, glace)
    corps = np.isin(cle(U, V), masque_decoupage((c, u, v, None)))
    g = glace & corps
    surf = []
    for k in (1, 2):
        cl, pr = np.asarray(getattr(las, f"classe_{k}")), np.nan_to_num(np.asarray(getattr(las, f"proba_glace_{k}")))
        vue = corps & ((cl == 1) | (pr >= SEUIL_GLACE) | ((cl == 3) & sig))
        surf.append(float(len(np.unique(iu[vue] * 100_000 + iv[vue]))))
    bilan = json.loads((RES / f"{d1}__{d2}" / "bilan.json").read_text(encoding="utf-8"))
    dh = dist[g]
    gl = {"n": int(g.sum()), "dh_median_m": float(np.median(dh)), "dh_moyen_m": float(dh.mean()),
          "part_significative": float(sig[g].mean()), "volume_m3": float(dh.sum()),
          "surface_1_m2": surf[0], "surface_2_m2": surf[1], "lod95_median_m": bilan["lod95_median_m"],
          "nmad_roche_m": bilan["roche_sure_stable"]["nmad_m"],
          "glace_hors_decoupage_n": int((glace & ~corps).sum())}
    return U, V, g, glace & ~corps, dist, sig, gl


def figure_paire(d1, d2):
    R = repere_glacier()
    U, V, g, exclu, dist, sig, gl = lire(d1, d2, R)
    fond = fond_relief(d1, d2, R)
    u, v, dh, sg = U[g], V[g], dist[g], sig[g]
    fig = plt.figure(figsize=(22, 9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.8], wspace=0.35)
    a0 = fig.add_subplot(gs[0])
    a1 = fig.add_subplot(gs[1], sharex=a0, sharey=a0)
    a2 = fig.add_subplot(gs[2])
    kw = dict(cmap="RdBu", vmin=-ECHELLE, vmax=ECHELLE, s=0.8, rasterized=True)
    for a in (a0, a1):
        a.scatter(U[exclu], V[exclu], c="#f4f4f4", s=0.4, rasterized=True)
    sc = a0.scatter(u, v, c=dh, **kw)
    a0.set_title("dh sur le corps du glacier, vue de face\n(fond : relief de la paroi ; blanc : glace hors du découpage, exclue)", fontsize=10)
    a1.scatter(u[~sg], v[~sg], c="#9a9a9a", s=0.8, rasterized=True)
    a1.scatter(u[sg], v[sg], c=dh[sg], **kw)
    a1.set_title(f"Changement significatif ({sg.mean():.0%} du glacier)\ngris = sous le LoD95", fontsize=10)
    for a in (a0, a1):
        habiller(a, R, fond)
        a.set_xlim(u.min() - 40, u.max() + 40)
        a.set_ylim(v.min() - 40, v.max() + 40)
    a0.set_ylabel("dans la pente du glacier (m)")
    fig.colorbar(sc, ax=[a0, a1], label="dh M3C2 (m) : rouge = perte, bleu = gain",
                 shrink=0.75, extend="both", pad=0.08)

    bins = np.linspace(-4, 2, 121)
    a2.hist(dh, bins, color="#4fa3e0", alpha=0.85)
    a2.axvspan(-gl["lod95_median_m"], gl["lod95_median_m"], color="0.85", zorder=0, label="± LoD95 médian")
    a2.axvline(gl["dh_median_m"], color="k", lw=1.5, label=f"médiane {gl['dh_median_m']:+.2f} m")
    a2.axvline(gl["dh_moyen_m"], color="k", ls="--", lw=1.5, label=f"moyenne {gl['dh_moyen_m']:+.2f} m")
    a2.axvline(0, color="0.4", lw=0.8)
    a2.set_xlabel("dh M3C2 (m)")
    a2.set_ylabel("points de calcul (1 m)")
    a2.legend(loc="upper left", fontsize=9)
    s1, s2 = gl["surface_1_m2"], gl["surface_2_m2"]
    a2.text(0.02, 0.62, f"{gl['n']:,} points (1 m²)\nvolume {gl['volume_m3']:+,.0f} m³\n"
            f"surface {s1:,.0f} → {s2:,.0f} m² ({s2 - s1:+,.0f})", transform=a2.transAxes, fontsize=9,
            va="top", bbox=dict(fc="w", ec="0.7"))
    a2.set_title("Distribution du dh sur le glacier")
    fig.suptitle(f"Glacier du Linceul : {NOMS[d1]} → {NOMS[d2]}", fontsize=14)
    fig.savefig(RES / f"{d1}__{d2}" / "glace.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return {"date1": d1, "date2": d2, **gl}


def synthese(bilans):
    lab = [f"{NOMS[b['date1']]}\n→ {NOMS[b['date2']]}" for b in bilans]
    x = np.arange(len(bilans))
    fig, ax = plt.subplots(1, 3, figsize=(20, 6))
    med = [b["dh_median_m"] for b in bilans]
    moy = [b["dh_moyen_m"] for b in bilans]
    lod = [b["lod95_median_m"] for b in bilans]
    ax[0].bar(x - 0.2, med, 0.4, color="#4fa3e0", label="médiane")
    ax[0].bar(x + 0.2, moy, 0.4, color="#1f5f8b", label="moyenne")
    ax[0].errorbar(x - 0.2, med, yerr=lod, fmt="none", ecolor="k", capsize=4, label="± LoD95 médian")
    ax[0].set_ylabel("dh sur le glacier (m)")
    ax[0].set_title("Changement de hauteur de la surface")
    vol = [b["volume_m3"] / 1000 for b in bilans]
    ax[1].bar(x, vol, 0.6, color=["#c0392b" if v < 0 else "#2e86c1" for v in vol])
    ax[1].set_ylabel("volume (milliers de m³)")
    ax[1].set_title("Volume (corps du glacier)")
    s1 = [b["surface_1_m2"] / 1000 for b in bilans]
    s2 = [b["surface_2_m2"] / 1000 for b in bilans]
    ax[2].bar(x - 0.2, s1, 0.4, color="#9fd3ff", label="date 1")
    ax[2].bar(x + 0.2, s2, 0.4, color="#4fa3e0", label="date 2")
    ax[2].set_ylim(0.8 * min(s1 + s2), 1.05 * max(s1 + s2))
    ax[2].set_ylabel("surface (milliers de m², plan de la paroi)")
    ax[2].set_title("Surface du glacier (plan de la paroi)")
    for a in ax:
        a.set_xticks(x, lab, fontsize=8)
        a.axhline(0, color="0.4", lw=0.8)
        a.grid(axis="y", alpha=0.3)
    ax[0].legend(fontsize=9)
    ax[2].legend(fontsize=9)
    fig.suptitle("Glacier du Linceul (sans la glace des parois), M3C2 2022–2026 ; neige non distinguée de la glace", fontsize=13)
    fig.tight_layout()
    fig.savefig(RES / "glace_synthese.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    bilans = []
    paires = [tuple(sys.argv[1:3])] if len(sys.argv) >= 3 else PAIRES
    for d1, d2 in paires:
        bilans.append(figure_paire(d1, d2))
        print(f"{d1} -> {d2} : glace.png", flush=True)
    if len(bilans) > 1:
        synthese(bilans)
        import csv
        with open(RES / "glace_bilan.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(bilans[0]))
            w.writeheader()
            w.writerows(bilans)
        print("glace_synthese.png, glace_bilan.csv")
