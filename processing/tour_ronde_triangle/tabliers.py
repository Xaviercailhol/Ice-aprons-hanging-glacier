"""Tabliers de glace délimités à la main (emprise 2022, polygones en Lambert 93) et règle du Linceul.

Usage : tabliers.py <dossier epaisseurs> <emprise.gpkg> [marge_m]
Écrit <paire>/tabliers.npz pour chaque paire, et <dossier epaisseurs>/tabliers_bilan.json.

Règle (comme ../../../linceul_propre/01_surface_m3c2/m3c2_auto/figures_glace.py) :
 - corps du tablier : points dont la position en plan tombe dans un polygone élargi de MARGE m (3 m) ;
 - dans le corps, classe finale :
     glace         : classée glace (classe 1) à l'une des deux dates ;
     glace (chgt)  : incertaine (classe 3 ou inconnue), avec un changement significatif ;
     roche         : roche sûre ou incertaine, sans changement significatif ;
     roche changée : roche sûre aux deux dates avec un changement significatif (neige résiduelle, débris,
                     éboulement) : exclue du bilan de glace et comptée à part ;
 - surface de glace de chaque date : cellules de 1 m, sur le plan moyen de chaque tablier, où la date voit
   de la glace (classe 1, ou incertaine avec un changement significatif). Les points de calcul viennent de la
   date 1 : une glace nouvelle hors de l'emprise de la date 1 n'est pas comptée.
"""
import sys, json
from pathlib import Path
import numpy as np
import geopandas as gpd
from shapely import contains_xy

MARGE = 3.0


def charger(paire):
    """points.npz d'une paire ; si tabliers.npz existe, la glace devient celle des tabliers (règle du Linceul)
    et les champs tablier, corps et roche_changee sont ajoutés."""
    paire = Path(paire); d = dict(np.load(paire / "points.npz"))
    f = paire / "tabliers.npz"
    if f.exists():
        t = np.load(f); d["glace_classif"] = d["glace"]
        d.update(glace=t["glace"], tablier=t["tablier"], corps=t["corps"], roche_changee=t["roche_changee"])
    return d


def plan(xyz):
    c = xyz.mean(0); _, vec = np.linalg.eigh(np.cov((xyz - c).T))
    n = vec[:, 0] * np.sign(vec[1, 0] + 1e-9); u = np.cross([0, 0, 1.0], n); u /= np.linalg.norm(u); v = np.cross(n, u)
    return c, u, v


def surface(xyz, R):
    c, u, v = R
    return float(len(np.unique(np.floor(np.c_[(xyz - c) @ u, (xyz - c) @ v]).astype(np.int64), axis=0)))


def classer(d, polys):
    xyz = d["xyz"]; ok = np.isfinite(d["dist"]); sig = d["signif"].astype(bool) & ok
    tab = np.zeros(len(xyz), np.int8)
    for i, p in enumerate(polys, 1):
        tab[(tab == 0) & contains_xy(p, xyz[:, 0], xyz[:, 1])] = i
    corps = ok & (tab > 0)
    k1, k2 = d["k1"], d["k2"]
    gl_cl = (k1 == 1) | (k2 == 1)
    roche_sure = (k1 == 2) & ((k2 == 2) | (k2 == 0))
    incertain = ~gl_cl & ~roche_sure
    glace = corps & (gl_cl | (incertain & sig))
    roche_ch = corps & roche_sure & sig
    vue1 = corps & ((k1 == 1) | ((k1 != 2) & sig & ~roche_sure))
    vue2 = corps & ((k2 == 1) | ((k2 != 2) & sig & ~roche_sure))
    return tab, corps, glace, roche_ch, vue1, vue2


if __name__ == "__main__":
    dos, fgp = Path(sys.argv[1]), sys.argv[2]
    marge = float(sys.argv[3]) if len(sys.argv) > 3 else MARGE
    G = gpd.read_file(fgp).to_crs(2154)
    G = G.assign(nom=[("tablier inférieur" if a == G.area.max() else "tablier supérieur") if len(G) == 2 else f"tablier {i + 1}"
                      for i, a in enumerate(G.area)])
    polys = [g.buffer(marge) for g in G.geometry]
    paires = sorted(p for p in dos.iterdir() if p.is_dir() and (p / "points.npz").exists())
    # repère de chaque tablier : plan moyen des points du corps (première paire TLS)
    d0 = np.load(paires[min(1, len(paires) - 1)] / "points.npz")
    tab0, corps0, *_ = classer(d0, polys)
    R = [plan(d0["xyz"][corps0 & (tab0 == i)]) for i in range(1, len(polys) + 1)]
    out = {"emprise": fgp, "marge_m": marge,
           "tabliers": [{"nom": n, "surface_plan_2022_m2": float(a)} for n, a in zip(G["nom"], G.area)], "paires": {}}
    for p in paires:
        d = np.load(p / "points.npz")
        tab, corps, glace, roche_ch, vue1, vue2 = classer(d, polys)
        np.savez_compressed(p / "tabliers.npz", tablier=tab, corps=corps, glace=glace, roche_changee=roche_ch)
        b = {}
        for i, nom in enumerate(G["nom"], 1):
            m = glace & (tab == i); rc = roche_ch & (tab == i); dist = d["dist"]
            b[nom] = {"surface_glace_date1_m2": surface(d["xyz"][vue1 & (tab == i)], R[i - 1]),
                      "surface_glace_date2_m2": surface(d["xyz"][vue2 & (tab == i)], R[i - 1]),
                      "surface_bilan_m2": float(m.sum()),
                      "dh_mediane_m": float(np.median(dist[m])) if m.any() else None,
                      "dh_moyenne_m": float(dist[m].mean()) if m.any() else None,
                      "part_significative": float(d["signif"][m].mean()) if m.any() else None,
                      "volume_m3": float(dist[m].sum()),
                      "roche_changee": {"surface_m2": float(rc.sum()), "volume_m3": float(dist[rc].sum()),
                                        "dh_mediane_m": float(np.median(dist[rc])) if rc.any() else None},
                      "points_corps": int((corps & (tab == i)).sum())}
        m = glace
        b["total"] = {"surface_bilan_m2": float(m.sum()), "dh_mediane_m": float(np.median(d["dist"][m])),
                      "dh_moyenne_m": float(d["dist"][m].mean()), "volume_m3": float(d["dist"][m].sum()),
                      "part_significative": float(d["signif"][m].mean())}
        out["paires"][p.name] = b
        print(p.name)
        for nom, v in b.items():
            if nom == "total":
                print(f"   total : {v['surface_bilan_m2']:.0f} m², dh méd. {v['dh_mediane_m']:+.2f} m, vol. {v['volume_m3']:+.0f} m³")
            else:
                print(f"   {nom} : surf. {v['surface_glace_date1_m2']:.0f} -> {v['surface_glace_date2_m2']:.0f} m² ; bilan "
                      f"{v['surface_bilan_m2']:.0f} m², dh méd. {v['dh_mediane_m']:+.2f} m, vol. {v['volume_m3']:+.0f} m³ ; "
                      f"roche changée {v['roche_changee']['surface_m2']:.0f} m² ({v['roche_changee']['volume_m3']:+.0f} m³)")
    json.dump(out, open(dos / "tabliers_bilan.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
