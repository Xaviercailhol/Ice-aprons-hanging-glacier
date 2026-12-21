"""Pertes d'épaisseur des tabliers de glace et écroulements rocheux entre dates successives (M3C2).
Même paramétrage que le Linceul (01_surface_m3c2/m3c2_auto/calculer_m3c2.py) : points de calcul à 1 m,
normales à 6 m orientées vers le haut (+Z, vers l'extérieur de la paroi), cylindre de 2 m, profondeur 15 m.
LoD95 = 1,96 (sqrt(s1²/n1 + s2²/n2) + reg), reg = NMAD du M3C2 sur la roche sûre et non changée.
usage : epaisseurs.py <dossier site> <date1>=<classe.laz> <date2>=<classe.laz> ...
"""
import os as _os  # roots of the input data: set them with environment variables or edit here
THESIS_ROOT = _os.environ.get("THESIS_ROOT", "path/to/thesis_folder")
WORK_DIR = _os.environ.get("WORK_DIR", "path/to/intermediate_files")
import json, os, subprocess, sys, time
from pathlib import Path
import laspy, numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage

CCR = Path(THESIS_ROOT + r"\travail_en_cours\cloudcompare\CloudCompy312")
HELPER = Path(THESIS_ROOT + r"\linceul_propre\01_surface_m3c2\m3c2_auto\m3c2_cloudcompy.py")
PAS_COEUR, NORMALE, PROJECTION, PROFONDEUR = 1.0, 6.0, 2.0, 15.0
SEUIL_ECROUL = 0.5          # m, perte minimale (en plus de la LoD95) pour un écroulement
SURF_MIN_ECROUL = 4.0       # m², surface minimale d'une niche
PROF_NOYAU = 3.0            # m, perte minimale du noyau d'une niche d'écroulement
site = Path(sys.argv[1]); site.mkdir(exist_ok=True)
dates = [a.split('=') for a in sys.argv[2:]]


def lire(f):
    l = laspy.read(f); return np.c_[l.x, l.y, l.z], np.asarray(l.classification), np.asarray(l.proba_glace)


def ecrire(xyz, f):
    h = laspy.LasHeader(point_format=0, version="1.2"); h.offsets = [0, 0, 0]; h.scales = [1e-4] * 3
    l = laspy.LasData(h); l.x, l.y, l.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]; l.write(f)


def voxel(xyz, pas):
    ijk = np.floor((xyz - xyz.min(0)) / pas).astype(np.int64)
    _, idx = np.unique(np.ravel_multi_index(ijk.T, ijk.max(0) + 1), return_index=True); return np.sort(idx)


def nmad(x): x = x[np.isfinite(x)]; return 1.4826 * np.median(np.abs(x - np.median(x)))


def m3c2(x1, x2, coeur, d, O):
    for nom, a in (("nuage1", x1), ("nuage2", x2), ("coeur", coeur)): ecrire(a - O, d / f"{nom}.las")
    p = {"nuage1": str(d / "nuage1.las"), "nuage2": str(d / "nuage2.las"), "coeur": str(d / "coeur.las"),
         "fichier_param": str(d / "m3c2_parametres.txt"), "sortie": str(d / "m3c2_brut.npz"),
         "parametres": {"NormalScale": NORMALE, "NormalMode": 0, "NormalUseCorePoints": False, "NormalPreferedOri": 4,
                        "SearchScale": PROJECTION, "SearchDepth": PROFONDEUR, "SubsampleEnabled": False,
                        "RegistrationErrorEnabled": False, "UseMedian": False, "UseMinPoints4Stat": True,
                        "MinPoints4Stat": 5, "UseOriginalCloud": False, "ExportStdDevInfo": True,
                        "PositiveSearchOnly": False}}
    (d / "m3c2_entree.json").write_text(json.dumps(p, indent=1), encoding="utf-8")
    env = dict(os.environ); cc = CCR / "CloudCompare"
    env["PYTHONPATH"] = str(cc); env["PATH"] = f"{cc};{cc / 'plugins'};{env['PATH']}"
    r = subprocess.run([str(CCR / "cloudcompy_env" / "Scripts" / "python.exe"), str(HELPER), str(d / "m3c2_entree.json")],
                       env=env, capture_output=True, text=True)
    if r.returncode != 0: raise RuntimeError(r.stdout + r.stderr)
    for nom in ("nuage1", "nuage2", "coeur"): (d / f"{nom}.las").unlink()
    return dict(np.load(d / "m3c2_brut.npz"))


data = {n: lire(f) for n, f in dates}
O = np.floor(data[dates[0][0]][0].mean(0))
bilans = []
for (n1, _), (n2, _) in zip(dates[:-1], dates[1:]):
    t0 = time.time(); d = site / f"{n1}__{n2}"; d.mkdir(exist_ok=True)
    (x1, c1, p1), (x2, c2, p2) = data[n1], data[n2]
    coeur = x1[voxel(x1, PAS_COEUR)]
    r = m3c2(x1, x2, coeur, d, O)
    xyz = r["xyz"].astype(float) + O; dist = r["M3C2_distance"].astype(float)
    s1, s2 = r["STD_cloud1"].astype(float), r["STD_cloud2"].astype(float)
    n1p, n2p = r["Npoints_cloud1"].astype(float), r["Npoints_cloud2"].astype(float)
    # classes des deux dates au point de calcul (voxel le plus proche, à moins de 0,5 m)
    def cl(x, c, p):
        dd, i = cKDTree(x).query(xyz, distance_upper_bound=0.5); ok = np.isfinite(dd)
        cc_ = np.zeros(len(xyz), np.uint8); pp = np.full(len(xyz), np.nan); cc_[ok] = c[i[ok]]; pp[ok] = p[i[ok]]; return cc_, pp
    # normale locale (ACP sur 3 m) : pente et orientation de la paroi au point de calcul
    tq = cKDTree(xyz); nb = tq.query(xyz, k=30)[1]; Q = xyz[nb] - xyz[nb].mean(1, keepdims=True)
    w, v = np.linalg.eigh(np.einsum('nki,nkj->nij', Q, Q)); nrm = v[:, :, 0]; nrm[nrm[:, 2] < 0] *= -1
    k1, q1 = cl(x1, c1, p1); k2, q2 = cl(x2, c2, p2)
    # date 2 : si la surface a bougé de plus de 0,5 m, classe lue au point projeté le long de la normale
    proj = np.isfinite(dist) & (k2 == 0)
    if proj.any():
        dd, i = cKDTree(x2).query(xyz[proj] + dist[proj, None] * nrm[proj], distance_upper_bound=1.0); okp = np.isfinite(dd)
        ii = np.where(proj)[0][okp]; k2[ii] = c2[i[okp]]; q2[ii] = p2[i[okp]]
    pente = np.degrees(np.arccos(np.clip(nrm[:, 2], -1, 1))); expo = np.degrees(np.arctan2(nrm[:, 0], nrm[:, 1])) % 360
    roche_sure = (k1 == 2) & ((k2 == 2) | (k2 == 0))
    reg = nmad(dist[roche_sure & (np.abs(dist) < 1.0)])
    lod = 1.96 * (np.sqrt(s1 ** 2 / np.maximum(n1p, 1) + s2 ** 2 / np.maximum(n2p, 1)) + reg)
    # emprise commune en vue de face (plan X-Z, faces orientées au nord), érodée de 3 m (effets de bord du M3C2)
    def emprise(x):
        i = np.floor(x[:, 0] - O[0]).astype(int) + 2000; j = np.floor(x[:, 2] - O[2]).astype(int) + 2000
        g = np.zeros((4000, 4000), bool); g[i, j] = True
        return ndimage.binary_erosion(ndimage.binary_closing(g, iterations=2), iterations=3)
    i_c = np.floor(xyz[:, 0] - O[0]).astype(int) + 2000; j_c = np.floor(xyz[:, 2] - O[2]).astype(int) + 2000
    dedans = np.ones(len(xyz), bool)
    for x_ in (x1, x2):
        e = emprise(x_); ii = np.clip(i_c, 0, e.shape[0] - 1); jj = np.clip(j_c, 0, e.shape[1] - 1); dedans &= e[ii, jj]
    dist[~dedans] = np.nan
    ok = np.isfinite(dist); signif = ok & (np.abs(dist) > lod)
    glace = ok & ((k1 == 1) | (k2 == 1))
    # écroulements : roche (sûre ou incertaine, non glace) avec perte significative > SEUIL_ECROUL ;
    # regroupés en niches (composantes connexes à 1,5 m)
    perte = ok & ~glace & (k1 >= 2) & (k2 >= 2) & (pente > 50) & signif & (dist < -SEUIL_ECROUL)
    # noyau : perte > PROF_NOYAU m (au-delà des pertes de glace ou de neige de la période), élargi de 2 m
    # aux pertes significatives voisines ; le reste (abaissement large et peu profond) est compté à part
    abaiss = perte.copy()
    noyau = perte & (dist < -PROF_NOYAU)
    if noyau.any():
        pres = cKDTree(xyz[noyau]).query(xyz, distance_upper_bound=2.0)[0]
        perte = perte & np.isfinite(pres)
    else:
        perte = noyau
    abaiss &= ~perte
    lab = np.zeros(len(xyz), int); niches = []
    if perte.any():
        idx = np.where(perte)[0]; t = cKDTree(xyz[idx]); paires = t.query_pairs(1.5, output_type='ndarray')
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        g = coo_matrix((np.ones(len(paires)), (paires[:, 0], paires[:, 1])), shape=(len(idx), len(idx)))
        nc, cc_ = connected_components(g, directed=False)
        for k in range(nc):
            m = idx[cc_ == k]
            if len(m) * PAS_COEUR ** 2 < SURF_MIN_ECROUL: continue
            lab[m] = len(niches) + 1
            zg = xyz[glace, 2]
            niches.append({"id": len(niches) + 1, "surface_m2": float(len(m) * PAS_COEUR ** 2),
                           "volume_m3": float(np.sum(dist[m]) * PAS_COEUR ** 2), "perte_max_m": float(dist[m].min()),
                           "perte_moy_m": float(dist[m].mean()), "x": float(xyz[m, 0].mean()), "y": float(xyz[m, 1].mean()),
                           "z": float(xyz[m, 2].mean()), "z_min": float(xyz[m, 2].min()), "z_max": float(xyz[m, 2].max())})
    niches.sort(key=lambda v: v["volume_m3"])
    b = {"paire": f"{n1}__{n2}", "reg_m": float(reg), "lod95_mediane_m": float(np.nanmedian(lod[ok])),
         "n_points": int(ok.sum()),
         "glace": {"surface_m2": float(glace.sum() * PAS_COEUR ** 2), "dh_mediane_m": float(np.median(dist[glace])),
                   "dh_moyenne_m": float(np.mean(dist[glace])), "part_significative": float(signif[glace].mean()),
                   "part_perte_signif": float((signif & (dist < 0))[glace].mean()),
                   "volume_m3": float(np.sum(dist[glace]) * PAS_COEUR ** 2),
                   "volume_signif_m3": float(np.sum(np.where(signif, dist, 0)[glace]) * PAS_COEUR ** 2)},
         "roche_sure": {"dh_mediane_m": float(np.median(dist[roche_sure & ok])), "nmad_m": float(nmad(dist[roche_sure & ok]))},
         "abaissement_hors_glace": {"surface_m2": float(abaiss.sum() * PAS_COEUR ** 2),
                                    "volume_m3": float(np.sum(dist[abaiss]) * PAS_COEUR ** 2),
                                    "dh_mediane_m": float(np.median(dist[abaiss])) if abaiss.any() else 0.0},
         "ecroulements": {"n": len(niches), "volume_total_m3": float(sum(v["volume_m3"] for v in niches)),
                          "surface_totale_m2": float(sum(v["surface_m2"] for v in niches)), "niches": niches[:15]}}
    bilans.append(b)
    np.savez_compressed(d / "points.npz", xyz=xyz, dist=dist, lod=lod, signif=signif, glace=glace, roche_sure=roche_sure,
                        k1=k1, k2=k2, niche=lab, pente=pente, expo=expo, abaiss=abaiss)
    (d / "bilan.json").write_text(json.dumps(b, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{n1} -> {n2} ({time.time()-t0:.0f} s) : reg {reg:.2f} m, LoD95 méd. {b['lod95_mediane_m']:.2f} m ; "
          f"glace {b['glace']['surface_m2']:.0f} m², dh méd. {b['glace']['dh_mediane_m']:+.2f} moy. {b['glace']['dh_moyenne_m']:+.2f} m, "
          f"vol. {b['glace']['volume_m3']:+.0f} m³ ; écroulements {len(niches)}, {b['ecroulements']['volume_total_m3']:+.0f} m³"
          + (f" (plus gros {niches[0]['volume_m3']:+.0f} m³ à {niches[0]['z']:.0f} m)" if niches else ""), flush=True)
(site / "bilans.json").write_text(json.dumps(bilans, indent=1, ensure_ascii=False), encoding="utf-8")
