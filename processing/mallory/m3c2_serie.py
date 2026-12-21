"""Série 2022 → 2024 → 2025 → 2026 sur le Mallory seul, fins d'été : LiDAR HD 07/2022, drone 18/09/2024, drone
18/08/2025, lidar 03/09/2026. M3C2 de m3c2.py (mêmes paramètres, même contour), deux calages :
  « utilisateur » : calages manuels des .bin de cloudcompare/Mallory/nuages_traites (matrices lues dans
                    l'historique des transformations, vérifiées à 6-8 cm près, voir caler.matrice_manuelle),
                    appliquées aux nuages bruts ; pour 2026, pas de calage utilisateur exploitable (pré-alignement
                    décalé de dizaines de mètres) : calage de la chaîne ;
  « chaine »      : calages de caler.py (et calage grossier + ICP pour 2026).
Usage : python m3c2_serie.py
Sorties : resultats/m3c2_serie/<calage>/<d1>__<d2>/, resultats/m3c2_serie/serie.csv, figures/mallory_serie_2022_2026.png
"""
import csv

import numpy as np

import m3c2 as MM
from caler import matrice_manuelle
from commun import FIG, RES

SERIE = ["lhd_2022", "drone_09_2024", "drone_08_2025", "lidar_09_2026"]
ANNEE = {"lhd_2022": 2022.55, "drone_09_2024": 2024.71, "drone_08_2025": 2025.63, "lidar_09_2026": 2026.67}
PAIRES = [(SERIE[i], SERIE[i + 1]) for i in range(3)] + [("lhd_2022", d) for d in SERIE[2:]]
matrice_chaine = MM.matrice


def matrice_utilisateur(date, mode=None):
    if date in ("lhd_2022", "lidar_09_2026"):
        return matrice_chaine(date)
    G, _ = matrice_manuelle(date)
    return G


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lignes = []
    for cal, fm in (("chaine", matrice_chaine), ("utilisateur", matrice_utilisateur)):
        MM.matrice = fm
        MM.SORTIE = RES / "m3c2_serie" / cal
        MM.SORTIE.mkdir(parents=True, exist_ok=True)
        for d1, d2 in PAIRES:
            f = MM.SORTIE / f"{d1}__{d2}" / "bilan.json"
            if f.exists():
                import json
                b = json.loads(f.read_text(encoding="utf-8"))
            else:
                b = MM.comparer(d1, d2)
            g = b["glacier"]
            lignes.append({"calage": cal, "date1": d1, "date2": d2, "duree_ans": ANNEE[d2] - ANNEE[d1],
                           "dh_moyen_m": g["dh_moyen_m"], "dh_median_m": g["dh_median_m"],
                           "dh_par_an_m": g["dh_moyen_m"] / (ANNEE[d2] - ANNEE[d1]), "volume_m3": g["volume_m3"],
                           "part_significative": g["part_significative"], "roche_mediane_m": b["roche_stable"]["mediane_m"],
                           "roche_nmad_m": b["roche_stable"]["nmad_m"], "lod95_m": b["lod95_median_m"]})
    with open(RES / "m3c2_serie" / "serie.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(lignes[0]))
        w.writeheader(); w.writerows(lignes)
    for l in lignes:
        print(f"{l['calage']:11s} {l['date1']:>14s} -> {l['date2']:14s} : dh {l['dh_moyen_m']:+.2f} m (médian {l['dh_median_m']:+.2f}), "
              f"{l['dh_par_an_m']:+.2f} m/an, {l['volume_m3']:+,.0f} m³, roche {l['roche_mediane_m']*100:+.0f} / {l['roche_nmad_m']*100:.0f} cm")
    fig, ax = plt.subplots(figsize=(8, 5))
    for cal, c in (("chaine", "C0"), ("utilisateur", "C3")):
        succ = [l for l in lignes if l["calage"] == cal and SERIE.index(l["date2"]) == SERIE.index(l["date1"]) + 1]
        cum = np.r_[0, np.cumsum([l["dh_moyen_m"] for l in succ])]
        ax.plot([ANNEE[d] for d in SERIE], cum, "-o", color=c, label=f"calage {cal}, périodes successives cumulées")
        directs = [l for l in lignes if l["calage"] == cal and l["date1"] == "lhd_2022"]
        ax.plot([ANNEE[l["date2"]] for l in directs], [l["dh_moyen_m"] for l in directs], "s", mfc="none", color=c, ms=9,
                label=f"calage {cal}, M3C2 direct depuis 2022")
    ax.set_xticks([2022, 2023, 2024, 2025, 2026, 2027])
    ax.set_ylabel("dh moyen cumulé depuis 07/2022 (m)"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title("Mallory, fins d'été 2022-2026")
    fig.tight_layout(); fig.savefig(FIG / "mallory_serie_2022_2026.png", dpi=110)
