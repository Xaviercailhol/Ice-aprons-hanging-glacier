"""Comparison of the recomputed results with the values of the paper and of the dataset.

Writes <out>/comparison_with_published.csv: one line per published number (Tables 2 and 3, runout zone), with the
published value, the recomputed one and their difference.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

# Table 2 of the paper (site, date1, date2): dh (m), volume (m3)
TABLE2 = {
    ("linceul_grandes_jorasses", "lhd_2022", "riegl_10_09_2023"): (-0.36, -27400),
    ("linceul_grandes_jorasses", "riegl_10_09_2023", "riegl_04_2025"): (0.19, 13900),
    ("linceul_grandes_jorasses", "riegl_04_2025", "drone_11_10_2025"): (-0.12, -9100),
    ("linceul_grandes_jorasses", "drone_11_10_2025", "16_06_2026"): (0.16, 11100),
    ("linceul_grandes_jorasses", "16_06_2026", "riegl_05_09_2026"): (-0.28, -17600),
    ("linceul_grandes_jorasses", "lhd_2022", "riegl_05_09_2026"): (-0.42, -31400),
    ("mallory_aiguille_du_midi", "lhd_2022", "drone_09_2024"): (-1.26, -92600),
    ("mallory_aiguille_du_midi", "drone_09_2024", "drone_04_2025"): (0.32, 21500),
    ("mallory_aiguille_du_midi", "drone_04_2025", "drone_08_2025"): (-0.67, -48500),
    ("mallory_aiguille_du_midi", "drone_08_2025", "lidar_09_2026"): (-0.88, -65100),
    ("mallory_aiguille_du_midi", "lhd_2022", "lidar_09_2026"): (-2.61, -195800),
    ("tour_ronde_north_face", "lhd_2022-07-16", "tls_2022-08-24"): (-0.46, -17888),
    ("tour_ronde_north_face", "tls_2022-08-24", "tls_2023-09-30"): (-0.50, -9533),
    ("tour_ronde_north_face", "tls_2023-09-30", "tls_2026-09-05"): (-2.05, -71027),
    ("tour_ronde_north_face", "tls_2022-08-24", "tls_2026-09-05"): (-2.10, -79933),
    ("triangle_du_tacul", "lhd_2022-07-17", "tls_2022-08-29"): (0.06, 80),
    ("triangle_du_tacul", "tls_2022-08-29", "tls_2023-09"): (-0.15, -594),
}
# Table 3: file, set, block (plan analyses) -> n_blocks, repeated share, rho(alpha, PISR)
TABLE3 = [
    ("Linceul, summers 2022-2023, 2025, 2026", "lliboutry_linceul_grandes_jorasses.csv", "etes", 10, (267, 0.07, -0.64)),
    ("Linceul, summers 2022-2023 and 2026", "lliboutry_linceul_grandes_jorasses.csv", "etes_sans_2025", 10, (268, 0.49, -0.81)),
    ("Mallory (glacier body), summers 2024 and 2025", "lliboutry_mallory_aiguille_du_midi_glacier_body.csv", "etes", 10, (409, 0.35, -0.33)),
    ("Tour Ronde (aprons), 2022-2023 and 2023-2026", "lliboutry_tour_ronde_north_face_tls.json", "ice", None, (635, 0.40, 0.07)),
    ("Triangle du Tacul (apron)", "lliboutry_triangle_du_tacul_tls.json", "ice", None, (132, 0.19, -0.51)),
]
RUNOUT = {"zone_area_m2": 9469, "dh_median_in_zone_m": -2.74, "dh_median_outside_m": -1.67,
          "zone_effect_m": -1.30, "zone_effect_edge_m": -0.82}


def compare(out: Path) -> list[dict]:
    out = Path(out)
    rows = []
    add = lambda what, pub, new: rows.append({"quantity": what, "published": pub, "recomputed": new,
                                             "difference": None if new is None else new - pub})
    f = out / "ice_budgets.csv"
    if f.exists():
        got = {(r["site"], r["date1"], r["date2"]): r for r in csv.DictReader(open(f, encoding="utf-8"))}
        for k, (dh, vol) in TABLE2.items():
            r = got.get(k)
            add(f"Table 2 {k[0]} {k[1]} -> {k[2]}: dh (m)", dh, round(float(r["dh_m"]), 2) if r else None)
            add(f"Table 2 {k[0]} {k[1]} -> {k[2]}: volume (m3)", vol, round(float(r["volume_m3"])) if r else None)
    for label, fname, name, block, (nb, share, rho) in TABLE3:
        f = out / fname
        if not f.exists():
            continue
        if fname.endswith(".csv"):
            r = next(r for r in csv.DictReader(open(f, encoding="utf-8")) if r["set"] == name and int(r["block_m"]) == block)
            got = (int(r["n_blocks"]), float(r["repeated_share"]), float(r["PISR_rho"]))
        else:
            r = json.load(open(f))[name]
            got = (r["n_blocks"], r["repeated_share"], r["spearman"]["PISR"][0])
        add(f"Table 3 {label}: blocks", nb, got[0])
        add(f"Table 3 {label}: repeated share", share, round(got[1], 2))
        add(f"Table 3 {label}: rho(alpha, PISR)", rho, round(got[2], 2))
    f = out / "tour_ronde_north_face" / "runout_ablation.json"
    if f.exists():
        r = json.load(open(f))["tls_2023-09-30__tls_2026-09-05"]
        got = {"zone_area_m2": r["zone_area_m2"], "dh_median_in_zone_m": round(r["dh_median_in_zone_m"], 2),
               "dh_median_outside_m": round(r["dh_median_outside_m"], 2),
               "zone_effect_m": round(r["block_regression"]["zone_effect_m"], 2),
               "zone_effect_edge_m": round(r["block_regression_edge"]["zone_effect_m"], 2)}
        for k, v in RUNOUT.items():
            add(f"Tour Ronde runout 2023-2026: {k}", v, got[k])
    with open(out / "comparison_with_published.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["quantity", "published", "recomputed", "difference"])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        d = r["difference"]
        tol = 50 + 0.005 * abs(r["published"]) if "volume" in r["quantity"] else 0.011   # paper: volumes rounded to 100 m3
        flag = "" if d is not None and abs(d) <= tol else "  <--"
        print(f"{r['quantity']:80s} {r['published']:>10} {str(r['recomputed']):>10}{flag}")
    return rows
