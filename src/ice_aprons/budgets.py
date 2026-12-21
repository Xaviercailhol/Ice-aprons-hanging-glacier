"""Ice budget of each pair (Table 2 of the paper).

For the ice of the pair (see sites.read_pair):
* dh: mean (Linceul, Mallory) or median (Tour Ronde, Triangle du Tacul) of the M3C2 distances;
* LoD95: median level of detection of all the core points where M3C2 is defined;
* volume: sum of the M3C2 distances of the ice core points (one core point per m2 of surface), except at the
  Mallory, where the distances are averaged on 1 m cells in plan and divided by the cosine of the slope
  (|normal_z|, at least 0.2), i.e. the volume of a vertical column;
* ice area: number of ice core points (Tour Ronde, Triangle du Tacul) or, at the Linceul, 1 m cells of the mean plane
  of the glacier where each survey sees ice (columns area_date1_m2 and area_date2_m2).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .sites import LINCEUL_ORIGIN, SITES, read_pair


def nmad(x):
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def linceul_areas(d: dict, frame: dict) -> tuple[float, float]:
    """Ice area of each date on 1 m cells of the mean plane of the glacier body: cells of the envelope where the
    survey sees ice (class ice, ice probability >= 0.5, or uncertain with a significant change)."""
    xyz = d["xyz"] - LINCEUL_ORIGIN
    c, u, v = (np.array(frame[k]) for k in ("centre_local", "u", "v"))
    U, V = (xyz - c) @ u, (xyz - c) @ v
    iu, iv = np.floor(U - U.min()).astype(np.int64), np.floor(V - V.min()).astype(np.int64)
    out = []
    for cl, pr in ((d["class1"], d["proba1"]), (d["class2"], d["proba2"])):
        seen = d["glacier_body"] & ((cl == 1) | (np.nan_to_num(pr) >= 0.5) | ((cl == 3) & d["significant"]))
        out.append(float(len(np.unique(iu[seen] * 100_000 + iv[seen]))))
    return out[0], out[1]


def column_volume(xyz, dh, nz, cell=1.0):
    """Mallory: volume of vertical columns on cells of `cell` m in plan (dh along the normal / cos slope)."""
    k = np.floor(xyz[:, 0] / cell).astype(np.int64) * 10_000_000 + np.floor(xyz[:, 1] / cell).astype(np.int64)
    _, inv, n = np.unique(k, return_inverse=True, return_counts=True)
    mean_dh = np.bincount(inv, dh) / n
    cos = np.clip(np.bincount(inv, nz) / n, 0.2, 1.0)
    return float(np.sum(mean_dh / cos) * cell * cell)


def budget(data: Path, site: str, pair) -> dict:
    s = SITES[site]
    d = read_pair(data, pair)
    ok, ice = np.isfinite(d["dh"]), d["ice"]
    dh = d["dh"][ice]
    row = {"site": site, "date1": pair.d1, "date2": pair.d2, "period": pair.label, "direct": pair.direct,
           "n_ice_points": int(ice.sum()), "dh_mean_m": float(dh.mean()), "dh_median_m": float(np.median(dh)),
           "dh_m": float(dh.mean() if s["summary"] == "mean" else np.median(dh)),
           "lod95_median_m": float(np.median(d["lod95"][ok])),
           "significant_share": float(d["significant"][ice].mean())}
    if s["volume"] == "plan_cells":
        row["volume_m3"] = column_volume(d["xyz"][ice], dh, d["normal_z"][ice])
    else:
        row["volume_m3"] = float(dh.sum())
    if s["area"] == "points":
        row["ice_area_m2"] = float(ice.sum())
    elif s["area"] == "frame_cells":
        frame = json.load(open(Path(data) / site / "processed" / "m3c2" / "glacier_frame.json"))
        row["area_date1_m2"], row["area_date2_m2"] = linceul_areas(d, frame)
    if site == "tour_ronde_north_face":
        for k, name in ((1, "lower"), (2, "upper")):
            m = ice & (d["apron_id"] == k)
            row[f"volume_{name}_apron_m3"] = float(d["dh"][m].sum())
            row[f"dh_median_{name}_apron_m"] = float(np.median(d["dh"][m]))
    return row


def all_budgets(data: Path, out: Path, sites=None) -> list[dict]:
    rows = []
    for site in sites or SITES:
        if not (Path(data) / site).exists():
            print(f"{site}: not in {data}, skipped")
            continue
        for pair in SITES[site]["pairs"]:
            r = budget(data, site, pair)
            rows.append(r)
            print(f"{SITES[site]['name']:28s} {pair.label:38s} dh {r['dh_m']:+.2f} m  LoD95 {r['lod95_median_m']:.2f} m  "
                  f"volume {r['volume_m3']:+10,.0f} m3".replace(",", " "), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "ice_budgets.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return rows
