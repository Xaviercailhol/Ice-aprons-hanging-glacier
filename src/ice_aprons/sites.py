"""Sites, pairs of surveys and reading of the M3C2 core points of the Zenodo dataset.

Each M3C2 file (<data>/<site>/processed/m3c2/m3c2_<date1>__<date2>.laz) holds the core points of one pair of
surveys (one point every 1 m on the first survey), in Lambert-93 / IGN69, with the M3C2 distance along the
outward normal of the face (positive = the surface moved outward: accumulation, thickening), its 95 % level of
detection (LoD95) and the classes needed to keep the ice. The field names differ between sites (they come from
three processing chains, see docs/method.md); `read_pair` returns them under common names.

What is 'ice' at each site (the rule of the paper, Sect. 4.2):
* Linceul: classification in (1 ice, 2 uncertain with a significant change) inside the envelope of the hand-drawn
  cut-outs of the glacier (glacier_body = 1).
* Mallory: inside the glacier body (processed/glacier_body_mask_0.5m.tif), the same for all pairs.
* Tour Ronde: ice of the pair (Linceul rule inside the two hand-drawn aprons grown by 3 m), apron_id > 0.
* Triangle du Tacul: ice of the classifier (no hand-drawn outline yet).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import laspy
import numpy as np


@dataclass
class Pair:
    site: str
    d1: str
    d2: str
    label: str
    direct: bool = False          # direct comparison first -> last survey (closure check)

    @property
    def name(self) -> str:
        return f"{self.d1}__{self.d2}"


SITES = {
    "linceul_grandes_jorasses": dict(
        name="Linceul (Grandes Jorasses)", summary="mean", area="frame_cells", volume="sum",
        pairs=[Pair("linceul_grandes_jorasses", "lhd_2022", "riegl_10_09_2023", "07/2022 (LiDAR HD) - 09/2023 (TLS)"),
               Pair("linceul_grandes_jorasses", "riegl_10_09_2023", "riegl_04_2025", "09/2023 (TLS) - 04/2025 (TLS)"),
               Pair("linceul_grandes_jorasses", "riegl_04_2025", "drone_11_10_2025", "04/2025 (TLS) - 10/2025 (UAV)"),
               Pair("linceul_grandes_jorasses", "drone_11_10_2025", "16_06_2026", "10/2025 (UAV) - 06/2026 (UAV)"),
               Pair("linceul_grandes_jorasses", "16_06_2026", "riegl_05_09_2026", "06/2026 (UAV) - 09/2026 (TLS)"),
               Pair("linceul_grandes_jorasses", "lhd_2022", "riegl_05_09_2026", "07/2022 - 09/2026 (direct)", True),
               # other pairs of the dataset (not in Table 2)
               Pair("linceul_grandes_jorasses", "riegl_10_09_2023", "drone_10_11_2024", "09/2023 (TLS) - 11/2024 (UAV)"),
               Pair("linceul_grandes_jorasses", "drone_10_11_2024", "riegl_04_2025", "11/2024 (UAV) - 04/2025 (TLS)"),
               Pair("linceul_grandes_jorasses", "riegl_04_2025", "riegl_05_09_2026", "04/2025 (TLS) - 09/2026 (TLS)"),
               Pair("linceul_grandes_jorasses", "riegl_10_09_2023", "riegl_05_09_2026", "09/2023 (TLS) - 09/2026 (TLS)")]),
    "mallory_aiguille_du_midi": dict(
        name="Mallory (Aiguille du Midi)", summary="mean", area=None, volume="plan_cells",
        pairs=[Pair("mallory_aiguille_du_midi", "lhd_2022", "drone_09_2024", "07/2022 (LiDAR HD) - 09/2024 (UAV)"),
               Pair("mallory_aiguille_du_midi", "drone_09_2024", "drone_04_2025", "09/2024 - 04/2025 (UAV)"),
               Pair("mallory_aiguille_du_midi", "drone_04_2025", "drone_08_2025", "04/2025 - 08/2025 (UAV)"),
               Pair("mallory_aiguille_du_midi", "drone_08_2025", "lidar_09_2026", "08/2025 (UAV) - 09/2026 (TLS)"),
               Pair("mallory_aiguille_du_midi", "lhd_2022", "lidar_09_2026", "07/2022 - 09/2026 (direct)", True)]),
    "tour_ronde_north_face": dict(
        name="Tour Ronde", summary="median", area="points", volume="sum",
        pairs=[Pair("tour_ronde_north_face", "lhd_2022-07-16", "tls_2022-08-24", "07/2022 (LiDAR HD) - 08/2022 (TLS)"),
               Pair("tour_ronde_north_face", "tls_2022-08-24", "tls_2023-09-30", "08/2022 - 09/2023 (TLS)"),
               Pair("tour_ronde_north_face", "tls_2023-09-30", "tls_2026-09-05", "09/2023 - 09/2026 (TLS)"),
               Pair("tour_ronde_north_face", "tls_2022-08-24", "tls_2026-09-05", "08/2022 - 09/2026 (direct)", True)]),
    "triangle_du_tacul": dict(
        name="Triangle du Tacul", summary="median", area="points", volume="sum",
        pairs=[Pair("triangle_du_tacul", "lhd_2022-07-17", "tls_2022-08-29", "07/2022 (LiDAR HD) - 08/2022 (TLS)"),
               Pair("triangle_du_tacul", "tls_2022-08-29", "tls_2023-09", "08/2022 - 09/2023 (TLS)")]),
}

LINCEUL_ORIGIN = np.array([1009000.0, 6537000.0, 3000.0])   # local frame of the Linceul processing


def m3c2_path(data: Path, pair: Pair) -> Path:
    return Path(data) / pair.site / "processed" / "m3c2" / f"m3c2_{pair.name}.laz"


def read_pair(data: Path, pair: Pair) -> dict:
    """Core points of a pair with common field names:
    xyz (n x 3, Lambert-93), dh (M3C2 distance, m, NaN where undefined), lod95 (m), significant (bool),
    ice (bool, the ice of the paper at this site), and, when available: class1, class2 (1 ice, 2 sure rock,
    3 uncertain, 0 no voxel near), proba1, proba2 (ice probability), normal_z (|z component of the normal|),
    apron_id, scar_id, slope_deg, aspect_deg, sure_rock, changed_rock."""
    las = laspy.read(m3c2_path(data, pair))
    ex = set(las.point_format.extra_dimension_names)
    g = lambda k: np.asarray(las[k])
    out = {"xyz": np.c_[las.x, las.y, las.z]}
    dist = "distance_m3c2" if "distance_m3c2" in ex else "m3c2_distance"
    out["dh"] = g(dist).astype(float)
    out["lod95"] = g("lod95").astype(float)
    out["significant"] = g("significatif" if "significatif" in ex else "significant").astype(bool)
    ok = np.isfinite(out["dh"])
    if pair.site == "linceul_grandes_jorasses":
        out["classification"] = np.asarray(las.classification)
        out["class1"], out["class2"] = g("classe_1"), g("classe_2")
        out["proba1"], out["proba2"] = g("proba_glace_1"), g("proba_glace_2")
        out["glacier_body"] = g("glacier_body").astype(bool)
        out["ice"] = ok & np.isin(out["classification"], [1, 2]) & out["glacier_body"]
    elif pair.site == "mallory_aiguille_du_midi":
        out["class1"], out["class2"] = g("classe_1"), g("classe_2")
        out["normal_z"] = g("normale_z").astype(float)
        out["stable_rock"] = g("roche_stable").astype(bool)
        # glacier body (same outline for all pairs), not the wider hand-drawn outline (field glacier)
        import rasterio
        with rasterio.open(Path(data) / pair.site / "processed" / "glacier_body_mask_0.5m.tif") as r:
            body, t = r.read(1) == 1, r.transform
        c = np.floor((out["xyz"][:, 0] - t.c) / t.a).astype(int)
        w = np.floor((out["xyz"][:, 1] - t.f) / t.e).astype(int)
        inside = (c >= 0) & (w >= 0) & (c < body.shape[1]) & (w < body.shape[0])
        out["glacier_body"] = np.zeros(len(c), bool)
        out["glacier_body"][inside] = body[w[inside], c[inside]]
        out["ice"] = ok & out["glacier_body"]
        out["outline"] = ok & (g("glacier") == 1)      # dh grids of the decomposition, masked later on the body
    else:
        for k in ("class_date1", "class_date2", "scar_id", "slope_deg", "aspect_deg", "apron_id"):
            out[k] = g(k)
        out["class1"], out["class2"] = out.pop("class_date1"), out.pop("class_date2")
        out["sure_rock"], out["changed_rock"] = g("sure_rock").astype(bool), g("changed_rock").astype(bool)
        out["ice"] = ok & (g("ice") > 0)
        if pair.site == "tour_ronde_north_face":
            out["ice"] &= out["apron_id"] > 0
    return out


def find_pair(site: str, d1: str, d2: str) -> Pair:
    for p in SITES[site]["pairs"]:
        if (p.d1, p.d2) == (d1, d2):
            return p
    return Pair(site, d1, d2, f"{d1} - {d2}")
