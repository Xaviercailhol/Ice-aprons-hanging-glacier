# Ice-aprons-hanging-glacier

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25484833.svg)](https://doi.org/10.5281/zenodo.25484833)

Code of the data paper

> Cailhol, X., Uhlmann, D., Chalé-Briand, A., Courtial-Manent, L. and Ravanel, L.: Surface elevation changes of ice
> aprons and hanging glaciers in the Mont Blanc massif from repeated terrestrial LiDAR, UAV photogrammetry and the
> national airborne LiDAR (2022–2026), Earth System Science Data, submitted.

and of its dataset on Zenodo: **[doi:10.5281/zenodo.25482120](https://doi.org/10.5281/zenodo.25482120)**.

Five sites of the Mont Blanc massif: the Linceul (ice apron of the Grandes Jorasses), the Mallory (hanging glacier of
the Aiguille du Midi), the ice aprons of the Tour Ronde north face and of the Triangle du Tacul, and the serac falls of
the east face of the Mont Blanc du Tacul. Each survey (IGN LiDAR HD of July 2022, terrestrial laser scans, UAV
photogrammetry) was registered on the LiDAR HD using the stable rock only, and the surface changes between surveys
were measured with M3C2 along the normal of the face.

This repository recomputes every number of the paper from the dataset: the ice budget of each pair (Table 2), the
correlations of the surface change with the potential incoming solar radiation (PISR), slope and aspect, the Lliboutry
decomposition of what repeats from one period to the next (Table 3), and, at the Tour Ronde, the runout of the
rockfall debris and the ablation of the ice aprons in the runout zone.

## Contents

```
src/ice_aprons/
    sites.py          sites, pairs of surveys, reading of the M3C2 core points and the ice rule of each site
    budgets.py        ice budget of each pair (dh, LoD95, volume, ice area)
    topo.py           PISR, slope, aspect, plan blocks, 1 m dh grids
    correlations.py   dh - PISR / slope / aspect correlations at three scales; summer controls of the Linceul
    lliboutry.py      Lliboutry variance model on plan blocks (Linceul, Mallory) or front-view blocks (Tour Ronde, Triangle)
    runout.py         Tour Ronde: debris runout (multiple flow + energy line) and ablation in the runout zone
    report.py         comparison with the published values
    __main__.py       command line
config/tacul_seracs.toml   serac falls of the Mont Blanc du Tacul, computed with the rockfall code (see below)
processing/        registration, classification, M3C2 and PISR scripts (CloudComPy), as run for the paper
docs/method.md     the method and the parameters, step by step
tests/             quick tests on synthetic data
```

## Installation

Python 3.11 or later:

```bash
git clone https://github.com/Xaviercailhol/Ice-aprons-hanging-glacier.git
cd Ice-aprons-hanging-glacier
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[test]"
pytest                                                 # 5 tests, a few seconds
```

or `conda env create -f environment.yml && conda activate ice-aprons && pip install -e .`

Tested on Windows 11 with Python 3.12 (NumPy, SciPy, laspy, rasterio, Matplotlib, Numba).

## Data

Download the archives of the dataset from Zenodo and unzip them in one folder, so that each site has its own folder:

```
data/
    linceul_grandes_jorasses/  mallory_aiguille_du_midi/  tour_ronde_north_face/
    triangle_du_tacul/  mont_blanc_du_tacul_east_face_seracs/
```

The analyses use only `<site>/processed/` (M3C2 core points, PISR and DEM rasters, outlines); the raw clouds
are needed only by `processing/`. The drone images are not in the dataset (size).

## Use

```bash
ice-aprons all --data data --out results          # about 1 minute
# or step by step:
ice-aprons budgets --data data --out results       # Table 2 -> results/ice_budgets.csv
ice-aprons correlations --data data --out results  # results/correlations_*.csv
ice-aprons lliboutry --data data --out results     # Table 3 -> results/lliboutry_*.csv / .json
ice-aprons runout --data data --out results        # results/tour_ronde_north_face/runout_*.json, .npz
ice-aprons compare --out results                   # results/comparison_with_published.csv
```

Serac falls of the Mont Blanc du Tacul (DEM of difference, as for the rockfalls): install
[rockfall-volumes-lidarhd](https://github.com/Xaviercailhol/rockfall-volumes-lidarhd) and run, from this folder,

```bash
rockfall-volumes volume mont_blanc_du_tacul_east_face_seracs --data data --config config/tacul_seracs.toml --out results
```

## Reproduction of the paper

From the Zenodo dataset, this code gives the values of the paper:

| | published | recomputed |
|---|---|---|
| Table 2, 17 pairs: dh and volume | | identical (Mallory volumes: within 0.2 %, rounded to 100 m3 in the paper) |
| Table 3, Lliboutry: blocks, repeated share, rho(alpha, PISR) | 5 rows | identical |
| Tour Ronde 2023-2026: runout zone, median dh in / out, zone effect (95 % interval) | 9 469 m2, -2.74 / -1.67 m, -1.30 m [-1.98, -0.56] | identical |
| Tacul seracs: loss vertical / normal to the face | -130 600 / -126 800 m3 | -130 555 / -126 748 m3 |

The M3C2 itself was computed with CloudCompare (through CloudComPy, `processing/`); its outputs (core points with
distance, LoD95 and classes) are in the dataset, so the analyses above do not need CloudCompare.

## Citation and licence

Code under the MIT licence; please cite the paper and the dataset (see `CITATION.cff`). The LiDAR HD is © IGN,
under the Etalab 2.0 open licence.
