# Processing chain: registration, classification, M3C2, PISR

These are the scripts that produced the M3C2 core points, the registration matrices and the PISR rasters of the
dataset, **as they were run** for the paper (comments in French). The analyses of the paper (`src/ice_aprons`)
start from their outputs, which are all in the Zenodo dataset: you need these scripts only to redo the processing
from the raw clouds, or to apply it to another site.

## Software

* **CloudComPy** (Python interface of CloudCompare, used for the ICP, the normals and M3C2), with CloudCompare 2.13:
  download the Windows binary from https://www.simulation.openfields.fr/index.php/cloudcompy-downloads
  (`CloudComPy312_...zip`), unzip it, and run the scripts with its Python (`envCloudComPy.bat`), or install it with
  conda on Linux (https://github.com/CloudCompare/CloudComPy, `conda install -c conda-forge cloudcompy`).
  The scripts that call CloudComPy from the main environment use the variable `CLOUDCOMPY_ROOT`
  (folder of the unzipped binary) in `linceul/aligner_sur_lhd.py`.
* The other scripts need NumPy, SciPy, laspy, rasterio, scikit-learn (classifier), shapely, numba and pysolar
  (PISR), and Open3D for the coarse registration of the Tour Ronde scan of 2026 (`tour_ronde_triangle/global_o3d.py`).
* PISR: the horizon and sky-view functions come from the *complex_terrain* algorithm of M. Lamare, M. Dumont and
  G. Picard (IGE, CEN; Dozier et al. 1981, 1990), files `horizon.py` and `dem_products.py`, which are not
  redistributed here: get them from their authors and put them in `processing/pisr/`.

## Paths

The scripts read and write the folders of the thesis computer. Two variables set their roots:

* `THESIS_ROOT`: root of the thesis folders (`linceul_propre/`, `travail_en_cours/`, ...);
* `WORK_DIR`: folder of intermediate files.

To rerun a step from the Zenodo dataset, edit the paths at the top of the script so that they point to the dataset
files (raw clouds in `<site>/raw/`, matrices in `<site>/processed/registration/`, see the README of the dataset).

## Steps

| step | Linceul | Mallory | Tour Ronde, Triangle du Tacul |
|---|---|---|---|
| coarse registration of clouds offset by tens of metres or tilted | `linceul/prealigner_riegl_brut.py` | `mallory/caler_grossier.py` | `tour_ronde_triangle/global_o3d.py` (FPFH + RANSAC) |
| ICP on the LiDAR HD, on stable rock only | `linceul/aligner_sur_lhd.py` (+ `icp_cloudcompy.py`) | `mallory/caler.py` | `tour_ronde_triangle/affiner3d.py` (3D point-to-point, pruned) |
| ice / rock classification (random forest on geometric features of 20 cm voxels) | `linceul/classifier_roche.py` | `mallory/classer.py` (same model) | same model, through `tour_ronde_triangle/epaisseurs.py` |
| M3C2 (core points 1 m, normals 6 m, cylinder 2 m) and ice budget | `linceul/calculer_m3c2.py` (+ `m3c2_cloudcompy.py`), `linceul/figures_glace_en.py` (glacier body) | `mallory/m3c2.py`, `mallory/m3c2_serie.py` | `tour_ronde_triangle/epaisseurs.py`, `tour_ronde_triangle/tabliers.py` (hand-drawn aprons) |
| DEM of the LiDAR HD and PISR | `pisr/calcul_pisr_corrige.py`, `pisr/calcul_pisr_grand_mnt.py` | `mallory/pisr.py` | `tour_ronde_triangle/mnt_lhd.py`, `tour_ronde_triangle/pisr_site.py` |

Parameters (all in the headers of the scripts):

* ICP (Linceul, Mallory): rock outside the ice outline + 15 m, point-to-plane on the LiDAR HD mesh, outliers beyond
  3 NMAD rejected, rigid for TLS, free scale for UAV clouds; a quarter of the rock, in 20 m blocks, kept out of the
  ICP for control.
* M3C2 (CloudCompare): normal scale 6 m, oriented outward of the face, projection diameter 2 m, depth 15 m,
  core points every 1 m on the first survey, at least 5 points per cylinder; LoD95 = 1.96 (sqrt(s1^2/n1 + s2^2/n2) + reg),
  reg measured on the sure stable rock of the pair. The CloudCompare parameter files are in the dataset
  (`processed/m3c2/parameters/`).
* PISR: mean annual clear-sky irradiance on the inclined surface, all hours of 2024 every second day; direct beam
  1361 W m-2 with an exponential transmission (optical depth 0.25), cast shadows from horizons in 36 directions,
  diffuse (25 W m-2 sr-1, weighted by the sky-view factor) and terrain-reflected (50 W m-2 sr-1) terms.
