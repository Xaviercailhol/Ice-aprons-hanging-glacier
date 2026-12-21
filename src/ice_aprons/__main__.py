"""Command line of the ice-apron analyses.

Steps (all start from the M3C2 core points, PISR and DEM rasters of the Zenodo dataset):
    budgets       ice budget of each pair (Table 2)
    correlations  dh - PISR, slope, aspect correlations (Linceul, Mallory) and the summer controls of the Linceul
    lliboutry     Lliboutry decomposition (Table 3)
    runout        Tour Ronde: rockfall runout and ablation in the runout zone
    compare       table of the recomputed values against the published ones
    all           everything, then compare

The registration, classification and M3C2 of the clouds (CloudComPy) are in processing/ (see its README).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from . import budgets, correlations, lliboutry, report, runout


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ice_aprons", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["budgets", "correlations", "lliboutry", "runout", "compare", "all"])
    ap.add_argument("sites", nargs="*", help="site folders of the dataset (default: all)")
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("ICE_APRON_DATA", "data")),
                    help="folder where the Zenodo archives were unzipped (default: $ICE_APRON_DATA or ./data)")
    ap.add_argument("--out", type=Path, default=Path("results"), help="results folder (default: ./results)")
    a = ap.parse_args(argv)
    sites = a.sites or None
    if a.step in ("budgets", "all"):
        budgets.all_budgets(a.data, a.out, sites)
    if a.step in ("correlations", "all"):
        correlations.run(a.data, a.out, sites)
    if a.step in ("lliboutry", "all"):
        lliboutry.run(a.data, a.out, sites)
    if a.step in ("runout", "all"):
        runout.run(a.data, a.out)
    if a.step in ("compare", "all"):
        report.compare(a.out)


if __name__ == "__main__":
    main()
