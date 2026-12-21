"""Classification glace / roche des nuages du Mallory avec le classifieur du Linceul (forêt aléatoire,
descripteurs géométriques 0,5–4 m, appris sur quatre nuages du Linceul), sans réapprentissage.

Usage : python classer.py [date ...]   -> donnees/classes/<date>_classe.laz (+ .png)
classification : 1 glace (proba lissée >= 0,5), 2 roche sûre (proba < 0,1 et à plus de 5 m de la glace), 3 incertain.
La transposition au Mallory est vérifiée dans verifier_classification.py.
"""
import sys
import time

from commun import DATES, DONNEES
from classifier_roche import appliquer

if __name__ == "__main__":
    out = DONNEES / "classes"
    out.mkdir(exist_ok=True)
    for nom in sys.argv[1:] or list(DATES):
        s = out / f"{nom}_classe.laz"
        if s.exists():
            continue
        t = time.time()
        appliquer(DONNEES / f"{nom}_vox20.las", s)
        print(f"== {nom} classé ({time.time()-t:.0f} s)", flush=True)
