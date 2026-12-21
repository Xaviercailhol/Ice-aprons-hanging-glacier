"""Affinage ICP 3D élagué (point à point, Kabsch) d'un nuage sur le LiDAR HD, à partir de la meilleure de
plusieurs matrices de départ. usage : affiner3d.py <ref npz,...> <nuage npz> <sortie.txt> <matrice depart>..."""
import numpy as np, sys
from scipy.spatial import cKDTree
rng = np.random.default_rng(0)
L = np.vstack([(lambda d: d['xyz'][np.isin(d['Classification'], [1,2,3,4,5,6])] if 'Classification' in d else d['xyz'])(np.load(f)) for f in sys.argv[1].split(',')])
p = np.load(sys.argv[2])['xyz']; p = p[rng.choice(len(p), min(len(p), 400000), replace=False)]
L = L[np.all((L > p.min(0)-30) & (L < p.max(0)+30), 1)]; O = L.mean(0); t = cKDTree(L - O); P0 = p - O
def mesure(R, T):
    d = t.query(P0 @ R.T + T)[0]; return np.median(d), np.mean(d < .3), np.mean(d < .5), np.mean(d < 1)
def vers_local(M): return M[:3,:3], M[:3,:3] @ O + M[:3,3] - O
def kabsch(A, B):
    ca, cb = A.mean(0), B.mean(0); U, S, Vt = np.linalg.svd((A-ca).T @ (B-cb)); D = np.eye(3); D[2,2] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T; return R, cb - R @ ca
departs = [np.eye(4)] + [np.loadtxt(f) for f in sys.argv[4:]]
sc = [(mesure(*vers_local(M)), k) for k, M in enumerate(departs)]
for (m, k) in sc: print('depart', k, 'mediane %.2f <0.3 %.0f%% <0.5 %.0f%% <1 %.0f%%' % (m[0], 100*m[1], 100*m[2], 100*m[3]))
k0 = max(sc, key=lambda s: s[0][2])[1]; R, T = vers_local(departs[k0])
for dmax in [1.5]*10 + [1.0]*10 + [0.6]*15 + [0.4]*15:
    Q = P0 @ R.T + T; d, i = t.query(Q, distance_upper_bound=dmax); m = np.isfinite(d)
    dR, dT = kabsch(Q[m], t.data[i[m]]); R = dR @ R; T = dR @ T + dT
m = mesure(R, T); print('affine (depart %d) mediane %.2f <0.3 %.0f%% <0.5 %.0f%% <1 %.0f%%' % (k0, m[0], 100*m[1], 100*m[2], 100*m[3]))
M = np.eye(4); M[:3,:3] = R; M[:3,3] = T + O - R @ O
print('rotation / depart brut %.3f deg' % np.degrees(np.arccos(np.clip((np.trace(R)-1)/2, -1, 1))))
np.savetxt(sys.argv[3], M, fmt='%.10f')
