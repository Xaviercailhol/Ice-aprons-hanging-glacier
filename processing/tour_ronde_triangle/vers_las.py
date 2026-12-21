import numpy as np, sys, laspy
d = np.load(sys.argv[1]); x = d['xyz']
if 'Classification' in d: x = x[np.isin(d['Classification'], [1,2,3,4,5,6])]
if sys.argv[3] != '-': M = np.loadtxt(sys.argv[3]); x = x @ M[:3,:3].T + M[:3,3]
if len(sys.argv) > 4:
    b = np.array(list(map(float, sys.argv[4].split(',')))); x = x[np.all((x >= b[:3]) & (x <= b[3:]), 1)]
h = laspy.LasHeader(point_format=0, version="1.2"); h.offsets = np.floor(x.min(0)/1000)*1000; h.scales = [0.001]*3
l = laspy.LasData(h); l.x, l.y, l.z = x[:,0], x[:,1], x[:,2]; l.write(sys.argv[2]); print(sys.argv[2], len(x))
