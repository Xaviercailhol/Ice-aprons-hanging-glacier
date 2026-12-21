import numpy as np, open3d as o3d, sys
rng = np.random.default_rng(0)
L = np.vstack([(lambda d: d['xyz'][np.isin(d['Classification'], [1,2,3,4,5,6])])(np.load(f)) for f in ['lhd1002.npz','lhd1003.npz','lhd1002_6536.npz','lhd1003_6536.npz']])
lo = np.array([1002500., 6534300., 3150.]); hi = np.array([1003900., 6535900., 3900.]); L = L[np.all((L > lo) & (L < hi), 1)]
O = L.mean(0)
sc = np.load(sys.argv[1])['xyz']; sc = sc[np.hypot(sc[:,0], sc[:,1]) < 900]
def pc(a, v):
    p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(a)); p = p.voxel_down_sample(v)
    p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=v*4, max_nn=40)); return p
res = []
for V in [float(v) for v in sys.argv[2].split(',')]:
    T = pc(L - O, V); S = pc(sc - sc.mean(0), V)
    fT = o3d.pipelines.registration.compute_fpfh_feature(T, o3d.geometry.KDTreeSearchParamHybrid(radius=V*8, max_nn=100))
    fS = o3d.pipelines.registration.compute_fpfh_feature(S, o3d.geometry.KDTreeSearchParamHybrid(radius=V*8, max_nn=100))
    for seed in range(3):
        o3d.utility.random.seed(seed)
        r = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(S, T, fS, fT, True, V*1.5,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False), 3,
            [o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9), o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(V*1.5)],
            o3d.pipelines.registration.RANSACConvergenceCriteria(4000000, 0.9999))
        M = r.transformation
        for d in [V, V/2, 1.0, 0.5]:
            M = o3d.pipelines.registration.registration_icp(S, T, d, M, o3d.pipelines.registration.TransformationEstimationPointToPlane()).transformation
        ev = o3d.pipelines.registration.evaluate_registration(S, T, 1.0, M)
        tilt = np.degrees(np.arccos(np.clip(M[2,2], -1, 1))); yaw = np.degrees(np.arctan2(M[1,0], M[0,0]))
        print(f'V {V} seed {seed}: ransac fitness {r.fitness:.3f} -> ICP fitness(1 m) {ev.fitness:.3f} rmse {ev.inlier_rmse:.3f} tilt {tilt:.2f} yaw {yaw:.1f}', flush=True)
        G = np.eye(4); G[:3,:3] = M[:3,:3]; G[:3,3] = M[:3,3] + O - M[:3,:3] @ sc.mean(0)
        res.append((ev.fitness, G))
res.sort(key=lambda r: -r[0]); np.savetxt('T_o3d_2026.txt', res[0][1], fmt='%.10f'); print('retenu fitness', res[0][0]); print(res[0][1])
