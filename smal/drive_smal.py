"""Drive the fitted SMAL dog with the mocap: per-frame IK of SMAL joint rotations onto our keypoints (shape and scale fixed from the rest fit).
   python3 -I drive_smal.py <dogsim dir> <clip> <start> <end> <step> <out name>"""
import sys, time, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
D, clip, f0, f1, step, name = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
sys.path.insert(0, D); import dog_model as dm
M = np.load(D + '/smal/smal_model.npz'); TPL, SD, JR, F, W, KT = M['v_template'], M['shapedirs'], M['J_regressor'], M['faces'], M['weights'], M['kintree'][0]
KT = np.where(KT > 100, -1, KT.astype(np.int64)).astype(int); NJ = 35
Z = np.load(D + '/smal/smal_fit_rest.npz'); betas, S = Z['betas'], float(Z['scale']); th_rest = Z['theta'].ravel(); pairs = Z['pairs']
oi, si = pairs[:, 0], pairs[:, 1]
wts = np.array([1]*17 + [.5, .4, .3, .5, .5, .5], float)    # same order as PAIRS in fit_smal_pose.py
Vs = TPL + SD @ betas; Jr = JR @ Vs
def fk(th):
    G = np.zeros((NJ, 4, 4)); R = Rot.from_rotvec(th.reshape(NJ, 3)).as_matrix()
    for j in range(NJ):
        loc = np.eye(4); loc[:3, :3] = R[j]; loc[:3, 3] = Jr[j] - (Jr[KT[j]] if KT[j] >= 0 else 0)
        G[j] = loc if KT[j] < 0 else G[KT[j]] @ loc
    return G
def joints(x):
    G = fk(x[6:]); return (G[:, :3, 3] @ Rot.from_rotvec(x[:3]).as_matrix().T) * S + x[3:6], G
LEG = [7,8,9,10,11,12,13,14,17,18,19,20,21,22,23,24]
LAM = np.full(NJ, 0.6); LAM[LEG] = 0.08; LAM[[0, 1]] = 5.0; LAM[[15, 16]] = 0.15
def resid(x, tgt, prev):
    Jp, _ = joints(x)
    return np.concatenate([((Jp[si] - tgt) * wts[:, None]).ravel() * 10,
                           (x[6:] - th_rest).reshape(NJ, 3).ravel() * np.repeat(LAM, 3) * 0.3,
                           (x[6:] - prev[6:]) * 0.05])
def skin(x):
    Jp, G = joints(x); G = fk(x[6:]); A = G.copy()
    for j in range(NJ): A[j, :3, 3] = G[j, :3, 3] - G[j, :3, :3] @ Jr[j]
    T = np.einsum('vj,jab->vab', W, A); Vp = np.einsum('vab,vb->va', T[:, :3, :3], Vs) + T[:, :3, 3]
    return (Vp @ Rot.from_rotvec(x[:3]).as_matrix().T) * S + x[3:6]
P = dm.load_clips()[clip]; frames = list(range(f0, f1, step))
x = np.concatenate([Z['rotvec'], Z['t'], th_rest]); out_x, out_err, out_V = [], [], []; t0 = time.time()
for k, f in enumerate(frames):
    tgt = P[f][oi]
    if k == 0: x[3:6] = tgt.mean(0) - ((Jr[si] * S).mean(0))   # coarse translation start
    x = least_squares(resid, x, args=(tgt, x.copy()), method='trf', max_nfev=25, x_scale='jac').x
    Jp, _ = joints(x); out_x.append(x.copy()); out_err.append(np.linalg.norm(Jp[si] - tgt, axis=1) * 1000); out_V.append(skin(x).astype(np.float32))
    if k % 10 == 0: print(f'{name} frame {f} ({k+1}/{len(frames)}) mean err {out_err[-1].mean():.1f} mm, elapsed {time.time()-t0:.0f}s', flush=True)
V = np.array(out_V); E = np.array(out_err)
np.savez(f'{D}/smal/{name}.npz', frames=np.array(frames), x=np.array(out_x), vertices=V, faces=F, err_mm=E, frame_dt=0.01677 * step, clip=clip)
print(f'{name}: mean keypoint error {E.mean():.1f} mm (legs/toes {E[:, :17].mean():.1f}), worst frame mean {E.mean(1).max():.1f} mm; lowest vertex z min {V[:, :, 2].min():.3f}')
