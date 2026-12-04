"""Fit SMAL (betas + similarity scale + joint rotations) to our rest-pose keypoints, then skin the mesh.
   python3 -I fit_smal_pose.py <dogsim dir>"""
import sys, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
D = sys.argv[1]; sys.path.insert(0, D)
import dog_model as dm
M = np.load(D + '/smal/smal_model.npz'); TPL, SD, JR, F, W, KT = M['v_template'], M['shapedirs'], M['J_regressor'], M['faces'], M['weights'], M['kintree'][0]
KT = np.where(KT > 100, -1, KT.astype(np.int64)).astype(int); STD = M['shape_space_std']; beta0 = M['cluster_means'][1]; NJ = 35
rest = dm.widen_rest(np.load(D + '/rest.npy'), 0.10)
PAIRS = [(0,0,1,'pelvis'),(16,17,1,'RL hip'),(17,18,1,'RL knee'),(18,19,1,'RL hock'),(19,20,1,'RL toe'),
         (20,21,1,'RR hip'),(21,22,1,'RR knee'),(22,23,1,'RR hock'),(23,24,1,'RR toe'),
         (7,7,1,'FL shoulder'),(8,8,1,'FL elbow'),(9,9,1,'FL wrist'),(10,10,1,'FL toe'),
         (12,11,1,'FR shoulder'),(13,12,1,'FR elbow'),(14,13,1,'FR wrist'),(15,14,1,'FR toe'),
         (3,15,.5,'neck base'),(4,16,.4,'head'),(5,32,.3,'nose'),(24,25,.5,'tail base'),(25,27,.5,'tail mid'),(26,29,.5,'tail tip')]
oi = np.array([p[0] for p in PAIRS]); si = np.array([p[1] for p in PAIRS]); w = np.array([p[2] for p in PAIRS]); tgt = rest[oi]
S0 = 0.69
def fk(Jrest, th):
    """posed joint positions and per-joint 4x4 transforms (SMPL convention, root at its rest position)"""
    G = np.zeros((NJ, 4, 4)); R = Rot.from_rotvec(th.reshape(NJ, 3)).as_matrix()
    for j in range(NJ):
        loc = np.eye(4); loc[:3, :3] = R[j]; loc[:3, 3] = Jrest[j] - (Jrest[KT[j]] if KT[j] >= 0 else 0)
        G[j] = loc if KT[j] < 0 else G[KT[j]] @ loc
    return G
def unpack(x): return x[0], x[1:4], x[4:7], x[7:48], x[48:].reshape(NJ, 3)
LAM_TH = np.full(NJ, 0.5); LAM_TH[[7,8,9,10,11,12,13,14,17,18,19,20,21,22,23,24]] = 0.05; LAM_TH[[0,1]] = 5.0   # root joints fixed (similarity does the global part)
def posed_joints(x):
    ls, rv, t, db, th = unpack(x)
    Jr = JR @ (TPL + SD @ (beta0 + db)); G = fk(Jr, th)
    return (G[:, :3, 3] @ Rot.from_rotvec(rv).as_matrix().T) * np.exp(ls) + t, Jr, G
def resid(x, lb):
    Jp, _, _ = posed_joints(x); ls, rv, t, db, th = unpack(x)
    return np.concatenate([((Jp[si] - tgt) * w[:, None]).ravel() * 10, lb * db / STD, (ls - np.log(S0)) / 0.1 * np.ones(1), (th.reshape(NJ, 3) * LAM_TH[:, None]).ravel()])
x0 = np.zeros(48 + NJ * 3); x0[0] = np.log(S0); x0[4:7] = tgt.mean(0) - (JR @ (TPL + SD @ beta0))[si].mean(0) * S0
for lb in (0.3,):
    r = least_squares(resid, x0, args=(lb,), method='trf', max_nfev=300, x_scale='jac'); x = r.x
Jp, Jr, G = posed_joints(x); err = np.linalg.norm(Jp[si] - tgt, axis=1) * 1000
ls, rv, t, db, th = unpack(x); print(f'scale {np.exp(ls):.3f}; mean joint error {err.mean():.1f} mm, max {err.max():.1f} mm; |dbeta/std| max {np.abs(db/STD).max():.2f}')
for p, e in zip(PAIRS, err): print(f'  {p[3]:12s} {e:5.1f} mm')
print('largest joint rotations (deg):', sorted([(round(float(np.degrees(np.linalg.norm(th.reshape(NJ,3)[j]))),1), j) for j in range(NJ)], reverse=True)[:8])
# linear blend skinning
Vs = TPL + SD @ (beta0 + db); A = G.copy()
for j in range(NJ): A[j, :3, 3] = G[j, :3, 3] - G[j, :3, :3] @ Jr[j]
T = np.einsum('vj,jab->vab', W, A); Vp = np.einsum('vab,vb->va', T[:, :3, :3], Vs) + T[:, :3, 3]
Rg = Rot.from_rotvec(rv).as_matrix(); V = (Vp @ Rg.T) * np.exp(ls) + t
print('mesh bbox', V.min(0).round(3), V.max(0).round(3), '| lowest paw vertex z %.3f' % V[:, 2].min())
np.savez(D + '/smal/smal_fit_rest.npz', x=x, betas=beta0 + db, scale=np.exp(ls), rotvec=rv, t=t, theta=th.reshape(NJ, 3), vertices=V, joints=Jp, faces=F, pairs=np.array([[p[0], p[1]] for p in PAIRS]), err_mm=err)
