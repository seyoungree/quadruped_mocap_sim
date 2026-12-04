"""Stage A: fit SMAL shape (betas) + similarity transform so SMAL joints match our rest-pose keypoints. Pose fixed at SMAL rest.
   python3 -I fit_smal_rest.py <dogsim dir>"""
import sys, json, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
D = sys.argv[1]; sys.path.insert(0, D)
import dog_model as dm
M = np.load(D + '/smal/smal_model.npz'); TPL, SD, JR, F = M['v_template'], M['shapedirs'], M['J_regressor'], M['faces']
STD = np.load(D + '/smal/smal_model.npz')['cluster_means'].std(0) * 0 + 1   # placeholder, replaced below
import pickle
beta0 = M['cluster_means'][1]
rest = dm.widen_rest(np.load(D + '/rest.npy'), 0.10)
# (our keypoint, SMAL joint, weight, label)
PAIRS = [(0,0,1,'pelvis'),(16,17,1,'RL hip'),(17,18,1,'RL knee'),(18,19,1,'RL hock'),(19,20,1,'RL toe'),
         (20,21,1,'RR hip'),(21,22,1,'RR knee'),(22,23,1,'RR hock'),(23,24,1,'RR toe'),
         (7,7,1,'FL shoulder'),(8,8,1,'FL elbow'),(9,9,1,'FL wrist'),(10,10,1,'FL toe'),
         (12,11,1,'FR shoulder'),(13,12,1,'FR elbow'),(14,13,1,'FR wrist'),(15,14,1,'FR toe'),
         (3,15,.5,'neck base'),(24,25,.5,'tail base'),(25,28,.5,'tail mid'),(26,31,.5,'tail tip')]
oi = np.array([p[0] for p in PAIRS]); si = np.array([p[1] for p in PAIRS]); w = np.array([p[2] for p in PAIRS])
tgt = rest[oi]
def shape(db): return TPL + SD @ (beta0 + db)
def xform(p): return np.exp(p[0]), Rot.from_rotvec(p[1:4]).as_matrix(), p[4:7]
def joints(db): return JR @ shape(db)
SIG = 1.0   # SMAL betas are in model units (eigen-scaled); penalty on deviation from the canine mean
def resid(x, lam):
    s, R, t = xform(x[:7]); db = x[7:]
    J = (joints(db)[si] @ R.T) * s + t
    return np.concatenate([((J - tgt) * w[:, None]).ravel(), lam * db])
def run(lam, shape_free=True):
    x0 = np.zeros(7 + 41); x0[0] = np.log(0.7); x0[4:7] = tgt.mean(0) - joints(np.zeros(41))[si].mean(0) * 0.7
    if not shape_free: lam = 1e6
    r = least_squares(resid, x0, args=(lam,), method='lm', max_nfev=4000)
    return r.x
for lam, free in [(None, False), (0.05, True), (0.01, True)]:
    x = run(lam if lam else 0, free); s, R, t = xform(x[:7]); db = x[7:]
    J = (joints(db)[si] @ R.T) * s + t; err = np.linalg.norm(J - tgt, axis=1) * 1000
    print(f"{'similarity only' if not free else 'shape lam=%g' % lam}: scale {s:.3f}, mean err {err.mean():.0f} mm, max {err.max():.0f} mm, |dbeta| max {np.abs(db).max():.2f}")
    if free and lam == 0.05: best = (x, err.copy())
x, err = best; s, R, t = xform(x[:7]); db = x[7:]
V = (shape(db) @ R.T) * s + t; Jall = (joints(db) @ R.T) * s + t
for p, e in zip(PAIRS, err): print(f'  {p[3]:12s} {e:5.0f} mm')
np.savez(D + '/smal/smal_fit_rest.npz', betas=beta0 + db, delta=db, scale=s, R=R, t=t, vertices=V, joints=Jall, faces=F, pairs=np.array([[p[0], p[1]] for p in PAIRS]), err_mm=err)
print('yaw deg %.1f, pitch/roll from rotvec:' % np.degrees(Rot.from_matrix(R).as_euler('zyx')[0]), np.degrees(Rot.from_matrix(R).as_euler('zyx')).round(1))
print('mesh bbox', V.min(0).round(3), V.max(0).round(3))
