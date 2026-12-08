"""Retarget the dog's mocap-fitted SMAL motion (smal/smal_pace.npz) to the other SMAL shape families (cat, horse, cow, hippo).
Same 35-joint skeleton, different proportions.
  naive : copy the joint rotations and the root path; feet slide / sink / float depending on leg length.
  pinned: Gleicher-style space-time fix. Free: root translation + leg joint rotations per frame. Residuals: stance feet pinned to one
          point per stance phase, no foot below the floor, stay near the copied rotations, velocity/acceleration smoothness.
   python -I retarget_smal.py [out_dir]   -> <out>/<animal>_{naive,pinned}.npz, prints metrics table"""
import os, sys, numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.signal import medfilt
from scipy.spatial.transform import Rotation as Rot
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1] if len(sys.argv) > 1 else HERE + '/smal_retarget'; os.makedirs(OUT, exist_ok=True)
M = np.load(f'{HERE}/smal/smal_model.npz'); TPL, SD, JR, F, W, KT, CM = M['v_template'], M['shapedirs'], M['J_regressor'], M['faces'], M['weights'], M['kintree'][0], M['cluster_means']
KT = np.where(KT > 100, -1, KT.astype(np.int64)).astype(int); NJ = 35
Z = np.load(f'{HERE}/smal/smal_fit_rest.npz'); S_DOG = float(Z['scale']); BETAS_DOG = Z['betas']
P = np.load(f'{HERE}/smal/smal_pace.npz'); XS, FRAMES, DT = P['x'], P['frames'], float(P['frame_dt']); T = len(XS)
FAMILY = {'cat': 0, 'dog': 1, 'horse': 2, 'cow': 3, 'hippo': 4}
LEGJ = [7, 8, 9, 10, 11, 12, 13, 14, 17, 18, 19, 20, 21, 22, 23, 24]; PAW = [10, 14, 20, 24]      # FL FR RL RR paw joints
FOOT_R = 0.0

class Body:
    def __init__(self, betas, scale):
        self.Vs = TPL + SD @ betas; self.Jr = JR @ self.Vs; self.S = scale
    def fk(self, th):
        G = np.zeros((NJ, 4, 4)); R = Rot.from_rotvec(th.reshape(NJ, 3)).as_matrix()
        for j in range(NJ):
            loc = np.eye(4); loc[:3, :3] = R[j]; loc[:3, 3] = self.Jr[j] - (self.Jr[KT[j]] if KT[j] >= 0 else 0)
            G[j] = loc if KT[j] < 0 else G[KT[j]] @ loc
        return G
    def joints(self, x):
        G = self.fk(x[6:]); return (G[:, :3, 3] @ Rot.from_rotvec(x[:3]).as_matrix().T) * self.S + x[3:6]
    def skin(self, x):
        G = self.fk(x[6:]); A = G.copy()
        for j in range(NJ): A[j, :3, 3] = G[j, :3, 3] - G[j, :3, :3] @ self.Jr[j]
        Tm = np.einsum('vj,jab->vab', W, A); Vp = np.einsum('vab,vb->va', Tm[:, :3, :3], self.Vs) + Tm[:, :3, 3]
        return (Vp @ Rot.from_rotvec(x[:3]).as_matrix().T) * self.S + x[3:6]

dog = Body(BETAS_DOG, S_DOG)
JD = np.array([dog.joints(x) for x in XS]); PAWD = JD[:, PAW]                                      # dog paw trajectories (world)
ground = PAWD[:, :, 2].min()
vel = np.linalg.norm(np.gradient(PAWD[:, :, :2], DT, axis=0), axis=2)
ST = (PAWD[:, :, 2] < ground + 0.03) & (vel < 0.35); ST = np.stack([medfilt(ST[:, i].astype(float), 7) > 0.5 for i in range(4)], 1)   # stance from the dog's paws

def metrics(body, X):
    J = np.array([body.joints(x) for x in X]); pw = J[:, PAW]; low = pw[:, :, 2]
    slip = sum(np.linalg.norm(pw[t, i, :2] - pw[t - 1, i, :2]) for i in range(4) for t in range(1, T) if ST[t, i] and ST[t - 1, i])
    sink = -np.minimum(0, low - ground).max(); floatz = np.array([low[t, i] - ground for i in range(4) for t in range(T) if ST[t, i]]).mean()
    dq = np.degrees(np.abs(X[:, 6:] - XS[:, 6:])).mean()
    return dict(slip_mm=1000 * slip, max_sink_mm=1000 * sink, stance_float_mm=1000 * floatz, joint_change_deg=dq)

def pinned(body, X0):
    """space-time solve: unknowns per frame = root t (3) + leg joint rotvecs (48)."""
    nv = 3 + 3 * len(LEGJ); li = np.array([6 + 3 * j + k for j in LEGJ for k in range(3)])
    PIN = np.zeros((T, 4, 3)); J0 = np.array([body.joints(x) for x in X0])
    for i in range(4):
        t = 0
        while t < T:
            if ST[t, i]:
                t1 = t
                while t1 < T and ST[t1, i]: t1 += 1
                PIN[t:t1, i] = J0[t:t1, PAW[i]].mean(0); PIN[t:t1, i, 2] = ground + FOOT_R; t = t1
            else: t += 1
    def build(v):
        V = v.reshape(T, nv); X = X0.copy(); X[:, 3:6] = V[:, :3]; X[:, li] = V[:, 3:]; return X
    def resid(v):
        X = build(v); out = []
        for t in range(T):
            J = body.joints(X[t]); pw = J[PAW]
            out.append(np.concatenate([np.concatenate([(pw[i] - PIN[t, i]) * (40 if ST[t, i] else 0) for i in range(4)]), [min(0, pw[i, 2] - ground) * 60 for i in range(4)],
                                       2.0 * (X[t, li] - X0[t, li]), 1.0 * (X[t, 3:6] - X0[t, 3:6])]))
        V = v.reshape(T, nv)
        return np.concatenate(out + [3.0 * np.diff(V, axis=0).ravel(), 8.0 * np.diff(V, n=2, axis=0).ravel()])
    per = 12 + 4 + len(li) + 3; m_ = T * per + (T - 1) * nv + (T - 2) * nv; Jsp = lil_matrix((m_, T * nv), dtype=int)
    for t in range(T): Jsp[t * per:(t + 1) * per, t * nv:(t + 1) * nv] = 1
    r0 = T * per
    for t in range(T - 1): Jsp[r0 + nv * t:r0 + nv * (t + 1), t * nv:(t + 2) * nv] = 1
    r0 += (T - 1) * nv
    for t in range(T - 2): Jsp[r0 + nv * t:r0 + nv * (t + 1), t * nv:(t + 3) * nv] = 1
    v0 = np.concatenate([np.concatenate([X0[t, 3:6], X0[t, li]]) for t in range(T)])
    res = least_squares(resid, v0, jac_sparsity=Jsp, method='trf', max_nfev=40, verbose=0)
    return build(res.x)

rows = []
for name, c in FAMILY.items():
    betas = BETAS_DOG if name == 'dog' else CM[c]; body = Body(betas, S_DOG)
    # naive: same rotations, root path shifted so the stance paws start on the floor
    X = XS.copy(); J = np.array([body.joints(x) for x in X]); X[:, 5] += ground - J[:, PAW, 2].min()
    mn = metrics(body, X); np.savez(f'{OUT}/{name}_naive.npz', x=X, vertices=np.array([body.skin(x) for x in X]).astype(np.float32), faces=F, frames=FRAMES, frame_dt=DT, stance=ST)
    Xp = pinned(body, X); mp = metrics(body, Xp); np.savez(f'{OUT}/{name}_pinned.npz', x=Xp, vertices=np.array([body.skin(x) for x in Xp]).astype(np.float32), faces=F, frames=FRAMES, frame_dt=DT, stance=ST)
    leg = np.linalg.norm(body.Jr[7] - body.Jr[8]) + np.linalg.norm(body.Jr[8] - body.Jr[9]) + np.linalg.norm(body.Jr[9] - body.Jr[10]); legd = np.linalg.norm(dog.Jr[7] - dog.Jr[8]) + np.linalg.norm(dog.Jr[8] - dog.Jr[9]) + np.linalg.norm(dog.Jr[9] - dog.Jr[10])
    rows.append((name, leg / legd, mn, mp)); print(name, 'naive', {k: round(v, 1) for k, v in mn.items()}, 'pinned', {k: round(v, 1) for k, v in mp.items()}, flush=True)
print('\n| body | front leg / dog | naive: slip (mm) | naive: max sink (mm) | naive: stance float (mm) | pinned: slip | pinned: sink | pinned: float | pinned: joint change (deg) |')
print('|---|---|---|---|---|---|---|---|---|')
for name, lr, mn, mp in rows:
    print(f"| {name} | {lr:.2f} | {mn['slip_mm']:.0f} | {mn['max_sink_mm']:.0f} | {mn['stance_float_mm']:.0f} | {mp['slip_mm']:.0f} | {mp['max_sink_mm']:.0f} | {mp['stance_float_mm']:.0f} | {mp['joint_change_deg']:.1f} |")
