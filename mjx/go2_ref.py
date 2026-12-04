"""Retarget a dog mocap segment to a Go2 (optionally with scaled leg lengths) and write an MJX reference file.
Same two retargeting methods as go2_compare.py: 'fourleg' (repo recipe: base copied from mocap, per-leg toe IK) and
'wholebody' (base free; toes, knees, hips as targets).   python -I go2_ref.py <dir> <clip> <start> <end> <mode> <leg_scale> <out.npz>"""
import sys, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
D = sys.argv[1]; sys.path.insert(0, D); import dog_model as dm
clip, f0, f1, mode, S_LEG, OUT = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], float(sys.argv[6]), sys.argv[7]
HIP = {'FL': [0.1934, 0.0465, 0], 'FR': [0.1934, -0.0465, 0], 'RL': [-0.1934, 0.0465, 0], 'RR': [-0.1934, -0.0465, 0]}
THIGH_OFF = {'FL': [0, 0.0955, 0], 'FR': [0, -0.0955, 0], 'RL': [0, 0.0955, 0], 'RR': [0, -0.0955, 0]}
L_THIGH = L_CALF = 0.213 * S_LEG
FOOT_R = 0.022
LIM = {'F': np.array([[-1.0472, 1.0472], [-1.5708, 3.4907], [-2.7227, -0.83776]]), 'R': np.array([[-1.0472, 1.0472], [-0.5236, 4.5379], [-2.7227, -0.83776]])}
LEGS = ['FL', 'FR', 'RL', 'RR']
DEF = np.tile([0, 0.9, -1.8], 4)
REF_DT = 0.01677
def Rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def Ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def leg_fk(q):
    out = {}
    for i, leg in enumerate(LEGS):
        r, p, k = q[3 * i:3 * i + 3]
        h = np.array(HIP[leg]); R1 = Rx(r); t = h + R1 @ THIGH_OFF[leg]; R2 = R1 @ Ry(p)
        knee = t + R2 @ [0, 0, -L_THIGH]; R3 = R2 @ Ry(k); foot = knee + R3 @ [0, 0, -L_CALF] + R3 @ [-0.002, 0, 0]
        out[leg] = (h, t, knee, foot)
    return out
def fk(x):
    R = Rot.from_rotvec(x[3:6]).as_matrix(); b = x[:3]; o = leg_fk(x[6:])
    return {leg: tuple(b + R @ v for v in (o[leg][1], o[leg][2], o[leg][3])) for leg in LEGS}
KP = {'FL': (6, 8, 10), 'FR': (11, 13, 15), 'RL': (16, 18, 19), 'RR': (20, 22, 23)}
SCALE, TOE_OFF = 0.825, {'FL': [0, .06, 0], 'FR': [0, -.06, 0], 'RL': [0, .06, 0], 'RR': [0, -.06, 0]}
ROOT_OFF = np.array([0, 0, -0.04 + (S_LEG - 1.0) * 0.27])          # base lowered/raised with the leg length (standing leg extent ~0.27 m)
P = dm.load_clips()[clip] * SCALE; fit = np.load(D + '/dog_motions_fit.npz'); quat0 = fit[clip + '__quat']; frames = range(f0, f1)
P[:, :, 2] += FOOT_R - P[f0:f1][:, [10, 15, 19, 23], 2].min()          # ground the segment: lowest toe at foot-sphere height
def root_of(f): return 0.5 * (P[f][0] + P[f][3]) + ROOT_OFF
def targets(f, sim_hip=None):
    out = {}
    for leg in LEGS:
        h, k, t = (P[f][i] for i in KP[leg]); hip = h if sim_hip is None else sim_hip[leg]
        yaw = Rot.from_quat(quat0[f]).as_euler('zyx')[0]
        tt = hip + (t - h); tt[2] = t[2]; tt = tt + Rot.from_euler('z', yaw).as_matrix() @ TOE_OFF[leg]     # lateral offset in the yaw frame (keeps toe height)
        out[leg] = (h, k, tt)
    return out
def limit_pen(q): return np.concatenate([np.maximum(0, LIM[l[0]][:, 0] - q[3 * i:3 * i + 3]) + np.maximum(0, q[3 * i:3 * i + 3] - LIM[l[0]][:, 1]) for i, l in enumerate(LEGS)])
def solve():
    X = []; x = np.concatenate([root_of(f0), Rot.from_quat(quat0[f0]).as_rotvec(), DEF])
    for f in frames:
        prev = x.copy()
        if mode == 'fourleg':
            x[:3] = root_of(f); x[3:6] = Rot.from_quat(quat0[f]).as_rotvec()
            T = targets(f, {l: fk(x)[l][0] for l in LEGS})
            def r(q):
                y = x.copy(); y[6:] = q; k = fk(y)
                return np.concatenate([np.concatenate([(k[l][2] - T[l][2]) for l in LEGS]) * 100, 300 * limit_pen(q), 0.3 * (q - prev[6:]), 1.0 * (q - DEF)])
            x[6:] = least_squares(r, prev[6:], method='lm', max_nfev=300).x
        else:
            T = targets(f)
            def r(y):
                k = fk(y)
                return np.concatenate([np.concatenate([((k[l][2] - k[l][0]) - (T[l][2] - T[l][0]))[:2] for l in LEGS]) * 100,
                                       np.array([k[l][2][2] - T[l][2][2] for l in LEGS]) * 100,
                                       np.concatenate([(k[l][1] - T[l][1]) for l in LEGS]) * 30,
                                       np.concatenate([(k[l][0] - T[l][0]) for l in LEGS]) * 30,
                                       5 * (y[3:6] - Rot.from_quat(quat0[f]).as_rotvec()),
                                       300 * limit_pen(y[6:]), 0.3 * (y[6:] - prev[6:]), 1.0 * (y[6:] - DEF), 3 * (y[:3] - prev[:3])])
            x = least_squares(r, prev, method='lm', max_nfev=300).x
        X.append(x.copy())
    return np.array(X)
X = solve(); K = [fk(x) for x in X]
toe_err = np.array([[np.linalg.norm(K[i][l][2] - targets(f, {m: K[i][m][0] for m in LEGS})[l][2]) for l in LEGS] for i, f in enumerate(frames)]) * 1000
toes = np.array([[K[i][l][2] for l in LEGS] for i in range(len(X))])
quat = Rot.from_rotvec(X[:, 3:6]).as_quat()[:, [3, 0, 1, 2]]                # wxyz
qpos = np.concatenate([X[:, :3], quat, X[:, 6:]], 1)
qvel = np.gradient(X[:, 6:], REF_DT, axis=0); root_vel = np.gradient(X[:, :3], REF_DT, axis=0)
np.savez(OUT, qpos=qpos.astype(np.float32), qvel=qvel.astype(np.float32), root_vel=root_vel.astype(np.float32), toes=toes.astype(np.float32),
         dt=REF_DT, frames=np.arange(f0, f1), leg_scale=S_LEG, mode=mode)
viol = np.mean([((X[:, 6 + 3 * i:9 + 3 * i] < LIM[l[0]][:, 0]) | (X[:, 6 + 3 * i:9 + 3 * i] > LIM[l[0]][:, 1])).mean() for i, l in enumerate(LEGS)])
print(f'{OUT}: {mode} leg x{S_LEG}: toe err {toe_err.mean():.1f} mm (max {toe_err.max():.0f}), base height {X[:, 2].mean():.3f} m, min toe z {toes[:, :, 2].min():.3f}, '
      f'limit viol {100 * viol:.1f}%, joint speed max {np.degrees(np.abs(qvel).max()):.0f} deg/s, root speed {np.linalg.norm(root_vel[:, :2], axis=1).mean():.2f} m/s')
