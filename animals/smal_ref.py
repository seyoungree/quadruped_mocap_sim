"""Fitted SMAL motion (smal/smal_<clip>.npz) -> reference for the hinge ragdoll, in the mj_env/mjx_env format:
qpos (root pos, quat wxyz, hinge angles in qpos order), qvel (hinges), root_vel, toes (site positions), dt, frames.
Also checks the conversion: MuJoCo FK joint positions vs SMAL FK joint positions.
   python -I smal_ref.py dog pace"""
import os, sys, numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot
HERE = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1] if len(sys.argv) > 1 else 'dog'; clip = sys.argv[2] if len(sys.argv) > 2 else 'pace'
m = mujoco.MjModel.from_xml_path(f'{HERE}/smal_{name}.xml'); d = mujoco.MjData(m); meta = np.load(f'{HERE}/smal_{name}_meta.npz'); J = meta['J']; NAME = list(meta['names'])
P = np.load(f'{HERE}/smal/smal_{clip}.npz'); X, frames, dt = P['x'], P['frames'], float(P['frame_dt'])
jadr = {}
for j in list(meta['actuated']) + list(meta['passive']):
    jadr[j] = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'{NAME[j]}_{ax}')] for ax in ['z', 'x', 'y']]
toe_sites = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, NAME[t] + '_site') for t in meta['toes']]
toe_r = np.array([min([m.geom_size[g, 0] for g in range(m.ngeom) if m.geom_bodyid[g] == m.site_bodyid[s] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE] or [0.02]) for s in toe_sites])

def to_qpos(x):
    Rg = Rot.from_rotvec(x[:3]); th = x[6:].reshape(35, 3); q = np.zeros(m.nq)
    q[:3] = Rg.apply(J[0]) + x[3:6]; q[3:7] = (Rg * Rot.from_rotvec(th[0])).as_quat()[[3, 0, 1, 2]]
    for j, adr in jadr.items(): q[adr] = Rot.from_rotvec(th[j]).as_euler('ZXY')
    return q

# SMAL FK for the check
M = np.load(f'{HERE}/smal/smal_model.npz'); KT = M['kintree'][0]; KT = np.where(KT > 100, -1, KT.astype(np.int64)).astype(int)
Jr = J / float(meta['scale'])
def smal_joints(x):
    G = np.zeros((35, 4, 4)); R = Rot.from_rotvec(x[6:].reshape(35, 3)).as_matrix()
    for j in range(35):
        loc = np.eye(4); loc[:3, :3] = R[j]; loc[:3, 3] = Jr[j] - (Jr[KT[j]] if KT[j] >= 0 else 0); G[j] = loc if KT[j] < 0 else G[KT[j]] @ loc
    return (G[:, :3, 3] @ Rot.from_rotvec(x[:3]).as_matrix().T) * float(meta['scale']) + x[3:6]

Q = np.array([to_qpos(x) for x in X]); toes = []; errs = []
bid = {j: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, NAME[j]) for j in list(meta['actuated']) + list(meta['passive'])}
for k, q in enumerate(Q):
    d.qpos[:] = q; mujoco.mj_forward(m, d); toes.append(d.site_xpos[toe_sites].copy())
    js = smal_joints(X[k]); errs.append(np.mean([np.linalg.norm(d.xpos[bid[j]] - js[j]) for j in bid]))
toes = np.array(toes); z_off = -(toes[:, :, 2] - toe_r).min(); Q[:, 2] += z_off; toes[:, :, 2] += z_off
qvel = np.gradient(Q[:, 7:], dt, axis=0); root_vel = np.gradient(Q[:, :3], dt, axis=0)
lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]; viol = ((Q[:, 7:] < lo) | (Q[:, 7:] > hi)).mean()
out = f'{HERE}/ref_smal_{name}_{clip}.npz'
np.savez(out, qpos=Q.astype(np.float32), qvel=qvel.astype(np.float32), root_vel=root_vel.astype(np.float32), toes=toes.astype(np.float32), dt=dt, frames=frames, leg_scale=1.0, mode='smal_fit')
print(f'{out}: {len(Q)} frames at {1/dt:.0f} Hz; MuJoCo-vs-SMAL joint position error {1000*np.mean(errs):.2f} mm (max {1000*np.max(errs):.2f}); limit violations {100*viol:.2f}%; root z mean {Q[:,2].mean():.3f}; peak joint speed {np.degrees(np.abs(qvel).max()):.0f} deg/s')
