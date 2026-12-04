"""DeepMimic-style motion-tracking environment for the dog in PyBullet.
Action = residual joint targets on the leg (and lumbar) pitch/roll joints, added to the reference pose; explicit PD at 1 kHz.
Reward = DeepMimic pose/velocity/end-effector/root terms vs the reference at the same phase. RSI + early termination."""
import sys, os, numpy as np, pybullet as pb
OUT = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], OUT] + sys.argv[1:]; sys.path.insert(0, OUT)
import simulate as S
from scipy.spatial.transform import Rotation as Rot

CTRL_HZ = 50; SUB = int(round(1 / (S.DT * CTRL_HZ)))          # 20 physics substeps per control step
ACT_SCALE = 0.5                                                  # rad
TOES = [10, 15, 19, 23]
ACT_LINKS = ('lumbar', 'FL_shoulder', 'FL_upper', 'FL_lower', 'FL_paw', 'FR_shoulder', 'FR_upper', 'FR_lower', 'FR_paw',
             'RL_thigh', 'RL_shin', 'RL_foot', 'RR_thigh', 'RR_shin', 'RR_foot')


class MimicEnv:
    def __init__(self, clip='dog_walk00', start=201, end=400, max_steps=200, seed=0):
        self.rng = np.random.default_rng(seed)
        self.urdf = S.armature_urdf(OUT + '/dog_wide.urdf')
        self.cl, self.dog = S.make_world(self.urdf)
        self.jid = [self.dog.jidx[n] for n in S.names]
        self.ref = S.Ref(clip, start); self.start, self.end, self.max_steps = start, end, max_steps
        self.act_idx = np.array([i for i, n in enumerate(S.names) if n.rsplit('_', 1)[0] in ACT_LINKS and n.endswith(('_pitch', '_roll'))])
        self.n_act = len(self.act_idx); self.KP = S.EXP_KP_SCALE * S.KP; self.KD = S.EXP_KD_SCALE * S.KD
        self.n_obs = 3 + 3 + 3 + 60 + 60 + 2 + self.n_act
        self.h_ref = float(np.mean(self.ref.pos[start:end, 2]))
        self.prev_a = np.zeros(self.n_act)

    # ---- helpers
    def _ref(self, t):
        pos, quat, q, vel, x = self.ref.at(t); return pos, quat, q, vel, x
    def _state(self):
        st = pb.getJointStates(self.dog.id, self.jid, physicsClientId=self.cl)
        q = np.array([s[0] for s in st]); qd = np.array([s[1] for s in st])
        pos, quat = self.dog.base_node0(); lv, av = pb.getBaseVelocity(self.dog.id, physicsClientId=self.cl)
        return q, qd, np.array(pos), np.array(quat), np.array(lv), np.array(av)
    def _obs(self, q, qd, pos, quat, lv, av, t):
        R = Rot.from_quat(quat).as_matrix()
        g = R.T @ np.array([0, 0, -1.]); lvb = R.T @ lv; avb = R.T @ av
        ph = 2 * np.pi * ((self.ref.start + t / S.REF_DT) % 60) / 60.0       # ~1 s gait phase proxy (stride ~ 60 frames)
        return np.concatenate([g, lvb, avb * 0.25, q, qd * 0.05, [np.sin(ph), np.cos(ph)], self.prev_a]).astype(np.float32)

    def reset(self, t0=None):
        self.t = 0.0 if t0 is None else t0
        f0 = self.rng.uniform(self.start, self.end - 60) if t0 is None else self.start + t0 / S.REF_DT
        self.ref.start = f0 - 0.0; self.t = 0.0
        pos, quat, q, vel, x = self._ref(0.0)
        i = int(x); qd = (self.ref.q[min(i + 1, self.ref.n - 1)] - self.ref.q[i]) / S.REF_DT
        self.dog.set_pose(pos, quat, dict(zip(S.names, q)))
        for j, v in zip(self.jid, qd): pb.resetJointState(self.dog.id, j, pb.getJointState(self.dog.id, j, physicsClientId=self.cl)[0], float(v), physicsClientId=self.cl)
        pb.resetBaseVelocity(self.dog.id, vel.tolist(), [0, 0, 0], physicsClientId=self.cl)
        self.prev_a = np.zeros(self.n_act); self.steps = 0
        return self._obs(*self._state(), self.t)

    def step(self, a):
        a = np.clip(np.asarray(a, float), -1, 1)
        _, _, qt_ref, _, _ = self._ref(self.t)
        qt = qt_ref.copy(); qt[self.act_idx] += ACT_SCALE * a
        for _ in range(SUB):
            st = pb.getJointStates(self.dog.id, self.jid, physicsClientId=self.cl)
            q = np.array([s[0] for s in st]); qd = np.array([s[1] for s in st])
            tau = np.clip(self.KP * (qt - q) - self.KD * qd, -S.EFF, S.EFF)
            pb.setJointMotorControlArray(self.dog.id, self.jid, pb.TORQUE_CONTROL, forces=tau.tolist(), physicsClientId=self.cl)
            pb.stepSimulation(physicsClientId=self.cl)
        self.t += 1.0 / CTRL_HZ; self.steps += 1; self.prev_a = a
        q, qd, pos, quat, lv, av = self._state()
        rpos, rquat, rq, rvel, x = self._ref(self.t)
        i = int(x); rqd = (self.ref.q[min(i + 1, self.ref.n - 1)] - self.ref.q[i]) / S.REF_DT
        kp = self.dog.keypoints()[TOES]; rkp = self.ref.P[i][TOES]
        # DeepMimic reward
        r_pose = np.exp(-2.0 * np.sum((q - rq) ** 2))
        r_vel = np.exp(-0.1 * np.sum((qd - rqd) ** 2))
        r_ee = np.exp(-40.0 * np.sum((kp - rkp) ** 2))
        yaw_err = (Rot.from_quat(quat) * Rot.from_quat(rquat).inv()).magnitude()
        r_root = np.exp(-10.0 * np.sum((pos - rpos) ** 2) - 2.0 * yaw_err ** 2)
        r = 0.5 * r_pose + 0.05 * r_vel + 0.25 * r_ee + 0.2 * r_root
        up = Rot.from_quat(quat).as_matrix()[:, 2]; tilt = np.degrees(np.arccos(np.clip(up[2], -1, 1)))
        fell = pos[2] < 0.6 * self.h_ref or tilt > 50 or np.linalg.norm(pos - rpos) > 0.5
        done = fell or self.steps >= self.max_steps or x >= self.ref.n - 2
        info = dict(fell=fell, r_pose=r_pose, r_ee=r_ee, r_root=r_root, toe_err=float(np.linalg.norm(kp - rkp, axis=1).mean()))
        return self._obs(q, qd, pos, quat, lv, av, self.t), float(r), bool(done), info


if __name__ == '__main__':
    import time
    env = MimicEnv(); o = env.reset(); print('obs', o.shape, 'act', env.n_act)
    t0 = time.time(); n = 0; R = 0; ep = 0; lens = []
    while time.time() - t0 < 20:
        o, r, d, info = env.step(np.zeros(env.n_act)); n += 1; R += r
        if d: lens.append(env.steps); ep += 1; env.reset()
    print(f'{n / (time.time() - t0):.0f} control steps/s; zero-action episodes: mean len {np.mean(lens):.1f} steps, mean reward/step {R / n:.3f}')
