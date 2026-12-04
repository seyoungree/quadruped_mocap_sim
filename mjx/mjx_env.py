"""DeepMimic tracking env for the dog in MuJoCo MJX (JAX), for GPU training with Brax PPO.
Mirrors mimic_env.py: 50 Hz residual actions on 30 leg/lumbar joints, explicit PD per 2 ms substep, DeepMimic reward, RSI."""
import os, numpy as np, jax, jax.numpy as jp, mujoco
from mujoco import mjx
from brax import base
from brax.envs.base import Env, State
HERE = os.path.dirname(os.path.abspath(__file__))
CTRL_HZ, ACT_SCALE = 50, 0.5
# bodies for the morphology-gap study: same reward, same policy architecture, same training budget
BODIES = {
    'dog':      dict(xml='dog_mjx.xml', tables='mjx_tables.npz', toe_bodies=['FL_paw', 'FR_paw', 'RL_foot', 'RR_foot'], ref='ref_{ref}.npz'),
    'go2':      dict(xml='go2_mjx.xml', tables='go2_tables.npz', toe_sites=['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot'], ref='ref_go2_fourleg_{ref}.npz'),
    'go2_wb':   dict(xml='go2_mjx.xml', tables='go2_tables.npz', toe_sites=['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot'], ref='ref_go2_wholebody_{ref}.npz'),
    'go2_s075': dict(xml='go2_s075_mjx.xml', tables='go2_s075_tables.npz', toe_sites=['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot'], ref='ref_go2_s075_fourleg_{ref}.npz'),
    'go2_s125': dict(xml='go2_s125_mjx.xml', tables='go2_s125_tables.npz', toe_sites=['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot'], ref='ref_go2_s125_fourleg_{ref}.npz'),
}


def quat_rotate_inv(q, v):            # q wxyz, rotate v by q^-1
    w, x, y, z = q[0], q[1], q[2], q[3]
    qv = jp.array([x, y, z]); t = 2.0 * jp.cross(qv, v)
    return v - w * t + jp.cross(qv, t)


def quat_mul(a, b):
    aw, ax, ay, az = a; bw, bx, by, bz = b
    return jp.array([aw*bw - ax*bx - ay*by - az*bz, aw*bx + ax*bw + ay*bz - az*by, aw*by - ax*bz + ay*bw + az*bx, aw*bz + ax*by - ay*bx + az*bw])


class DogMimic(Env):
    def __init__(self, ref='pace', body='dog', max_steps=200, start_margin=60):
        B = BODIES[body]; self.body = body
        self.m = mujoco.MjModel.from_xml_path(HERE + '/' + B['xml']); self.mx = mjx.put_model(self.m)
        self.n_sub = int(round(1 / (self.m.opt.timestep * CTRL_HZ)))
        T = np.load(HERE + '/' + B['tables']); self.kp, self.kd, self.eff = (jp.array(T[k]) for k in ('kp', 'kd', 'eff'))
        self.act_idx = jp.array(T['act_idx']); self.n_act = len(T['act_idx'])
        R = np.load(HERE + '/' + B['ref'].format(ref=ref)); self.ref_qpos, self.ref_qvel, self.ref_rootvel, self.ref_toes = (jp.array(R[k]) for k in ('qpos', 'qvel', 'root_vel', 'toes'))
        self.ref_dt = float(R['dt']); self.n_ref = len(R['qpos']); self.max_steps = max_steps; self.start_margin = start_margin
        self.h_ref = float(np.mean(R['qpos'][:, 2]))
        if 'toe_bodies' in B:       # dog: toe keypoint ~ paw body position (small bias)
            self.toe_bid = jp.array([mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, b) for b in B['toe_bodies']]); self.toe_from = 'body'
        else:                       # go2: foot sites at the calf end
            self.toe_bid = jp.array([mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, b) for b in B['toe_sites']]); self.toe_from = 'site'
        self.nq = self.m.nq - 7
        self.n_obs = 3 + 3 + 3 + 2 * self.nq + 2 + self.n_act

    def toes(self, d): return d.xpos[self.toe_bid] if self.toe_from == 'body' else d.site_xpos[self.toe_bid]

    # --- Brax Env API
    @property
    def observation_size(self): return self.n_obs
    @property
    def action_size(self): return self.n_act
    @property
    def backend(self): return 'mjx'

    def _ref_at(self, f):
        f = jp.clip(f, 0, self.n_ref - 1.001); i = jp.floor(f).astype(int); a = f - i
        return ((1 - a) * self.ref_qpos[i] + a * self.ref_qpos[i + 1], self.ref_qvel[i], self.ref_rootvel[i], self.ref_toes[i])

    def _obs(self, d, f, prev_a):
        q = d.qpos[7:]; qd = d.qvel[6:]; quat = d.qpos[3:7]
        g = quat_rotate_inv(quat, jp.array([0, 0, -1.])); lv = quat_rotate_inv(quat, d.qvel[:3]); av = quat_rotate_inv(quat, d.qvel[3:6])
        ph = 2 * jp.pi * (f % 60) / 60.0
        return jp.concatenate([g, lv, av * 0.25, q, qd * 0.05, jp.array([jp.sin(ph), jp.cos(ph)]), prev_a])

    def reset(self, rng):
        rng, r1 = jax.random.split(rng)
        f0 = jax.random.uniform(r1, (), minval=0.0, maxval=self.n_ref - self.start_margin)
        return self.reset_at(rng, f0)

    def reset_at(self, rng, f0):
        f0 = jp.asarray(f0, jp.float32); qpos, qvel, rv, _ = self._ref_at(f0)
        d = mjx.make_data(self.mx); d = d.replace(qpos=qpos, qvel=jp.concatenate([rv, jp.zeros(3), qvel])); d = mjx.forward(self.mx, d)
        prev_a = jp.zeros(self.n_act); obs = self._obs(d, f0, prev_a)
        info = dict(frame=f0, steps=jp.zeros((), int), prev_a=prev_a, rng=rng)
        return State(pipeline_state=d, obs=obs, reward=jp.zeros(()), done=jp.zeros(()), metrics=dict(r_pose=jp.zeros(()), r_ee=jp.zeros(()), r_root=jp.zeros(()), fell=jp.zeros(())), info=info)

    def step(self, state, action):
        a = jp.clip(action, -1, 1); d = state.pipeline_state; f = state.info['frame']
        qt = self._ref_at(f)[0][7:]; qt = qt.at[self.act_idx].add(ACT_SCALE * a)
        def sub(d, _):
            tau = jp.clip(self.kp * (qt - d.qpos[7:]) - self.kd * d.qvel[6:], -self.eff, self.eff)
            d = mjx.step(self.mx, d.replace(ctrl=tau)); return d, None
        d, _ = jax.lax.scan(sub, d, None, self.n_sub)
        f1 = f + (1.0 / CTRL_HZ) / self.ref_dt
        rqpos, rqvel, _, rtoes = self._ref_at(f1)
        q, qd, pos, quat = d.qpos[7:], d.qvel[6:], d.qpos[:3], d.qpos[3:7]
        toes = self.toes(d)
        r_pose = jp.exp(-2.0 * jp.sum((q - rqpos[7:]) ** 2)); r_vel = jp.exp(-0.1 * jp.sum((qd - rqvel) ** 2))
        r_ee = jp.exp(-40.0 * jp.sum((toes - rtoes) ** 2))
        qerr = quat_mul(quat, rqpos[3:7] * jp.array([1, -1, -1, -1])); yaw_err = 2 * jp.arccos(jp.clip(jp.abs(qerr[0]), 0, 1))
        r_root = jp.exp(-10.0 * jp.sum((pos - rqpos[:3]) ** 2) - 2.0 * yaw_err ** 2)
        reward = 0.5 * r_pose + 0.05 * r_vel + 0.25 * r_ee + 0.2 * r_root
        up_z = 1 - 2 * (quat[1] ** 2 + quat[2] ** 2)
        fell = (pos[2] < 0.6 * self.h_ref) | (up_z < jp.cos(jp.radians(50))) | (jp.linalg.norm(pos - rqpos[:3]) > 0.5) | (~jp.isfinite(pos).all())
        steps = state.info['steps'] + 1
        done = fell | (steps >= self.max_steps) | (f1 >= self.n_ref - 2)
        obs = self._obs(d, f1, a)
        info = dict(state.info, frame=f1, steps=steps, prev_a=a)
        metrics = dict(state.metrics, r_pose=r_pose, r_ee=r_ee, r_root=r_root, fell=fell.astype(jp.float32))
        return state.replace(pipeline_state=d, obs=obs, reward=reward, done=done.astype(jp.float32), metrics=metrics, info=info)


if __name__ == '__main__':
    import time, sys
    body = sys.argv[1] if len(sys.argv) > 1 else 'dog'
    env = DogMimic(body=body); print(body, 'obs', env.observation_size, 'act', env.action_size, 'substeps', env.n_sub, 'ref frames', env.n_ref, 'h_ref %.3f' % env.h_ref)
    rng = jax.random.PRNGKey(0); t0 = time.time()
    reset = jax.jit(env.reset); step = jax.jit(env.step)
    s = reset(rng); print('reset compiled %.0fs' % (time.time() - t0), 'height', float(s.pipeline_state.qpos[2]))
    t0 = time.time(); s = step(s, jp.zeros(env.action_size)); print('step compiled %.0fs' % (time.time() - t0))
    t0 = time.time(); R = []; 
    for k in range(60):
        s = step(s, jp.zeros(env.action_size)); R.append(float(s.reward))
        if float(s.done) > 0: print('done at step', k + 1, 'fell', float(s.metrics['fell'])); break
    print('zero-action: %d steps, mean reward %.3f, %.1f ms/step (CPU, 1 env)' % (len(R), np.mean(R), 1000 * (time.time() - t0) / len(R)))
