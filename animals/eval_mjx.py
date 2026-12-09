"""Evaluate a train_smal.py agent on the MJX env it was trained in (N parallel episodes on the GPU): episode lengths / falls, qpos dump of the first episode
(for render_skinned.py and gait_analysis.py).   python -I eval_smal.py <run_dir> [--episodes 5] [--seconds 10]"""
import os, sys, glob, argparse, json, numpy as np, jax, jax.numpy as jnp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('--episodes', type=int, default=256); p.add_argument('--tag', default=''); p.add_argument('--ckpt', default=None); p.add_argument('--seconds', type=float, default=10); p.add_argument('--stochastic', action='store_true'); p.add_argument('--animal', default='dog'); p.add_argument('--clip', default='pace')
a = p.parse_args()
RA = json.load(open(f'{a.run}/run_args.json')) if os.path.exists(f'{a.run}/run_args.json') else {}   # written by train_smal.py: task, clips, SMAL_* settings
for k, v in RA.get('env_vars', {}).items(): os.environ.setdefault(k, v)
task = RA.get('task', 'clip'); clip = RA.get('clip', a.clip)
import loco_smal
from loco_mujoco.algorithms import AMPJax, PPOJax
pkl = a.ckpt or glob.glob(f'{a.run}/*_saved.pkl')[0]; Algo = PPOJax if 'PPO' in os.path.basename(pkl) else AMPJax
agent_conf, agent_state = Algo.load_agent(pkl); algo = 'ppo' if Algo is PPOJax else 'amp'
env, traj = loco_smal.make_env(a.animal, algo, task, clip)
from loco_mujoco.algorithms.common.policies import PPOPolicy
pol = PPOPolicy(agent_conf.network); ts = agent_state.train_state
if agent_conf.config.experiment.n_seeds > 1: ts = jax.tree.map(lambda x: x[0], ts)
if not a.stochastic: ts = ts.replace(params={**ts.params, 'log_std': np.ones_like(ts.params['log_std']) * -np.inf})
N = a.episodes; T = int(a.seconds / env.dt)
reset = jax.jit(jax.vmap(env.mjx_reset)); step = jax.jit(jax.vmap(env.mjx_step))
@jax.jit
def act(ts, obs, key): return pol.get_action_and_value(obs, ts, key)[0]
key = jax.random.PRNGKey(0); key, k = jax.random.split(key)
st = reset(jax.random.split(k, N))
alive = np.ones(N, bool); length = np.zeros(N, int); fell = np.zeros(N, bool)
Q = [np.asarray(st.data.qpos)]
xy0 = Q[0][:, :2].copy(); xy_end = xy0.copy(); zsum = np.zeros(N)
path = np.zeros(N)
if task == 'cmd': cmd = np.asarray(st.observation)[:, np.asarray(env.obs_container['GoalRandomRootVelocity'].obs_ind)]   # (vx, vy, yaw rate) per episode
for t in range(T):
    key, k = jax.random.split(key)
    st = step(st, act(ts, st.observation, k))
    ab = np.asarray(st.absorbing).astype(bool); dn = np.asarray(st.done).astype(bool)
    Q.append(np.asarray(st.data.qpos))
    qp = Q[-2]; xy_end[alive] = qp[alive, :2]; zsum += np.where(alive, qp[:, 2], 0)
    if len(Q) >= 3: path += np.where(alive, np.linalg.norm(Q[-2][:, :2] - Q[-3][:, :2], axis=1), 0)     # the env auto-resets on done, so the post-step frame of a finished episode is a fresh start: measure on the frame before
    length += alive; fell |= alive & ab; alive &= ~(ab | dn)
    if not alive.any(): break
sec = length * env.dt
zmean = zsum / np.maximum(length, 1); head = f'MJX eval{" " + a.tag if a.tag else ""}, {N} episodes, {"stochastic" if a.stochastic else "deterministic"}: mean {sec.mean():.2f} s, fell {100*fell.mean():.0f}%'
if task == 'cmd':
    v = path / np.maximum((length - 1) * env.dt, 1e-6); err = np.abs(v - np.hypot(cmd[:, 0], cmd[:, 1]))
    print(f'{head} | speed error {err.mean():.2f} m/s | pelvis height {zmean.mean():.3f} m', flush=True)
    edges = [0.6, 1.2, 1.8, 2.4, 3.01]
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (cmd[:, 0] >= lo) & (cmd[:, 0] < hi)
        if b.any(): print(f'   commanded {lo:.1f}-{min(hi, 3.0):.1f} m/s: achieved {v[b].mean():.2f} m/s, fell {100*fell[b].mean():.0f}%  ({b.sum()} episodes)', flush=True)
else:
    ref = np.load(f'{loco_smal.HERE}/ref_smal_{a.animal}_{clip.split(",")[0]}.npz'); rq = ref['qpos']; rdt = float(ref['dt'])
    ref_speed = np.linalg.norm(rq[-1, :2] - rq[0, :2]) / ((len(rq) - 1) * rdt); ref_z = rq[:, 2].mean()
    speed = np.linalg.norm(xy_end - xy0, axis=1) / np.maximum(length * env.dt, 1e-6)
    print(f'{head} | speed {speed.mean():.2f} m/s (ref {ref_speed:.2f}) | pelvis height {zmean.mean():.3f} m (ref {ref_z:.3f})', flush=True)
best = int(np.argmax(length)); q = loco_smal.full_qpos(a.animal, np.stack(Q)[: length[best], best])
qf = f'{a.run}/eval_mjx_qpos{"_" + a.tag if a.tag else ""}.npy'; np.save(qf, q)
def _smooth(qh, dt):                                     # mean |joint acceleration| (deg/s^2) and |jerk| (deg/s^3) over the moving hinges
    qh = qh[:, np.abs(qh).sum(0) > 0]
    return np.degrees(np.abs(np.diff(qh, 2, axis=0))).mean() / dt**2, np.degrees(np.abs(np.diff(qh, 3, axis=0))).mean() / dt**3
if len(q) > 4:
    acc, jerk = _smooth(q[:, 7:], env.dt)
    rf = np.load(f'{loco_smal.HERE}/ref_smal_{a.animal}_{clip.split(",")[0]}.npz'); racc, rjerk = _smooth(rf['qpos'][:, 7:], float(rf['dt']))
    print(f'smoothness: joint acc {acc:.0f} deg/s^2 ({acc / racc:.1f}x ref), jerk {jerk:.0f} deg/s^3 ({jerk / rjerk:.1f}x ref)', flush=True)
print(f'saved episode {best} ({length[best] * env.dt:.2f} s, {"fell" if fell[best] else "no fall"}) -> {qf}  {q.shape} at {1 / env.dt:.0f} Hz')

clips = [c.strip() for c in clip.split(',') if c.strip()]
if task == 'clip' and len(clips) > 1:                     # per-clip breakdown: which clip each episode started in (nearest reference frame), speed, falls, smoothness
    Qs = np.stack(Q); refs = [loco_smal._load_clip(a.animal, c) for c in clips]
    allq = np.concatenate([r[0][:, 7:] for r in refs]); owner = np.concatenate([np.full(len(r[0]), k) for k, r in enumerate(refs)])
    cid = owner[np.argmin(((Qs[0][:, None, 7:] - allq[None]) ** 2).sum(-1), axis=1)]
    print('per-clip:', flush=True)
    for k, c in enumerate(clips):
        b = np.where(cid == k)[0]
        if not len(b): continue
        rq, _, rdt = refs[k]; rspeed = np.linalg.norm(rq[-1, :2] - rq[0, :2]) / ((len(rq) - 1) * rdt); _, rjerk = _smooth(rq[:, 7:], rdt)
        sp = [np.linalg.norm(Qs[length[i] - 1, i, :2] - Qs[0, i, :2]) / max((length[i] - 1) * env.dt, 1e-6) for i in b if length[i] > 1]
        jk = [_smooth(Qs[:length[i], i, 7:], env.dt)[1] for i in b if length[i] > 5]
        bi = int(b[np.argmax(length[b])]); qc = loco_smal.full_qpos(a.animal, Qs[:length[bi], bi])     # longest episode of this clip, for a per-gait video
        np.save(f'{a.run}/eval_mjx_qpos{"_" + a.tag if a.tag else ""}_{c}.npy', qc)
        print(f'   clip {c:11s} {len(b):3d} eps | speed {np.mean(sp):.2f} m/s (ref {rspeed:.2f}) | fell {100 * fell[b].mean():3.0f}% | jerk {np.mean(jk) / rjerk if jk else float("nan"):.1f}x ref', flush=True)
