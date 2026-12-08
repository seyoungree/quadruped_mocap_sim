"""Evaluate a train_smal.py agent on the MJX env it was trained in (N parallel episodes on the GPU): episode lengths / falls, qpos dump of the first episode
(for render_skinned.py and gait_analysis.py).   python -I eval_smal.py <run_dir> [--episodes 5] [--seconds 10]"""
import os, sys, glob, argparse, json, numpy as np, jax, jax.numpy as jnp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('--episodes', type=int, default=256); p.add_argument('--tag', default=''); p.add_argument('--seconds', type=float, default=10); p.add_argument('--stochastic', action='store_true'); p.add_argument('--animal', default='dog'); p.add_argument('--clip', default='pace')
a = p.parse_args()
import loco_smal
from omegaconf import OmegaConf
from loco_mujoco.task_factories import ImitationFactory, CustomDatasetConf
from loco_mujoco.algorithms import AMPJax, PPOJax
pkl = glob.glob(f'{a.run}/*_saved.pkl')[0]; Algo = PPOJax if 'PPO' in os.path.basename(pkl) else AMPJax
agent_conf, agent_state = Algo.load_agent(pkl); algo = 'ppo' if Algo is PPOJax else 'amp'
traj = loco_smal.make_trajectory(a.animal, a.clip); name = f'MjxSmal{a.animal.capitalize()}'
if algo == 'ppo':
    from loco_mujoco.datasets.humanoids.LAFAN1.load import extend_motion
    traj = extend_motion(name, OmegaConf.create(dict(env_params={})), traj, False)
    env, traj = ImitationFactory.make(name, custom_dataset_conf=CustomDatasetConf(traj), reward_type='MimicReward', goal_type='GoalTrajMimic',
                                      terminal_state_type='RootPoseTrajTerminalStateHandler', init_state_type='TrajInitialStateHandler')
else:
    env, traj = ImitationFactory.make(name, custom_dataset_conf=CustomDatasetConf(traj), reward_type='TargetVelocityTrajReward', goal_type='GoalTrajRootVelocity',
                                      terminal_state_type='RootPoseTrajTerminalStateHandler', init_state_type='TrajInitialStateHandler')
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
for t in range(T):
    key, k = jax.random.split(key)
    st = step(st, act(ts, st.observation, k))
    ab = np.asarray(st.absorbing).astype(bool); dn = np.asarray(st.done).astype(bool)
    Q.append(np.asarray(st.data.qpos))
    qp = Q[-2]; xy_end[alive] = qp[alive, :2]; zsum += np.where(alive, qp[:, 2], 0)     # the env auto-resets on done, so the post-step frame of a finished episode is a fresh start: measure on the frame before
    length += alive; fell |= alive & ab; alive &= ~(ab | dn)
    if not alive.any(): break
sec = length * env.dt
ref = np.load(f'{loco_smal.HERE}/ref_smal_{a.animal}_{a.clip}.npz'); rq = ref['qpos']; rdt = float(ref['dt'])
ref_speed = np.linalg.norm(rq[-1, :2] - rq[0, :2]) / ((len(rq) - 1) * rdt); ref_z = rq[:, 2].mean()
speed = np.linalg.norm(xy_end - xy0, axis=1) / np.maximum(length * env.dt, 1e-6); zmean = zsum / np.maximum(length, 1)
print(f'MJX eval{" " + a.tag if a.tag else ""}, {N} episodes, {"stochastic" if a.stochastic else "deterministic"}: mean {sec.mean():.2f} s, fell {100*fell.mean():.0f}% | '
      f'speed {speed.mean():.2f} m/s (ref {ref_speed:.2f}) | pelvis height {zmean.mean():.3f} m (ref {ref_z:.3f})', flush=True)
best = int(np.argmax(length)); q = loco_smal.full_qpos(a.animal, np.stack(Q)[: length[best], best])
qf = f'{a.run}/eval_mjx_qpos{"_" + a.tag if a.tag else ""}.npy'; np.save(qf, q)
print(f'saved episode {best} ({length[best] * env.dt:.2f} s, {"fell" if fell[best] else "no fall"}) -> {qf}  {q.shape} at {1 / env.dt:.0f} Hz')
