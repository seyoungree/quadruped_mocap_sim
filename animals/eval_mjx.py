"""Evaluate a train_smal.py agent on the MJX env it was trained in (N parallel episodes on the GPU): episode lengths / falls, qpos dump of the first episode
(for render_skinned.py and gait_analysis.py).   python -I eval_smal.py <run_dir> [--episodes 5] [--seconds 10]"""
import os, sys, glob, argparse, json, numpy as np, jax, jax.numpy as jnp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('--episodes', type=int, default=256); p.add_argument('--seconds', type=float, default=10); p.add_argument('--stochastic', action='store_true'); p.add_argument('--animal', default='dog'); p.add_argument('--clip', default='pace')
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
for t in range(T):
    key, k = jax.random.split(key)
    st = step(st, act(ts, st.observation, k))
    ab = np.asarray(st.absorbing).astype(bool); dn = np.asarray(st.done).astype(bool)
    Q.append(np.asarray(st.data.qpos))
    length += alive; fell |= alive & ab; alive &= ~(ab | dn)
    if not alive.any(): break
sec = length * env.dt
print(f'MJX eval, {N} episodes, {"stochastic" if a.stochastic else "deterministic"}: mean {sec.mean():.2f} s, median {np.median(sec):.2f} s, fell {100*fell.mean():.0f}%')
best = int(np.argmax(length)); q = loco_smal.full_qpos(a.animal, np.stack(Q)[: length[best] + 1, best])
np.save(f'{a.run}/eval_mjx_qpos.npy', q)
print(f'saved episode {best} ({length[best] * env.dt:.2f} s, {"fell" if fell[best] else "no fall"}) -> {a.run}/eval_mjx_qpos.npy  {q.shape} at {1 / env.dt:.0f} Hz')
