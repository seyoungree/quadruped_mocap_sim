"""Evaluate a train_smal.py agent headless on the CPU MuJoCo env: episode lengths / falls, qpos dump of the first episode
(for render_skinned.py and gait_analysis.py).   python -I eval_smal.py <run_dir> [--episodes 5] [--seconds 10]"""
import os, sys, glob, argparse, json, numpy as np, jax, jax.numpy as jnp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('--episodes', type=int, default=5); p.add_argument('--seconds', type=float, default=10); p.add_argument('--stochastic', action='store_true'); p.add_argument('--animal', default='dog'); p.add_argument('--clip', default='pace')
a = p.parse_args()
import loco_smal
from omegaconf import OmegaConf
from loco_mujoco.task_factories import ImitationFactory, CustomDatasetConf
from loco_mujoco.algorithms import AMPJax, PPOJax
pkl = glob.glob(f'{a.run}/*_saved.pkl')[0]; Algo = PPOJax if 'PPO' in os.path.basename(pkl) else AMPJax
agent_conf, agent_state = Algo.load_agent(pkl); algo = 'ppo' if Algo is PPOJax else 'amp'
traj = loco_smal.make_trajectory(a.animal, a.clip); name = f'Smal{a.animal.capitalize()}'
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
if not a.stochastic: ts = ts.replace(params={**ts.params, 'log_std': np.ones_like(ts.params['log_std']) * -np.inf})     # deterministic unless --stochastic
@jax.jit
def act(ts, obs, key): return pol.get_action_and_value(obs, ts, key)[0]
rng = jax.random.key(0); res = []; qpos0 = None; max_steps = int(a.seconds / env.dt)
for ep in range(a.episodes):
    obs = env.reset(); Q = [env._data.qpos.copy()]; R = 0.0; fell = False
    for t in range(max_steps):
        rng, k = jax.random.split(rng); action = np.asarray(act(ts, jnp.atleast_2d(jnp.asarray(obs)), k))[0]
        obs, r, absorbing, done, info = env.step(action); R += float(r); Q.append(env._data.qpos.copy())
        if absorbing: fell = True
        if absorbing or done: break
    res.append(dict(steps=t + 1, seconds=(t + 1) * env.dt, fell=fell, ret=R)); print(f'episode {ep}: {res[-1]["seconds"]:.2f} s, {"fell" if fell else "clip end / horizon"}, return {R:.2f}', flush=True)
    if qpos0 is None: qpos0 = np.array(Q)
summ = dict(algo=algo, run=a.run, mean_seconds=float(np.mean([r['seconds'] for r in res])), fell=float(np.mean([r['fell'] for r in res])), mean_return=float(np.mean([r['ret'] for r in res])), episodes=res)
json.dump(summ, open(f'{a.run}/eval.json', 'w'), indent=1); np.save(f'{a.run}/eval_qpos.npy', qpos0)
print(f'mean {summ["mean_seconds"]:.2f} s, fell {100*summ["fell"]:.0f}%  -> {a.run}/eval.json, eval_qpos.npy ({len(qpos0)} frames at {1/env.dt:.0f} Hz)')
