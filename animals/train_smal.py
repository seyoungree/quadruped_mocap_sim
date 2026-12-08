"""Train a SMAL ragdoll on its fitted mocap with LocoMuJoCo (MJX).  Two algorithms, one stack:
   --algo ppo : DeepMimic-style tracking (PPOJax + MimicReward + GoalTrajMimic)     - the "can this body balance" test
   --algo amp : AMP (AMPJax: discriminator style reward + velocity task reward)       - the actual goal
   python -I train_smal.py dog --algo ppo --smoke                       # tiny CPU run to check the loop turns over
   python -I train_smal.py dog --algo ppo --steps 2e8 --envs 2048       # GPU, ~1-2 h on a 4090
   python -I train_smal.py dog --algo amp --steps 2e8 --envs 2048
Saves <out>/<Algo>Jax_saved.pkl (load with <Algo>Jax.load_agent) and <out>/metrics.npz."""
import os, sys, time, argparse, numpy as np, jax
from omegaconf import OmegaConf
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
p = argparse.ArgumentParser(); p.add_argument('animal', nargs='?', default='dog'); p.add_argument('--algo', choices=['ppo', 'amp'], default='amp')
p.add_argument('--smoke', action='store_true'); p.add_argument('--steps', type=float, default=1e8); p.add_argument('--envs', type=int, default=1024); p.add_argument('--num_steps', type=int, default=32)
p.add_argument('--out', default=None); p.add_argument('--clip', default='pace'); p.add_argument('--vel_weight', type=float, default=0.3); p.add_argument('--seed', type=int, default=0)
a = p.parse_args()
import loco_smal
from loco_mujoco.task_factories import ImitationFactory, CustomDatasetConf
from loco_mujoco.algorithms import AMPJax, PPOJax
if a.smoke: a.envs, a.num_steps, a.steps = 4, 8, 4 * 8 * 3
name = f'MjxSmal{a.animal.capitalize()}'; traj = loco_smal.make_trajectory(a.animal, a.clip)
if a.algo == 'ppo':                                                                 # mimic reward needs site/body kinematics in the trajectory
    from loco_mujoco.datasets.humanoids.LAFAN1.load import extend_motion
    traj = extend_motion(f'Smal{a.animal.capitalize()}', OmegaConf.create(dict(env_params={})), traj, False)
    env, traj = ImitationFactory.make(name, custom_dataset_conf=CustomDatasetConf(traj), reward_type='MimicReward', goal_type='GoalTrajMimic',
                                      terminal_state_type='RootPoseTrajTerminalStateHandler', init_state_type='TrajInitialStateHandler')
else:
    env, traj = ImitationFactory.make(name, custom_dataset_conf=CustomDatasetConf(traj), reward_type='TargetVelocityTrajReward', goal_type='GoalTrajRootVelocity',
                                      terminal_state_type='RootPoseTrajTerminalStateHandler', init_state_type='TrajInitialStateHandler')
print('env', env.__class__.__name__, 'algo', a.algo, 'obs', env.info.observation_space.shape, 'act', env.info.action_space.shape, 'dt', env.dt, flush=True)
common = dict(task_factory=dict(name='ImitationFactory'), env_params=dict(env_name=name),
              num_envs=a.envs, num_steps=a.num_steps, total_timesteps=int(a.steps), lr=3e-4, weight_decay=0.0, anneal_lr=False, max_grad_norm=1.0,
              hidden_layers=[512, 256], activation='relu', init_std=0.3, learnable_std=True, len_obs_history=1, actor_obs_group=None, critic_obs_group=None,
              update_epochs=4, num_minibatches=4, gamma=0.99, gae_lambda=0.95, clip_eps=0.2, ent_coef=0.0, vf_coef=0.5,
              normalize_env=True, n_seeds=1, debug=False, validation=dict(active=False, num=1, num_steps=200, num_envs=4))
if a.algo == 'amp':
    common.update(disc_lr=1e-4, n_disc_epochs=2, disc_minibatch_size=min(1024, a.envs * a.num_steps // 2), disc_ent_coef=0.0, proportion_env_reward=a.vel_weight)
config = OmegaConf.create(dict(experiment=common)); Algo = AMPJax if a.algo == 'amp' else PPOJax
agent_conf = Algo.init_agent_conf(env, config)
if a.algo == 'amp':
    expert = env.create_dataset(); print('expert transitions', expert.observations.shape, flush=True); agent_conf = agent_conf.add_expert_dataset(expert)
agent_state = Algo.init_agent_state(env, agent_conf, jax.random.PRNGKey(a.seed))
train_fn = jax.jit(Algo.build_train_fn(env, agent_conf))
t0 = time.time(); out = train_fn(jax.random.PRNGKey(a.seed + 1), agent_state, traj); jax.block_until_ready(out)
print(f'trained {int(a.steps)} steps in {time.time()-t0:.0f} s ({int(a.steps)/(time.time()-t0):.0f} steps/s)', flush=True)
agent_state = out['agent_state']; metrics = out.get('training_metrics', None)
out_dir = a.out or f'{HERE}/runs/{a.algo}_{a.animal}_s{a.seed}'; os.makedirs(out_dir, exist_ok=True)
if metrics is not None:
    M = metrics[0] if isinstance(metrics, tuple) else metrics; Md = M.__dict__ if hasattr(M, '__dict__') else dict(M)
    arr = {k: np.asarray(v) for k, v in Md.items() if hasattr(v, 'shape')}; np.savez(f'{out_dir}/metrics.npz', **arr)
    print('last updates:', {k: v.ravel()[-3:].round(3).tolist() for k, v in arr.items()})
Algo.save_agent(out_dir, agent_conf, agent_state); print('saved', out_dir)
