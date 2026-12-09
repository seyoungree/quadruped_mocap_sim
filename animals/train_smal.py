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
p.add_argument('--out', default=None); p.add_argument('--chunks', type=int, default=20); p.add_argument('--clip', default='pace'); p.add_argument('--vel_weight', type=float, default=0.3); p.add_argument('--seed', type=int, default=0)
p.add_argument('--task', choices=['clip', 'cmd'], default='clip'); p.add_argument('--disc_lr', type=float, default=1e-4)       # cmd: AMP on all --clip clips with a random commanded velocity
a = p.parse_args()
import loco_smal
from loco_mujoco.task_factories import ImitationFactory, CustomDatasetConf
from loco_mujoco.algorithms import AMPJax, PPOJax
if a.smoke: a.envs, a.num_steps, a.steps, a.chunks = 4, 8, 4 * 8 * 3, 3
name = f'MjxSmal{a.animal.capitalize()}'
env, traj = loco_smal.make_env(a.animal, a.algo, a.task, a.clip)
print('env', env.__class__.__name__, 'algo', a.algo, 'task', a.task, 'clips', a.clip, 'obs', env.info.observation_space.shape, 'act', env.info.action_space.shape, 'dt', env.dt, flush=True)
common = dict(task_factory=dict(name='ImitationFactory'), env_params=dict(env_name=name),
              num_envs=a.envs, num_steps=a.num_steps, total_timesteps=int(a.steps) // a.chunks, lr=3e-4, weight_decay=0.0, anneal_lr=False, max_grad_norm=1.0,
              hidden_layers=[512, 256], activation='relu', init_std=0.3, learnable_std=True, len_obs_history=1, actor_obs_group=None, critic_obs_group=None,
              update_epochs=4, num_minibatches=4, gamma=0.99, gae_lambda=0.95, clip_eps=0.2, ent_coef=0.0, vf_coef=0.5,
              normalize_env=True, n_seeds=1, debug=False, validation=dict(active=False, num=1, num_steps=200, num_envs=4))
if a.algo == 'amp':
    common.update(disc_lr=a.disc_lr, n_disc_epochs=2, disc_minibatch_size=min(1024, a.envs * a.num_steps // 2), disc_ent_coef=0.0, proportion_env_reward=a.vel_weight)
config = OmegaConf.create(dict(experiment=common)); Algo = AMPJax if a.algo == 'amp' else PPOJax
agent_conf = Algo.init_agent_conf(env, config)
if a.task == 'cmd':                                                               # the discriminator must not see the command (expert data has none)
    agent_conf, drop = loco_smal.masked_discriminator(agent_conf, env)
    print('command ranges', loco_smal.command_ranges(), '| discriminator ignores obs', list(drop), flush=True)
if a.algo == 'amp':
    expert = env.create_dataset(); print('expert transitions', expert.observations.shape, flush=True); agent_conf = agent_conf.add_expert_dataset(expert)
agent_state = Algo.init_agent_state(env, agent_conf, jax.random.PRNGKey(a.seed))
train_fn = jax.jit(Algo.build_train_fn(env, agent_conf))
out_dir = a.out or f'{HERE}/runs/{a.algo}_{a.animal}_s{a.seed}'; os.makedirs(out_dir, exist_ok=True)
import json; json.dump(dict(vars(a), env_vars={k: v for k, v in os.environ.items() if k.startswith('SMAL_')}), open(f'{out_dir}/run_args.json', 'w'), indent=1)
log = open(f'{out_dir}/progress.csv', 'w'); log.write('chunk,steps,elapsed_s,steps_per_s,ep_len,ep_return\n'); log.flush()
t0 = time.time(); hist = {}; rng = jax.random.PRNGKey(a.seed + 1)
for c in range(a.chunks):                                                            # train in chunks: progress + checkpoint after each
    rng, k = jax.random.split(rng); tc = time.time()
    out = train_fn(k, agent_state, traj); jax.block_until_ready(out); agent_state = out['agent_state']
    M = out.get('training_metrics', None); M = M[0] if isinstance(M, tuple) else M; Md = M.__dict__ if hasattr(M, '__dict__') else dict(M)
    arr = {kk: np.asarray(v) for kk, v in Md.items() if hasattr(v, 'shape')}
    for kk, v in arr.items(): hist.setdefault(kk, []).append(v)
    steps = (c + 1) * (int(a.steps) // a.chunks); el = time.time() - t0
    ep_len = float(np.nanmean(arr['mean_episode_length'].ravel()[-10:])) if 'mean_episode_length' in arr else float('nan')
    ep_ret = float(np.nanmean(arr['mean_episode_return'].ravel()[-10:])) if 'mean_episode_return' in arr else float('nan')
    print(f'[{c+1}/{a.chunks}] {steps/1e6:.0f}M steps  {el/60:.1f} min  {steps/el:.0f} steps/s  ep_len {ep_len:.1f} ({ep_len*env.dt:.2f} s)  ep_return {ep_ret:.2f}', flush=True)
    log.write(f'{c+1},{steps},{el:.0f},{steps/el:.0f},{ep_len:.2f},{ep_ret:.3f}\n'); log.flush()
    np.savez(f'{out_dir}/metrics.npz', **{kk: np.concatenate([np.asarray(x).reshape(-1) for x in v]) for kk, v in hist.items()})
    Algo.save_agent(out_dir, agent_conf, agent_state)
    import glob, shutil; os.makedirs(f'{out_dir}/ckpt', exist_ok=True)                  # keep every chunk's agent, not only the latest
    for f in glob.glob(f'{out_dir}/*_saved.pkl'): shutil.copy(f, f'{out_dir}/ckpt/chunk_{c+1:02d}_' + os.path.basename(f))
print(f'trained {int(a.steps)} steps in {time.time()-t0:.0f} s ({int(a.steps)/(time.time()-t0):.0f} steps/s)', flush=True); print('saved', out_dir)
