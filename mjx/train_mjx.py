"""Brax PPO on the MJX dog tracking env (GPU).  python3 train_mjx.py <out_dir> [--ref pace] [--steps 50_000_000] [--envs 2048] [--body dog|go2|go2_wb|go2_s075|go2_s125] [--smoke]"""
import os, sys, time, argparse, functools, pickle, numpy as np, jax
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--ref', default='pace'); p.add_argument('--steps', type=int, default=50_000_000)
p.add_argument('--envs', type=int, default=2048); p.add_argument('--body', default='dog'); p.add_argument('--smoke', action='store_true'); a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
from brax.training.agents.ppo import train as ppo, networks as ppo_networks
from mjx_env import DogMimic
env = DogMimic(ref=a.ref, body=a.body); print('body', a.body, 'obs', env.observation_size, 'act', env.action_size, flush=True)
if a.smoke:
    kw = dict(num_timesteps=4000, num_envs=4, episode_length=200, num_minibatches=2, unroll_length=5, batch_size=4, num_updates_per_batch=1, num_evals=2, num_eval_envs=4)
else:
    kw = dict(num_timesteps=a.steps, num_envs=a.envs, episode_length=200, unroll_length=20, num_minibatches=32, num_updates_per_batch=4,
              batch_size=256, num_evals=20, num_eval_envs=256, discounting=0.97, learning_rate=3e-4, entropy_cost=1e-3, normalize_observations=True,
              reward_scaling=1.0, action_repeat=1, max_devices_per_host=1)
nets = functools.partial(ppo_networks.make_ppo_networks, policy_hidden_layer_sizes=(256, 256), value_hidden_layer_sizes=(256, 256))
log = open(a.out + '/log.csv', 'a'); t0 = time.time()
def progress(steps, metrics):
    r = metrics.get('eval/episode_reward', float('nan')); L = metrics.get('eval/avg_episode_length', float('nan'))
    line = f'{steps},{time.time()-t0:.0f},{float(r):.2f},{float(L):.1f}'; log.write(line + '\n'); log.flush(); print('steps,sec,eval_return,eval_len:', line, flush=True)
make_inference, params, _ = ppo.train(environment=env, network_factory=nets, progress_fn=progress, seed=0, **kw)
pickle.dump(dict(params=params, body=a.body, ref=a.ref), open(a.out + '/params.pkl', 'wb')); print('saved', a.out + '/params.pkl', 'devices:', jax.devices())
