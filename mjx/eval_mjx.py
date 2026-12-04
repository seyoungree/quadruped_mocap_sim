"""Evaluate a trained MJX policy unassisted and render a video.  python3 eval_mjx.py <run_dir> [--ref pace] [--seconds 6] [--video out.mp4]"""
import os, sys, argparse, functools, pickle, numpy as np, jax, jax.numpy as jp, mujoco
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('--ref', default='pace'); p.add_argument('--seconds', type=float, default=6.0); p.add_argument('--video', default=None); a = p.parse_args()
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.acme import running_statistics
from mjx_env import DogMimic, CTRL_HZ
env = DogMimic(ref=a.ref, max_steps=int(a.seconds * CTRL_HZ))
params = pickle.load(open(a.run + '/params.pkl', 'rb'))
nets = ppo_networks.make_ppo_networks(env.observation_size, env.action_size, preprocess_observations_fn=running_statistics.normalize, policy_hidden_layer_sizes=(256, 256), value_hidden_layer_sizes=(256, 256))
policy = ppo_networks.make_inference_fn(nets)(params, deterministic=True)
reset = jax.jit(env.reset_at); step = jax.jit(env.step); act = jax.jit(policy)
rng = jax.random.PRNGKey(1); s = reset(rng, 0.0)     # start at the segment start
qpos_hist, rewards, toe_err = [], [], []
for k in range(env.max_steps):
    a_, _ = act(s.obs, jax.random.PRNGKey(k)); s = step(s, a_)
    qpos_hist.append(np.array(s.pipeline_state.qpos)); rewards.append(float(s.reward))
    rq = np.array(env._ref_at(s.info['frame'])[3]); toe_err.append(np.linalg.norm(np.array(s.pipeline_state.xpos[env.toe_bid]) - rq, axis=1).mean())
    if float(s.done) > 0: break
fell = bool(s.metrics['fell'] > 0); T = len(rewards) / CTRL_HZ
print(f'unassisted {a.ref}: survived {T:.2f} s ({len(rewards)} steps){" then FELL" if fell else " (clip end / horizon)"}; mean reward {np.mean(rewards):.3f}; mean toe error {1000*np.mean(toe_err):.0f} mm; distance {np.linalg.norm(qpos_hist[-1][:2]-qpos_hist[0][:2]):.2f} m')
if a.video:
    import imageio
    m = env.m; d = mujoco.MjData(m); r = mujoco.Renderer(m, 480, 640); cam = mujoco.MjvCamera(); cam.distance = 2.0; cam.elevation = -15; cam.azimuth = 135
    frames = []
    for qp in qpos_hist[::2]:
        d.qpos[:] = qp; mujoco.mj_forward(m, d); cam.lookat[:] = qp[:3] + [0.1, 0, -0.15]; r.update_scene(d, cam); frames.append(r.render())
    imageio.mimsave(a.video, frames, fps=CTRL_HZ // 2); print('wrote', a.video)
