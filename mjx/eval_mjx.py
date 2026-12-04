"""Evaluate a trained MJX policy unassisted and render a video.  python3 eval_mjx.py <run_dir> [--ref pace] [--seconds 6] [--video out.mp4]"""
import os, sys, argparse, functools, pickle, numpy as np, jax, jax.numpy as jp, mujoco
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('--ref', default='pace'); p.add_argument('--seconds', type=float, default=6.0); p.add_argument('--video', default=None); p.add_argument('--body', default=None); p.add_argument('--json', default=None); a = p.parse_args()
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.acme import running_statistics
from mjx_env import DogMimic, CTRL_HZ
ck = pickle.load(open(a.run + '/params.pkl', 'rb'))
if isinstance(ck, dict) and 'params' in ck: params, body = ck['params'], ck['body']
else: params, body = ck, 'dog'
body = a.body or body
env = DogMimic(ref=a.ref, body=body, max_steps=int(a.seconds * CTRL_HZ))
nets = ppo_networks.make_ppo_networks(env.observation_size, env.action_size, preprocess_observations_fn=running_statistics.normalize, policy_hidden_layer_sizes=(256, 256), value_hidden_layer_sizes=(256, 256))
policy = ppo_networks.make_inference_fn(nets)(params, deterministic=True)
reset = jax.jit(env.reset_at); step = jax.jit(env.step); act = jax.jit(policy)
rng = jax.random.PRNGKey(1); s = reset(rng, 0.0)     # start at the segment start
qpos_hist, rewards, toe_err, pose_err, tau_hist = [], [], [], [], []
for k in range(env.max_steps):
    a_, _ = act(s.obs, jax.random.PRNGKey(k)); s = step(s, a_)
    qpos_hist.append(np.array(s.pipeline_state.qpos)); rewards.append(float(s.reward))
    rq = np.array(env._ref_at(s.info['frame'])[3]); toe_err.append(np.linalg.norm(np.array(env.toes(s.pipeline_state)) - rq, axis=1).mean())
    rq_all = np.array(env._ref_at(s.info['frame'])[0]); pose_err.append(np.degrees(np.abs(np.array(s.pipeline_state.qpos[7:]) - rq_all[7:])).mean())
    tau_hist.append(np.abs(np.array(s.pipeline_state.ctrl)) / np.array(env.eff))
    if float(s.done) > 0: break
fell = bool(s.metrics['fell'] > 0); T = len(rewards) / CTRL_HZ
res = dict(body=body, ref=a.ref, survived_s=T, steps=len(rewards), fell=fell, reward=float(np.mean(rewards)), toe_err_mm=1000*float(np.mean(toe_err)), joint_err_deg=float(np.mean(pose_err)), torque_frac=float(np.mean(tau_hist)), distance_m=float(np.linalg.norm(qpos_hist[-1][:2]-qpos_hist[0][:2])))
if a.json: import json; json.dump(res, open(a.json, 'w'))
print(f'[{body}] unassisted {a.ref}: survived {T:.2f} s ({len(rewards)} steps){" then FELL" if fell else " (clip end / horizon)"}; mean reward {np.mean(rewards):.3f}; mean toe error {1000*np.mean(toe_err):.0f} mm; joint error {np.mean(pose_err):.1f} deg; torque {100*np.mean(tau_hist):.0f}% of limit; distance {np.linalg.norm(qpos_hist[-1][:2]-qpos_hist[0][:2]):.2f} m')
if a.video:
    import imageio
    m = env.m; d = mujoco.MjData(m); r = mujoco.Renderer(m, 480, 640); cam = mujoco.MjvCamera(); cam.distance = 2.0 if body == 'dog' else 1.5; cam.elevation = -15; cam.azimuth = 135
    frames = []
    for qp in qpos_hist[::2]:
        d.qpos[:] = qp; mujoco.mj_forward(m, d); cam.lookat[:] = qp[:3] + [0.1, 0, -0.15]; r.update_scene(d, cam); frames.append(r.render())
    imageio.mimsave(a.video, frames, fps=CTRL_HZ // 2); print('wrote', a.video)
