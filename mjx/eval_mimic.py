"""Evaluate a DeepMimic PPO checkpoint unassisted in PyBullet.  python eval_mimic.py runs/pace_v1 [best|latest] [gif]"""
import sys, os, numpy as np, torch
OUT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OUT)
run = sys.argv[1]; which = sys.argv[2] if len(sys.argv) > 2 else 'best'; gif = sys.argv[3] if len(sys.argv) > 3 else None
sys.argv = [sys.argv[0]]
import mimic_env as ME, simulate as S
from train_mimic import Policy, RunningNorm

env = ME.MimicEnv(max_steps=400)
ck = torch.load(f'{run}/{which}.pt', weights_only=False)
pol = Policy(env.n_obs, env.n_act); pol.load_state_dict(ck['sd']); norm = RunningNorm(env.n_obs)
norm.mean, norm.M2, norm.n = ck['norm']['mean'], ck['norm']['M2'], ck['norm']['n']
print('checkpoint iteration', ck['it'])
frames = []
for t0 in [0.0, 1.0, 2.0]:
    o = env.reset(t0=t0); heading = 0.0; toe, n = [], 0
    for k in range(400):
        with torch.no_grad(): a = pol.pi(torch.as_tensor(norm(o), dtype=torch.float32)).numpy()
        o, r, done, info = env.step(a); toe.append(info['toe_err']); n += 1
        if t0 == 0.0 and gif and k % 2 == 0 and len(frames) < 150: S.render(env.cl, env.dog, heading, frames)
        if done: break
    print(f'start +{t0:.0f}s: survived {n/ME.CTRL_HZ:.2f} s ({n} steps), fell={bool(info["fell"])}, mean toe err {np.mean(toe)*1000:.0f} mm')
if gif and frames:
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=80, loop=0); print('wrote', gif)
