"""CPU PPO for the DeepMimic tracking env. Workers run full rollouts with a copy of the policy (low IPC).
   python3 -I train_mimic.py <run_dir> [hours] [n_workers]"""
import sys, os, time, json, numpy as np, torch, torch.nn as nn
import multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RUN = sys.argv[1]; HOURS = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0; NW = int(sys.argv[3]) if len(sys.argv) > 3 else 2
os.makedirs(RUN, exist_ok=True)
STEPS_PER_WORKER, EPOCHS, MB, LR, GAMMA, LAM, CLIP, ENT = 1024, 4, 512, 3e-4, 0.97, 0.95, 0.2, 0.0

class Policy(nn.Module):
    def __init__(self, n_obs, n_act):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(n_obs, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, n_act))
        self.v = nn.Sequential(nn.Linear(n_obs, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 1))
        self.log_std = nn.Parameter(torch.full((n_act,), -1.2))
        nn.init.zeros_(self.pi[-1].bias); self.pi[-1].weight.data *= 0.01
    def dist(self, o): return torch.distributions.Normal(self.pi(o), self.log_std.exp())

class RunningNorm:
    def __init__(self, n): self.n, self.mean, self.M2 = 1e-4, np.zeros(n), np.ones(n)
    def update(self, x):
        b = len(x); bm = x.mean(0); bv = x.var(0); d = bm - self.mean; tot = self.n + b
        self.mean += d * b / tot; self.M2 = self.M2 * self.n / tot + bv * b / tot + d ** 2 * self.n * b / tot ** 2; self.n = tot
    def __call__(self, x): return np.clip((x - self.mean) / np.sqrt(self.M2 + 1e-8), -10, 10)
    def state(self): return dict(n=self.n, mean=self.mean, M2=self.M2)

def worker(rank, conn):
    torch.set_num_threads(1)
    import mimic_env as ME
    env = ME.MimicEnv(seed=1000 + rank); pol = Policy(env.n_obs, env.n_act); norm = RunningNorm(env.n_obs)
    o = env.reset(); ep_r, ep_len, ep_stats = 0.0, 0, []
    while True:
        msg = conn.recv()
        if msg is None: break
        pol.load_state_dict(msg['sd']); norm.mean, norm.M2, norm.n = msg['norm']['mean'], msg['norm']['M2'], msg['norm']['n']
        O, A, LP, R, D, V, RAW = [], [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(STEPS_PER_WORKER):
                on = torch.as_tensor(norm(o), dtype=torch.float32)
                d = pol.dist(on); a = d.sample(); lp = d.log_prob(a).sum(); v = pol.v(on).item()
                o2, r, done, info = env.step(a.numpy())
                O.append(on.numpy()); RAW.append(o); A.append(a.numpy()); LP.append(lp.item()); R.append(r); D.append(done); V.append(v)
                ep_r += r; ep_len += 1; o = o2
                if done:
                    ep_stats.append((ep_r, ep_len, info['toe_err'], info['fell'])); ep_r, ep_len = 0.0, 0; o = env.reset()
            last_v = pol.v(torch.as_tensor(norm(o), dtype=torch.float32)).item()
        conn.send(dict(O=np.array(O), RAW=np.array(RAW), A=np.array(A), LP=np.array(LP), R=np.array(R), D=np.array(D), V=np.array(V), last_v=last_v, eps=ep_stats)); ep_stats = []

def gae(R, D, V, last_v):
    T = len(R); adv = np.zeros(T); last = 0.0
    for t in reversed(range(T)):
        nv = last_v if t == T - 1 else V[t + 1]; nonterm = 1.0 - D[t]
        delta = R[t] + GAMMA * nv * nonterm - V[t]; last = delta + GAMMA * LAM * nonterm * last; adv[t] = last
    return adv, adv + V

if __name__ == '__main__':
    mp.set_start_method('fork'); torch.set_num_threads(1)
    import mimic_env as ME
    probe = ME.MimicEnv(); n_obs, n_act = probe.n_obs, probe.n_act; del probe
    pol = Policy(n_obs, n_act); norm = RunningNorm(n_obs); opt = torch.optim.Adam(pol.parameters(), lr=LR)
    it0 = 0
    if os.path.exists(RUN + '/latest.pt'):
        ck = torch.load(RUN + '/latest.pt', weights_only=False); pol.load_state_dict(ck['sd']); norm.mean, norm.M2, norm.n = ck['norm']['mean'], ck['norm']['M2'], ck['norm']['n']; it0 = ck['it']; print('resumed from it', it0)
    conns, procs = [], []
    for r in range(NW):
        a, b = mp.Pipe(); p = mp.Process(target=worker, args=(r, b), daemon=True); p.start(); conns.append(a); procs.append(p)
    log = open(RUN + '/log.csv', 'a'); t0 = time.time(); total = it0 * NW * STEPS_PER_WORKER; it = it0; best = -1
    while time.time() - t0 < HOURS * 3600:
        msg = dict(sd={k: v.clone() for k, v in pol.state_dict().items()}, norm=norm.state())
        for c in conns: c.send(msg)
        outs = [c.recv() for c in conns]
        O = np.concatenate([o['O'] for o in outs]); A = np.concatenate([o['A'] for o in outs]); LP = np.concatenate([o['LP'] for o in outs])
        ADV, RET = zip(*[gae(o['R'], o['D'].astype(float), o['V'], o['last_v']) for o in outs]); ADV = np.concatenate(ADV); RET = np.concatenate(RET)
        norm.update(np.concatenate([o['RAW'] for o in outs]))
        eps = sum([o['eps'] for o in outs], []); total += len(O); it += 1
        O_t, A_t, LP_t = map(lambda x: torch.as_tensor(x, dtype=torch.float32), (O, A, LP)); ADV_t = torch.as_tensor((ADV - ADV.mean()) / (ADV.std() + 1e-8), dtype=torch.float32); RET_t = torch.as_tensor(RET, dtype=torch.float32)
        for _ in range(EPOCHS):
            idx = torch.randperm(len(O))
            for s in range(0, len(O), MB):
                b = idx[s:s + MB]; d = pol.dist(O_t[b]); lp = d.log_prob(A_t[b]).sum(-1); ratio = (lp - LP_t[b]).exp()
                l_pi = -torch.min(ratio * ADV_t[b], ratio.clamp(1 - CLIP, 1 + CLIP) * ADV_t[b]).mean()
                l_v = ((pol.v(O_t[b]).squeeze(-1) - RET_t[b]) ** 2).mean()
                loss = l_pi + 0.5 * l_v - ENT * d.entropy().sum(-1).mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
        if eps:
            er = np.mean([e[0] for e in eps]); el = np.mean([e[1] for e in eps]); te = np.mean([e[2] for e in eps]); fell = np.mean([e[3] for e in eps])
        else: er = el = te = fell = float('nan')
        line = f'{it},{total},{time.time()-t0:.0f},{er:.2f},{el:.1f},{te:.4f},{fell:.2f},{pol.log_std.exp().mean().item():.3f}'
        log.write(line + '\n'); log.flush()
        if it % 5 == 0: print('it,steps,sec,ep_ret,ep_len,toe_err,fell,std:', line, flush=True)
        ck = dict(sd=pol.state_dict(), norm=norm.state(), it=it)
        torch.save(ck, RUN + '/latest.pt')
        if eps and el > best: best = el; torch.save(ck, RUN + '/best.pt')
    for c in conns: c.send(None)
    print('done', it, 'iterations,', total, 'steps')
