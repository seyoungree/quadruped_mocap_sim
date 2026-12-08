"""Gait descriptors (Hildebrand 1965) and motion-quality metrics from the raw marker/joint positions of every clip.
Stance = paw low and slow. Per clip: speed, stride period, duty factor, phase lag of each paw vs LH, footskate, stride regularity,
L/R symmetry, jerk; and a Hildebrand gait diagram.  python -I gait_analysis.py <out_dir>"""
import os, sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import medfilt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import dog_model as dm
OUT = sys.argv[1] if len(sys.argv) > 1 else HERE + '/gait'; os.makedirs(OUT, exist_ok=True)
FPS = 60.0; PAW = {'LF': 10, 'RF': 15, 'LH': 19, 'RH': 23}; ORDER = ['LH', 'LF', 'RH', 'RF']

def stance_flags(P):
    z = P[:, [PAW[k] for k in ORDER], 2]; z0 = np.percentile(z, 5, axis=0)
    v = np.linalg.norm(np.gradient(P[:, [PAW[k] for k in ORDER], :2], 1 / FPS, axis=0), axis=2)
    st = (z < z0 + 0.03) & (v < 0.35)
    return np.stack([medfilt(st[:, i].astype(float), 5) > 0.5 for i in range(4)], 1)

def touchdowns(c):
    return np.where(np.diff(c.astype(int)) == 1)[0] + 1

def analyse(name, P):
    T = len(P); c = stance_flags(P)
    root = 0.5 * (P[:, 0, :2] + P[:, 3, :2]); speed = np.linalg.norm(np.gradient(root, 1 / FPS, axis=0), axis=1)
    moving = speed > 0.3
    if moving.mean() < 0.3: return dict(name=name, length_s=T / FPS, speed=float(np.median(speed)), gait='stationary', stance=c)
    td = {k: touchdowns(c[:, i]) for i, k in enumerate(ORDER)}
    if len(td['LH']) < 3: return dict(name=name, length_s=T / FPS, speed=float(np.median(speed[moving])), gait='too short', stance=c)
    period = np.diff(td['LH']); period = period[(period > 8) & (period < 120)]           # frames per stride, reject dropouts
    Tstride = float(np.median(period)); duty = c[moving].mean(0)
    lag = {}
    for k in ORDER:
        if k == 'LH': lag[k] = 0.0; continue
        ph = []
        for t in td['LH']:
            nxt = td[k][td[k] >= t]
            if len(nxt): ph.append(((nxt[0] - t) / Tstride) % 1.0)
        lag[k] = float(np.median(ph)) if ph else np.nan
    # classify: Hildebrand. LF lag relative to LH: ~0 pace, ~0.5 trot, ~0.25 (lateral-sequence) walk.  duty < 0.5 and asymmetric -> gallop/canter
    lf = lag['LF']; mean_duty = duty.mean(); lr = abs(lag['RH'] - 0.5)
    if mean_duty < 0.45 and lr > 0.15: gait = 'gallop/canter'
    elif mean_duty < 0.45 and min(abs(lf), abs(lf - 1)) < 0.15: gait = 'pace (running)'
    elif min(abs(lf), abs(lf - 1)) < 0.15: gait = 'pace'
    elif abs(lf - 0.5) < 0.15: gait = 'trot'
    elif mean_duty > 0.5: gait = 'walk (lateral sequence)' if 0.15 <= lf < 0.5 else 'walk (diagonal sequence)'
    else: gait = 'running walk / amble'
    # quality
    skate = sum(np.linalg.norm(P[t, PAW[k], :2] - P[t - 1, PAW[k], :2]) for i, k in enumerate(ORDER) for t in range(1, T) if c[t, i] and c[t - 1, i])
    stride_len = np.array([np.linalg.norm(root[b] - root[a]) for a, b in zip(td['LH'][:-1], td['LH'][1:])]); stride_len = stride_len[(stride_len > 0.1) & (stride_len < 3)]
    reg = float(np.std(period) / np.mean(period)) if len(period) > 2 else np.nan
    sym = float(abs(duty[ORDER.index('LF')] - duty[ORDER.index('RF')]) + abs(duty[ORDER.index('LH')] - duty[ORDER.index('RH')]))
    jerk = float(np.linalg.norm(np.diff(P[moving], n=3, axis=0) * FPS ** 3, axis=2).mean())
    return dict(name=name, length_s=T / FPS, speed=float(np.median(speed[moving])), stride_s=Tstride / FPS, stride_m=float(np.median(stride_len)) if len(stride_len) else np.nan,
                duty=duty, lag=lag, gait=gait, skate_mm_per_s=1000 * skate / (moving.sum() / FPS), regularity=reg, asym=sym, jerk=jerk, stance=c, moving=moving)

rows = [analyse(n, P) for n, P in dm.load_clips().items()]
print('| clip | len (s) | speed (m/s) | stride (s) | stride (m) | duty LH LF RH RF | lag LF RH RF (vs LH) | gait | footskate (mm/s) | stride CV | L/R asym | jerk (m/s³) |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|')
for r in rows:
    if 'duty' not in r: print(f"| {r['name']} | {r['length_s']:.1f} | {r['speed']:.2f} | | | | | {r['gait']} | | | | |"); continue
    print(f"| {r['name']} | {r['length_s']:.1f} | {r['speed']:.2f} | {r['stride_s']:.2f} | {r['stride_m']:.2f} | {' '.join(f'{d:.2f}' for d in r['duty'])} | {r['lag']['LF']:.2f} {r['lag']['RH']:.2f} {r['lag']['RF']:.2f} | {r['gait']} | {r['skate_mm_per_s']:.0f} | {r['regularity']:.2f} | {r['asym']:.2f} | {r['jerk']:.0f} |")
# Hildebrand diagrams: 3 s window from the middle of the moving part
good = [r for r in rows if 'duty' in r]
fig, axs = plt.subplots(len(good), 1, figsize=(11, 1.1 * len(good)), sharex=True)
for ax, r in zip(axs, good):
    c = r['stance']; mv = np.where(r['moving'])[0]; t0 = mv[len(mv) // 2] - 90; t0 = max(t0, 0); seg = c[t0:t0 + 180]
    for i, k in enumerate(ORDER):
        on = np.where(seg[:, i])[0]
        if len(on): ax.broken_barh([(s / FPS, (e - s + 1) / FPS) for s, e in [(g[0], g[-1]) for g in np.split(on, np.where(np.diff(on) > 1)[0] + 1)]], (3 - i + 0.1, 0.8), color=['#1b4f9c', '#2a9d3f', '#d6336c', '#e6a700'][i])
    ax.set_yticks([3.5, 2.5, 1.5, 0.5]); ax.set_yticklabels(ORDER, fontsize=8); ax.set_ylim(0, 4); ax.set_ylabel(r['name'].replace('dog_', ''), rotation=0, ha='right', va='center', fontsize=9)
    ax.text(0.995, 0.85, f"{r['gait']}  ·  {r['speed']:.2f} m/s  ·  duty {r['duty'].mean():.2f}", transform=ax.transAxes, ha='right', va='top', fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)
axs[-1].set_xlabel('time (s), 3 s window; bars = paw on the ground'); fig.suptitle('Hildebrand gait diagrams from the marker data', fontsize=11); plt.tight_layout(); fig.savefig(f'{OUT}/hildebrand.png', dpi=140); print('wrote', f'{OUT}/hildebrand.png')
