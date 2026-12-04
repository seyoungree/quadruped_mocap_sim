import sys, json
import numpy as np
sys.path.insert(0, sys.argv[1])
import dog_model as dm

OUT = sys.argv[1]
clips = dm.load_clips()
name, f, rest = dm.choose_rest(clips)
np.save(OUT + '/rest.npy', rest)
print(f'rest pose from {name} frame {f}')
print('rest: pelvis z=%.3f  hip->toe heights: FL %.3f FR %.3f RL %.3f RR %.3f' % (
    rest[0, 2], rest[6, 2], rest[11, 2], rest[16, 2], rest[20, 2]))

all3 = {l['name']: '3' for l in dm.LINKS if l['parent']}
Q, DIAG = [], {n: [] for n in all3}
names = dm.ordered_joint_names(all3)
for cn, P in clips.items():
    for fr in range(0, P.shape[0], 2):
        d = {}
        t, R, ang = dm.fit_frame(P[fr], rest, all3, diag=d)
        Q.append([ang[n] for n in names])
        for k, v in d.items(): DIAG[k].append(v)
Q = np.array(Q)
print(f'\nfitted {Q.shape[0]} frames (every 2nd) from {len(clips)} clips')
print('\nout-of-swing-plane deviation of each bone (deg): 95th pct of |dev|, and max |dev|')
hinge_ok = []
for n, v in DIAG.items():
    if not v: continue
    v = np.degrees(np.abs(v))
    print(f'  {n:13s} p95 {np.percentile(v,95):6.1f}   max {v.max():6.1f}')
print('\njoint angle ranges (deg): p1 .. p99   [min..max]')
lim = {}
for i, n in enumerate(names):
    lo, hi = np.percentile(Q[:, i], [1, 99])
    lim[n] = [float(Q[:, i].min()), float(Q[:, i].max())]
    print(f'  {n:18s} {np.degrees(lo):7.1f} .. {np.degrees(hi):7.1f}   [{np.degrees(Q[:,i].min()):7.1f}..{np.degrees(Q[:,i].max()):7.1f}]')
json.dump(lim, open(OUT + '/range_all3.json', 'w'))
