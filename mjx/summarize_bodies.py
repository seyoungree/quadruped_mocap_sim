"""Morphology-gap table and figure from runs/<body>/eval.json and runs/<body>/log.csv.  python summarize_bodies.py runs"""
import sys, os, json, glob, numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else 'runs'
LABEL = {'dog': 'dog skeleton (60 DOF)', 'go2': 'Go2, four-leg IK', 'go2_wb': 'Go2, whole-body', 'go2_s075': 'Go2, legs x0.75', 'go2_s125': 'Go2, legs x1.25'}
rows = []
for b in ['dog', 'go2', 'go2_wb', 'go2_s075', 'go2_s125']:
    j = f'{R}/{b}/eval.json'
    if not os.path.exists(j): continue
    e = json.load(open(j)); L = np.loadtxt(f'{R}/{b}/log.csv', delimiter=',', ndmin=2)
    e['final_eval_len'] = float(L[-1, 3]); e['final_eval_return'] = float(L[-1, 2]); e['train_min'] = float(L[-1, 1]) / 60; rows.append(e)
print('| body | eval ep. len (of 200) | eval return | survived (s) | toe err (mm) | joint err (deg) | torque (% limit) | train (min) |')
print('|---|---|---|---|---|---|---|---|')
for e in rows:
    print(f"| {LABEL[e['body']]} | {e['final_eval_len']:.0f} | {e['final_eval_return']:.1f} | {e['survived_s']:.1f}{' (fell)' if e['fell'] else ''} | {e['toe_err_mm']:.0f} | {e['joint_err_deg']:.1f} | {100*e['torque_frac']:.0f} | {e['train_min']:.0f} |")
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
names = [LABEL[e['body']] for e in rows]; cols = ['#1b4f9c', '#2a9d3f', '#2a9d3f', '#d6336c', '#d6336c'][:len(rows)]
for ax, key, title in zip(axs, ['final_eval_len', 'toe_err_mm', 'joint_err_deg'], ['episode length (200 = never falls)', 'toe error vs reference (mm)', 'joint error vs reference (deg)']):
    ax.bar(range(len(rows)), [e[key] for e in rows], color=cols); ax.set_xticks(range(len(rows))); ax.set_xticklabels(names, rotation=20, ha='right', fontsize=8); ax.set_title(title, fontsize=9)
plt.tight_layout(); plt.savefig(f'{R}/morphology_gap.png', dpi=110); print('wrote', f'{R}/morphology_gap.png')
