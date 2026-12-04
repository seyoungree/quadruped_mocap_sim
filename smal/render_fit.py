import sys, json, numpy as np
D = sys.argv[1]; sys.path.insert(0, D)
import dog_model as dm
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
Z = np.load(D + '/smal/smal_fit_rest.npz'); V, F = Z['vertices'], Z['faces']
rest = dm.widen_rest(np.load(D + '/rest.npy'), 0.10); sk = json.load(open(D + '/dog_skeleton.json'))
bones = [(int(k), v['parent']) for k, v in sk.items() if k.isdigit() and v['parent'] is not None and int(k) != 0]
paired = Z['pairs'][:, 0]
def view(ax, a, b, d, title):
    """a,b: screen axes (0=x fwd,1=y left,2=z up); d: depth axis; larger d is nearer"""
    tri = V[F]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    cam = np.zeros(3); cam[d] = 1.0 if d != 1 else -1.0
    vis = n @ cam > -0.2; shade = np.clip(0.45 + 0.55 * np.abs(n @ cam), 0, 1)
    order = np.argsort(tri[:, :, d].mean(1) * (1 if d != 1 else -1))
    sel = [i for i in order if vis[i] or True]
    pc = PolyCollection(tri[sel][:, :, [a, b]], facecolors=np.c_[shade[sel] * .86, shade[sel] * .72, shade[sel] * .52], edgecolors='none', alpha=0.55)
    ax.add_collection(pc)
    for c, p in bones: ax.plot([rest[c, a], rest[p, a]], [rest[c, b], rest[p, b]], '-', color='#1b4f9c', lw=1.6)
    ax.scatter(rest[:, a], rest[:, b], s=14, color='#1b4f9c', zorder=5)
    J = Z['joints'][Z['pairs'][:, 1]]; T = rest[paired]
    for p, q in zip(T, J): ax.plot([p[a], q[a]], [p[b], q[b]], '-', color='#d6336c', lw=1.2, zorder=6)
    ax.set_aspect('equal'); ax.autoscale_view(); ax.set_title(title, fontsize=10); ax.tick_params(labelsize=7)
fig, axs = plt.subplots(1, 3, figsize=(17, 5.2))
view(axs[0], 0, 2, 1, 'side (x forward, z up)'); view(axs[1], 1, 2, 0, 'front (y left, z up)'); view(axs[2], 0, 1, 2, 'top (x forward, y left)')
axs[2].set_xlim(axs[0].get_xlim())
fig.suptitle('SMAL dog fitted to our rest pose: blue = our measured skeleton, pink = gap to matched SMAL joint (mean %.0f mm)' % Z['err_mm'].mean(), fontsize=11)
plt.tight_layout(); plt.savefig(D + '/smal/smal_fit_rest.png', dpi=100)
