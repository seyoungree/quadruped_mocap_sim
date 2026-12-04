import sys, numpy as np
from PIL import Image
D, name = sys.argv[1], sys.argv[2]; sys.path.insert(0, D)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
Z = np.load(f'{D}/smal/{name}.npz'); V, F = Z['vertices'].astype(float), Z['faces']
V[:, :, 2] -= V[:, :, 2].min()          # one ground offset for the whole clip
cx = V[:, :, 0].mean(1)
frames = []
for k in range(0, len(V), 2):
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), dpi=70)
    for ax, (a, b, d, lab) in zip(axs, [(0, 2, 1, 'side'), (1, 2, 0, 'front')]):
        v = V[k]; tri = v[F]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        cam = np.zeros(3); cam[d] = 1 if d != 1 else -1
        sh = np.clip(0.4 + 0.6 * np.abs(n @ cam), 0, 1); o = np.argsort(tri[:, :, d].mean(1) * (1 if d != 1 else -1))
        ax.add_collection(PolyCollection(tri[o][:, :, [a, b]], facecolors=np.c_[sh[o] * .86, sh[o] * .70, sh[o] * .48], edgecolors='none'))
        ax.axhline(0, color='#888', lw=1); ax.set_aspect('equal'); ax.set_ylim(-0.05, 0.85)
        c = cx[k] if a == 0 else 0.0; ax.set_xlim(c - 0.8, c + 0.8) if a == 0 else ax.set_xlim(-0.6, 0.6); ax.set_title(lab, fontsize=8); ax.tick_params(labelsize=6)
    fig.suptitle(f'{name}: SMAL dog driven by mocap, frame {Z["frames"][k]}', fontsize=9); plt.tight_layout()
    fig.canvas.draw(); frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])); plt.close(fig)
frames[0].save(f'{D}/smal/{name}.gif', save_all=True, append_images=frames[1:], duration=int(1000 * Z['frame_dt'] * 2 * 1.0), loop=0)
frames[len(frames) // 2].save(f'{D}/smal/{name}_still.png'); print('saved', name, len(frames), 'frames')
