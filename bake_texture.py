"""UV-unwrap the combined dog mesh (xatlas) and bake a procedural fur-coat albedo texture from 3D position/normal/link.
Outputs: textures/dog_fur.png, meshes/<link>_vis_tex.obj (UV + normals, link frame), dog_rest_pose_textured.obj/.mtl,
dog_wide_mesh_tex.urdf.   Coat colours and markings are ASSUMED (stylised), not taken from any real dog.
"""
import sys, os, json
import numpy as np
import xatlas
from PIL import Image
from scipy import ndimage as ndi
OUT = sys.argv[1]; sys.path.insert(0, OUT)
import dog_model as dm

sk = np.load(OUT + '/dog_skin.npz')
V = sk['vertices'].astype(np.float64); F = sk['faces'].astype(np.int64)
L = sk['vertex_link']; names = [str(n) for n in sk['link_names']]; origins = sk['link_origins']
lid = {n: i for i, n in enumerate(names)}

# ---------------------------------------------------------------- unwrap
atlas = xatlas.Atlas(); atlas.add_mesh(V.astype(np.float32), F.astype(np.uint32))
co = xatlas.ChartOptions(); po = xatlas.PackOptions()
po.resolution = 2048; po.padding = 6
for k, v in (('bilinear', True), ('create_image', False)):
    if hasattr(po, k): setattr(po, k, v)
atlas.generate(co, po)
vmap, idx, uv = atlas[0]
vmap = vmap.astype(np.int64); idx = idx.astype(np.int64); uv = uv.astype(np.float64)
W, H = int(atlas.width), int(atlas.height)
print(f'atlas {W}x{H}, charts {atlas.chart_count}, vertices {len(V)} -> {len(vmap)} after seam splitting, triangles {len(idx)}')

# smooth vertex normals on the original mesh
fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
N = np.zeros_like(V)
for k in range(3): np.add.at(N, F[:, k], fn)
N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
Vn, Nn, Ln = V[vmap], N[vmap], L[vmap]
face_link = Ln[idx[:, 0]]

# texel density check (texels per square metre) -> uniformity of the unwrap
a3 = 0.5 * np.linalg.norm(np.cross(Vn[idx[:, 1]] - Vn[idx[:, 0]], Vn[idx[:, 2]] - Vn[idx[:, 0]]), axis=1)
t = uv[idx] * [W, H]
a2 = 0.5 * np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))
dens = a2 / np.maximum(a3, 1e-12)
print('texel density (texels per m^2 x1e6): p5 %.2f  median %.2f  p95 %.2f   -> about %.0f texels/cm' % (
    np.percentile(dens, 5) / 1e6, np.median(dens) / 1e6, np.percentile(dens, 95) / 1e6, np.sqrt(np.median(dens)) / 100))

# ---------------------------------------------------------------- rasterise attributes into UV space
tex_pos = np.zeros((H, W, 3), np.float32); tex_n = np.zeros((H, W, 3), np.float32)
tex_l = np.full((H, W), -1, np.int16); mask = np.zeros((H, W), bool)
for ti in range(len(idx)):
    ia, ib, ic = idx[ti]
    P = np.array([[uv[i, 0] * W, (1 - uv[i, 1]) * H] for i in (ia, ib, ic)])
    x0, x1 = int(np.floor(P[:, 0].min())), int(np.ceil(P[:, 0].max()))
    y0, y1 = int(np.floor(P[:, 1].min())), int(np.ceil(P[:, 1].max()))
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, W - 1), min(y1, H - 1)
    if x1 < x0 or y1 < y0: continue
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
    d = (P[1, 1] - P[2, 1]) * (P[0, 0] - P[2, 0]) + (P[2, 0] - P[1, 0]) * (P[0, 1] - P[2, 1])
    if abs(d) < 1e-12: continue
    w0 = ((P[1, 1] - P[2, 1]) * (gx - P[2, 0]) + (P[2, 0] - P[1, 0]) * (gy - P[2, 1])) / d
    w1 = ((P[2, 1] - P[0, 1]) * (gx - P[2, 0]) + (P[0, 0] - P[2, 0]) * (gy - P[2, 1])) / d
    w2 = 1 - w0 - w1
    inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
    if not inside.any(): continue
    ys, xs = np.nonzero(inside); ys = ys + y0; xs = xs + x0
    b = np.stack([w0[inside], w1[inside], w2[inside]], 1)
    tex_pos[ys, xs] = b @ Vn[[ia, ib, ic]]; tex_n[ys, xs] = b @ Nn[[ia, ib, ic]]
    tex_l[ys, xs] = face_link[ti]; mask[ys, xs] = True
print('texels covered by charts: %.1f%% of the atlas' % (100 * mask.mean()))

# ---------------------------------------------------------------- coat
rest_w = dm.widen_rest(np.load(OUT + '/rest.npy'), 0.10) + np.array([0, 0, 0.025])
p4, p5 = rest_w[4], rest_w[5]; hd = (p5 - p4); hL = np.linalg.norm(hd); hd /= hL
up = np.array([0, 0, 1.0]); hup = up - (up @ hd) * hd; hup /= np.linalg.norm(hup)

pos = tex_pos[mask].astype(np.float64); nrm = tex_n[mask].astype(np.float64)
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
lk = tex_l[mask]
def ids(*ns): return np.isin(lk, [lid[n] for n in ns])
sm = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))

legs_u = ids(*[f'{s}_{p}' for s in ('FL', 'FR') for p in ('shoulder', 'upper')], 'RL_thigh', 'RR_thigh')
legs_l = ids(*[f'{s}_{p}' for s in ('FL', 'FR') for p in ('lower', 'paw')], *[f'{s}_{p}' for s in ('RL', 'RR') for p in ('shin', 'foot')])
toes = ids('FL_toe', 'FR_toe', 'RL_toe', 'RR_toe')
head = ids('head'); nose = ids('nose'); tail = ids('tail1', 'tail2'); tip = ids('tail_tip')
leg_any = legs_u | legs_l | toes

TAN = np.array([0.67, 0.48, 0.27]); DARK = np.array([0.30, 0.18, 0.10]); CREAM = np.array([0.90, 0.80, 0.62])
col = np.tile(TAN, (len(pos), 1))
saddle = sm(0.05, 0.75, nrm[:, 2]) * (~leg_any & ~head)[:, None].ravel() * 0.70
col = col * (1 - saddle[:, None]) + DARK * saddle[:, None]
belly = sm(-0.05, -0.65, -nrm[:, 2] * -1.0 * -1.0) if False else sm(0.0, 0.65, -nrm[:, 2])
col = col * (1 - 0.85 * belly[:, None]) + CREAM * (0.85 * belly[:, None])
col[legs_l] = col[legs_l] * 0.45 + CREAM * 0.55                     # lighter "socks"
fwd = (pos - p4) @ hd / hL; upc = (pos - p4) @ hup
muzzle = head & (fwd > 0.55); ear = head & (upc > 0.075)
col[head] = col[head] * 0.75 + TAN * 0.25
col[muzzle] = col[muzzle] * 0.35 + np.array([0.20, 0.14, 0.10]) * 0.65
col[ear] = DARK * 0.9 + 0.05
col[tail] = col[tail] * 0.6 + DARK * 0.4
col[tip] = np.array([0.93, 0.88, 0.78])
col[nose] = np.array([0.05, 0.045, 0.045])
pad = toes & (nrm[:, 2] < -0.25)
col[toes] = col[toes] * 0.45 + CREAM * 0.55
col[pad] = np.array([0.11, 0.10, 0.10])

# strand noise: 3-D lattice noise stretched along the hair direction (x on the body, z on the legs) -> seam free
rng = np.random.default_rng(7); lat = rng.random((64, 64, 64)).astype(np.float32)
def noise(p, f):
    c = (p * np.asarray(f)).T
    return ndi.map_coordinates(lat, c, order=1, mode='grid-wrap')
body_f = np.array([28.0, 150.0, 150.0]); leg_f = np.array([150.0, 150.0, 28.0])
F0 = np.where(leg_any[:, None], leg_f, body_f)
n1 = noise(pos, F0); n2 = noise(pos, F0 * 2.3); n3 = noise(pos, F0 * 5.0)
n = 0.5 * n1 + 0.3 * n2 + 0.2 * n3
shade = 0.74 + 0.5 * n
tips = np.clip((n3 - 0.72) * 4.0, 0, 1) * 0.10
col = np.clip(col * shade[:, None] + tips[:, None] * np.array([1.0, 0.92, 0.75]), 0, 1)
col[nose] = np.array([0.05, 0.045, 0.045]) * (0.8 + 0.4 * n[nose][:, None])

img = np.zeros((H, W, 3), np.float32); img[mask] = col
_, (iy, ix) = ndi.distance_transform_edt(~mask, return_indices=True)    # pad charts so bilinear filtering never bleeds
img = img[iy, ix]
os.makedirs(OUT + '/textures', exist_ok=True)
Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(OUT + '/textures/dog_fur.png')
print('wrote textures/dog_fur.png', (W, H))

# ---------------------------------------------------------------- OBJ writers
def write_obj(path, Vv, UVv, Nv, Ff, mtl=None, mat='fur'):
    with open(path, 'w') as f:
        if mtl: f.write(f'mtllib {mtl}\n')
        for v in Vv: f.write('v %.6f %.6f %.6f\n' % tuple(v))
        for u in UVv: f.write('vt %.6f %.6f\n' % (u[0], u[1]))
        for n_ in Nv: f.write('vn %.5f %.5f %.5f\n' % tuple(n_))
        if mtl: f.write(f'usemtl {mat}\n')
        for a, b, c in Ff + 1: f.write(f'f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n')

mtl_txt = 'newmtl fur\nKa 1 1 1\nKd 1 1 1\nKs 0.02 0.02 0.02\nNs 8\nmap_Kd textures/dog_fur.png\n'
open(OUT + '/dog_rest_pose_textured.mtl', 'w').write(mtl_txt)
write_obj(OUT + '/dog_rest_pose_textured.obj', Vn, uv, Nn, idx, mtl='dog_rest_pose_textured.mtl')
open(OUT + '/meshes/dog_fur.mtl', 'w').write(mtl_txt.replace('textures/', '../textures/'))
for n_, i in lid.items():
    fsel = idx[face_link == i]
    used = np.unique(fsel); rm = -np.ones(len(Vn), int); rm[used] = np.arange(len(used))
    write_obj(f'{OUT}/meshes/{n_}_vis_tex.obj', Vn[used] - origins[i], uv[used], Nn[used], rm[fsel], mtl='dog_fur.mtl')

u = open(OUT + '/dog_wide_mesh.urdf').read()
assert '<color rgba="0.72 0.55 0.36 1"/>' in u and '_vis.obj' in u
u = u.replace('<color rgba="0.72 0.55 0.36 1"/>', '<texture filename="textures/dog_fur.png"/>').replace('_vis.obj', '_vis_tex.obj')
u = u.replace('robot name="dog_wide_mesh"', 'robot name="dog_wide_mesh_tex"')
open(OUT + '/dog_wide_mesh_tex.urdf', 'w').write(u)
print('wrote %d textured link meshes, dog_rest_pose_textured.obj/.mtl, dog_wide_mesh_tex.urdf' % len(lid))
