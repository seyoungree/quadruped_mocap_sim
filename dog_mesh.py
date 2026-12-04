"""Triangle meshes for the dog, one per link, in that link's joint frame (origin = joint node, axes = rest-pose world axes).

Every part is the convex hull of sampled points (ellipsoids, tapered capsules, cones), so each part is a closed,
consistently wound, convex triangle mesh.  Visual mesh = union of parts; collision mesh = single convex hull.
Sizes are ASSUMPTIONS chosen to look like a medium dog; link lengths/joint positions come from the measured skeleton.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.spatial import ConvexHull
import trimesh
import dog_model as dm


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


def hull(points):
    """Outward-oriented triangle mesh of the convex hull of `points`."""
    h = ConvexHull(points, qhull_options='Qt')
    used = np.unique(h.simplices)
    remap = -np.ones(len(points), int); remap[used] = np.arange(len(used))
    V = points[used]; F = remap[h.simplices]
    c = V.mean(0)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = np.einsum('ij,ij->i', n, V[F[:, 0]] - c) < 0
    F[flip] = F[flip][:, [0, 2, 1]]
    return V, F


def ellipsoid(center, axes, semi, n=260):
    """axes: 3x3 with unit column vectors; semi: semi-axis lengths along them."""
    u = fib_sphere(n) * np.asarray(semi)
    return np.asarray(center) + u @ np.asarray(axes).T


def capsule(p0, p1, r0, r1, n=180):
    s = fib_sphere(n)
    return np.vstack([p0 + r0 * s, p1 + r1 * s])


def frame_from(d, up=(0, 0, 1)):
    d = d / np.linalg.norm(d)
    u = np.asarray(up, float) - (np.asarray(up, float) @ d) * d
    u /= np.linalg.norm(u)
    l = np.cross(u, d)
    return np.c_[d, l, u]          # columns: forward, lateral, up  (right-handed)


BONE_R = {
    'lumbar': (0.070, 0.085), 'neck': (0.066, 0.046),
    'FL_shoulder': (0.050, 0.048), 'FL_upper': (0.046, 0.032), 'FL_lower': (0.030, 0.022), 'FL_paw': (0.021, 0.024),
    'RL_thigh': (0.062, 0.036), 'RL_shin': (0.033, 0.021), 'RL_foot': (0.021, 0.023),
    'tail1': (0.026, 0.020), 'tail2': (0.020, 0.011),
}
for k in list(BONE_R):
    if k.startswith('FL_'): BONE_R['FR_' + k[3:]] = BONE_R[k]
    if k.startswith('RL_'): BONE_R['RR_' + k[3:]] = BONE_R[k]

LEAF_SHAPE = {'FL_toe': (0.04, 0.028, 0.025), 'FR_toe': (0.04, 0.028, 0.025),
              'RL_toe': (0.04, 0.028, 0.025), 'RR_toe': (0.04, 0.028, 0.025),
              'nose': (0.022, 0.022, 0.022), 'tail_tip': (0.011, 0.011, 0.011)}


def parts_for(link, rest):
    """Return (visual_parts, collision_points) in WORLD rest coordinates relative to the link origin (added later)."""
    l = dm.BY_NAME[link]; o = rest[l['node']]
    I3 = np.eye(3)
    if link in ('pelvis', 'chest'):
        pts = rest[l['pts']]
        pad = np.array([0.07, 0.02, 0.06]) if link == 'pelvis' else np.array([0.07, 0.02, 0.075])
        lo, hi = pts.min(0) - pad, pts.max(0) + pad
        semi = np.maximum((hi - lo) / 2, [0.11, 0.095, 0.085] if link == 'pelvis' else [0.15, 0.11, 0.11])
        e = ellipsoid((hi + lo) / 2, I3, semi)
        return [e], e
    if link == 'head':
        p4, p5 = rest[4], rest[5]; d = p5 - p4; L = np.linalg.norm(d)
        R = frame_from(d); f, la, u = R[:, 0], R[:, 1], R[:, 2]
        c = p4 + 0.38 * L * f
        skull = ellipsoid(c, R, (0.095, 0.065, 0.062))
        snout = capsule(p4 + 0.62 * L * f - 0.012 * u, p5 - 0.004 * u, 0.036, 0.021)
        ears = []
        for s in (+1, -1):
            b = c + 0.048 * u + s * 0.042 * la - 0.012 * f
            tri = [b + 0.035 * f, b - 0.030 * f + s * 0.022 * la, b - 0.030 * f - s * 0.022 * la]
            apex = b + 0.075 * u + s * 0.018 * la - 0.022 * f
            ears.append(np.array(tri + [apex] + [t - 0.012 * u for t in tri]))
        return [skull, snout] + ears, np.vstack([skull, snout])
    if 'end' in l:
        r0, r1 = BONE_R[link]
        cap = capsule(rest[l['node']], rest[l['end']], r0, r1)
        return [cap], cap
    raise KeyError(link)


def tri_stats(V, F):
    m = trimesh.Trimesh(V, F, process=False)
    return dict(tris=len(F), watertight=bool(m.is_watertight), winding=bool(m.is_winding_consistent),
                volume=float(m.volume), min_area=float(m.area_faces.min()))


def build_meshes(rest, outdir):
    os.makedirs(outdir, exist_ok=True)
    info = {}
    names = [l['name'] for l in dm.LINKS] + list(dm.LEAF_NAMES.values())
    for name in names:
        if name in LEAF_SHAPE:
            leaf = [k for k, v in dm.LEAF_NAMES.items() if v == name][0]
            o = rest[leaf]
            vis_parts = [ellipsoid(np.zeros(3), np.eye(3), LEAF_SHAPE[name], n=140)]
            col_pts = vis_parts[0]
            local = True
        else:
            o = rest[dm.BY_NAME[name]['node']]
            vis_parts, col_pts = parts_for(name, rest)
            local = False
        pieces = []; stats = []
        for p in vis_parts:
            V, F = hull(p if local else p - o)
            stats.append(tri_stats(V, F)); pieces.append(trimesh.Trimesh(V, F, process=False))
        vis = trimesh.util.concatenate(pieces)
        Vc, Fc = hull(col_pts if local else col_pts - o)
        col = trimesh.Trimesh(Vc, Fc, process=False)
        assert col.is_watertight and col.volume > 0, name
        vis.export(f'{outdir}/{name}_vis.obj'); col.export(f'{outdir}/{name}_col.obj')
        vis.export(f'{outdir}/{name}_vis.stl')
        info[name] = dict(vis=f'{name}_vis.obj', col=f'{name}_col.obj', V=float(col.volume),
                          com=col.center_mass.tolist(), I1=col.moment_inertia.tolist(),
                          vis_tris=int(len(vis.faces)), col_tris=int(len(col.faces)),
                          parts=stats, origin=o.tolist())
    json.dump(info, open(f'{outdir}/mesh_info.json', 'w'), indent=1)
    return info


if __name__ == '__main__':
    import sys
    O = sys.argv[1]
    rest = dm.widen_rest(np.load(O + '/rest.npy'), 0.10)
    info = build_meshes(rest, O + '/meshes')
    allp = [s for v in info.values() for s in v['parts']]
    print(f'{len(info)} link meshes; visual triangles {sum(v["vis_tris"] for v in info.values())}, collision triangles {sum(v["col_tris"] for v in info.values())}')
    print(f'all {len(allp)} parts watertight: {all(s["watertight"] for s in allp)}; consistent winding: {all(s["winding"] for s in allp)}; '
          f'min volume {min(s["volume"] for s in allp)*1e6:.2f} cm^3; min triangle area {min(s["min_area"] for s in allp):.2e} m^2')
    for k in ['pelvis', 'chest', 'head', 'RL_thigh', 'FL_paw', 'RL_toe']:
        v = info[k]
        print(f'  {k:9s} vis {v["vis_tris"]:4d} tris   col {v["col_tris"]:4d} tris   volume {v["V"]*1e6:8.1f} cm^3   parts {len(v["parts"])}')
