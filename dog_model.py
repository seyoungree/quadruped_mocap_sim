"""Dog skeleton, rest pose, joint-angle fitting and URDF generation.

Skeleton structure is MEASURED (bone-length constancy, see dog_skeleton.json).
Link names, radii, masses, effort limits and DOF choices are ASSUMPTIONS (marked).
Sim frame: x forward, y left, z up  (raw mocap is x lateral/left, y up, z forward).
"""
import glob
import json
import numpy as np
from scipy.spatial.transform import Rotation as Rot

DATA = '/tmp/AMP_for_hardware/datasets/keypoint_datasets/ai4animation/'
K = 27
LEAVES = [5, 10, 15, 19, 23, 26]
LEAF_NAMES = {5: 'nose', 10: 'FL_toe', 15: 'FR_toe', 19: 'RL_toe', 23: 'RR_toe', 26: 'tail_tip'}
LEAF_RADIUS = {5: 0.04, 10: 0.025, 15: 0.025, 19: 0.025, 23: 0.025, 26: 0.012}

# name, joint node, parent link, kind ('body' pts | 'bone' end node), DOF ('3' = pitch/roll/yaw, 'Y' = pitch hinge)
LINKS = [
    dict(name='pelvis',      node=0,  parent=None,       pts=[0, 16, 20, 24], pad=0.05),
    dict(name='lumbar',      node=0,  parent='pelvis',   end=2,  r=0.065),
    dict(name='chest',       node=2,  parent='lumbar',   pts=[2, 3, 6, 11], pad=0.06),
    dict(name='neck',        node=3,  parent='chest',    end=4,  r=0.045),
    dict(name='head',        node=4,  parent='neck',     end=5,  r=0.05),
]
for side, (n0, n1, n2, n3, n4) in dict(FL=(6, 7, 8, 9, 10), FR=(11, 12, 13, 14, 15)).items():
    LINKS += [
        dict(name=f'{side}_shoulder', node=n0, parent='chest' if side else None, end=n1, r=0.04),
        dict(name=f'{side}_upper',    node=n1, parent=f'{side}_shoulder', end=n2, r=0.04),
        dict(name=f'{side}_lower',    node=n2, parent=f'{side}_upper',    end=n3, r=0.028),
        dict(name=f'{side}_paw',      node=n3, parent=f'{side}_lower',    end=n4, r=0.022),
    ]
for side, (n0, n1, n2, n3) in dict(RL=(16, 17, 18, 19), RR=(20, 21, 22, 23)).items():
    LINKS += [
        dict(name=f'{side}_thigh', node=n0, parent='pelvis',            end=n1, r=0.05),
        dict(name=f'{side}_shin',  node=n1, parent=f'{side}_thigh',     end=n2, r=0.03),
        dict(name=f'{side}_foot',  node=n2, parent=f'{side}_shin',      end=n3, r=0.022),
    ]
LINKS += [
    dict(name='tail1', node=24, parent='pelvis', end=25, r=0.02),
    dict(name='tail2', node=25, parent='tail1',  end=26, r=0.015),
]
BY_NAME = {l['name']: l for l in LINKS}
NODE_LINK = {l['node']: l['name'] for l in LINKS if l['name'] != 'lumbar'}   # node -> link whose frame origin is at that node
NODE_LINK[0] = 'pelvis'

# default DOF: 'Y' hinge for distal leg joints, otherwise 3-DOF.  (ASSUMPTION, checked by verify.py)
DEFAULT_DOF = {l['name']: '3' for l in LINKS if l['parent']}
for n in ['FL_lower', 'FL_paw', 'FR_lower', 'FR_paw', 'RL_shin', 'RL_foot', 'RR_shin', 'RR_foot']:
    DEFAULT_DOF[n] = 'Y'

# effort limits N*m (ASSUMPTION, sized for a ~25 kg dog)
def effort_for(name):
    if name in ('lumbar', 'chest'): return 80.0
    if name == 'neck': return 30.0
    if name == 'head': return 15.0
    if name.startswith('tail'): return 5.0
    if name.endswith(('_thigh', '_upper', '_shoulder')): return 70.0
    return 50.0


def to_sim(P_raw):
    """raw (x lateral/left, y up, z forward) -> sim (x forward, y left, z up)."""
    return P_raw[..., [2, 0, 1]]


def load_clips():
    out = {}
    for f in sorted(glob.glob(DATA + '*_joint_pos.txt')):
        d = np.loadtxt(f, delimiter=',')
        out[f.split('/')[-1].replace('_joint_pos.txt', '')] = to_sim(d.reshape(d.shape[0], K, 3))
    return out


# ---------------------------------------------------------------- rest pose
LEG_CHAINS = [(6, 10), (11, 15), (16, 19), (20, 23)]

def choose_rest(clips):
    """Standing frame: legs most extended, torso level. Returns (clip, frame, rest[27,3] aligned & grounded)."""
    best = None
    for name, P in clips.items():
        for f in range(P.shape[0]):
            p = P[f]
            ext = 0
            for a, b in LEG_CHAINS:
                chain = sum(np.linalg.norm(p[i + 1] - p[i]) for i in range(a, b))
                ext += np.linalg.norm(p[b] - p[a]) / chain
            ext /= 4
            tv = p[3] - p[0]
            level = abs(tv[2]) / np.linalg.norm(tv)
            fh = np.array([tv[0], tv[1], 0.0]); fh /= np.linalg.norm(fh)
            stagger = np.mean([abs((p[b] - p[a]) @ fh) for a, b in LEG_CHAINS])   # toe fore/aft of its hip
            tz = [p[t, 2] for t in (10, 15, 19, 23)]
            score = ext - 2.0 * level - 3.0 * stagger - 5.0 * (max(tz) - min(tz))
            if best is None or score > best[0]:
                best = (score, name, f)
    _, name, f = best
    p = clips[name][f].copy()
    fwd = p[3] - p[0]
    yaw = np.arctan2(fwd[1], fwd[0])
    Rz = Rot.from_euler('z', -yaw).as_matrix()
    p = (p - p[0]) @ Rz.T
    p[:, 2] -= min(p[t, 2] for t in (10, 15, 19, 23))
    return name, f, p


LIMB_NODES = {6: [6, 7, 8, 9, 10], 11: [11, 12, 13, 14, 15], 16: [16, 17, 18, 19], 20: [20, 21, 22, 23]}


def widen_rest(rest, half_width=0.10):
    """Morphology change: move the four limb roots (shoulders 6/11, hips 16/20) out to +-half_width
    from the body centreline (rest y), translating each limb with its root. Joint angles are unchanged,
    so mocap swing is preserved but the feet land on a wider base."""
    r = rest.copy()
    for root, nodes in LIMB_NODES.items():
        target = np.sign(rest[root, 1] - rest[0, 1]) * half_width + rest[0, 1]
        r[nodes, 1] += target - rest[root, 1]
    return r


# ---------------------------------------------------------------- math helpers
def kabsch(A, B):
    """R with B ~ R A (rows are points, centred internally)."""
    A = A - A.mean(0); B = B - B.mean(0)
    U, S, Vt = np.linalg.svd(A.T @ B)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def swing(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    c = np.cross(a, b); d = float(a @ b)
    if d < -0.999999:
        ax = np.cross(a, [1, 0, 0])
        if np.linalg.norm(ax) < 1e-6: ax = np.cross(a, [0, 1, 0])
        ax /= np.linalg.norm(ax)
        return Rot.from_rotvec(ax * np.pi).as_matrix()
    q = np.array([c[0], c[1], c[2], 1 + d]); q /= np.linalg.norm(q)
    return Rot.from_quat(q).as_matrix()


def Ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# ---------------------------------------------------------------- fitting
def joint_names(link, dof):
    return [f'{link}_pitch', f'{link}_roll', f'{link}_yaw'] if dof == '3' else [f'{link}_pitch']


def ordered_joint_names(dof_map):
    out = []
    for l in LINKS:
        if l['parent']:
            out += joint_names(l['name'], dof_map[l['name']])
    return out


def fit_frame(p, rest, dof_map, diag=None):
    """p: [27,3] current keypoints (sim frame). Returns base_pos(node0), base_R, dict joint->angle.
    diag (dict, optional): receives per-bone out-of-swing-plane angle (rad) for hinge diagnostics."""
    Rw = {}
    ang = {}
    pel = BY_NAME['pelvis']['pts']
    Rw['pelvis'] = kabsch(rest[pel], p[pel])
    for l in LINKS[1:]:
        n = l['name']; Rp = Rw[l['parent']]
        if 'pts' in l:                                   # rigid body: exact fit
            R = kabsch(rest[l['pts']], p[l['pts']])
            Rloc = Rp.T @ R
            Rw[n] = R
        else:
            d0 = rest[l['end']] - rest[l['node']]
            dc = p[l['end']] - p[l['node']]
            if diag is not None:
                vloc = Rp.T @ dc
                diag[n] = float(np.arcsin(vloc[1] / np.linalg.norm(vloc)) - np.arcsin(d0[1] / np.linalg.norm(d0)))
            if dof_map[n] == '3':
                R = swing(Rp @ d0, dc) @ Rp
                Rloc = Rp.T @ R
                Rw[n] = R
            else:                                        # pitch hinge about local y
                v = Rp.T @ dc
                a = d0
                th = np.arctan2(-(a[0] * v[2] - a[2] * v[0]), a[0] * v[0] + a[2] * v[2])
                Rloc = Ry(th)
                Rw[n] = Rp @ Rloc
        if dof_map[n] == '3':
            e = Rot.from_matrix(Rloc).as_euler('YXZ')    # R = Ry(e0) Rx(e1) Rz(e2)
            ang[f'{n}_pitch'], ang[f'{n}_roll'], ang[f'{n}_yaw'] = map(float, e)
        else:
            ang[f'{n}_pitch'] = float(np.arctan2(Rloc[0, 2], Rloc[0, 0]))
    return p[0].copy(), Rw['pelvis'], ang


def fit_clip(P, rest, dof_map):
    names = ordered_joint_names(dof_map)
    F = P.shape[0]
    pos = np.zeros((F, 3)); quat = np.zeros((F, 4)); q = np.zeros((F, len(names)))
    for f in range(F):
        t, R, ang = fit_frame(P[f], rest, dof_map)
        pos[f] = t; quat[f] = Rot.from_matrix(R).as_quat()
        q[f] = [ang[n] for n in names]
    return pos, quat, q, names


# ---------------------------------------------------------------- URDF
def _fmt(v):
    return ' '.join(f'{x:.6f}' for x in v)


def _rpy_z_to(v):
    v = np.asarray(v, float); L = np.linalg.norm(v)
    R = swing(np.array([0, 0, 1.0]), v / L)
    return Rot.from_matrix(R).as_euler('xyz'), R


def build_urdf(rest, dof_map, limits=None, total_mass=25.0, robot='dog', damping=0.2, friction=0.0, armature=0.0, meshes=None, mesh_prefix='meshes/'):
    """limits: {joint_name: (lo, hi)}; None -> +-pi.
    armature: kg*m^2 added to every principal inertia of each real link (stand-in for motor rotor inertia;
    keeps tiny distal links numerically stable under PD control)."""
    # ---- geometry descriptors per link (in link frame, origin at joint node)
    geoms = {}       # name -> list of dict(kind, origin, rpy, size/radius/length)
    vol = {}
    inertia_data = {}
    def cyl_inertia(m, r, L, R):
        Ia = 0.5 * m * r * r; Ip = m * (3 * r * r + L * L) / 12
        return R @ np.diag([Ip, Ip, Ia]) @ R.T
    def box_inertia(m, s):
        return np.diag([m * (s[1] ** 2 + s[2] ** 2) / 12, m * (s[0] ** 2 + s[2] ** 2) / 12, m * (s[0] ** 2 + s[1] ** 2) / 12])

    shapes = {}      # name -> dict(volume, com(link frame), builder(mass)->inertia)
    for l in LINKS:
        n = l['name']; o = rest[l['node']]
        g = []
        if 'pts' in l:
            pts = rest[l['pts']] - o
            lo, hi = pts.min(0) - l['pad'], pts.max(0) + l['pad']
            size = np.maximum(hi - lo, [0.12, 0.10, 0.10]); ctr = (lo + hi) / 2
            g.append(dict(kind='box', xyz=ctr, rpy=np.zeros(3), size=size))
            V = float(np.prod(size)); com = ctr
            inertia_fn = lambda m, size=size: box_inertia(m, size)
        else:
            v = rest[l['end']] - o; L = float(np.linalg.norm(v)); r = l['r']
            rpy, R = _rpy_z_to(v)
            g.append(dict(kind='cyl', xyz=v / 2, rpy=rpy, r=r, L=L))
            g.append(dict(kind='sph', xyz=np.zeros(3), rpy=np.zeros(3), r=r))
            g.append(dict(kind='sph', xyz=v, rpy=np.zeros(3), r=r))
            V = np.pi * r * r * L + 4 / 3 * np.pi * r ** 3; com = v / 2
            inertia_fn = lambda m, r=r, L=L, R=R: cyl_inertia(m, r, L, R)
        geoms[n] = g
        shapes[n] = dict(V=V, com=com, inertia=inertia_fn)
    for leaf in LEAVES:
        r = LEAF_RADIUS[leaf]
        shapes[LEAF_NAMES[leaf]] = dict(V=4 / 3 * np.pi * r ** 3, com=np.zeros(3),
                                        inertia=lambda m, r=r: np.eye(3) * 0.4 * m * r * r)
        geoms[LEAF_NAMES[leaf]] = [dict(kind='sph', xyz=np.zeros(3), rpy=np.zeros(3), r=r)]
    if meshes:   # replace primitive shapes by triangle meshes (mass/inertia from mesh volume, uniform density)
        for nm, m in meshes.items():
            I1 = np.array(m['I1']); V = m['V']
            shapes[nm] = dict(V=V, com=np.array(m['com']), inertia=(lambda mm, I1=I1, V=V: I1 * mm / V))
            geoms[nm] = [dict(kind='mesh', vis=mesh_prefix + m['vis'], col=mesh_prefix + m['col'], xyz=np.zeros(3), rpy=np.zeros(3))]
    rho = total_mass / sum(s['V'] for s in shapes.values())
    for s in shapes.values():
        s['m'] = rho * s['V']

    def geom_xml(gs, tag):
        out = []
        for g in gs:
            if g['kind'] == 'box':
                shp = f'<box size="{_fmt(g["size"])}"/>'
            elif g['kind'] == 'cyl':
                shp = f'<cylinder radius="{g["r"]:.5f}" length="{g["L"]:.5f}"/>'
            elif g['kind'] == 'mesh':
                shp = f'<mesh filename="{g["vis"] if tag == "visual" else g["col"]}"/>'
            else:
                shp = f'<sphere radius="{g["r"]:.5f}"/>'
            col = '' if tag == 'collision' else '<material name="dogcol"/>'
            out.append(f'    <{tag}><origin xyz="{_fmt(g["xyz"])}" rpy="{_fmt(g["rpy"])}"/><geometry>{shp}</geometry>{col}</{tag}>')
        return '\n'.join(out)

    def link_xml(name, shape_name):
        s = shapes[shape_name]; I = s['inertia'](s['m']) + armature * np.eye(3)
        return (f'  <link name="{name}">\n'
                f'    <inertial><origin xyz="{_fmt(s["com"])}" rpy="0 0 0"/><mass value="{s["m"]:.5f}"/>'
                f'<inertia ixx="{I[0,0]:.7f}" ixy="{I[0,1]:.7f}" ixz="{I[0,2]:.7f}" iyy="{I[1,1]:.7f}" iyz="{I[1,2]:.7f}" izz="{I[2,2]:.7f}"/></inertial>\n'
                f'{geom_xml(geoms[shape_name], "visual")}\n{geom_xml(geoms[shape_name], "collision")}\n  </link>')

    def dummy_xml(name):
        return (f'  <link name="{name}"><inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="0.01"/>'
                f'<inertia ixx="1e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="1e-5"/></inertial></link>')

    def joint_xml(jn, parent, child, xyz, axis, eff, lim):
        lo, hi = lim.get(jn, (-np.pi, np.pi)) if lim else (-np.pi, np.pi)
        return (f'  <joint name="{jn}" type="revolute"><parent link="{parent}"/><child link="{child}"/>'
                f'<origin xyz="{_fmt(xyz)}" rpy="0 0 0"/><axis xyz="{axis}"/>'
                f'<limit lower="{lo:.4f}" upper="{hi:.4f}" effort="{eff:.1f}" velocity="40"/>'
                f'<dynamics damping="{damping}" friction="{friction}"/></joint>')

    X = [f'<?xml version="1.0"?>',
         f'<!-- Dog skeleton: structure measured from AI4Animation dog mocap keypoints; masses/radii/limits are assumptions. -->',
         f'<robot name="{robot}">', '  <material name="dogcol"><color rgba="0.72 0.55 0.36 1"/></material>']
    X.append(link_xml('pelvis', 'pelvis'))
    for l in LINKS[1:]:
        n = l['name']; par = BY_NAME[l['parent']]
        off = rest[l['node']] - rest[par['node']]
        eff = effort_for(n)
        if dof_map[n] == '3':
            X.append(dummy_xml(f'{n}_d1')); X.append(dummy_xml(f'{n}_d2'))
            X.append(link_xml(n, n))
            X.append(joint_xml(f'{n}_pitch', l['parent'], f'{n}_d1', off, '0 1 0', eff, limits))
            X.append(joint_xml(f'{n}_roll', f'{n}_d1', f'{n}_d2', np.zeros(3), '1 0 0', eff, limits))
            X.append(joint_xml(f'{n}_yaw', f'{n}_d2', n, np.zeros(3), '0 0 1', eff, limits))
        else:
            X.append(link_xml(n, n))
            X.append(joint_xml(f'{n}_pitch', l['parent'], n, off, '0 1 0', eff, limits))
    for leaf in LEAVES:
        ln = LEAF_NAMES[leaf]
        parent_link = [l['name'] for l in LINKS if l.get('end') == leaf][0]
        off = rest[leaf] - rest[BY_NAME[parent_link]['node']]
        X.append(link_xml(ln, ln))
        X.append(f'  <joint name="{ln}_fixed" type="fixed"><parent link="{parent_link}"/><child link="{ln}"/>'
                 f'<origin xyz="{_fmt(off)}" rpy="0 0 0"/></joint>')
    X.append('</robot>')
    return '\n'.join(X), rho, {k: v['m'] for k, v in shapes.items()}
