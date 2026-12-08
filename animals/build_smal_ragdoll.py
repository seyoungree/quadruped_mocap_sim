"""Physical ragdoll from a SMAL body: one rigid body per skeleton joint, capsules along the bones with radii from the mesh,
masses from mesh volume (per-joint skinning ownership), ball joints with cone limits from the mocap range, 3 torque motors per
actuated joint (explicit PD applied by the env).  Zero pose = SMAL template (x forward, z up).
   python -I build_smal_ragdoll.py [dog|cat|horse|cow|hippo ...]   -> smal_<name>.xml, smal_<name>_meta.npz"""
import os, sys, numpy as np, trimesh, mujoco
from scipy.spatial.transform import Rotation as Rot
HERE = os.path.dirname(os.path.abspath(__file__))
M = np.load(f'{HERE}/smal/smal_model.npz'); TPL, SD, JR, F, W, KT, CM = M['v_template'], M['shapedirs'], M['J_regressor'], M['faces'], M['weights'], M['kintree'][0], M['cluster_means']
KT = np.where(KT > 100, -1, KT.astype(np.int64)).astype(int); NJ = 35
Z = np.load(f'{HERE}/smal/smal_fit_rest.npz'); S_DOG = float(Z['scale']); BETAS = {'dog': Z['betas'], 'cat': CM[0], 'horse': CM[2], 'cow': CM[3], 'hippo': CM[4]}
NAME = ['pelvis', 'spine0', 'spine1', 'spine2', 'spine3', 'spine4', 'chest', 'FL_shoulder', 'FL_elbow', 'FL_wrist', 'FL_toe', 'FR_shoulder', 'FR_elbow', 'FR_wrist', 'FR_toe',
        'neck', 'head', 'RL_hip', 'RL_stifle', 'RL_hock', 'RL_toe', 'RR_hip', 'RR_stifle', 'RR_hock', 'RR_toe', 'tail0', 'tail1', 'tail2', 'tail3', 'tail4', 'tail5', 'tail6', 'nose', 'ear_L', 'ear_R']
ACTUATED = [2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 18, 19, 21, 22, 23]      # spine, chest, legs, neck, head
PASSIVE = [25, 26, 27, 28]                                                            # tail, springs only
FIXED = [1, 10, 14, 20, 24, 29, 30, 31, 32, 33, 34]                                   # fused to parent (no joint)
TOES = [10, 14, 20, 24]; MIMIC_SITES = [0, 6, 16]                                   # pelvis, chest, head: reference keypoints for mimic rewards
TOTAL_MASS = {'dog': 30.0, 'cat': 5.0, 'horse': 450.0, 'cow': 600.0, 'hippo': 1500.0}
# per joint group, scaled by total body mass M (kg): torque limit (N m) and PD gains (N m/rad); Go2 reference: 12 kg, 45 N m knees, kp 30
GROUP = {**{j: 'leg' for j in [7, 8, 9, 11, 12, 13, 17, 18, 19, 21, 22, 23]}, **{j: 'spine' for j in [2, 3, 4, 5, 6]}, 15: 'neck', 16: 'neck'}
EFF_PER_KG = {'leg': 4.0, 'spine': 6.0, 'neck': 2.0}; KP_PER_KG = {'leg': 4.0, 'spine': 10.0, 'neck': 3.0}; KD_RATIO = 0.01

AXIS = {'x': '1 0 0', 'y': '0 1 0', 'z': '0 0 1'}
AXES = ['z', 'x', 'y']                                                               # hinge order per joint; MuJoCo composes Rz Rx Ry (SciPy 'ZXY')
def rotvec_to_hinges(th): return Rot.from_rotvec(th).as_euler('ZXY')                 # -> [z, x, y] angles (rad)
def mocap_limits():
    """per-axis hinge range (deg, [NJ, 3, 2]) from the Euler angles seen in all fitted clips, widened by 30% + 10 deg, at least +-20."""
    import glob
    lo, hi = np.full((NJ, 3), np.inf), np.full((NJ, 3), -np.inf)
    for f in glob.glob(f'{HERE}/smal/smal_*.npz'):
        d = np.load(f)
        if 'x' in d and d['x'].ndim == 2:
            e = np.degrees(np.array([[rotvec_to_hinges(t) for t in x[6:].reshape(NJ, 3)] for x in d['x']]))
            lo = np.minimum(lo, e.min(0)); hi = np.maximum(hi, e.max(0))
    lo = np.where(np.isfinite(lo), lo, 0); hi = np.where(np.isfinite(hi), hi, 0); mid = 0.5 * (lo + hi); half = np.maximum(0.65 * (hi - lo) + 10, 20)
    return np.stack([mid - half, mid + half], -1)

def subtree(j, children):
    out = [j]
    for c in children[j]: out += subtree(c, children)
    return out

def build(name, scale=None, total_mass=None):
    betas = BETAS[name]; scale = scale or S_DOG; V = (TPL + SD @ betas) * scale; J = (JR @ (TPL + SD @ betas)) * scale
    children = {j: [c for c in range(NJ) if KT[c] == j] for j in range(NJ)}
    own = W.argmax(1)
    # per-part volume: convex hull of owned vertices; scaled so the whole body has total_mass
    vol = np.zeros(NJ)
    for j in range(NJ):
        pts = V[own == j]
        if len(pts) >= 4:
            try: vol[j] = trimesh.convex.convex_hull(pts).volume
            except Exception: vol[j] = 0
    # segment-mass fractions for a dog (trunk ~55%, head 7%, neck 5%, each foreleg 7%, each hindleg 8.5%, tail 2%); volume splits within a segment
    SEG = {'trunk': [0, 1, 2, 3, 4, 5, 6], 'head': [16, 32, 33, 34], 'neck': [15], 'FL': [7, 8, 9, 10], 'FR': [11, 12, 13, 14], 'RL': [17, 18, 19, 20], 'RR': [21, 22, 23, 24], 'tail': list(range(25, 32))}
    FRAC = {'trunk': 0.55, 'head': 0.07, 'neck': 0.05, 'FL': 0.07, 'FR': 0.07, 'RL': 0.085, 'RR': 0.085, 'tail': 0.02}
    mass = np.zeros(NJ); Mt = total_mass or TOTAL_MASS[name]
    for seg, js in SEG.items():
        v = np.array([max(vol[j], 1e-6) for j in js]); mass[js] = FRAC[seg] * Mt * v / v.sum()
    # fold fixed joints' mass into their parents (keeps the rigid-body count right)
    eff_parent = {j: (KT[j] if j not in FIXED else None) for j in range(NJ)}
    def host(j):
        while j in FIXED: j = KT[j]
        return j
    m_body = np.zeros(NJ)
    for j in range(NJ): m_body[host(j)] += mass[j]
    # one capsule per rigid body, fitted to the mesh vertices the body owns (skinning argmax; fixed children fold into their host):
    # axis = the bone direction (to the next joint of the same segment: along the spine, down the leg, along the snout),
    # length = vertex extent along it, radius = median perpendicular distance.  Paws are separate contact spheres at the toe joint.
    def capvol(r, L): return np.pi * r ** 2 * L + 4 / 3 * np.pi * r ** 3
    seg_of = {j: s for s, js in SEG.items() for j in js}; NEXT_SEG = {'trunk': 'neck', 'neck': 'head', 'head': None}
    def bone_axis(j):
        cs = children[j]; same = [c for c in cs if seg_of.get(c) == seg_of.get(j)] or [c for c in cs if seg_of.get(c) == NEXT_SEG.get(seg_of.get(j))] or cs
        cands = [J[c] - J[j] for c in same] + [J[cc] - J[j] for c in same if c in FIXED for cc in children[c]]
        cands = [d for d in cands if np.linalg.norm(d) > 0.01] or [J[j] - J[KT[j]]]
        return cands[0] / np.linalg.norm(cands[0])
    def fit_capsule(pts, origin, u):
        p = pts - origin; c = p.mean(0)
        t = (p - c) @ u; perp = np.linalg.norm((p - c) - t[:, None] * u, axis=1)
        r = float(np.clip(np.median(perp) * 1.05, 0.012, 0.16)); half = float(0.5 * (t.max() - t.min()))
        L = max(2 * half - 2 * r, 0.0); a, b = c - u * L / 2, c + u * L / 2
        return r, L, a, b
    shapes = {}                                                                       # host j -> list of (kind, params, volume)
    for j in range(NJ):
        if j in FIXED and j not in TOES: continue
        if j in TOES:
            r = 0.025; shapes[j] = [('sphere', (J[j] - J[host(KT[j])], r), capvol(r, 0))]; continue
        members = [j] + [c for c in range(NJ) if c in FIXED and c not in TOES + [33, 34] and host(c) == j]   # ears left out
        pts = V[np.isin(own, members)]
        if len(pts) < 8: r = 0.02; shapes[j] = [('sphere', (np.zeros(3), r), capvol(r, 0))]; continue
        u = bone_axis(j); r, L, a, b = fit_capsule(pts, J[j], u)
        if seg_of.get(j) in ('FL', 'FR', 'RL', 'RR', 'neck', 'head'):                 # bone-like parts: capsule spans exactly joint -> next joint
            nxt = [c for c in children[j] if seg_of.get(c) == seg_of.get(j)] or [c for c in children[j] if seg_of.get(c) == NEXT_SEG.get(seg_of.get(j))]
            Lb = np.linalg.norm(J[nxt[0]] - J[j]); r = min(r, Lb / 2); L = max(Lb - 2 * r, 0.0); a, b = u * r, u * (r + L)
        shapes[j] = [('capsule', (a, b, r), capvol(r, L))] if L > 0.005 else [('sphere', (0.5 * (a + b), r), capvol(r, 0))]
    rad = {j: shapes[j][0][1][-1] for j in shapes}
    lim = mocap_limits(); m_sub = {j: sum(m_body[k] for k in subtree(j, children)) for j in range(NJ)}
    def body_xml(j, depth):
        ind = '  ' * depth; pos = J[j] - (J[host(KT[j])] if KT[j] >= 0 else 0)
        s = f'{ind}<body name="{NAME[j]}" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}">\n'
        if KT[j] < 0: s += f'{ind}  <freejoint name="root"/>\n'
        elif j in ACTUATED:
            for k, ax in enumerate(AXES): s += f'{ind}  <joint name="{NAME[j]}_{ax}" type="hinge" axis="{AXIS[ax]}" range="{lim[j, k, 0]:.0f} {lim[j, k, 1]:.0f}" damping="{0.08*KP_PER_KG[GROUP[j]]*m_body.sum():.2f}" armature="{0.02 if GROUP[j]=='leg' else 0.05}"/>\n'
        elif j in PASSIVE:
            for k, ax in enumerate(AXES): s += f'{ind}  <joint name="{NAME[j]}_{ax}" type="hinge" axis="{AXIS[ax]}" range="-60 60" stiffness="0.3" damping="0.02" armature="0.001"/>\n'
        if j in MIMIC_SITES: s += f'{ind}  <site name="{NAME[j]}_site" size="0.005" group="4"/>\n'
        # geometry: the body's fitted capsule plus the paw spheres of fixed toe children; density so the body carries its segment mass
        geoms = list(shapes[j]) + [g for c in children[j] if c in TOES for g in shapes[c]]
        dens = m_body[j] / max(sum(g[2] for g in geoms), 1e-6)
        for kind, prm, _ in geoms:
            if kind == 'capsule': a, b, r = prm; s += f'{ind}  <geom type="capsule" fromto="{a[0]:.4f} {a[1]:.4f} {a[2]:.4f} {b[0]:.4f} {b[1]:.4f} {b[2]:.4f}" size="{r:.4f}" density="{dens:.1f}"/>\n'
            else: p, r = prm; s += f'{ind}  <geom type="sphere" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" size="{r:.4f}" density="{dens:.1f}"/>\n'
        for c in children[j]:
            if c in TOES: d = J[c] - J[j]; s += f'{ind}  <site name="{NAME[c]}_site" pos="{d[0]:.4f} {d[1]:.4f} {d[2]:.4f}" size="0.005" group="4"/>\n'
        for c in moving_children(j): s += body_xml(c, depth + 1)
        return s + f'{ind}</body>\n'
    def moving_children(j):
        """non-fixed descendants reached through fixed nodes (a fixed joint is fused into its parent body)."""
        out = []
        for c in children[j]: out += ([c] if c not in FIXED else moving_children(c))
        return out
    Mtot = m_body.sum(); eff = {j: EFF_PER_KG[GROUP[j]] * Mtot for j in ACTUATED}
    act = ''.join(f'<motor name="{NAME[j]}_{ax}" joint="{NAME[j]}_{ax}" ctrlrange="-{eff[j]:.1f} {eff[j]:.1f}"/>\n    ' for j in ACTUATED for ax in AXES)
    xml = f'''<mujoco model="smal_{name}">
  <compiler angle="degree"/>
  <option timestep="0.002" integrator="implicitfast" cone="pyramidal"/>
  <default>
    <geom friction="0.8" margin="0.001" condim="3" contype="1" conaffinity="0" group="0" rgba="0.75 0.6 0.45 1"/>
    <joint limited="true"/>
  </default>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" contype="0" conaffinity="1" friction="1.0" rgba="0.8 0.85 0.8 1"/>
{body_xml(0, 2)}  </worldbody>
  <actuator>
    {act}</actuator>
</mujoco>'''
    path = f'{HERE}/smal_{name}.xml'; open(path, 'w').write(xml)
    m = mujoco.MjModel.from_xml_path(path)
    kp = np.array([KP_PER_KG[GROUP[j]] * Mtot for j in ACTUATED for _ in range(3)]); kd = KD_RATIO * kp
    act_idx = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'{NAME[j]}_{ax}')] - 7 for j in ACTUATED for ax in AXES])
    np.savez(f'{HERE}/smal_{name}_meta.npz', actuated=np.array(ACTUATED), passive=np.array(PASSIVE), kp=kp, kd=kd, eff=m.actuator_ctrlrange[:, 1].copy(), act_idx=act_idx,
             scale=scale, betas=betas, J=J, names=np.array(NAME), toes=np.array(TOES), mass=m_body, total_mass=m_body.sum())
    np.savez(f'{HERE}/smal_{name}_tables.npz', kp=kp, kd=kd, eff=m.actuator_ctrlrange[:, 1].copy(), act_idx=act_idx, names=np.array([f'{NAME[j]}_{ax}' for j in ACTUATED for ax in AXES]))
    print(f'{name}: nbody {m.nbody} nq {m.nq} nv {m.nv} nu {m.nu} ngeom {m.ngeom}  mass {m_body.sum():.1f} kg  leg radius FL {rad[8]:.3f} torso {rad[5]:.3f}  kp range {kp.min():.0f}-{kp.max():.0f}')
    return path

if __name__ == '__main__':
    for n in (sys.argv[1:] or ['dog']): build(n)
