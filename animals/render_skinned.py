"""Skinned render of a simulated SMAL ragdoll: physics capsules (left) | SMAL mesh skinned from the same joint angles (right).
   python -I render_skinned.py <qpos.npy> <animal> <out.mp4>      (qpos: [T, nq] from the simulator, 30 Hz)
   python -I render_skinned.py --rollout <run_dir> <qpos.npy>     (dump a policy rollout from a train_mj.py checkpoint first)
Capsules are rendered by MuJoCo (EGL) and the mesh by pyrender in a subprocess, since the two GL stacks can't share a process."""
import os, sys, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

if sys.argv[1] == '--rollout':
    run, out = sys.argv[2], sys.argv[3]
    import torch; sys.argv = [sys.argv[0], 'x']
    from train_mj import Policy, RunningNorm
    from mj_env import MjMimic, CTRL_HZ
    ck = torch.load(f'{run}/latest.pt', weights_only=False); env = MjMimic(body=ck['body'], ref=ck['ref'], max_steps=6 * CTRL_HZ)
    pol = Policy(env.n_obs, env.n_act); pol.load_state_dict(ck['sd']); norm = RunningNorm(env.n_obs); norm.mean, norm.M2, norm.n = ck['norm']['mean'], ck['norm']['M2'], ck['norm']['n']
    o = env.reset(0); Q = [env.d.qpos.copy()]
    for k in range(env.max_steps):
        with torch.no_grad(): act = pol.pi(torch.as_tensor(norm(o), dtype=torch.float32)).numpy()
        o, r, done, info = env.step(act); Q.append(env.d.qpos.copy())
        if done: break
    np.save(out, np.array(Q)); print('rollout', len(Q), 'frames ->', out); sys.exit()

if sys.argv[1] == '--mesh':                                                             # pyrender subprocess: skin + render mesh frames
    if sys.platform.startswith('linux'): os.environ['PYOPENGL_PLATFORM'] = 'egl'
    qpos_f, animal, out, W, H = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
    import trimesh, pyrender
    from scipy.spatial.transform import Rotation as Rot
    from retarget_smal import Body, FAMILY, BETAS_DOG, S_DOG, CM, F, KT, NJ
    meta = np.load(f'{HERE}/smal_{animal}_meta.npz'); body = Body(meta['betas'], float(meta['scale'])); J0 = meta['J'][0]
    names = list(meta['names']); jnt = list(np.load(f'{HERE}/smal_{animal}_tables.npz')['names'])
    import mujoco; m = mujoco.MjModel.from_xml_path(f'{HERE}/smal_{animal}.xml')
    adr = {}
    for j in list(meta['actuated']) + list(meta['passive']):
        adr[j] = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'{names[j]}_{ax}')] for ax in 'zxy']
    def to_x(q):
        Rg = Rot.from_quat(q[[4, 5, 6, 3]]); th = np.zeros((NJ, 3))
        for j, a in adr.items(): th[j] = Rot.from_euler('ZXY', q[a]).as_rotvec()
        return np.concatenate([Rg.as_rotvec(), q[:3] - Rg.apply(J0), th.ravel()])
    Q = np.load(qpos_f); scene = pyrender.Scene(bg_color=[0.72, 0.76, 0.72, 1], ambient_light=[0.35] * 3)
    floor = pyrender.Mesh.from_trimesh(trimesh.creation.box([20, 20, 0.01]).apply_translation([0, 0, -0.005]), smooth=False); scene.add(floor)
    light = pyrender.DirectionalLight(intensity=4.0); scene.add(light, pose=trimesh.transformations.rotation_matrix(-0.6, [1, 0, 0]))
    cam = pyrender.PerspectiveCamera(yfov=np.radians(45)); cam_node = scene.add(cam); r = pyrender.OffscreenRenderer(W, H); frames = []
    mesh_node = None
    for q in Q:
        V = body.skin(to_x(q)); tm = trimesh.Trimesh(V, F, process=False); tm.visual.vertex_colors = [190, 150, 110, 255]
        if mesh_node: scene.remove_node(mesh_node)
        mesh_node = scene.add(pyrender.Mesh.from_trimesh(tm, smooth=True))
        look = q[:3] + [0.1, 0, -0.15]; eye = look - 2.0 * np.array([np.cos(np.radians(135)) * np.cos(np.radians(-15)), np.sin(np.radians(135)) * np.cos(np.radians(-15)), np.sin(np.radians(-15))])   # = MuJoCo az 135, el -15
        z = (eye - look) / np.linalg.norm(eye - look); x = np.cross([0, 0, 1], z); x /= np.linalg.norm(x); y = np.cross(z, x)
        pose = np.eye(4); pose[:3, :3] = np.stack([x, y, z], 1); pose[:3, 3] = eye; scene.set_pose(cam_node, pose)
        frames.append(r.render(scene)[0])
    np.save(out, np.array(frames)); print('mesh frames', len(frames)); sys.exit()

qpos_f, animal, out = sys.argv[1:4]; fps = int(sys.argv[4]) if len(sys.argv) > 4 else 30; W, H = 640, 480
if sys.platform.startswith('linux'): os.environ.setdefault('MUJOCO_GL', 'egl')     # headless on Linux; macOS uses its native GL
import mujoco, imageio
m = mujoco.MjModel.from_xml_path(f'{HERE}/smal_{animal}.xml'); d = mujoco.MjData(m); r = mujoco.Renderer(m, H, W); cam = mujoco.MjvCamera(); cam.distance = 2.0; cam.elevation = -15; cam.azimuth = 135
Q = np.load(qpos_f); caps = []
for q in Q:
    d.qpos[:] = q; mujoco.mj_forward(m, d); cam.lookat[:] = q[:3] + [0.1, 0, -0.15]; r.update_scene(d, cam); caps.append(r.render())
if not os.path.exists(f'{HERE}/smal/smal_model.npz'):                                   # no SMAL model here: write the ragdoll view only
    print(f'{HERE}/smal/smal_model.npz not found: skipping the skinned SMAL panel')
    imageio.mimsave(out, caps, fps=fps); print('wrote', out, '(ragdoll only)'); sys.exit()
mesh_f = out + '.mesh.npy'
subprocess.run([sys.executable, '-I', __file__, '--mesh', qpos_f, animal, mesh_f, str(W), str(H)], check=True)
mesh = np.load(mesh_f); os.remove(mesh_f)
imageio.mimsave(out, [np.concatenate([c, mm], 1) for c, mm in zip(caps, mesh)], fps=fps); print('wrote', out)
