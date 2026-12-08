"""Hold test + overlay render for a hinge ragdoll: python -I check_ragdoll.py dog [old_xml]
Stands the body in the template pose under PD for 6 s (drift printed; mocap joint limits disabled for the test since the template lies outside them), and renders ragdoll | SMAL mesh | old ragdoll."""
import os, sys, numpy as np, mujoco, trimesh, imageio
HERE = os.path.dirname(os.path.abspath(__file__)); name = sys.argv[1]; old = sys.argv[2] if len(sys.argv) > 2 else None
os.environ.setdefault('MUJOCO_GL', 'egl')
meta = np.load(f'{HERE}/smal_{name}_meta.npz'); tab = np.load(f'{HERE}/smal_{name}_tables.npz')
M = np.load(f'{HERE}/smal/smal_model.npz')
V = (M['v_template'] + M['shapedirs'] @ meta['betas']) * float(meta['scale']); F = M['faces']
m = mujoco.MjModel.from_xml_path(os.environ.get('XML', f'{HERE}/smal_{name}.xml')); d = mujoco.MjData(m)
# ground the template: lowest paw-sphere bottom at z=0
toe_sites = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n + '_site') for n in meta['names'][meta['toes']]]
m.jnt_limited[:] = 0; q_hold = np.zeros(m.nq - 7)      # template stance (wide, statically stable); mocap limits exclude it, so they're off for this test only
d.qpos[:] = 0; d.qpos[3] = 1; d.qpos[7:] = q_hold; mujoco.mj_forward(m, d)
low = min(d.site_xpos[s, 2] - 0.025 for s in toe_sites); d.qpos[2] = -low + 0.002; mujoco.mj_forward(m, d)
z0 = d.qpos[2]; kp, kd, idx = tab['kp'], tab['kd'], tab['act_idx']
def pd():
    d.ctrl[:] = np.clip(kp * (q_hold[idx] - d.qpos[7:][idx]) - kd * d.qvel[6:][idx], -tab['eff'], tab['eff'])
for i in range(3000):
    pd(); mujoco.mj_step(m, d)
print(f'{name}: hold 6 s  height drift {1000*(d.qpos[2]-z0):+.1f} mm  pitch/roll {np.degrees(np.abs(d.qpos[4:6])).max()*2:.1f} deg  max actuated joint error {np.degrees(np.abs(d.qpos[7:][idx]-q_hold[idx])).max():.1f} deg  torque {100*np.abs(d.ctrl).max()/tab['eff'].max():.0f}%')
# ---- render overlay: ragdoll (template) | mesh | old ragdoll
def render(xml_path, cam_azim=135):
    mm = mujoco.MjModel.from_xml_path(xml_path); dd = mujoco.MjData(mm); dd.qpos[:] = 0; dd.qpos[3] = 1; dd.qpos[2] = z0
    if mm.nq == m.nq: dd.qpos[7:] = q_hold
    mujoco.mj_forward(mm, dd)
    r = mujoco.Renderer(mm, 480, 640); cam = mujoco.MjvCamera(); cam.lookat[:] = [0, 0, 0.35]; cam.distance = 2.2; cam.elevation = -12; cam.azimuth = cam_azim
    r.update_scene(dd, cam); img = r.render(); r.close(); return img
mesh_dir = f'{HERE}/_mesh_tmp'; os.makedirs(mesh_dir, exist_ok=True)
trimesh.Trimesh(V, F).export(f'{mesh_dir}/smal_{name}.stl')
xml_mesh = f'''<mujoco><asset><mesh name="skin" file="{mesh_dir}/smal_{name}.stl"/></asset><worldbody>
<light pos="0 0 3" dir="0 0 -1" directional="true"/><geom type="plane" size="0 0 0.05" rgba="0.8 0.85 0.8 1"/>
<body pos="0 0 {z0}"><freejoint/><geom type="mesh" mesh="skin" rgba="0.75 0.6 0.45 1" contype="0" conaffinity="0"/></body></worldbody></mujoco>'''
open(f'{mesh_dir}/mesh_{name}.xml', 'w').write(xml_mesh)
panels = [render(f'{HERE}/smal_{name}.xml'), render(f'{mesh_dir}/mesh_{name}.xml')] + ([render(old)] if old else [])
imageio.imwrite(f'{HERE}/ragdoll_{name}_overlay.png', np.concatenate(panels, 1)); print('wrote', f'ragdoll_{name}_overlay.png')
