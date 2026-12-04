import sys, json, numpy as np
O = sys.argv[1]; sys.path.insert(0, O)
import dog_model as dm
rest = dm.widen_rest(np.load(O + '/rest.npy'), 0.10)
lim = {k: tuple(v) for k, v in json.load(open(O + '/joint_limits.json')).items()}
info = json.load(open(O + '/meshes/mesh_info.json'))
all3 = {l['name']: '3' for l in dm.LINKS if l['parent']}
xml, rho, masses = dm.build_urdf(rest, all3, lim, total_mass=25.0, robot='dog_wide_mesh', armature=1.5e-3, meshes=info)
open(O + '/dog_wide_mesh.urdf', 'w').write(xml)
print('wrote dog_wide_mesh.urdf  density %.0f kg/m^3  total %.2f kg' % (rho, sum(masses.values())))
for k in ['pelvis', 'chest', 'lumbar', 'head', 'RL_thigh', 'RL_shin', 'FL_upper', 'FL_lower', 'tail1']:
    print(f'   {k:9s} {masses[k]:.2f} kg')
