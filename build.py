import sys, json
import numpy as np
OUT = sys.argv[1]
sys.path.insert(0, OUT)
import dog_model as dm

clips = dm.load_clips()
rest = np.load(OUT + '/rest.npy')
all3 = {l['name']: '3' for l in dm.LINKS if l['parent']}

store = {}
Qall = []
for cn, P in clips.items():
    pos, quat, q, names = dm.fit_clip(P, rest, all3)
    store[cn + '__pos'] = pos; store[cn + '__quat'] = quat; store[cn + '__q'] = q
    Qall.append(q)
Qall = np.concatenate(Qall, 0)
np.savez(OUT + '/dog_motions_fit.npz', joint_names=np.array(names), **store)
print('fitted', Qall.shape[0], 'frames,', len(names), 'joints (all 3-DOF)')

MARGIN = 0.15
limits = {n: (float(Qall[:, i].min() - MARGIN), float(Qall[:, i].max() + MARGIN)) for i, n in enumerate(names)}
json.dump(limits, open(OUT + '/joint_limits.json', 'w'), indent=1)

ARM = 1.5e-3
xml, rho, masses = dm.build_urdf(rest, all3, limits, total_mass=25.0, robot='dog', armature=ARM)
open(OUT + '/dog.urdf', 'w').write(xml)
print('wrote dog.urdf  density %.0f kg/m^3  total link mass %.2f kg' % (rho, sum(masses.values())))
for k in ['pelvis', 'chest', 'lumbar', 'RL_thigh', 'RL_shin', 'RL_foot', 'FL_upper', 'FL_lower', 'head']:
    print(f'   {k:10s} {masses[k]:.2f} kg')

xmlw, _, _ = dm.build_urdf(dm.widen_rest(rest, 0.10), all3, limits, total_mass=25.0, robot='dog_wide', armature=ARM)
open(OUT + '/dog_wide.urdf', 'w').write(xmlw)
print('wrote dog_wide.urdf (hips/shoulders at +-0.10 m)')

# hinge-leg variant for comparison (axis = local y, hinges on distal leg joints)
xml2, _, _ = dm.build_urdf(rest, dm.DEFAULT_DOF, None, total_mass=25.0, robot='dog_hinge', armature=ARM)
open(OUT + '/dog_hinge.urdf', 'w').write(xml2)
print('wrote dog_hinge.urdf')
