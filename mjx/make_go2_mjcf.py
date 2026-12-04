"""Go2 MJCF for MJX from the repo's (Menagerie-style) go2.xml: visual meshes stripped, floor added, foot sites, optional leg-length
scale (thigh and calf lengths x s, masses unchanged).  python make_go2_mjcf.py [scale ...]  -> go2_mjx.xml / go2_s075_mjx.xml ..."""
import re, sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = '/tmp/AMP_for_hardware/deploy/assets/go2/go2.xml'
L = 0.213
KP, KD = 30.0, 0.7          # explicit PD per 2 ms substep (legged_gym go2 defaults are 20 / 0.5)


def build(s):
    xml = open(SRC).read()
    xml = re.sub(r'\n\s*<geom[^>]*class="visual"[^>]*/>', '', xml)
    xml = re.sub(r'\n\s*<mesh file="[^"]*"/>', '', xml)
    xml = xml.replace('<option cone="elliptic" impratio="100"/>', '<option timestep="0.002" integrator="implicitfast" cone="pyramidal"/>')
    xml = xml.replace('<geom friction="0.6" margin="0.001" condim="1"/>', '<geom friction="0.6" margin="0.001" condim="1" contype="1" conaffinity="0"/>')
    xml = xml.replace('condim="6"', 'condim="3"')
    xml = xml.replace('<geom group="3"/>', '<geom group="0" rgba="0.25 0.25 0.28 1"/>')        # collision geoms are what we render
    xml = xml.replace('size="0.005"/>', 'size="0.005" group="4"/>')
    # leg lengths
    xml = xml.replace(f'pos="-0.002 0 -{L}"', f'pos="-0.002 0 -{L*s:.4f}"')                       # foot geom (default class)
    xml = xml.replace(f'<body name="FL_calf" pos="0 0 -{L}">', f'<body name="FL_calf" pos="0 0 -{L*s:.4f}">')
    for leg in ['FL', 'FR', 'RL', 'RR']:
        xml = xml.replace(f'<body name="{leg}_calf" pos="0 0 -{L}">', f'<body name="{leg}_calf" pos="0 0 -{L*s:.4f}">')
        xml = xml.replace(f'<geom name="{leg}" class="foot"/>', f'<site name="{leg}_foot" pos="-0.002 0 -{L*s:.4f}" size="0.005"/>\n            <geom name="{leg}" class="foot"/>')
    xml = xml.replace('size="0.1065 0.01225 0.017" pos="0 0 -0.1065"', f'size="{0.1065*s:.4f} 0.01225 0.017" pos="0 0 -{0.1065*s:.4f}"')  # thigh box
    xml = re.sub(r'size="(0\.01[23]) 0\.06" pos="(0\.0(?:08|1)) 0 -0\.06"', lambda m: f'size="{m.group(1)} {0.06*s:.4f}" pos="{m.group(2)} 0 -{0.06*s:.4f}"', xml)
    xml = xml.replace('size="0.011 0.0325" pos="0.02 0 -0.148"', f'size="0.011 {0.0325*s:.4f}" pos="0.02 0 -{0.148*s:.4f}"')
    # world: floor + light
    xml = xml.replace('<worldbody>', '<worldbody>\n    <light pos="0 0 3" dir="0 0 -1" directional="true"/>\n'
                      '    <geom name="floor" type="plane" size="0 0 0.05" contype="0" conaffinity="1" friction="1.0" rgba="0.8 0.85 0.8 1"/>')
    return xml


if __name__ == '__main__':
    scales = [float(a) for a in sys.argv[1:]] or [1.0, 0.75, 1.25]
    import mujoco
    for s in scales:
        name = 'go2' if s == 1.0 else f'go2_s{int(round(s*100)):03d}'
        path = f'{HERE}/{name}_mjx.xml'; open(path, 'w').write(build(s))
        m = mujoco.MjModel.from_xml_path(path)
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
        eff = m.actuator_ctrlrange[:, 1].copy()
        np.savez(f'{HERE}/{name}_tables.npz', kp=np.full(m.nu, KP), kd=np.full(m.nu, KD), eff=eff, act_idx=np.arange(m.nu), names=np.array(names))
        print(name, 'nq', m.nq, 'nv', m.nv, 'nu', m.nu, 'ngeom', m.ngeom, 'mass %.2f' % sum(m.body_mass), 'leg', round(L * s, 4), 'effort', eff.round(1))
