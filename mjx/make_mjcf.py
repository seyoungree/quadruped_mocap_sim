"""dog_wide_arm.urdf -> dog_mjx.xml: free-floating pelvis, floor, motors on all 60 joints, dog-floor contacts only, capsules.
   python3 -I make_mjcf.py"""
import re, mujoco, numpy as np, os
HERE = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_string(open(HERE + '/dog_wide_arm.urdf').read())
mujoco.mj_saveLastXML(HERE + '/dog_mj_raw.xml', m)
xml = open(HERE + '/dog_mj_raw.xml').read()
xml = xml.replace('type="cylinder"', 'type="capsule"')
# pelvis: worldbody geom + inertial -> a free body
inner = re.search(r'<worldbody>(.*)</worldbody>', xml, re.S).group(1)
pel_inertial = None
# URDF root inertial is dropped by the importer; recompute from the URDF text
u = open(HERE + '/dog_wide_arm.urdf').read()
root = re.search(r'<link name="pelvis">.*?<mass value="([\d.eE+-]+)"/>\s*<inertia ixx="([\d.eE+-]+)" ixy="[^"]*" ixz="[^"]*" iyy="([\d.eE+-]+)" iyz="[^"]*" izz="([\d.eE+-]+)"/>', u, re.S)
mass, ixx, iyy, izz = map(float, root.groups())
origin = re.search(r'<link name="pelvis">\s*<inertial>\s*<origin xyz="([^"]+)"', u, re.S)
com = origin.group(1) if origin else '0 0 0'
joints = re.findall(r'<joint name="(\w+)"', xml)
motors = '\n'.join(f'    <motor name="{j}" joint="{j}" gear="1" ctrlrange="-80 80"/>' for j in joints)
new = f'''<mujoco model="dog_mjx">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" iterations="4" ls_iterations="8">
    <flag eulerdamp="disable"/>
  </option>
  <default>
    <geom contype="1" conaffinity="0" friction="1.0 0.005 0.0001" solref="0.01 1" solimp="0.9 0.95 0.001"/>
    <joint armature="0.01" frictionloss="0.0"/>
  </default>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="0 0 1" contype="0" conaffinity="1" rgba="0.8 0.8 0.85 1"/>
    <body name="pelvis" pos="0 0 0.5">
      <freejoint name="root"/>
      <inertial pos="{com}" mass="{mass}" diaginertia="{ixx} {iyy} {izz}"/>
{inner}
    </body>
  </worldbody>
  <actuator>
{motors}
  </actuator>
</mujoco>'''
open(HERE + '/dog_mjx.xml', 'w').write(new)
m2 = mujoco.MjModel.from_xml_string(new); d = mujoco.MjData(m2)
print('dog_mjx.xml: nq', m2.nq, 'nv', m2.nv, 'nu', m2.nu, 'ngeom', m2.ngeom, 'total mass %.2f kg' % sum(m2.body_mass))
print('joint order:', [mujoco.mj_id2name(m2, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, 6)], '...')
