import sys
import numpy as np
import pybullet as pb
from scipy.spatial.transform import Rotation as Rot
OUT = sys.argv[1]
sys.path.insert(0, OUT)
import dog_model as dm

clips = dm.load_clips()
rest = np.load(OUT + '/rest.npy')


class Dog:
    def __init__(self, urdf, client):
        self.c = client
        self.id = pb.loadURDF(urdf, useFixedBase=False, flags=pb.URDF_USE_INERTIA_FROM_FILE, physicsClientId=client)
        self.jidx, self.lidx = {}, {}
        for i in range(pb.getNumJoints(self.id, physicsClientId=client)):
            info = pb.getJointInfo(self.id, i, physicsClientId=client)
            if info[2] == pb.JOINT_REVOLUTE: self.jidx[info[1].decode()] = i
            self.lidx[info[12].decode()] = i
        self.com_off = np.array(pb.getDynamicsInfo(self.id, -1, physicsClientId=client)[3])

    def set_pose(self, pos_node0, quat, joint_angles):
        R = Rot.from_quat(quat).as_matrix()
        pb.resetBasePositionAndOrientation(self.id, pos_node0 + R @ self.com_off, quat, physicsClientId=self.c)
        for n, a in joint_angles.items():
            pb.resetJointState(self.id, self.jidx[n], a, physicsClientId=self.c)

    def keypoints(self):
        out = np.full((dm.K, 3), np.nan)
        pos, orn = pb.getBasePositionAndOrientation(self.id, physicsClientId=self.c)
        R = Rot.from_quat(orn).as_matrix()
        out[0] = np.array(pos) - R @ self.com_off
        for node, ln in dm.NODE_LINK.items():
            if node == 0: continue
            out[node] = pb.getLinkState(self.id, self.lidx[ln], computeForwardKinematics=1, physicsClientId=self.c)[4]
        for leaf, ln in dm.LEAF_NAMES.items():
            out[leaf] = pb.getLinkState(self.id, self.lidx[ln], computeForwardKinematics=1, physicsClientId=self.c)[4]
        return out


def evaluate(urdf, dof_map, label):
    cl = pb.connect(pb.DIRECT)
    dog = Dog(urdf, cl)
    names = dm.ordered_joint_names(dof_map)
    errs = []
    for cn, P in clips.items():
        pos, quat, q, _ = dm.fit_clip(P[::8], rest, dof_map)
        for f in range(pos.shape[0]):
            dog.set_pose(pos[f], quat[f], dict(zip(names, q[f])))
            kp = dog.keypoints()
            ids = [i for i in range(dm.K) if i != 1]
            errs.append(np.linalg.norm(kp[ids] - P[::8][f][ids], axis=1))
    E = np.array(errs) * 1000.0     # mm
    ids = [i for i in range(dm.K) if i != 1]
    print(f'\n== {label}: {E.shape[0]} frames, {len(names)} DOF ==')
    print(f'   overall keypoint error: mean {E.mean():.2f} mm   p95 {np.percentile(E,95):.2f} mm   max {E.max():.2f} mm')
    toes = [ids.index(t) for t in (10, 15, 19, 23)]
    print(f'   toe error:              mean {E[:,toes].mean():.2f} mm   p95 {np.percentile(E[:,toes],95):.2f} mm   max {E[:,toes].max():.2f} mm')
    worst = np.argsort(E.mean(0))[::-1][:4]
    print('   worst keypoints (mean mm):', ', '.join(f'{ids[i]}:{E[:,i].mean():.1f}' for i in worst))
    pb.disconnect(cl)


all3 = {l['name']: '3' for l in dm.LINKS if l['parent']}
evaluate(OUT + '/dog.urdf', all3, 'dog.urdf (all 3-DOF)')
evaluate(OUT + '/dog_hinge.urdf', dm.DEFAULT_DOF, 'dog_hinge.urdf (hinge distal leg joints)')
