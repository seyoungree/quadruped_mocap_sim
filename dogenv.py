import numpy as np
import pybullet as pb
from scipy.spatial.transform import Rotation as Rot
import dog_model as dm


class Dog:
    """Thin PyBullet wrapper. Base pose is given as the position of keypoint 0 (the pelvis link-frame origin)."""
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

    def base_node0(self):
        pos, orn = pb.getBasePositionAndOrientation(self.id, physicsClientId=self.c)
        R = Rot.from_quat(orn).as_matrix()
        return np.array(pos) - R @ self.com_off, np.array(orn)

    def keypoints(self):
        out = np.full((dm.K, 3), np.nan)
        out[0] = self.base_node0()[0]
        for node, ln in dm.NODE_LINK.items():
            if node == 0: continue
            out[node] = pb.getLinkState(self.id, self.lidx[ln], computeForwardKinematics=1, physicsClientId=self.c)[4]
        for leaf, ln in dm.LEAF_NAMES.items():
            out[leaf] = pb.getLinkState(self.id, self.lidx[ln], computeForwardKinematics=1, physicsClientId=self.c)[4]
        return out
