"""Combined dog mesh (rest pose) with per-vertex link index (rigid skinning), and posed-mesh export from mocap fits.

  python3 export_mesh.py <dir> rest                      -> dog_rest_pose.{obj,stl,ply}, dog_skin.npz
  python3 export_mesh.py <dir> pose <clip> <frame> <out.obj>
"""
import json, os, sys
import numpy as np
import pybullet as pb
import trimesh
from scipy.spatial.transform import Rotation as Rot
OUT = sys.argv[1]; sys.path.insert(0, OUT)
import dog_model as dm
from dogenv import Dog

info = json.load(open(OUT + '/meshes/mesh_info.json'))
LINK_ORDER = [l['name'] for l in dm.LINKS] + list(dm.LEAF_NAMES.values())
local = {n: trimesh.load(f'{OUT}/meshes/{info[n]["vis"]}', process=False) for n in LINK_ORDER}


def stack(transform):
    """transform(name) -> (R 3x3, p 3). Returns vertices, faces, vertex->link index."""
    Vs, Fs, L, off = [], [], [], 0
    for i, n in enumerate(LINK_ORDER):
        R, p = transform(n)
        V = np.asarray(local[n].vertices) @ R.T + p
        Vs.append(V); Fs.append(np.asarray(local[n].faces) + off); L.append(np.full(len(V), i)); off += len(V)
    return np.vstack(Vs), np.vstack(Fs), np.concatenate(L)


def rest_transform(rest):
    def f(n):
        o = rest[[k for k, v in dm.LEAF_NAMES.items() if v == n][0]] if n in dm.LEAF_NAMES.values() else rest[dm.BY_NAME[n]['node']]
        return np.eye(3), o
    return f


def posed_transform(dog, cl):
    pos, orn = pb.getBasePositionAndOrientation(dog.id, physicsClientId=cl)
    Rb = Rot.from_quat(orn).as_matrix(); pb0 = np.array(pos) - Rb @ dog.com_off
    def f(n):
        if n == 'pelvis': return Rb, pb0
        st = pb.getLinkState(dog.id, dog.lidx[n], computeForwardKinematics=1, physicsClientId=cl)
        return Rot.from_quat(st[5]).as_matrix(), np.array(st[4])
    return f


def write(V, F, path):
    trimesh.Trimesh(V, F, process=False).export(path)


if __name__ == '__main__':
    mode = sys.argv[2]
    rest_w = dm.widen_rest(np.load(OUT + '/rest.npy'), 0.10)
    if mode == 'rest':
        V, F, L = stack(rest_transform(rest_w))
        V = V + np.array([0, 0, 0.025])      # toe pad half-height: feet rest on z=0
        for ext in ('obj', 'stl', 'ply'): write(V, F, f'{OUT}/dog_rest_pose.{ext}')
        np.savez(OUT + '/dog_skin.npz', vertices=V, faces=F, vertex_link=L, link_names=np.array(LINK_ORDER),
                 link_origins=np.array([rest_transform(rest_w)(n)[1] + [0, 0, 0.025] for n in LINK_ORDER]))
        print(f'dog_rest_pose: {len(V)} vertices, {len(F)} triangles, {len(LINK_ORDER)} links (rigid skinning: vertex_link)')
        print('bounding box (m): x %.2f..%.2f  y %.2f..%.2f  z %.2f..%.2f' % tuple(np.ravel(np.c_[V.min(0), V.max(0)])))
    else:
        fit = np.load(OUT + '/dog_motions_fit.npz'); names = [str(x) for x in fit['joint_names']]
        clip, frame, out = sys.argv[3], int(sys.argv[4]), sys.argv[5]
        cl = pb.connect(pb.DIRECT)
        dog = Dog(OUT + '/dog_wide_mesh.urdf', cl)
        toes = dm.load_clips()[clip][:, [10, 15, 19, 23], 2]; dz = 0.025 - toes.min()
        base = fit[clip + '__pos'][frame] + np.array([0, 0, dz])
        dog.set_pose(base, fit[clip + '__quat'][frame], dict(zip(names, fit[clip + '__q'][frame])))
        V, F, L = stack(posed_transform(dog, cl)); write(V, F, out)
        print(f'{clip} frame {frame}: {len(V)} vertices -> {out}')
