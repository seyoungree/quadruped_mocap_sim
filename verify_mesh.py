import sys
import numpy as np
import pybullet as pb
from PIL import Image, ImageDraw
OUT = sys.argv[1]; sys.path.insert(0, OUT)
import simulate as S
import dog_model as dm
from dogenv import Dog

MESH = OUT + '/dog_wide_mesh.urdf'; PRIM = OUT + '/dog_wide.urdf'

# 1) same motion for primitive and mesh URDF (joint tree identical -> keypoints must match)
c1 = pb.connect(pb.DIRECT); c2 = pb.connect(pb.DIRECT)
d1, d2 = Dog(PRIM, c1), Dog(MESH, c2)
print('mesh URDF loaded: %d joints (primitive: %d)' % (pb.getNumJoints(d2.id, physicsClientId=c2), pb.getNumJoints(d1.id, physicsClientId=c1)))
worst = 0.0
for cn in ['dog_walk00', 'dog_walk03', 'dog_run00']:
    pos, quat, q = S.fit[cn + '__pos'], S.fit[cn + '__quat'], S.fit[cn + '__q']
    for f in range(0, len(pos), 25):
        a = dict(zip(S.names, q[f]))
        d1.set_pose(pos[f], quat[f], a); d2.set_pose(pos[f], quat[f], a)
        worst = max(worst, np.nanmax(np.linalg.norm(d1.keypoints() - d2.keypoints(), axis=1)))
print('max keypoint difference primitive vs mesh URDF over sampled mocap frames: %.4f mm' % (worst * 1000))
pb.disconnect(c1); pb.disconnect(c2)

# 2) physics with the mesh collision shapes
for mode, label, kw in [('stand', 'stand at rest pose', {}),
                        ('assist', 'pace + base assist', dict(clip='dog_walk00', start=201)),
                        ('assist', 'trot + base assist', dict(clip='dog_walk03', start=400)),
                        ('driven', 'pace, base driven', dict(clip='dog_walk00', start=201))]:
    gif = OUT + '/mesh_' + label.split(',')[0].replace(' + ', '_').replace(' ', '_') + '.gif' if mode == 'assist' else None
    rec = S.run(mode, T=2.0 if mode == 'stand' else 3.2, gif=gif, urdf=MESH, **kw)
    S.summarize('MESH: ' + label, rec, mode)

# 3) views of the rest pose
cl, dog = S.make_world(MESH)
dog.set_pose(S.rest[0] + np.array([0, 0, S.TOE_R + 0.004]), [0, 0, 0, 1], {n: 0.0 for n in S.names})
for _ in range(300): pb.stepSimulation(physicsClientId=cl)
pos = np.array(dog.base_node0()[0]) + np.array([0.2, 0, -0.12])
imgs = []
for lab, yaw, pitch, dist in [('side', 0, -8, 1.5), ('front 3/4', -125, -14, 1.5), ('rear 3/4', 55, -14, 1.5), ('top', 0, -80, 1.5)]:
    V = pb.computeViewMatrixFromYawPitchRoll(pos.tolist(), dist, yaw + 90 if lab != 'top' else 90, pitch, 0, 2, physicsClientId=cl)
    P = pb.computeProjectionMatrixFOV(45, 4 / 3, 0.05, 20)
    im = pb.getCameraImage(560, 420, V, P, renderer=pb.ER_TINY_RENDERER, physicsClientId=cl)[2]
    im = Image.fromarray(np.reshape(im, (420, 560, 4))[:, :, :3].astype(np.uint8)); ImageDraw.Draw(im).text((8, 6), lab, fill=(0, 0, 0))
    imgs.append(im)
sheet = Image.new('RGB', (1120, 840))
for i, im in enumerate(imgs): sheet.paste(im, ((i % 2) * 560, (i // 2) * 420))
sheet.save(OUT + '/mesh_views.png'); print('saved mesh_views.png')
pb.disconnect(cl)
