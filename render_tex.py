import sys
import numpy as np, pybullet as pb
from PIL import Image, ImageDraw
OUT = sys.argv[1]; sys.path.insert(0, OUT)
import simulate as S
import dog_model as dm
urdf = OUT + '/dog_wide_mesh_tex.urdf'
fit = S.fit
cl, dog = S.make_world(urdf)
P = pb.computeProjectionMatrixFOV(40, 4 / 3, 0.05, 20)
def shot(eye, tgt, up=(0, 0, 1)):
    V = pb.computeViewMatrix(list(map(float, eye)), list(map(float, tgt)), list(up))
    im = pb.getCameraImage(560, 420, V, P, renderer=pb.ER_TINY_RENDERER, physicsClientId=cl)[2]
    return Image.fromarray(np.reshape(im, (420, 560, 4))[:, :, :3].astype(np.uint8))
dog.set_pose(S.rest[0] + np.array([0, 0, S.TOE_R + 0.004]), [0, 0, 0, 1], {n: 0.0 for n in S.names})
c = np.array(dog.base_node0()[0]) + np.array([0.2, 0, -0.08])
kp = dog.keypoints()
imgs = [('side', shot(c + [0, -1.5, 0.12], c)),
        ('front 3/4', shot(c + [1.1, -0.85, 0.30], c)),
        ('head close-up', shot(kp[4] + [0.45, -0.45, 0.05], kp[4] + [0.08, 0, 0.0])),
        ('torso close-up', shot(c + [0.0, -0.65, 0.12], c + [0.0, 0, 0.05]))]
# walking frame (kinematic pose from mocap fit)
cn, fr = 'dog_walk00', 221
toes = S.clips[cn][:, [10, 15, 19, 23], 2]; dz = S.TOE_R - toes.min()
dog.set_pose(fit[cn + '__pos'][fr] + [0, 0, dz], fit[cn + '__quat'][fr], dict(zip(S.names, fit[cn + '__q'][fr])))
cw = np.array(dog.base_node0()[0]) + np.array([0.15, 0, -0.1])
imgs.append(('walking (dog_walk00 frame 221)', shot(cw + [0, -1.5, 0.12], cw)))
tex = Image.open(OUT + '/textures/dog_fur.png').convert('RGB').resize((420, 420))
canvas = Image.new('RGB', (560 * 3, 420 * 2), 'white')
for i, (lab, im) in enumerate(imgs):
    ImageDraw.Draw(im).text((8, 6), lab, fill=(0, 0, 0)); canvas.paste(im, ((i % 3) * 560, (i // 3) * 420))
t = Image.new('RGB', (560, 420), 'white'); t.paste(tex, (70, 0)); ImageDraw.Draw(t).text((8, 6), 'texture atlas (2048x2048)', fill=(0, 0, 0))
canvas.paste(t, (2 * 560, 420)); canvas.save(OUT + '/textured_views.png'); print('saved textured_views.png')
