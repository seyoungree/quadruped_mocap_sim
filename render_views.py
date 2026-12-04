import sys
import numpy as np, pybullet as pb
from PIL import Image, ImageDraw
OUT = sys.argv[1]; sys.path.insert(0, OUT)
import simulate as S
urdf = sys.argv[2]; out = sys.argv[3]
cl, dog = S.make_world(urdf)
dog.set_pose(S.rest[0] + np.array([0, 0, S.TOE_R + 0.004]), [0, 0, 0, 1], {n: 0.0 for n in S.names})
c = np.array(dog.base_node0()[0]) + np.array([0.2, 0, -0.08])
views = [('side', c + [0, -1.5, 0.12], [0, 0, 1]), ('front 3/4', c + [1.1, -0.85, 0.30], [0, 0, 1]),
         ('rear 3/4', c + [-0.9, -0.95, 0.30], [0, 0, 1]), ('top', c + [0, -0.001, 1.6], [1, 0, 0])]
P = pb.computeProjectionMatrixFOV(40, 4 / 3, 0.05, 20)
sheet = Image.new('RGB', (1120, 840))
for i, (lab, eye, up) in enumerate(views):
    V = pb.computeViewMatrix(eye.tolist(), c.tolist(), up)
    im = pb.getCameraImage(560, 420, V, P, renderer=pb.ER_TINY_RENDERER, physicsClientId=cl)[2]
    im = Image.fromarray(np.reshape(im, (420, 560, 4))[:, :, :3].astype(np.uint8)); ImageDraw.Draw(im).text((8, 6), lab, fill=(0, 0, 0))
    sheet.paste(im, ((i % 2) * 560, (i // 2) * 420))
sheet.save(out); print('saved', out)
