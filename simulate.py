import sys, json
import numpy as np
import pybullet as pb
import pybullet_data
from scipy.spatial.transform import Rotation as Rot, Slerp
from PIL import Image
OUT = sys.argv[1]
sys.path.insert(0, OUT)
import dog_model as dm
from dogenv import Dog

DT = 1 / 1000.0
REF_DT = 0.01677            # mocap frame duration used by the repo's retargeting script
TOE_R = 0.025
CTRL = 'implicit'          # 'implicit' = PyBullet position motor (stable); 'explicit' = hand-written torque PD
KPG, KDG = 0.2, 1.0         # implicit-motor gains (dimensionless, PyBullet convention)
fit = np.load(OUT + '/dog_motions_fit.npz')
names = [str(n) for n in fit['joint_names']]
clips = dm.load_clips()
rest = np.load(OUT + '/rest.npy')
link_of = [n.rsplit('_', 1)[0] for n in names]
EFF = np.array([dm.effort_for(l) for l in link_of])

def gains(link):
    if link in ('lumbar', 'chest'): return 200., 6.
    if link == 'neck': return 40., 1.2
    if link == 'head': return 10., 0.3
    if link.startswith('tail'): return 2., 0.05
    if link.endswith(('_shoulder', '_upper', '_thigh')): return 60., 1.5
    return 30., 0.8
KP = np.array([gains(l)[0] for l in link_of]); KD = np.array([gains(l)[1] for l in link_of])


class Ref:
    def __init__(self, clip, start, dz_from_clip=True):
        self.pos = fit[clip + '__pos'].copy(); quat = fit[clip + '__quat']; self.q = fit[clip + '__q']
        P = clips[clip]
        toes = P[:, [10, 15, 19, 23], 2]
        self.dz = TOE_R - toes.min()
        self.pos[:, 2] += self.dz
        self.P = P.copy(); self.P[:, :, 2] += self.dz
        self.slerp = Slerp(np.arange(len(quat)), Rot.from_quat(quat))
        self.start = start; self.n = len(quat)
    def at(self, t):
        x = min(self.start + t / REF_DT, self.n - 1.001)
        i = int(np.floor(x)); a = x - i
        pos = (1 - a) * self.pos[i] + a * self.pos[i + 1]
        q = (1 - a) * self.q[i] + a * self.q[i + 1]
        quat = self.slerp([x]).as_quat()[0]
        vel = (self.pos[i + 1] - self.pos[i]) / REF_DT
        return pos, quat, q, vel, x


def make_world(urdf):
    cl = pb.connect(pb.DIRECT)
    pb.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cl)
    pb.setGravity(0, 0, -9.81, physicsClientId=cl); pb.setTimeStep(DT, physicsClientId=cl)
    plane = pb.loadURDF('plane.urdf', physicsClientId=cl)
    pb.changeDynamics(plane, -1, lateralFriction=1.0, physicsClientId=cl)
    dog = Dog(urdf, cl)
    for i in range(-1, pb.getNumJoints(dog.id, physicsClientId=cl)):
        pb.changeDynamics(dog.id, i, lateralFriction=1.0, linearDamping=0.0, angularDamping=0.0, physicsClientId=cl)
    for j in dog.jidx.values():
        pb.setJointMotorControl2(dog.id, j, pb.VELOCITY_CONTROL, force=0, physicsClientId=cl)
    return cl, dog


def render(cl, dog, heading, frames):
    pos = dog.base_node0()[0]
    R = Rot.from_euler('z', heading).as_matrix()
    eye = pos + R @ np.array([0.15, -1.5, 0.25]); tgt = pos + np.array([0, 0, -0.1])
    V = pb.computeViewMatrix(eye.tolist(), tgt.tolist(), [0, 0, 1])
    Pm = pb.computeProjectionMatrixFOV(50, 16 / 9, 0.05, 20)
    img = pb.getCameraImage(480, 270, V, Pm, renderer=pb.ER_TINY_RENDERER, physicsClientId=cl)[2]
    frames.append(Image.fromarray(np.reshape(img, (270, 480, 4))[:, :, :3].astype(np.uint8)))


def run(mode, clip='dog_walk02', start=120, T=3.0, gif=None, urdf=OUT + '/dog_wide.urdf'):
    cl, dog = make_world(urdf)
    ids = [dm.NODE_LINK[n] for n in ()]  # unused
    jid = [dog.jidx[n] for n in names]
    frames = []
    if mode == 'stand':
        ref = None
        p0 = rest[0] + np.array([0, 0, TOE_R + 0.004]); q0 = np.zeros(len(names))
        dog.set_pose(p0, [0, 0, 0, 1], dict(zip(names, q0)))
        heading = 0.0
    else:
        ref = Ref(clip, start)
        p0, quat0, q0, _, _ = ref.at(0)
        dog.set_pose(p0, quat0, dict(zip(names, q0)))
        heading = Rot.from_quat(quat0).as_euler('zyx')[0]
    steps = int(T / DT)
    rec = dict(jerr=[], toe=[], tau=[], assist_f=[], assist_t=[], h=[], tilt=[], fall=None)
    for s in range(steps):
        t = s * DT
        if mode == 'stand':
            qt = np.zeros(len(names)); rpos = rest[0]; rquat = np.array([0, 0, 0, 1.]); rvel = np.zeros(3)
        else:
            rpos, rquat, qt, rvel, x = ref.at(t)
        st = pb.getJointStates(dog.id, jid, physicsClientId=cl)
        q = np.array([a[0] for a in st]); qd = np.array([a[1] for a in st])
        if CTRL == 'explicit':
            tau = np.clip(KP * (qt - q) - KD * qd, -EFF, EFF)
            pb.setJointMotorControlArray(dog.id, jid, pb.TORQUE_CONTROL, forces=tau.tolist(), physicsClientId=cl)
        else:
            pb.setJointMotorControlArray(dog.id, jid, pb.POSITION_CONTROL, targetPositions=qt.tolist(),
                                         positionGains=[KPG] * len(jid), velocityGains=[KDG] * len(jid),
                                         forces=EFF.tolist(), physicsClientId=cl)
        bpos, bquat = dog.base_node0()
        if mode == 'driven':
            dog.set_pose(rpos, rquat, {})
            pb.resetBaseVelocity(dog.id, (rvel).tolist(), [0, 0, 0], physicsClientId=cl)
        elif mode == 'assist':
            lin, ang = pb.getBaseVelocity(dog.id, physicsClientId=cl)
            F = 400.0 * (rpos - bpos) + 40.0 * (rvel - np.array(lin))
            F[2] = 0.0   # never help against gravity: legs must carry the weight
            err = (Rot.from_quat(rquat) * Rot.from_quat(bquat).inv()).as_rotvec()
            Tq = 60.0 * err - 6.0 * np.array(ang)
            com = np.array(pb.getBasePositionAndOrientation(dog.id, physicsClientId=cl)[0])
            pb.applyExternalForce(dog.id, -1, F.tolist(), com.tolist(), pb.WORLD_FRAME, physicsClientId=cl)
            pb.applyExternalTorque(dog.id, -1, Tq.tolist(), pb.WORLD_FRAME, physicsClientId=cl)
            rec['assist_f'].append(np.linalg.norm(F)); rec['assist_t'].append(np.linalg.norm(Tq))
        pb.stepSimulation(physicsClientId=cl)
        if CTRL == 'implicit':
            tau = np.array([a[3] for a in pb.getJointStates(dog.id, jid, physicsClientId=cl)])
        # metrics
        rec['jerr'].append(np.degrees(np.abs(qt - q)))
        rec['tau'].append(np.abs(tau) / EFF)
        bpos, bquat = dog.base_node0()
        rec['h'].append(bpos[2])
        up = Rot.from_quat(bquat).as_matrix()[:, 2]
        tilt = np.degrees(np.arccos(np.clip(up[2], -1, 1)))
        if mode != 'stand':
            tilt = np.degrees((Rot.from_quat(rquat).inv() * Rot.from_quat(bquat)).magnitude())
        rec['tilt'].append(tilt)
        if ref is not None:
            kp = dog.keypoints(); Pm = ref.P[int(round(x))]
            rec['toe'].append(np.linalg.norm(kp[[10, 15, 19, 23]] - Pm[[10, 15, 19, 23]], axis=1))
        if rec['fall'] is None and (bpos[2] < 0.55 * (rest[0, 2] + TOE_R) or tilt > 60):
            rec['fall'] = t
        if gif and s % 33 == 0 and len(frames) < 100:
            render(cl, dog, heading, frames)
    pb.disconnect(cl)
    if gif and frames:
        frames[0].save(gif, save_all=True, append_images=frames[1:], duration=1000 * 33 * DT * 2, loop=0)
    return rec


def summarize(label, rec, mode):
    J = np.array(rec['jerr']); TAU = np.array(rec['tau']); h = np.array(rec['h'])
    print(f'\n== {label} ==')
    fall = rec['fall']
    print('   outcome:', f'FELL at t={fall:.2f}s' if fall is not None else 'stayed up for the whole run')
    print(f'   pelvis height: start {h[0]:.3f} m  end {h[-1]:.3f} m  min {h.min():.3f} m')
    print(f'   joint tracking error: mean {J.mean():.1f} deg   p95 {np.percentile(J,95):.1f} deg   max {J.max():.1f} deg')
    if rec['toe']:
        T = np.array(rec['toe']) * 1000
        print(f'   toe position error vs mocap: mean {T.mean():.0f} mm   p95 {np.percentile(T,95):.0f} mm')
    print(f'   torque use: mean {TAU.mean()*100:.0f}% of limit   saturated (>=99%) {np.mean(TAU>=0.99)*100:.1f}% of joint-steps')
    if mode == 'assist':
        print(f'   assist wrench: mean force {np.mean(rec["assist_f"]):.0f} N (weight 245 N)  peak {np.max(rec["assist_f"]):.0f} N;  mean torque {np.mean(rec["assist_t"]):.0f} N*m')


SEGMENTS = {'pace': ('dog_walk00', 201), 'trot': ('dog_walk03', 400)}   # frame ranges from the repo's retarget config

if __name__ == '__main__':
    modes = sys.argv[2:] or ['free', 'assist', 'driven']
    labels = {'free': 'free base, joints only', 'assist': 'free base + horizontal/rotational base assist',
              'driven': 'base driven by mocap (kinematic)'}
    for seg, (clip, start) in SEGMENTS.items():
        for m in modes:
            rec = run(m, clip=clip, start=start, T=3.2, gif=f'{OUT}/dog_{seg}_{m}.gif')
            summarize(f'{seg} ({clip} from frame {start}): {labels[m]}', rec, m)
