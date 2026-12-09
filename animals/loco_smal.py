"""LocoMuJoCo environment for the SMAL ragdolls (build_smal_ragdoll.py), CPU and MJX, plus a Trajectory builder from the
fitted SMAL motion (smal_ref.py output).  Lets LocoMuJoCo's AMP / GAIL / PPO run on the animal bodies.
   python -I loco_smal.py dog          # smoke test: build env, load the pace trajectory, step, create expert dataset"""
import os, re, sys, numpy as np, mujoco
from mujoco import MjSpec
import jax.numpy as jnp
from loco_mujoco.core import ObservationType
from loco_mujoco.environments.quadrupeds.base_robot_quadruped import BaseRobotQuadruped
from loco_mujoco.core.utils import info_property
from loco_mujoco.core.trajectory import Trajectory, TrajectoryInfo, TrajectoryData, TrajectoryModel
HERE = os.path.dirname(os.path.abspath(__file__))

NOTAIL = os.environ.get('SMAL_NOTAIL', '0') == '1'          # SMAL_NOTAIL=1: weld the passive tail (12 hinges) -> ~1.7x faster MJX; reference qpos/qvel are sliced to match
def _strip_tail(xml_text): return re.sub(r'^\s*<joint name="tail\d+_[xyz]"[^\n]*\n', '', xml_text, flags=re.M)
PD = os.environ.get('SMAL_PD', '0') == '1'      # SMAL_PD=1: actions are joint-angle targets (MuJoCo position servos, PD every physics step) instead of torques
PD_SCALE = float(os.environ.get('SMAL_PD_SCALE', 1.0))   # multiplies the kp/kd of smal_<animal>_tables.npz
def _to_pd(xml_text, animal):
    """<motor> torque actuators -> <position> servos with the kp/kd/effort tables of build_smal_ragdoll.py.
    ctrlrange = the joint's range (inheritrange), output torque clipped to the old motor limit."""
    t = np.load(f'{HERE}/smal_{animal}_tables.npz'); gains = {str(n): (float(kp), float(kd), float(e)) for n, kp, kd, e in zip(t['names'], t['kp'], t['kd'], t['eff'])}
    def rep(mt):
        name, joint = mt.group(1), mt.group(2); kp, kd, e = gains[name]
        return (f'<position name="{name}" joint="{joint}" kp="{kp * PD_SCALE:.2f}" kv="{kd * PD_SCALE:.3f}" inheritrange="1" '
                f'forcelimited="true" forcerange="-{e:.1f} {e:.1f}"/>')
    return re.sub(r'<motor name="([^"]+)" joint="([^"]+)" ctrlrange="[^"]*"/>', rep, xml_text)
def xml_path(animal):
    path = f'{HERE}/smal_{animal}.xml'
    if not NOTAIL and not PD: return path
    s = open(path).read()
    if NOTAIL: s = _strip_tail(s)
    if PD: s = _to_pd(s, animal)
    out = f'{HERE}/smal_{animal}{"_notail" if NOTAIL else ""}{"_pd" if PD else ""}.xml'
    open(out, 'w').write(s); return out
BODY_CONTACT = os.environ.get('SMAL_BODY_CONTACT', '0') == '1'   # SMAL_BODY_CONTACT=1: every body capsule collides with the floor in MJX too (no sinking through the ground)
MIN_HEIGHT = float(os.environ.get('SMAL_MIN_HEIGHT', 0.5))     # episode ends when the pelvis drops below this fraction of its standing height
MATCH_MJX = os.environ.get('SMAL_MATCH_MJX', '0') == '1'   # SMAL_MATCH_MJX=1: CPU env uses the MJX collision set (paws/feet only) and solver settings
MJX_OPTIONS = dict(iterations=8, ls_iterations=12, cone=mujoco.mjtCone.mjCONE_PYRAMIDAL, impratio=1, disableflags=mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
def full_qpos(animal, qpos):
    """qpos of the env model -> qpos of the full smal_<animal>.xml (welded tail hinges filled with 0), for render_skinned.py."""
    full = mujoco.MjModel.from_xml_path(f'{HERE}/smal_{animal}.xml')
    if qpos.shape[-1] == full.nq: return qpos
    names = [mujoco.mj_id2name(full, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(full.njnt)]
    drop = {int(full.jnt_qposadr[i]) for i, n in enumerate(names) if n and n.startswith('tail')}
    keep = [c for c in range(full.nq) if c not in drop]; assert len(keep) == qpos.shape[-1], (len(keep), qpos.shape)
    out = np.zeros(qpos.shape[:-1] + (full.nq,)); out[..., keep] = qpos; return out
def _drop_tail(animal, qpos, qvel_hinge):
    """Remove the tail hinges' columns from reference qpos (root 7 + hinges) and hinge qvel (no root)."""
    full = mujoco.MjModel.from_xml_path(f'{HERE}/smal_{animal}.xml'); names = [mujoco.mj_id2name(full, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(full.njnt)]
    tail = [i for i, n in enumerate(names) if n and n.startswith('tail')]
    qd = [int(full.jnt_qposadr[i]) for i in tail]; vd = [int(full.jnt_dofadr[i]) - 6 for i in tail]
    return np.delete(qpos, qd, axis=-1), np.delete(qvel_hinge, vd, axis=-1)

def make_classes(animal):
    xml = xml_path(animal); meta = np.load(f'{HERE}/smal_{animal}_meta.npz'); NAME = list(meta['names'])
    m = mujoco.MjModel.from_xml_path(xml)
    hinges = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, m.njnt)]
    motors = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    ref = np.load(f'{HERE}/ref_smal_{animal}_pace.npz'); q_init = ref['qpos'][0].astype(float)
    if NOTAIL: q_init = _drop_tail(animal, q_init[None], ref['qvel'][:1])[0][0]

    class SmalCPU(BaseRobotQuadruped):
        mjx_enabled = False
        def __init__(self, spec=None, camera_params=None, observation_spec=None, actuation_spec=None, **kwargs):
            spec = MjSpec.from_file(xml) if spec is None else (MjSpec.from_file(spec) if not isinstance(spec, MjSpec) else spec)
            observation_spec = self._get_observation_specification(spec) if observation_spec is None else self.parse_observation_spec(observation_spec)
            actuation_spec = self._get_action_specification(spec) if actuation_spec is None else actuation_spec
            _ns = int(os.environ.get('SMAL_SUBSTEPS', 10)); kwargs.setdefault('timestep', 0.02 / _ns); kwargs.setdefault('n_substeps', _ns)                  # 50 Hz control on CPU and MJX alike
            kwargs.setdefault('init_state_type', 'DefaultInitialStateHandler')
            if kwargs['init_state_type'] == 'DefaultInitialStateHandler' and kwargs.get('init_state_params') is None:
                kwargs['init_state_params'] = dict(qpos_init=self.init_qpos, qvel_init=self.init_qvel)
            if MATCH_MJX and not self.mjx_enabled and 'model_option_conf' not in kwargs: kwargs['model_option_conf'] = dict(MJX_OPTIONS)
            if self.mjx_enabled or MATCH_MJX: spec = self._modify_spec_for_mjx(spec)
            if camera_params is None: camera_params = dict(follow=dict(distance=3.0, elevation=-20.0, azimuth=90.0))
            super().__init__(spec=spec, actuation_spec=actuation_spec, observation_spec=observation_spec, camera_params=camera_params, **kwargs)
        @staticmethod
        def _get_observation_specification(spec):
            return ([ObservationType.FreeJointPosNoXY('q_root', xml_name='root')] + [ObservationType.JointPos(f'q_{h}', xml_name=h) for h in hinges]
                    + [ObservationType.FreeJointVel('dq_root', xml_name='root')] + [ObservationType.JointVel(f'dq_{h}', xml_name=h) for h in hinges])
        @staticmethod
        def _get_action_specification(spec): return list(motors)
        @classmethod
        def get_default_xml_file_path(cls): return xml
        @info_property
        def grf_size(self): return 12
        @info_property
        def upper_body_xml_name(self): return 'pelvis'
        @info_property
        def root_body_name(self): return 'pelvis'
        @info_property
        def root_free_joint_xml_name(self): return 'root'
        @info_property
        def root_height_healthy_range(self): return (MIN_HEIGHT * float(q_init[2]), 2.0 * float(q_init[2]))
        @info_property
        def foot_geom_names(self): return []
        @info_property
        def init_qpos(self): return q_init.copy()
        @info_property
        def init_qvel(self): return np.zeros(m.nv)
        @info_property
        def sites_for_mimic(self): return ['pelvis_site', 'chest_site', 'head_site'] + [NAME[t] + '_site' for t in meta['toes']]   # pelvis first = reference frame
        def _modify_spec_for_mjx(self, spec):
            # keep only floor contacts with the paw spheres and a few body capsules (cheap collision set for MJX)
            keep = {NAME[t] for t in meta['toes']}
            if BODY_CONTACT: return spec
            for g in spec.geoms:
                if g.name == 'floor': continue
                if g.type == mujoco.mjtGeom.mjGEOM_SPHERE and g.parent is not None and g.parent.name in {NAME[t - 0] for t in meta['toes']} | {'FL_wrist', 'FR_wrist', 'RL_hock', 'RR_hock'}: g.contype = 1
                else: g.contype = 0
            return spec

    class SmalMJX(SmalCPU):
        mjx_enabled = True
        def __init__(self, timestep=None, n_substeps=None, **kwargs):
            n_substeps = int(os.environ.get('SMAL_SUBSTEPS', 10)) if n_substeps is None else n_substeps          # SMAL_SUBSTEPS=5 -> 0.004 s physics step, same 50 Hz control
            timestep = 0.02 / n_substeps if timestep is None else timestep
            if 'model_option_conf' not in kwargs: kwargs['model_option_conf'] = dict(MJX_OPTIONS)
            super().__init__(timestep=timestep, n_substeps=n_substeps, **kwargs)

    SmalCPU.__name__ = f'Smal{animal.capitalize()}'; SmalMJX.__name__ = f'MjxSmal{animal.capitalize()}'
    SmalCPU.register(); SmalMJX.register()
    return SmalCPU, SmalMJX

def _load_clip(animal, clip):
    ref = np.load(f'{HERE}/ref_smal_{animal}_{clip}.npz')
    qpos = ref['qpos'].astype(float); qvh = ref['qvel'].astype(float)
    if NOTAIL: qpos, qvh = _drop_tail(animal, qpos, qvh)
    qvel = np.concatenate([ref['root_vel'], np.zeros((len(qpos), 3)), qvh], 1).astype(float)
    # root angular velocity from the quaternion sequence
    from scipy.spatial.transform import Rotation as Rot
    R = Rot.from_quat(qpos[:, [4, 5, 6, 3]]); dt = float(ref['dt'])
    w = np.array([(R[i].inv() * R[min(i + 1, len(qpos) - 1)]).as_rotvec() / dt for i in range(len(qpos))]); qvel[:, 3:6] = w
    return qpos, qvel, dt

def make_trajectory(animal, clip='pace'):
    """Trajectory from ref_smal_<animal>_<clip>.npz (qpos/qvel at the clip's rate). clip may be a comma list
    (e.g. 'walk_slow,pace,walk_fast,run'): the clips become separate trajectories of one Trajectory."""
    m = mujoco.MjModel.from_xml_path(xml_path(animal))
    parts = [_load_clip(animal, c.strip()) for c in clip.split(',') if c.strip()]
    dts = {round(p[2], 6) for p in parts}; assert len(dts) == 1, f'clips have different frame rates: {dts}'
    qpos = np.concatenate([p[0] for p in parts]); qvel = np.concatenate([p[1] for p in parts]); dt = parts[0][2]
    split = np.cumsum([0] + [len(p[0]) for p in parts])
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]
    info = TrajectoryInfo(names, model=TrajectoryModel(m.njnt, jnp.array(m.jnt_type)), frequency=1.0 / dt)
    data = TrajectoryData(jnp.array(qpos), jnp.array(qvel), split_points=jnp.array(split))
    return Trajectory(info, data)

# ---- commanded-velocity task (AMP): random (vx, vy, yaw rate) per episode, in the pelvis frame
CMD_RANGE = dict(vx=(0.6, 3.0), vy=(-0.2, 0.2), yaw=(-0.4, 0.4))     # override with SMAL_CMD_VX="lo,hi" etc.
def command_ranges():
    r = dict(CMD_RANGE)
    for k in r:
        v = os.environ.get(f'SMAL_CMD_{k.upper()}')
        if v: r[k] = tuple(float(x) for x in v.split(','))
    return r

def use_command_ranges():
    """LocoMuJoCo's GoalRandomRootVelocity samples each axis in [-max, max] (backwards too). Our clips only go forward,
    so sample each axis in its own [lo, hi] instead. Patches the class for this process."""
    import jax
    from loco_mujoco.core.observations.goals import GoalRandomRootVelocity, GoalRandomRootVelocityState
    r = command_ranges(); lo = np.array([r['vx'][0], r['vy'][0], r['yaw'][0]]); hi = np.array([r['vx'][1], r['vy'][1], r['yaw'][1]])
    def reset_state(self, env, model, data, carry, backend, traj=None):
        key = carry.key
        if backend == np: g = np.random.uniform(lo, hi)
        else:
            key, sub = jax.random.split(key); g = jax.random.uniform(sub, (3,), minval=jnp.array(lo), maxval=jnp.array(hi))
        st = GoalRandomRootVelocityState(g[0], g[1], g[2])
        return data, carry.replace(key=key, observation_states=carry.observation_states.replace(**{self.name: st}))
    GoalRandomRootVelocity.reset_state = reset_state
    return r

def masked_discriminator(agent_conf, env):
    """AMP discriminator that ignores the command dims of the observation (the expert data has no command). Defined here,
    not in train_smal.py, so saved agents unpickle in the eval scripts."""
    import dataclasses
    drop = tuple(int(i) for i in np.asarray(env.obs_container['GoalRandomRootVelocity'].obs_ind))
    d = agent_conf.discriminator
    return dataclasses.replace(agent_conf, discriminator=MaskedDisc(drop=drop, **{f.name: getattr(d, f.name) for f in dataclasses.fields(d) if f.name not in ('parent', 'name')})), drop

try:
    from loco_mujoco.algorithms.common.networks import FullyConnectedNet as _FCN
    class MaskedDisc(_FCN):
        drop: tuple = ()
        def __call__(self, x):
            return super().__call__(x.at[..., jnp.array(self.drop, dtype=int)].set(0.0) if self.drop else x)
except ImportError:
    pass

CONTACT_TERM = os.environ.get('SMAL_CONTACT_TERM', '0') == '1'   # SMAL_CONTACT_TERM=1: an episode also ends when any body part other than the lower legs/paws touches the floor
def _register_contact_handler():
    from loco_mujoco.core.terminal_state_handler.base import TerminalStateHandler
    if 'BodyContactTerminalStateHandler' in TerminalStateHandler.registered: return
    from loco_mujoco.core.terminal_state_handler.height import HeightBasedTerminalStateHandler
    class BodyContactTerminalStateHandler(HeightBasedTerminalStateHandler):
        """Pelvis-height check plus: the lowest point of every capsule/sphere that is not on a lower leg / paw must stay
        above the floor (+margin). Stops 'sit down and wait' policies. Works on CPU MuJoCo and MJX (geom poses only)."""
        def __init__(self, env, margin=0.01, **kw):
            super().__init__(env, **kw)
            m = env._model
            feet = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in ('FL_wrist', 'FR_wrist', 'RL_hock', 'RR_hock')}
            ok = (int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE))
            ids = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) != 0 and int(m.geom_bodyid[g]) not in feet and int(m.geom_type[g]) in ok
                   and not mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])).startswith('tail')]   # the tail may drag
            self._gid = np.array(ids, dtype=int); self._r = np.array(m.geom_size[ids, 0])
            self._hl = np.where(np.array(m.geom_type[ids]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE), np.array(m.geom_size[ids, 1]), 0.0); self._margin = margin
        def _violations(self, data):
            v = super()._violations(data)
            xp = np if isinstance(data.geom_xpos, np.ndarray) else jnp
            z = data.geom_xpos[self._gid, 2] - self._r - self._hl * xp.abs(data.geom_xmat.reshape(-1, 9)[self._gid, 8])
            return v + [(self._margin - xp.min(z), self.soft_temperature_m)]
    BodyContactTerminalStateHandler.register()

CONTROL = os.environ.get('SMAL_CONTROL', 'torque')   # SMAL_CONTROL=pd: the policy outputs joint-angle targets (offsets in rad from the clip's mean pose), a PD controller makes the torque
def _pd_kw(animal):
    """LocoMuJoCo PDControl: torque = kp (target - q) - kd dq, clipped to the motor's torque limit, run at the 500 Hz simulation rate.
    target = nominal + action, action in [-1, 1] rad; nominal = mean pose of the reference clip; kp/kd from build_smal_ragdoll.py (smal_<animal>_meta.npz)."""
    meta = np.load(f'{HERE}/smal_{animal}_meta.npz'); m = mujoco.MjModel.from_xml_path(xml_path(animal))
    ref = np.load(f'{HERE}/ref_smal_{animal}_pace.npz'); q = ref['qpos'].astype(float)
    if NOTAIL: q = _drop_tail(animal, q, ref['qvel'][:, 6:] if ref['qvel'].shape[-1] == m.nv + 0 else ref['qvel'])[0]
    assert q.shape[-1] == m.nq, (q.shape, m.nq)
    adr = [int(m.jnt_qposadr[int(m.actuator_trnid[i, 0])]) for i in range(m.nu)]
    kd_scale = float(os.environ.get('SMAL_PD_KD_SCALE', 1.0))
    return dict(control_type='PDControl', control_params=dict(p_gain=meta['kp'].astype(float), d_gain=meta['kd'].astype(float) * kd_scale,
                nominal_joint_positions=q[:, adr].mean(0), scale_action_to_jnt_limits=False))

def make_env(animal, algo, task='clip', clip='pace', mjx=True):
    """The env train_smal.py trains in (also used by the eval scripts, so they always match).
    task 'clip': PPO tracks the clip (MimicReward) / AMP matches the clip's root velocity.
    task 'cmd' : AMP only. Random commanded velocity per episode (TargetVelocityGoalReward), episodes run to the horizon,
                 end on a fall (pelvis below SMAL_MIN_HEIGHT x standing height)."""
    from omegaconf import OmegaConf
    from loco_mujoco.task_factories import ImitationFactory, CustomDatasetConf
    name = f'{"Mjx" if mjx else ""}Smal{animal.capitalize()}'; traj = make_trajectory(animal, clip)
    kw = dict(init_state_type='TrajInitialStateHandler')
    if CONTROL == 'pd': kw.update(_pd_kw(animal))
    if task == 'cmd':
        assert algo == 'amp', 'the commanded-velocity task is for AMP'
        use_command_ranges()
        w = float(os.environ.get('SMAL_TRACK_W', 1.0))     # reward = exp(-w * mean sq. velocity error); LocoMuJoCo's default 10 gives ~0 reward (no gradient) beyond ~0.5 m/s error
        wy = float(os.environ.get('SMAL_YAW_SUM', 1.0))     # weight of the yaw-rate term (it pays even when the dog stands still)
        if CONTACT_TERM: _register_contact_handler()
        return ImitationFactory.make(name, custom_dataset_conf=CustomDatasetConf(traj), reward_type='TargetVelocityGoalReward',
                                     reward_params=dict(tracking_w_exp_xy=w, tracking_w_exp_yaw=w, tracking_w_sum_yaw=wy),
                                     goal_type='GoalRandomRootVelocity',
                                     terminal_state_type='BodyContactTerminalStateHandler' if CONTACT_TERM else 'HeightBasedTerminalStateHandler', **kw)
    if algo == 'ppo':                                                                  # mimic reward needs site/body kinematics in the trajectory
        from loco_mujoco.datasets.humanoids.LAFAN1.load import extend_motion
        clips = [c.strip() for c in clip.split(',') if c.strip()]     # extend_motion takes one trajectory at a time
        parts = [extend_motion(f'Smal{animal.capitalize()}', OmegaConf.create(dict(env_params={})), make_trajectory(animal, c), False) for c in clips]
        traj = parts[0] if len(parts) == 1 else Trajectory.concatenate(parts)
        return ImitationFactory.make(name, custom_dataset_conf=CustomDatasetConf(traj), reward_type='MimicReward', goal_type='GoalTrajMimic',
                                     terminal_state_type='RootPoseTrajTerminalStateHandler', **kw)
    return ImitationFactory.make(name, custom_dataset_conf=CustomDatasetConf(traj), reward_type='TargetVelocityTrajReward', goal_type='GoalTrajRootVelocity',
                                 terminal_state_type='RootPoseTrajTerminalStateHandler', **kw)

for _a in ['dog', 'cat', 'horse', 'cow', 'hippo']:
    if os.path.exists(f'{HERE}/smal_{_a}.xml') and os.path.exists(f'{HERE}/ref_smal_{_a}_pace.npz'): make_classes(_a)

if __name__ == '__main__':
    from loco_mujoco.task_factories import ImitationFactory, CustomDatasetConf
    animal = sys.argv[1] if len(sys.argv) > 1 else 'dog'
    traj = make_trajectory(animal)
    env, traj = ImitationFactory.make(f'Smal{animal.capitalize()}', custom_dataset_conf=CustomDatasetConf(traj))
    print('env ok: obs dim', env.info.observation_space.shape, 'act dim', env.info.action_space.shape, 'dt', env.dt)
    obs = env.reset(); R = 0
    for t in range(60):
        obs, r, absorbing, done, info = env.step(np.zeros(env.info.action_space.shape[0])); R += r
        if absorbing or done: break
    print(f'zero-action rollout: {t+1} steps, return {R:.3f}')
    ds = env.create_dataset(); print('expert dataset:', {k: getattr(ds, k).shape for k in ['observations', 'next_observations'] if hasattr(ds, k) and getattr(ds, k) is not None})
