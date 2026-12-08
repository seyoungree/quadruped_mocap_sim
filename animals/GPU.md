# Physics-based SMAL animals: training on a GPU box

Everything in this folder is self-contained (no SMAL model file needed): the ragdoll XMLs, their PD tables, the
fitted dog reference clip, and the LocoMuJoCo env + training/eval scripts. CPU smoke tests of both algorithms and
the evaluator pass on this exact set of files.

## Machine
One GPU (RTX 4090 / A10 / L4 class is enough; MJX wants one fast GPU, not several), Ubuntu 22.04/24.04 with a CUDA 12
driver, ~20 GB disk. Python 3.11-3.13.

## Install (≈5 min)
```bash
git clone <repo> && cd <repo>/animals
python -m venv .venv && source .venv/bin/activate
pip install "jax[cuda12]" mujoco mujoco-mjx loco-mujoco omegaconf scipy imageio imageio-ffmpeg
python -c "import jax; print(jax.devices())"          # must say CudaDevice, not CpuDevice
python -I loco_smal.py dog                            # env smoke: obs dim 149, expert dataset 334 transitions
python -I train_smal.py dog --algo ppo --smoke        # loop smoke (~1 min)
```
Pin check: tested with loco-mujoco 1.2.1, mujoco/mjx 4.1.0, jax 0.10.1. If pip pulls a newer loco-mujoco and
something breaks, `pip install loco-mujoco==1.2.1`.

## Run 1: tracking (does this body learn to balance?)
```bash
python -I train_smal.py dog --algo ppo --steps 2e8 --envs 2048 --out runs/ppo_dog_s0 2>&1 | tee runs/ppo_dog_s0.log
```
200M steps ≈ 1-2 h on a 4090. Training runs in 20 chunks (`--chunks`): after each one the log prints
`[k/20] steps, minutes, steps/s, ep_len, ep_return`, `progress.csv` gets a row, and the agent is checkpointed, so a run
can be watched with `tail -f` and is never lost whole. `metrics.npz` has `mean_episode_length` / `mean_episode_return` per update. Success = episode length climbing to the clip length
(~165 steps at 50 Hz) and staying there. The old CPU baseline (different stack, 10M steps) plateaued at 77 steps.

## Run 2: AMP (the goal)
```bash
python -I train_smal.py dog --algo amp --steps 2e8 --envs 2048 --out runs/amp_dog_s0 2>&1 | tee runs/amp_dog_s0.log
```
Style reward from the discriminator on the fitted dog motion, task reward = root velocity tracking (0.3 weight,
`--vel_weight`). Seeds: `--seed 1`, `--seed 2`.

## Evaluate (CPU is fine)
```bash
python -I eval_smal.py runs/ppo_dog_s0 --episodes 5 --seconds 10     # eval.json + eval_qpos.npy (50 Hz)
```
Copy `runs/<name>/` back (the `*_saved.pkl`, `metrics.npz`, `eval*`). The skinned video
(`render_skinned.py <eval_qpos.npy> dog out.mp4 50`) and the gait descriptors need the SMAL model file, which is not
in the repo, so those run on the machine that has it.

## Other species
`smal_{cat,horse,cow,hippo}.xml` are built at dog scale and have no reference clip yet (`ref_smal_<animal>_pace.npz`
comes from `smal_ref.py`, which needs the retargeted SMAL fit). Dog first.

## If run 1 fails to balance after 200M
Reduce the action space before spending more: lock the spine/tail hinges (`ACTUATED` in `build_smal_ragdoll.py`),
rebuild, re-run `smal_ref.py`, re-train. 57 motors → ~24.
