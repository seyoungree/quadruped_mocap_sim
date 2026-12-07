# Retargeting dog motion capture to animal characters and a quadruped robot

Working notes, December 2026.

## 1. Summary

One dog mocap clip (27 markers, 60 Hz; frames 201–460 of `dog_walk00`, a pace) is fitted to a rigged SMAL dog, then retargeted to (a) SMAL's cat, horse, cow and hippo, which share the dog's 35-joint skeleton, and (b) the Unitree Go2 robot, which does not. Naive rotation copying produces footskate, floating feet and interpenetration; a Gleicher-style space-time solve with pinned stance feet fixes the first two. On the Go2, the toe-only IK used by AMP-style pipelines slides feet 2.5 m over the clip and never bends the knees; pinning feet cuts footskate 8×, but the Go2's two-segment legs have no honest angle mapping from the dog's three-segment legs. No reinforcement learning is involved; the earlier RL runs stay in `mjx/` as an appendix.

Remaining: make the animal pin solve converge (it fixes float, not yet footskate), before/after video, write-up.

![pipeline](pipeline.png)

*(vector version: `pipeline.pdf`)*

## 2. How the 35-joint character is driven by 27 markers

Of the 27 markers, 23 correspond to a SMAL joint: shoulder, elbow, wrist, paw on each front leg; hip, stifle, hock, paw on each hind leg; pelvis, neck base, head; three along the tail. The solver adjusts all 35 joint rotations and the root so those 23 joints land on their markers (whole-skeleton IK). The 12 unpaired joints (five spine segments, remaining tail segments, ears, mouth) are set by the priors and by whatever helps the pinned joints reach their markers. The 4 markers on the body surface (chest, withers, mid-spine) are not used. So: 23 joints pinned to data, 12 interpolated by a prior. The legs in the fitted mesh are data; the spine and tail are partly prior.

## 3. Math

Notation: frame $t$, joint $j$ (35 joints), parent $\pi(j)$.

### 3.1 SMAL character

Shape, 41 directions:

$$V(\beta) = \bar V + \sum_{k=1}^{41} \beta_k S_k, \qquad J(\beta) = \mathcal{R}\,V(\beta)$$

$\mathcal{R}$ is a fixed $35 \times 3889$ joint regressor. SMAL ships one $\beta$ per animal family (cluster means for cat, dog, horse, cow, hippo).

Pose: rotation vector $\theta_j \in \mathbb{R}^3$ per joint, $R_j = \exp([\theta_j]_\times)$. Forward kinematics:

$$G_j = G_{\pi(j)} \begin{bmatrix} R_j & J_j - J_{\pi(j)} \\ 0 & 1 \end{bmatrix}, \qquad G_{\text{root}} = \begin{bmatrix} R_{\text{root}} & 0 \\ 0 & 1 \end{bmatrix}$$

World joint positions with global scale $s$ and translation $\tau$: $\mathbf{j}_j = s\,G_j[{:}3,3] + \tau$.

Linear blend skinning with SMAL's weights $w_{vj}$:

$$\mathbf{v}' = s \sum_j w_{vj}\, G_j \begin{bmatrix} I & -J_j \\ 0 & 1 \end{bmatrix} \begin{bmatrix} \mathbf{v} \\ 1 \end{bmatrix} + \tau$$

### 3.2 Fitting the dog to the markers

Markers $m_{t,i}$, pairing set $\mathcal{P} = \{(i,j)\}$, 23 entries. Per-frame unknowns $x_t = (\theta_{\text{root}}, \tau, \theta_1 \ldots \theta_{35})$.

Shape, once, on a standing frame $t_0$:

$$\min_{\beta, s, x_{t_0}} \sum_{(i,j) \in \mathcal{P}} \| \mathbf{j}_j(\beta, s, x_{t_0}) - m_{t_0,i} \|^2 + \lambda_\beta \|\beta\|^2$$

Pose, each frame, $\beta$ and $s$ frozen:

$$\min_{x_t} \sum_{(i,j) \in \mathcal{P}} \| \mathbf{j}_j(x_t) - m_{t,i} \|^2 + \sum_j \lambda_j \|\theta_{t,j}\|^2 + \mu \|x_t - x_{t-1}\|^2$$

$\lambda_j$ small on leg joints, large on spine, tail and ears. Levenberg–Marquardt, warm-started from $x_{t-1}$. Residual 17 mm on leg markers, 22 mm overall.

### 3.3 Naive retarget to another animal

Target shape $\beta'$, same $s$. Copy the pose and shift once vertically so the lowest paw of the clip touches the floor:

$$x'_t = x_t, \qquad \tau'_{t,z} \mathrel{+}= z_{\text{floor}} - \min_{t,\,p \in \text{paws}} \mathbf{j}_p(\beta', x_t)_z$$

### 3.4 Space-time correction (Gleicher 1998)

Stance detection on the source dog's paws $p \in \{\text{FL, FR, RL, RR}\}$:

$$c_{t,p} = [\mathbf{j}_{p,z} < z_{\text{floor}} + 3\,\text{cm}] \wedge [\|\dot{\mathbf{j}}_{p,xy}\| < 0.35\ \text{m/s}]$$

median-filtered over 7 frames. Each maximal run $[t_a, t_b]$ of $c = 1$ is a stance phase; its pin is the mean paw position over the phase on the naive target, projected to the floor:

$$\mathbf{q}_p^{[t_a,t_b]} = \Big( \tfrac{1}{t_b - t_a + 1} \sum_{t=t_a}^{t_b} \mathbf{j}_p(x'_t)_{xy},\; z_{\text{floor}} \Big)$$

Unknowns per frame: root translation $\tau_t$ and the 16 leg joints' rotations $\theta_{t,\mathcal{L}}$ (51 numbers); spine, neck, tail and head keep the copied values. $u = \{(\tau_t, \theta_{t,\mathcal{L}})\}_{t=1}^T$.

Objective, one sparse nonlinear least-squares over the whole clip:

$$\min_u \sum_t \Big[ w_c \sum_p c_{t,p} \|\mathbf{j}_p(u_t) - \mathbf{q}_p\|^2 + w_f \sum_p \min(0,\ \mathbf{j}_{p,z}(u_t) - z_{\text{floor}})^2 + w_\theta \|\theta_{t,\mathcal{L}} - \theta'_{t,\mathcal{L}}\|^2 + w_\tau \|\tau_t - \tau'_t\|^2 \Big]$$
$$+ \sum_t w_v \|u_{t+1} - u_t\|^2 + \sum_t w_a \|u_{t+2} - 2u_{t+1} + u_t\|^2$$

Terms: feet pinned in stance; no penetration; stay near the copied motion; velocity and acceleration smoothness. Smoothness couples frames, so a foot correction at $t$ is spread over its neighbours instead of being a per-frame jerk. The Jacobian is block-banded (frame $t$ touches only $u_{t-1}, u_t, u_{t+1}$), so $T \times 51$ unknowns solve in minutes. Current weights (per-residual scale factors): $w_c = 40, w_f = 60, w_\theta = 2, w_\tau = 1, w_v = 3, w_a = 8$. Not yet tuned to convergence; see §5.

The Go2 version is the same objective with the robot's FK in place of $\mathbf{j}(\cdot)$, 13 unknowns per frame (base height + 12 joints, base position and orientation copied from the markers), and a joint-limit penalty added. There $\theta'$ has to be constructed from marker segment directions because the skeletons do not correspond (front: shoulder→elbow as thigh, elbow→toe as calf; hind: stifle→hock as thigh, hock→toe as calf), which is where that variant breaks down.

### 3.5 Metrics

Footskate over the clip:
$$\sum_p \sum_{t:\ c_{t,p} \wedge c_{t-1,p}} \|\mathbf{j}_{p,xy}(t) - \mathbf{j}_{p,xy}(t-1)\|$$

Stance float: $\operatorname{mean}_{t,p:\ c_{t,p}} (\mathbf{j}_{p,z} - z_{\text{floor}})$

Deviation from source: $\operatorname{mean}_{t,j} |\theta_{t,j} - \theta'_{t,j}|$ in degrees.

## 4. Failure modes of naive rotation copying

All three come from the joint angles being right for the dog's bone lengths and nobody else's.

- **Foot sliding (footskate).** A planted foot should stay at one point while the body moves over it. With longer legs, the same hip arc sweeps the foot further than the body advances, so it slides backward during stance; shorter legs slide it forward. Horse: 1.36 m over the clip vs. 0.40 m noise floor.
- **Floating and sinking.** The root is copied at one height. Legs shorter relative to the body (or a deeper body) leave the paws hanging in stance; longer legs push them through the floor. A single vertical shift cannot fix this because the mismatch varies over the stride. Hippo: 59 mm average float in stance.
- **Interpenetration.** The skin is attached to the skeleton but the skeleton does not know the skin exists. The dog's leg angles swing a thin leg past a lean belly; on the hippo the same angles swing the leg through the belly. Rotation copying has no term for surfaces. Fixing it needs a mesh collision term or a gait change; here it is measured and reported, not fixed.

The first two are skeleton-level and are what the Gleicher constraints address.

## 5. Current numbers

### Animals (naive copy; pinned solve not yet converged)

| body | front leg / dog | naive footskate (mm) | naive stance float (mm) | pinned footskate | pinned float | pinned joint change (deg) |
|---|---|---|---|---|---|---|
| cat | 0.94 | 725 | 40 | 694 | 3 | 1.3 |
| dog | 1.00 | 403 | 18 | 593 | 2 | 1.1 |
| horse | 1.27 | 1356 | 33 | 418 | 2 | 1.1 |
| cow | 1.05 | 1064 | 46 | 616 | 3 | 1.4 |
| hippo | 0.98 | 1125 | 59 | 614 | 3 | 1.3 |

The pinned solve removes float but not footskate: the solver moved the joints only ~1° (too few iterations, pin weight too weak relative to the prior). To be fixed.

### Go2 (metrics on the raw markers)

| retarget | footskate (mm) | distance to dog angles (deg) | knee range front / hind (deg) | limit violations | peak joint speed (deg/s) |
|---|---|---|---|---|---|
| toe-only IK (AMP recipe) | 2507 | 15.6 | 44–49 / 26–43 | 0 | 648 |
| whole-body IK | 917 | 17.0 | 40–43 / 35–39 | 0 | 615 |
| copy joints + pinned feet | 303 | 7.5 | 35–42 / 20–25 | 3.7 % | 507 |
| dog (source) | — | 0 | 49–52 / 37–38 | | |

Toe-only IK never bends the knees because with a two-segment leg and only the toe as target, the knee angle is a byproduct of foot distance. The Go2 calf limit caps hind-knee flexion at ~25° against the dog's 37°.

### Go2, mesh-surface comparison (SMAL mesh rigged to the Go2 skeleton, root-aligned, mm)

| retarget | mean | front legs |
|---|---|---|
| toe-only IK | 69 | — |
| whole-body IK | 50 | — |
| copy joints + pinned feet | 86 | 106 |
| dog's own angles, no constraints | 75 | 82 |

The last row is the metric's floor: even the dog's own angles on a rigid-trunk, fixed-hip rig score 75 mm, because the dog's scapula translates and the rig's hip cannot. A rigid-trunk body cannot match both limb angles and limb positions. The trunk/head/tail part of this metric is weak because those parts of the fitted mesh are mostly prior.

## 6. Where each piece comes from

- Rotation copying between characters sharing a skeleton: standard skeletal animation, no paper.
- Space-time correction with pinned feet: Gleicher, "Retargetting Motion to New Characters," SIGGRAPH 1998.
- Footskate metric and stance detection: Kovar, Schreiner, Gleicher, "Footskate Cleanup for Motion Capture Editing," SCA 2002.
- SMAL mesh, skeleton, shape families: Zuffi, Kanazawa, Jacobs, Black, "3D Menagerie: Modeling the 3D Shape and Pose of Animals," CVPR 2017.
- Toe-only IK retargeting as used by robot imitation pipelines: Peng et al., "Learning Agile Robotic Locomotion Skills by Imitating Animals," RSS 2020; Escontrela et al., "Adversarial Motion Priors Make Good Substitutes for Complex Reward Functions," IROS 2022 (`retarget_kp_motions.py` in the AMP_for_hardware repo).
- Dog mocap: Zhang et al., "Mode-Adaptive Neural Networks for Quadruped Motion Control," SIGGRAPH 2018 (AI4Animation dataset).

## 7. Files

- `go2_ref.py` — Go2 retargeting, modes `fourleg`, `wholebody`, `copyjoints`.
- `compare_retargets.py` — Go2 gait-structure metrics on the raw markers.
- `retarget_smal.py` — animal retargeting, naive and pinned, with metrics.
- `rig_go2.py`, `render_rig.py` — SMAL mesh rigged to the Go2 skeleton and the surface metric.
- `mjx/results/go2_retargets_vs_markers.mp4` — raw markers next to the Go2 playing the three retargets.
