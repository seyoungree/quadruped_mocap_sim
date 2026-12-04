# Simulatable dog (from AI4Animation dog mocap keypoints)

## Files
- `dog_wide_mesh.urdf` : same as dog_wide.urdf but links use the triangle meshes in `meshes/` (relative paths; keep the folder next to the URDF).
- `dog_wide.urdf`  : primitive-shape model for physics. Hips/shoulders at +-0.10 m (raw mocap stance is ~0.04-0.09 m wide and cannot balance).
- `dog.urdf`       : same model with the raw mocap proportions. Reproduces mocap keypoints to 0.01 mm (kinematics only).
- `dog_hinge.urdf` : comparison only. Hinge distal leg joints; toe error vs mocap 70 mm mean, 209 mm max. Not usable.
- `dog_skeleton.json` : measured parent/child structure and bone lengths (keypoint ids).
- `dog_motions_fit.npz` : per clip `<clip>__pos`, `__quat` (pelvis pose, xyzw), `__q` (60 joint angles; `joint_names`). Sim frame: x forward, y left, z up. Frame time 0.01677 s.
- `joint_limits.json` : data-driven limits (min/max over all clips +- 0.15 rad).
- `rest.npy`       : rest-pose keypoints (dog_walk09 frame 2968, aligned and grounded). Zero joint angles = this stance.
- Scripts: `dog_model.py` (skeleton, fit, URDF generator), `build.py`, `verify.py`, `simulate.py`, `dogenv.py`.
  They read the mocap from `/tmp/AMP_for_hardware/datasets/keypoint_datasets/ai4animation/` (edit `DATA` in `dog_model.py`).
- `dog_*.gif`, `montage.png` : renders.

## Model
26 distinct keypoints (keypoint 1 coincides with 0) -> 20 joints x 3 DOF (pitch Y, roll X, yaw Z chained revolutes,
euler order YXZ) = 60 DOF + floating pelvis. Capsule/box links.

## Measured vs assumed
Measured: skeleton structure and bone lengths, joint ranges, rest pose.
Assumed (change in `dog_model.py` / `build.py`): total mass 25 kg, link radii, density-based mass split,
effort limits (30-80 N*m), joint damping 0.2, armature 1.5e-3 kg*m^2 per link (keeps light links stable), anatomical link names.

## Controller notes
PyBullet explicit torque PD chattered (light distal links); use `POSITION_CONTROL` (implicit), gains 0.2 / 1.0.
Standing: settles 4 mm, 0.0 deg error. Walking needs a balance controller / learned policy; see simulate.py `assist` mode.

## Meshes
- `meshes/<link>_vis.obj|.stl` visual mesh, `meshes/<link>_col.obj` convex collision mesh, one per link (27: 21 links + 6 leaf pieces).
  Vertices are in the link's joint frame (origin = joint, axes = rest-pose world axes: x forward, y left, z up). Units: metres.
- `meshes/mesh_info.json`: per-link volume, centre of mass, unit-density inertia, triangle counts.
- `dog_rest_pose.obj|.stl|.ply`: all links merged at the rest pose, feet on z=0 (5,627 vertices, 11,134 triangles).
- `dog_skin.npz`: `vertices`, `faces`, `vertex_link` (index into `link_names`) = rigid skinning (each vertex follows exactly one link), `link_origins`.
- `export_mesh.py <dir> pose <clip> <frame> <out.obj>` exports the mesh posed at a mocap frame (`posed/` has four pace frames).
- Shapes (radii, ellipsoid sizes, head/ears) are ASSUMED/stylised; link lengths and joint positions are measured.
  Meshes are sized for the widened body (hips/shoulders at +-0.10 m), so use them with dog_wide*.urdf, not dog.urdf.
- Mass/inertia in dog_wide_mesh.urdf come from the collision-mesh volumes at uniform density (total 25 kg, assumed).
- Visual torso is three separate convex pieces (pelvis, belly, chest), so seams are visible; no smooth skinning.

## Texture (UV + fur look)
- `bake_texture.py <dir>`: xatlas UV unwrap of the 27 link meshes (one shared atlas) + procedural fur albedo baked from 3D position/normal/link id.
- `textures/dog_fur.png` (2048x2048 albedo): tan coat, darker saddle/back, cream belly/chest/socks, dark muzzle, ears, tail tip, paw pads, nose; strand-like noise.
- `meshes/<link>_vis_tex.obj` : textured per-link visuals (v/vt/vn), same local frames as `_vis.obj`. `dog_wide_mesh_tex.urdf` uses them via `<texture>`.
- `dog_rest_pose_textured.obj/.mtl` : whole dog at rest pose with UVs. `textured_views.png` : PyBullet render check.
- Albedo only (no normal/roughness maps). Colours and markings are ASSUMED. Fur is a painted look, not strand/shell geometry; collision still uses `_col.obj`.
- Seams: each link has own UV islands, so the pelvis/belly/chest pieces still show a visible join.

## SMAL dog body (`smal/`)
Visual body for the mocap dog: SMAL parametric animal model, fitted to our rest-pose skeleton and driven by the mocap (`gifs/smal_pace.gif`, `gifs/smal_trot.gif`).
- The SMAL model files are NOT included: SMAL is under a non-commercial research licence. Get them from https://github.com/silviazuffi/smalst (`smpl_models/`, see `LICENSE_SMAL_MODEL.txt`) and build `smal/smal_model.npz` (v_template, shapedirs, J_regressor, weights, faces, kintree, cluster_means, shape_space_std). Load the pickles with a restricted unpickler: they reference chumpy.
- `fit_smal_pose.py`: betas + scale + joint rotations to rest keypoints (mean joint error ~24 mm). `drive_smal.py`: per-frame IK of SMAL joints onto mocap keypoints. `render_*.py`: previews.
- The physics body stays the primitive/blob URDFs; SMAL is a visual only.

## Setup notes
Scripts read the mocap from `/tmp/AMP_for_hardware/datasets/keypoint_datasets/ai4animation/` (clone https://github.com/seyoungree/AMP_for_hardware, or edit `DATA` in `dog_model.py`). Dependencies: numpy, scipy, trimesh, pybullet, xatlas, pillow, matplotlib. Mocap data is not redistributed here.
