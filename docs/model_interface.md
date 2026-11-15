# Model interface — Phases 1–4

The trusted `model_3500.pt` checkpoint contains a deterministic **47 → 256 ELU → 128 ELU → 12** actor, a separate 47 → 256 → 128 → 1 critic, optimizer state, iteration 3500 and environment counter 84024. The Gaussian distribution standard deviation is training-only; deployment uses its deterministic mean. No recurrence, history buffer, encoder or observation normalizer is present. All observation scales are 1; term/group clipping and action clipping are absent in the current configuration. Training observation corruption is enabled but no term defines noise.

| Slice | Term | Definition / source |
|---|---|---|
| 0:12 | joint_pos | measured position minus default pose, rad |
| 12:24 | joint_vel | measured velocity minus default zero velocity, rad/s |
| 24:27 | base_ang_vel | body-frame angular velocity, rad/s |
| 27:30 | projected_gravity | inverse body-to-world rotation applied to world [0,0,-1] |
| 30:42 | last_action | previous raw deterministic 12-vector; zero after reset |
| 42:45 | command | vx, vy (m/s), yaw rate (rad/s), body frame |
| 45:47 | gait_phase | sin(2π phase), cos(2π phase) |

`phase = remainder(episode_step * 0.02 / 0.8 + phase_offset, 1)`.
Training uses `phase_offset = remainder(env_index * 0.61803398875, 1)`; the single robot uses index 0. Reset the step counter and previous action together. No base linear velocity is consumed by this actor. Joint sensors and an appropriately transformed IMU supply the physical terms; gravity is derived from attitude, not taken as an arbitrary IMU field. No linear-velocity estimator is needed. Heading commands in training are converted to yaw-rate commands upstream; deployment accepts the final twist directly.

Quaternion convention: unit **wxyz**, body-to-world, right-handed z-up. Angular velocity is in body coordinates. State timestamps use monotonic seconds. Invalid states and communication faults stop the mock loop; `finally` closes the robot.

Joint/action order:

1. left_hip_yaw
2. left_hip_roll
3. left_hip_pitch
4. left_knee_pitch
5. left_ankle_pitch
6. left_ankle_roll
7. right_hip_yaw
8. right_hip_roll
9. right_hip_pitch
10. right_knee_pitch
11. right_ankle_pitch
12. right_ankle_roll

`target_position_rad = default_joint_pos + 0.35 * raw_action`.
The precise default pose and XML joint ranges are in `models/dme_thubo_flat_velocity/model_config.yaml`. There is no tanh or implicit [-1,1] clamp. Previous action stores the raw network output, not scaled targets. The action processor preserves the training transform and separately rejects targets outside model ranges by default before mapping to device order. The mock control loop explicitly enables target saturation to XML ranges instead, without clipping raw actions or altering previous-action observations. Device direction, permutation and zero-offset conversion are reversible; defaults represent mock identity mapping, not real motor calibration or verified mechanical limits.

Simulation: 0.002 s timestep, decimation 10, policy 50 Hz. Builtin position actuators use stiffness 35, damping 1.3464038511725651, effort limit 8.716130441407099, armature 0.03999977737144798, frictionloss 0.19999504581400715. ONNX exports actor inference only; these actuator dynamics are not part of the graph.

Source commit: `1ad0daff4a643fc006dd0b57152ed381d1673d83`; existing training worktree modification: `.gitignore`. Source checkpoint: `logs/rsl_rl/dme_thubo_flat_velocity/model_3500.pt`, SHA256 `e7df017198d22d9358516735b9d8ec1edb9e4db8befab8b2a6e73b4e92079e25`.

The original training PyTorch version and exact training-time source revision cannot be recovered from this checkpoint: it contains neither provenance field and its original environment is absent. The commit above identifies the source inspected now. Export software versions, inspection, random parity results and CPU latency are recorded in `export_info.json`. Actual rollouts validate compatibility with that current source; they do not establish historical provenance.

`tools/replay_validation.py` runs actual MJLab CPU simulation, restores the original RSL-RL actor strictly, captures raw states and observations, and checks reconstructed inputs, original/exported PyTorch outputs, ONNX outputs, and processed training targets over four commands. Saved fixtures and measured results live under `tests/data/` and can be replayed without MJLab or PyTorch using pytest.
