# RAINBOW Standing Policy Interface

The deployment target is the RAINBOW robot defined by `models/rainbow/RAINBOW.xml` and its referenced meshes. The selected checkpoint is iteration 100 from `rainbow_stand_flat_woimu`. This task was trained without IMU observations.

The deterministic actor interface is **36 → 256 ELU → 128 ELU → 12**. It has no observation normalizer, recurrence, history, velocity command, or gait phase input. Deployment uses the actor mean; the Gaussian standard deviation is training-only.

| Slice | Term | Definition |
|---|---|---|
| 0:12 | `joint_pos_rel` | measured joint position minus model default pose, radians |
| 12:24 | `joint_vel_rel` | measured joint velocity minus zero default velocity, rad/s |
| 24:36 | `last_action` | previous raw deterministic actor output; zero after reset |

Observation scales are identity. Term order follows the saved training environment configuration. Policy update period is 20 ms (50 Hz), based on 2 ms simulation timestep and decimation 10. The standing task does not take a velocity command.

Joint/action order:

1. `left_hip_yaw`
2. `left_hip_roll`
3. `left_hip_pitch`
4. `left_knee_pitch`
5. `left_ankle_pitch`
6. `left_ankle_roll`
7. `right_hip_yaw`
8. `right_hip_roll`
9. `right_hip_pitch`
10. `right_knee_pitch`
11. `right_ankle_pitch`
12. `right_ankle_roll`

Training action mapping is `target_position_rad = default_joint_pos + 0.35 * raw_action`, with the default offset enabled. RAINBOW defaults, XML limits, and observation offsets are stored in `models/rainbow_stand_flat_woimu/model_config.yaml`. Joint mapping remains mock identity only and is not calibrated for physical servos.

Source checkpoint: `THUBO_rl_mjlab/logs/RAINBOW/rainbow_stand_flat_woimu/2026-11-23_22-10-25_thubo_hotload_20261123_221022/model_100.pt`. Its SHA256 and inspection metadata are recorded in `models/rainbow_stand_flat_woimu/export_info.json`. Training source task configuration is `src/tasks/standing/config.py` plus `dme_thubo/env_cfg.py`; the archived run configuration is in the training run's `params/env.yaml` and `params/agent.yaml`.

IMU fields remain optional in the generic robot-state type for future variants, but this policy does not read them. A missing IMU cannot change the actor observation vector.
