# HZW velocity deployment for I35

The controller follows [THUBO_rl_mjlab at afa4b955](https://github.com/DME-THUBO/THUBO_rl_mjlab/commit/afa4b9551fb9860c77e856e6870568a89d2d3f28). Only the two bundled iteration 2000 actors are accepted. The loader checks the weights, metadata, joint order and activation function before queuing any work. Loading a package does not evaluate the network.

## Observations and torque

Each policy frame is 20 ms. The 49 values are 12 joint offsets, 12 angular velocities, 3 pelvis gyro channels, 3 projected-gravity components, 12 previous raw actions, 3 velocity commands, 2 phase channels and 2 starting-line errors (lateral displacement and yaw). The phase pair is zero at standstill. Twelve residual outputs modify the velocity controller reference. The two resulting sets of 12 position targets are issued 10 ms apart.

The velocity actor and driver receive no hip torque observation. Both simulation variants use position actuators with stiffness 60, damping 1.68 and a 2.45 N·m limit. The training task records ten physics steps per policy frame and penalizes the load on the two hip roll axes. The hip penalty uses a 1.569064 N·m reference and weight −0.45. The physical servos use their own internal position loops. A torque-enable bit does not measure joint torque.

## Hardware limits

The read-only monitor does not offer motion. Installing files leaves it in place. For any later, separately authorized trial, the normal console requires confirmed I35 zeros and directions, IMU mounting, acceptable temperatures, voltage, posture, fresh feedback and a clear joint path. The sampled collision check cannot account for cabling or guarantee continuous clearance. The system has no measured absolute position or foot contact switches.

- **Suspended** uses Without IMU. The actor receives training placeholders for gyro, projected gravity and both line errors. The driver disables base feedback. The BNO085 is still required for independent motion checks. A suspended trial cannot demonstrate balance on the ground.
- **Ground** with With IMU assumes verified level ground and a non-slipping stance foot. Lateral motion is estimated using encoder geometry and the mounted IMU. Both feet must initially be supported. The estimate drifts and cannot detect common slip. The software rejects loss of a plausible continuous support foot.
- The nominal command range is 0.10–0.30 m/s. The proposed suspended test is 0.10 m/s. The request includes 2 s for entry, 1.2 s forward, 1 s at zero command and 1.5 s return. These are command durations. The robot may stop earlier if a check fails. Higher speeds can exceed tracking and command limits. No speed has been validated on this physical unit.

## Offline verification on the PC

Use the deployment dependencies for the unit checks and the upstream MJLab environment for the reference comparison. The training checkout defaults to a sibling directory named THUBO_rl_mjlab_hzw.

```shell
python checks/export_hzw49.py
python -m unittest discover -s checks -p "check_hzw*.py"
python checks/check_velocity_parity.py --steps 200 --torque --save-dir LOGS/reference
```

The reference comparison supplies simulation state, including exact joint velocities and displacement, to both implementations. It compares observations, residuals and rounded targets and checks every simulated force sample against the training buffer. It does not certify the physical sensor estimates, timing, servo response or mechanical strength.

For seed 42 and a 0.10 m/s command over 4 s, With IMU reached 2.120 N·m left and 2.450 N·m right in absolute hip roll torque. Without IMU reached 2.450 N·m left and 2.346 N·m right. The corresponding saturation counts were 0 and 27, then 12 and 0, out of 2,000 samples per axis. These are simulated values only.
