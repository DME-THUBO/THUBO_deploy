# THUBO I35 Operator Console

A streamlined implementation based on the [original THUBO_deploy Orange Pi 5 LogikTHUBO project](https://github.com/DME-THUBO/THUBO_deploy/tree/sxd/orangePi-5/logikTHUBO). One English-language window brings together the I35 model, connection status, Torque On and Torque Off, RL Walk, and calibration for the 12 servos and BNO085 IMU.

## Headless GUI demo

![THUBO I35 headless simulation showing With IMU and Without IMU walking previews](docs/headless-preview.gif)

Recorded from the Tk GUI on a virtual display using the local MuJoCo simulator. The demo shows **With IMU** followed by **Without IMU**, using the two bundled checkpoints. In each preview, the viewport animates the pelvis and all 12 joints while the panel shows the selected policy and displacement.

## Repository layout

| Path | Purpose |
| --- | --- |
| `logikTHubo.py`, `robot_view.py` | Operator GUI and embedded MJCF viewport |
| `thubo_pi.py`, `HARDWARE/` | Orange Pi service, servo and IMU interfaces, calibration and policy loading |
| `MODEL_I35_FOOT88/` | I35 MJCF and STL meshes |
| `hzw_preview.py` | Local HZW walking preview |
| `POLICY/` | Bundled training checkpoints and instructions for installed robot policies |
| `checks/` | GUI smoke test and HZW actor comparison |

## Walking policies

| GUI option | Bundled checkpoint | Preview inputs |
| --- | --- | --- |
| **With IMU** | `POLICY/with_imu/model_2000.pt` | Uses simulated pelvis gyro, gravity, and line feedback |
| **Without IMU** | `POLICY/without_imu/model_2000.pt` | Uses the training placeholders for those observations and disables controller base feedback |

Both models are 49-input, 12-output HZW actors from run `2026-12-24_12-27-32_thubo_hotload_20261224_122728`. The bundled `.pt` files run in local preview. Orange Pi walking uses a compatible installed 47-input `.npz` and the existing IMU readiness checks.

## Run the local GUI

Use a Python 3.13 environment with Tk and the GUI dependencies. The HZW preview also needs a sibling `THUBO_rl_mjlab_hzw` checkout containing the `vx_0p3` and `vx_0p3-woIMU` tasks. The bundled checkpoints load directly from `POLICY/`.

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements-gui.txt
```

Start these commands in separate terminals from the deploy directory.

```bash
.venv/bin/python thubo_pi.py --sim
.venv/bin/python logikTHubo.py
```

Wait for **Local Simulation**, select a policy, click **Torque On**, then wait for **Standing at mechanical zero**. Click **RL Walk Preview** to simulate up to four seconds at a forward command of 0.30 m/s. **Torque Off** stops the preview. **Connection and Calibration** expands at the bottom of the right panel. Drag the robot model to orbit or scroll to zoom.

## Orange Pi over direct Ethernet

The Pi's `end1` uses `192.168.68.68/24`. Set the PC's Ethernet adapter to a different free address on the same subnet. For example, set the PC to `192.168.68.67/24`. This direct link uses no default gateway. Check the route and SSH login with the known address.

```bash
ip route get 192.168.68.68
ssh orangepi@192.168.68.68
```

Deploy this directory to the Pi and install `requirements.txt`. Use the actual servo adapter path and reserve the adapter for this service. The default BNO085 configuration is I²C bus 5, address `0x4a`.

```bash
cd /path/to/THUBO_deploy_phh
python3 thubo_pi.py --port /dev/serial/by-id/<adapter-name>
```

The service listens on the Pi's loopback interface. From the PC, start the SSH tunnel and launch the GUI in another terminal.

```bash
ssh -N -L 127.0.0.1:8766:127.0.0.1:8766 orangepi@192.168.68.68
.venv/bin/python logikTHubo.py
```

For a live sensor-only check with the servo adapter disconnected, start the Pi service in IMU-only mode. Expand **Connection and Calibration** in the GUI to read orientation, gyro values, and sample age. To inspect readings relative to an existing installation, pass its mount file explicitly.

```bash
python3 thubo_pi.py --imu-only --bus 5 --addr 0x4a
python3 thubo_pi.py --imu-only --bus 5 --addr 0x4a --imu-mount ~/thubo/HARDWARE/imu_mount.json
```

The fixed address replaces the old subnet-wide discovery sweep. Check that `ip route get 192.168.68.68` shows the wired adapter and the PC's chosen static address. If the route goes through a VPN or proxy tunnel, check that the USB Ethernet adapter is present and that its static profile is active.

## Calibration and operation

Calibration files live under `~/.config/thubo_deploy_phh/` on the Pi. The initial I35 mapping is an uncalibrated template.

1. With torque released and the robot supported, verify the 12 servo IDs and directions. Place each joint at mechanical zero, click **Capture Zeros**, verify the readings, and click **Save Calibration**. **Restore Calibration** reloads the previous saved zeros.
2. With torque released, hold the robot upright, then click **Record IMU Upright**. Tilt the robot forward and click **Record IMU Forward Tilt**.
3. **Torque On** ramps from measured positions to mechanical zero and verifies all 12 joints. **Torque Off** interrupts motion, commands release, and checks that the 12 servos report torque off.
4. Install a deployment `.npz` in `POLICY/` on the Pi, click **Refresh Policies**, and select it. The existing I35 runtime expects 47 observations and 12 outputs. Each RL Walk returns to mechanical zero. A controller disconnect requests an orderly end to the walk with torque held at zero.

## Verification

Run the GUI smoke test from a graphical session. It exercises both bundled checkpoints, connection loss and reconnect, IMU-only mode, fullscreen scaling, and layout at the minimum window size.

```bash
.venv/bin/python checks/check_gui.py
```

`checks/check_hzw_actor.py` compares a checkpoint from the original fixed-speed HZW task and its optional export against the training observation and controller. Pass `--checkpoint` for that task and `--policy-npz` for its matching export. The bundled velocity variants use their own training tasks.
