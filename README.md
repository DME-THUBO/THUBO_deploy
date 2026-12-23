# logikTHubo · THUBO I35

This branch runs **I35 with the original 160 × 88 mm soles** on a PC and an Orange Pi 5.
The GUI and its simulation use MuJoCo XML (MJCF). There is no URDF to import or convert.

## I35 Orange Pi assembly

[HZW assembly](HZW/loaded_i35.xml) and the default I35 share a single B1 tray mounted directly on P0.
The rear D1 and T1 trays and 5 mm spacers are removed. The Orange Pi remains on 12 mm standoffs.
The blue 3S pack (65 × 19 × 70 mm, 300 g) and grey power bank (108 × 15 × 50 mm, 200 g)
are assumed envelopes, length × thickness × height. Each has 0.5 mm nominal clearance per side.
Verify actual packs, retention and wiring before assembly. The 40 g driver is a mass allowance under B1,
with its final attachment still unspecified.

Choose Orange Pi · LAN and hzw_i35_cem.npz in Walk. The direct connection expects a paired SSH key,
a trusted host key and matching files in ~/thubo. Set THUBO_PC_IPV4 and THUBO_PI_IPV4 if the wired
addresses differ from 192.168.68.67 and 192.168.68.68. HZW uses the SSH tunnel and a separate CEM controller.
The desktop simulation and hardware controls share the same policy selector.

## Current structure

| Item | File or setting |
|---|---|
| Robot description | [MODEL_I35_FOOT88/thubo_i35.xml](MODEL_I35_FOOT88/thubo_i35.xml) |
| Geometry | [16 STL meshes](MODEL_I35_FOOT88/meshes), resolved relative to the XML |
| Mass properties | [mass_properties.json](MODEL_I35_FOOT88/mass_properties.json), total model mass 3.010 kg |
| Pelvis and hips | P0_I30 pelvis with I35 L1/R1 upper hip links |
| Left and right legs | Hip yaw, roll, pitch → knee pitch → ankle pitch, roll |
| Drive and sensing | 12 FEETECH STS3250 servos, IDs 2–13, BNO085 IMU |
| Motion tables | [MOTION_I35_FOOT88](MOTION_I35_FOOT88), six motions at each of 125, 135, 145 and 155 mm |
| Default foot spacing | 135 mm on a fresh installation. The GUI keeps a valid saved I35 spacing. |

Keep the XML and its meshes together. The pelvis mesh named `P0_I30.stl` is part of this assembly.
The body name I35 selects the 88 mm soles. The previous branch revision
[24152a6](https://github.com/DME-THUBO/THUBO_deploy/tree/24152a6831dcc294bfde2e19f8c82a6c15448d25)
contains the retired I30 and I33 assemblies and the I35 alternative with 180 × 108 mm I40 feet.
Both I35 variants used the filename `thubo_i35.xml`. Their mesh sets and motion tables differ.

## Preview the model on a PC

Use a Python environment with Tk and install the following packages.

```sh
python -m pip install numpy scipy mujoco pillow pyserial
python logikTHubo.py
```

The window opens on the I35 MJCF. Drag to orbit, scroll to zoom or choose a camera preset.
Leave the robot disconnected for a preview. The right panel has three tabs.

- **Walk** lets you choose a policy, adjust speed, duration and action scale, then run the simulation.
- **Motions** previews six motion tables when disconnected and controls the standing robot when connected. Choose **Forward** to walk straight.
- **Setup** groups foot spacing, calibration, IMU feedback and servo settings.

The top bar shows the current body, foot spacing and connection state. **Stop** (`Esc`) requests
a normal stop. **E-STOP** (`Backspace`) requests torque off. **View log** opens the recent messages.
Keep `dashboard.py`, `console_widgets.py` and `viewport.py` beside `logikTHubo.py` on the PC.

## Offline checks

```sh
python logikTHubo.py --selftest
python SOURCE/pi_test.py
python lang.py --check
```

The first check runs all 24 table and spacing combinations and tests the virtual servo bus.
The Pi suite uses simulated devices and local TCP connections. Results describe the simulator,
not the physical robot. [Recorded motion checks](CHECKS/I35/width_variants.json) correspond to the
original I35 model and tables from commit 594c801.

## Orange Pi 5

`logikTHubo.py` runs the PC interface. `thubo_pi.py` and `HARDWARE/` handle the 100 Hz servo loop,
IMU feedback and 50 Hz policy inference on the Pi. The GUI sends the selected motion tables over
the network. For standalone keyboard control the Pi loads the same I35 tables locally.
Run `./send_to_pi.ps1 -Ip 127.0.0.1 -NoSend` in PowerShell to inspect the package without sending files.
The Pi runtime needs NumPy and pyserial. The checked-in calibration belongs to one robot.
Verify joint IDs, directions and offsets before using a different assembly.

On the Orange Pi (`numpy`, `pyserial`): `python3 thubo_pi.py`. With "Orange Pi (network)" as the port,
"Connect" in logikTHubo uses the saved address or asks for it. Stop an outdated runtime before updating.
SSH is by key only; the program never asks for or stores a password.

## Language: English / Korean

The button at the top right of the main window ("English" / "한국어") switches every open window at
once, and the choice is kept in the settings. `THUBO_LANG=en` in the environment starts in English.

The texts in the code are Korean. `lang.py` translates each text on its way to the screen from
`lang_en.json` (`"text"`: whole texts, `"format"`: texts with values in them). Messages that come from
the Orange Pi are translated the same way. After adding a text:

```
python lang.py --check    # lists Korean texts without an English one
python lang.py --add      # puts them into lang_en.json with an empty English text to fill in
```

A text without a translation is shown in Korean.

## Before walking the real robot

A standard neural policy starts on the real robot only if it carries a joint speed limit and the low-pass on its joint
targets (`target_rate`, `target_wn` in the `.npz`), the IMU reads less than 5° of tilt while standing,
and the battery is above the walking limit. The two older thubo_i35_iter policies in `POLICY/` are barred from the real robot
(`not_for_robot`): the first fell, the second moved the joints at 6 rad/s and broke a hip part. They
remain for the simulation on screen. A new policy starts at action scale 0.10, robot suspended or
supported, raised by 0.05 per trial.

## Project files

- `POLICY/` contains exported networks. `SOURCE/export_policy.py` converts checkpoints and
  `SOURCE/policy_eval.py` evaluates policies. Training lives in the MJLab repository.
- `SOURCE/make_widths.py` rebuilds I35 motion tables and overwrites the requested widths.
  It is unnecessary for GUI use.
- `README_KO.md` records the development history. Paths in older entries refer to earlier revisions.
- Local network settings, logs, calibration backups and print projects stay out of Git.
