# logikTHubo — THUBO control program (PC) and robot-side runtime (Orange Pi 5)

THUBO is a 12-DOF biped: 12 FEETECH STS3250 servos (IDs 2-13), an Orange Pi 5 on the pelvis,
a BNO085 IMU. This branch holds the program used to debug and run it:

- `logikTHubo.py` — the control program on the PC (Tk). MuJoCo simulation on screen, connection to the
  robot, zero setting / calibration, IMU mounting and zero, and the walk by a reinforcement-learning policy.
- `thubo_pi.py` + `HARDWARE/` — the runtime on the Orange Pi: servo bus at 100 Hz, IMU, policy at 50 Hz,
  guards (fall, voltage, shaking), logs. The PC sends these files to the Pi over SSH when it connects.
- `POLICY/` — exported policies (`.npz`: network weights and the settings they were trained with).
- `SOURCE/` — tools: `policy_eval.py` (a policy in the project's own servo model, many conditions),
  `export_policy.py` (checkpoint → `.npz`), `pi_test.py` (tests of the runtime on virtual servos).
- `MODEL*/`, `MOTION*/`, `CHECKS/` — MuJoCo models of the three hip variants (I30, I33, I35), motion
  tables, check results and test fixtures.
  The I35 model and its motion tables are for the I40 feet (sole 180 x 108 mm: 28 mm to the inside and
  80 mm to the outside of the leg's centre line, heel 80 mm, toe 100 mm), the outline that walked best in
  `SOURCE/foot_study.py`. Do not run these tables on a robot that still wears the older, narrower feet.
  The foot's ribs were laid out with `SOURCE/foot_fea.py` (strength, a voxel finite-element check in numpy / scipy)
  and checked against the rest of the leg with `SOURCE/part_clearance.py`.

The full notes, in Korean and in the order things happened, are in `README_KO.md`.

## Running

Python 3 with `numpy`, `mujoco`, `pillow`, `pyserial` (Tk comes with Python).

```
python logikTHubo.py              # the control program
python logikTHubo.py --selftest   # checks without a robot
python SOURCE/pi_test.py          # the Orange Pi runtime on virtual servos
```

On the Orange Pi (`numpy`, `pyserial`): `python3 thubo_pi.py`. With "Orange Pi (network)" as the port,
"Connect" in logikTHubo finds the Pi, updates its files when the torque is off, and starts the runtime.
SSH is by key only; the program never asks for or stores a password.

## Language: English / Korean

The button at the bottom right of the main window ("English" / "한국어") switches every open window at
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

A policy starts on the real robot only if it carries a joint speed limit and the low-pass on its joint
targets (`target_rate`, `target_wn` in the `.npz`), the IMU reads less than 5° of tilt while standing,
and the battery is above the walking limit. The two policies in `POLICY/` are barred from the real robot
(`not_for_robot`): the first fell, the second moved the joints at 6 rad/s and broke a hip part. They
remain for the simulation on screen. A new policy starts at action scale 0.10, robot suspended or
supported, raised by 0.05 per trial.

## Not in this branch

`.gitignore` leaves out: local settings (they hold the robot's network address), run logs, calibration
backups, CAD / print projects / STL / videos / preview images, and caches. The one design folder kept is
`CAD/I39_foot/` and `CAD/I40_foot/` (the feet: STEP, STL, the CadQuery scripts that build them, assembly notes in Korean). `HARDWARE/calibration.json`
is the calibration of one robot: another robot needs its own (zero setting window).

Training is in a separate repository (MJLab + RSL-RL, task `THUBO-Flat-Velocity`).
