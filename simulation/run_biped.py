#!/usr/bin/env python3
"""Run the deployed Rainbow MuJoCo model and accept GUI commands over localhost."""
from __future__ import annotations

import argparse
import json
import socket
import threading
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from servo_labels import draw_servo_labels

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/rainbow/RAINBOW.xml"
COMMAND_ADDR = ("127.0.0.1", 18742)
STATUS_ADDR = ("127.0.0.1", 18743)
LEG_JOINTS = (
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch",
    "right_knee_pitch", "right_ankle_pitch", "right_ankle_roll",
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch",
    "left_knee_pitch", "left_ankle_pitch", "left_ankle_roll",
)
SERVO_IDS = tuple(range(2, 14))
RADIANS_PER_COUNT = 2.0 * np.pi / 4096.0


def hold_without_gravity(model, data, root_pose):
    """Hold the base at its initial pose; allow feet to leave the floor."""
    data.qpos[:7] = root_pose
    data.qvel[:6] = 0.0
    mujoco.mj_forward(model, data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gravity", action="store_true", help="Enable model gravity (default: off)")
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    configured_gravity = model.opt.gravity.copy()
    gravity_enabled = args.gravity
    model.opt.gravity[:] = configured_gravity if gravity_enabled else 0.0
    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id < 0:
        raise RuntimeError("RAINBOW.xml has no 'home' keyframe")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    root_pose = data.qpos[:7].copy()
    if not gravity_enabled:
        hold_without_gravity(model, data, root_pose)

    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in LEG_JOINTS]
    actuator_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_motor") for name in LEG_JOINTS]
    if any(jid < 0 for jid in joint_ids) or any(aid < 0 for aid in actuator_ids):
        raise RuntimeError("Could not resolve all Rainbow leg joints/actuators")
    qpos_addr = np.array([model.jnt_qposadr[jid] for jid in joint_ids])
    dof_addr = np.array([model.jnt_dofadr[jid] for jid in joint_ids])
    target = data.qpos[qpos_addr].copy()
    actual_positions = None
    target_lock = threading.Lock()
    stop = threading.Event()

    def receive_commands() -> None:
        nonlocal gravity_enabled
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(COMMAND_ADDR)
        sock.settimeout(0.25)
        while not stop.is_set():
            try:
                payload, _ = sock.recvfrom(2048)
            except socket.timeout:
                continue
            try:
                command = json.loads(payload.decode("utf-8"))
                if command.get("action") == "set_gravity":
                    with target_lock:
                        gravity_enabled = bool(command["enabled"])
                    print(f"Gravity: {'on' if gravity_enabled else 'off'}", flush=True)
                elif command.get("action") == "stand_zero":
                    with target_lock:
                        target[:] = model.key_qpos[key_id][qpos_addr]
                    print("GUI command: zero-position stand target loaded from home keyframe", flush=True)
                elif command.get("action") == "reset":
                    with target_lock:
                        target[:] = model.key_qpos[key_id][qpos_addr]
                    mujoco.mj_resetDataKeyframe(model, data, key_id)
                    print("GUI command: simulation reset to home keyframe", flush=True)
                elif command.get("action") == "actual_positions":
                    actual_positions = command
                    right = command.get("right_leg", [])
                    left = command.get("left_leg", [])
                    if len(right) == 6 and len(left) == 6:
                        raw = np.asarray(right + left, dtype=float)
                        zero_counts = np.asarray(command.get("zero_counts", [2048] * 12), dtype=float)
                        home = model.key_qpos[key_id][qpos_addr]
                        lower = model.jnt_range[joint_ids, 0]
                        upper = model.jnt_range[joint_ids, 1]
                        # 2026-11-29：实机测试确认全部舵机编码器正方向与仿真相反，统一反转角度增量。
                        mapped = np.clip(home - (raw - zero_counts) * RADIANS_PER_COUNT, lower, upper)
                        with target_lock:
                            target[:] = mapped
                    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as status_sock:
                        status_sock.sendto(payload, STATUS_ADDR)
                    print(
                        f"actual right_leg={command.get('right_leg')} "
                        f"left_leg={command.get('left_leg')} (mapped around provisional 2048 counts)", flush=True
                    )
            except Exception as exc:
                print(f"Command error: {exc}", flush=True)
        sock.close()

    receiver = threading.Thread(target=receive_commands, daemon=True)
    receiver.start()
    print("Loaded Rainbow model; actuator mapping:", flush=True)
    for sid, joint, actuator in zip(SERVO_IDS, LEG_JOINTS, actuator_ids):
        print(f"  ID{sid:02d} -> {joint} -> actuator {actuator}", flush=True)

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = [0.0, 0.0, 0.38]
            viewer.cam.distance = 1.15
            viewer.cam.elevation = -12
            viewer.cam.azimuth = 135
            kp, kd = 45.0, 2.5
            while viewer.is_running():
                with target_lock:
                    desired = target.copy()
                    use_gravity = gravity_enabled
                    model.opt.gravity[:] = configured_gravity if use_gravity else 0.0
                if not use_gravity:
                    hold_without_gravity(model, data, root_pose)
                position = data.qpos[qpos_addr]
                velocity = data.qvel[dof_addr]
                for i, actuator_id in enumerate(actuator_ids):
                    ctrl_range = model.actuator_ctrlrange[actuator_id]
                    torque = kp * (desired[i] - position[i]) - kd * velocity[i]
                    data.ctrl[actuator_id] = np.clip(torque, ctrl_range[0], ctrl_range[1])
                mujoco.mj_step(model, data)
                if not use_gravity:
                    hold_without_gravity(model, data, root_pose)
                draw_servo_labels(viewer, data, joint_ids, SERVO_IDS)
                viewer.sync()
                time.sleep(model.opt.timestep)
    finally:
        stop.set()
        receiver.join(timeout=0.5)


if __name__ == "__main__":
    main()
