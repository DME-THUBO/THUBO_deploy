#!/usr/bin/env python3
"""Read real STS positions and publish left/right lists to the simulation port."""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ftservo-wiki/sdk/FTServo_Python"))

from scservo_sdk import COMM_SUCCESS, PortHandler, sms_sts  # noqa: E402

RIGHT_IDS = tuple(range(2, 8))
LEFT_IDS = tuple(range(8, 14))
ALL_IDS = RIGHT_IDS + LEFT_IDS
POSITION_ADDR = 56
COMMAND_ADDR = ("127.0.0.1", 18742)
JOINT_LABELS = ("Hip yaw", "Hip roll", "Hip pitch", "Knee pitch", "Ankle pitch", "Ankle roll")


def show_positions(values: dict[int, int], zero_counts: list[int]) -> None:
    """Display a fixed snapshot of measured positions, with IDs at joint anchors."""
    import mujoco
    import mujoco.viewer
    import numpy as np
    from run_biped import MODEL_PATH, LEG_JOINTS, RADIANS_PER_COUNT
    from servo_labels import draw_servo_labels

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    joint_ids = [model.joint(name).id for name in LEG_JOINTS]
    addresses = model.jnt_qposadr[joint_ids]
    raw = np.array([values[sid] for sid in ALL_IDS])
    data.qpos[addresses] = np.clip(
        data.qpos[addresses] - (raw - zero_counts) * RADIANS_PER_COUNT,
        model.jnt_range[joint_ids, 0], model.jnt_range[joint_ids, 1],
    )
    mujoco.mj_forward(model, data)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0, 0, 0.38]
        viewer.cam.distance = 1.15
        viewer.cam.elevation = -12
        viewer.cam.azimuth = 180
        while viewer.is_running():
            draw_servo_labels(viewer, data, joint_ids, ALL_IDS)
            viewer.sync()
            time.sleep(0.02)


def read_positions(port_name: str, baudrate: int) -> dict[int, int]:
    port = PortHandler(port_name)
    if not port.openPort():
        raise RuntimeError(f"无法打开串口 {port_name}")
    try:
        if not port.setBaudRate(baudrate):
            raise RuntimeError(f"无法设置波特率 {baudrate}")
        sts = sms_sts(port)
        values: dict[int, int] = {}
        for sid in ALL_IDS:
            value, comm, error = sts.read2ByteTxRx(sid, POSITION_ADDR)
            if comm != COMM_SUCCESS:
                raise RuntimeError(f"ID{sid} 读取失败：{sts.getTxRxResult(comm)}")
            if error:
                raise RuntimeError(f"ID{sid} 舵机错误：{sts.getRxPacketError(error)}")
            values[sid] = int(value)
        return values
    finally:
        port.closePort()


def calibrate_hardware(port_name: str, baudrate: int, confirmed: bool) -> dict[int, int]:
    if not confirmed:
        raise RuntimeError("硬件校准未确认；需要显式 --confirm-hardware-calibration")
    port = PortHandler(port_name)
    if not port.openPort():
        raise RuntimeError(f"无法打开串口 {port_name}")
    try:
        if not port.setBaudRate(baudrate):
            raise RuntimeError(f"无法设置波特率 {baudrate}")
        sts = sms_sts(port)
        before: dict[int, int] = {}
        for sid in ALL_IDS:
            value, comm, error = sts.read2ByteTxRx(sid, POSITION_ADDR)
            if comm != COMM_SUCCESS or error:
                detail = sts.getTxRxResult(comm) if comm != COMM_SUCCESS else sts.getRxPacketError(error)
                raise RuntimeError(f"ID{sid} 校准前读取失败：{detail}")
            before[sid] = int(value)
        for sid in ALL_IDS:
            comm, error = sts.write1ByteTxRx(sid, 40, 128)
            if comm != COMM_SUCCESS or error:
                detail = sts.getTxRxResult(comm) if comm != COMM_SUCCESS else sts.getRxPacketError(error)
                raise RuntimeError(f"ID{sid} 写入硬件校准命令失败：{detail}")
        time.sleep(0.3)
        after: dict[int, int] = {}
        for sid in ALL_IDS:
            value, comm, error = sts.read2ByteTxRx(sid, POSITION_ADDR)
            if comm != COMM_SUCCESS or error:
                detail = sts.getTxRxResult(comm) if comm != COMM_SUCCESS else sts.getRxPacketError(error)
                raise RuntimeError(f"ID{sid} 校准后读取失败：{detail}")
            after[sid] = int(value)
        return after
    finally:
        port.closePort()


def enable_standing(port_name: str, baudrate: int) -> dict[int, int]:
    """Latch measured positions before enabling torque, without changing zero points."""
    port = PortHandler(port_name)
    if not port.openPort():
        raise RuntimeError(f"无法打开串口 {port_name}")
    try:
        if not port.setBaudRate(baudrate):
            raise RuntimeError(f"无法设置波特率 {baudrate}")
        sts = sms_sts(port)

        def checked(result: tuple, sid: int, operation: str) -> None:
            comm, error = result
            if comm != COMM_SUCCESS or error:
                detail = sts.getTxRxResult(comm) if comm != COMM_SUCCESS else sts.getRxPacketError(error)
                raise RuntimeError(f"ID{sid} {operation}失败：{detail}；部分舵机可能已保持使能，请检查真机")

        values: dict[int, int] = {}
        for sid in ALL_IDS:
            mode, comm, error = sts.read1ByteTxRx(sid, 33)
            checked((comm, error), sid, "读取工作模式")
            if mode != 0:
                raise RuntimeError(f"ID{sid} 不是位置模式（mode={mode}），已取消站立使能")
        for sid in ALL_IDS:
            value, comm, error = sts.read2ByteTxRx(sid, POSITION_ADDR)
            checked((comm, error), sid, "读取当前位置")
            values[sid] = int(value)
        # Prepare every target before enabling any previously disabled servo.
        for sid in ALL_IDS:
            checked(sts.write2ByteTxRx(sid, 42, values[sid]), sid, "写入当前位置目标")
        for sid in ALL_IDS:
            checked(sts.write1ByteTxRx(sid, 40, 1), sid, "开启扭矩")
        return values
    finally:
        port.closePort()


def disable_standing(port_name: str, baudrate: int) -> None:
    """Disable torque on all leg servos."""
    port = PortHandler(port_name)
    if not port.openPort():
        raise RuntimeError(f"无法打开串口 {port_name}")
    try:
        if not port.setBaudRate(baudrate):
            raise RuntimeError(f"无法设置波特率 {baudrate}")
        sts = sms_sts(port)
        for sid in ALL_IDS:
            comm, error = sts.write1ByteTxRx(sid, 40, 0)
            if comm != COMM_SUCCESS or error:
                detail = sts.getTxRxResult(comm) if comm != COMM_SUCCESS else sts.getRxPacketError(error)
                raise RuntimeError(f"ID{sid} 关闭扭矩失败：{detail}；部分舵机可能仍处于使能状态，请检查真机")
    finally:
        port.closePort()


def publish(values: dict[int, int], zero_counts: list[int]) -> None:
    right = [values[sid] for sid in RIGHT_IDS]
    left = [values[sid] for sid in LEFT_IDS]
    payload = {
        "action": "actual_positions",
        "right_leg": right,
        "left_leg": left,
        "right_ids": list(RIGHT_IDS),
        "left_ids": list(LEFT_IDS),
        "unit": "raw_encoder_counts",
        "zero_counts": zero_counts,
        "timestamp": time.time(),
    }
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.sendto(json.dumps(payload).encode("utf-8"), COMMAND_ADDR)
    print(f"right_leg={right}")
    print(f"left_leg={left}")


def main() -> int:
    parser = argparse.ArgumentParser(description="只读读取 12 个 STS 舵机当前位置")
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--baudrate", type=int, default=1_000_000)
    parser.add_argument("--no-viewer", action="store_true", help="仅向已有仿真发布读数，不打开独立 GUI")
    parser.add_argument("--interval", type=float, default=0.0, help="持续读取间隔；0 代表只读取一次")
    parser.add_argument("--zero-count", type=int, default=2048,
                        help="仿真临时映射中心；正式对齐应替换为逐关节实测标定")
    parser.add_argument("--as-zero", action="store_true",
                        help="把本次读取的 12 个当前位置作为软件零位，不写舵机")
    parser.add_argument("--hardware-calibrate", action="store_true",
                        help="对 ID2-13 写入扭矩寄存器40=128，将当前机械位置校准为2048")
    parser.add_argument("--confirm-hardware-calibration", action="store_true",
                        help="确认机械已卸载/固定且接受改变所有舵机编码器零点")
    parser.add_argument("--enable-standing", action="store_true",
                        help="将 ID2-13 的当前位置写为目标后开启扭矩，保持当前位姿")
    parser.add_argument("--disable-standing", action="store_true",
                        help="关闭 ID2-13 的扭矩")
    args = parser.parse_args()
    if args.enable_standing or args.disable_standing:
        if args.enable_standing and args.disable_standing:
            parser.error("站立使能不能同时开启和关闭")
        if args.hardware_calibrate or args.as_zero or args.interval:
            parser.error("站立使能不能与校准、设置零位或持续读取同时使用")
        if args.disable_standing:
            disable_standing(args.port, args.baudrate)
            print("站立使能已关闭：ID2-13 扭矩关闭。", flush=True)
            return 0
        values = enable_standing(args.port, args.baudrate)
        publish(values, [args.zero_count] * len(ALL_IDS))
        print("站立使能完成：ID2-13 已开启扭矩，保持读取时的位姿。", flush=True)
        return 0
    if args.interval and not args.no_viewer:
        parser.error("持续读取请使用 --no-viewer，并在 run_biped.py 中查看带 ID 的实时姿态")
    if args.interval < 0:
        parser.error("--interval 不能为负数")
    if not 0 <= args.zero_count <= 4095:
        parser.error("--zero-count 必须处于 0..4095")
    if args.hardware_calibrate:
        if args.interval:
            parser.error("硬件校准不能与持续读取同时使用")
        values = calibrate_hardware(args.port, args.baudrate, args.confirm_hardware_calibration)
        publish(values, list(values.values()))
        print("硬件中点校准完成；请确认所有当前位置回读为 2048。")
        if not args.no_viewer:
            show_positions(values, list(values.values()))
        return 0
    while True:
        positions = read_positions(args.port, args.baudrate)
        zero_counts = list(positions.values()) if args.as_zero else [args.zero_count] * 12
        publish(positions, zero_counts)
        if args.interval == 0:
            if not args.no_viewer:
                show_positions(positions, zero_counts)
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
