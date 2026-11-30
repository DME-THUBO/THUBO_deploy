#!/usr/bin/env python3
"""双腿 STS3250 位置控制：零位阻尼站立、目标姿态、回零、释放与状态扫描。

设计边界
--------
* 左腿 ID 8-13，右腿 ID 2-7，每条腿 6 个关节；ID 顺序必须与机械装配一致。
* “零位”不是写 EEPROM 零点，也不是把当前位置当成零点；它是 calibration
  文件里记录的、已经由人工在承重/支撑条件下验证过的编码器计数。
* 上电/恢复时先把目标位置同步写成当前零位，再使能位置闭环。这样舵机
  不会因为 Goal Position 仍停留在上次的目标而突然甩腿。
* 阻尼（扭矩开关写 2）只用于受控的被动柔顺，不能支撑机器人站立。
  站立必须写 Torque Enable=1，持续以位置环保持 zero_pose。
* 本程序没有 IMU、足底力传感器或连杆动力学模型，因此不能证明机器人
  处于平衡状态；成功只代表总线指令完成、回读位置在容差内。
* 默认绝不写 EEPROM。只有显式 --calibrate-current 才会把当前位置设为
  编码器中点（寄存器的 128 校准命令），且要求先卸掉机构载荷。

官方 SDK / 寄存器依据
--------------------
* Python 包：ftservo-python-sdk，导入名 scservo_sdk；仓库里的
  sdk/scservo_sdk、sdk/sms_sts 即为同一份官方源码。[citation:2][citation:6]
* STS 系列使用 SMS_STS 协议类，12-bit 位置 0-4095，默认 1Mbps。
* 40 扭矩开关：0 关闭，1 打开，2 阻尼输出，128 当前位置校准为 2048。
* 42/43 目标位置（0.087 deg/step），56/57 当前位置，62 电压，63 温度。
* 33 运行模式：0 位置伺服，1 恒速，2 PWM，3 步进。[citation:3][citation:16]

典型流程
--------
    python robot_legs.py scan --port /dev/ttyUSB0
    python robot_legs.py check --port /dev/ttyUSB0
    python robot_legs.py stand --port /dev/ttyUSB0          # 位置保持零位
    python robot_legs.py damp --port /dev/ttyUSB0           # 断电式柔顺，非站立
    python robot_legs.py move knee_bend --side both --port /dev/ttyUSB0
    python robot_legs.py release --port /dev/ttyUSB0
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

try:
    from scservo_sdk import PortHandler, GroupSyncRead, GroupSyncWrite, sms_sts, COMM_SUCCESS
except ImportError as exc:  # pragma: no cover - 依赖缺失时给出可操作的提示
    raise SystemExit(
        "找不到 scservo_sdk。请先安装官方包：\n"
        "    python -m pip install ftservo-python-sdk\n"
        "或者使用仓库内的 sdk 目录：\n"
        "    export PYTHONPATH=/path/to/ftservo-wiki/sdk:$PYTHONPATH"
    ) from exc


ROOT = Path(__file__).resolve().parent
DEFAULT_CALIBRATION = ROOT / "legs_calibration.json"
DEFAULT_LOG_DIR = ROOT / "leg_logs"

# ── 寄存器地址（SMS/STS 内存表）──────────────────────────────────────────
ADDR_MODE = 33
ADDR_ACCELERATION = 41
ADDR_GOAL_POSITION = 42
ADDR_GOAL_SPEED = 46
ADDR_TORQUE_ENABLE = 40
ADDR_PRESENT_POSITION = 56
ADDR_PRESENT_SPEED = 58
ADDR_PRESENT_LOAD = 60
ADDR_PRESENT_VOLTAGE = 62
ADDR_PRESENT_TEMPERATURE = 63
ADDR_MOVING = 66

LEN_POSITION = 2
LEN_SPEED = 2
LEN_1 = 1
TORQUE_OFF, TORQUE_ON, TORQUE_DAMP, TORQUE_CALIBRATE = 0, 1, 2, 128
POSITION_MODE = 0
STEPS_PER_REV = 4096
DEG_PER_STEP = 360.0 / STEPS_PER_REV

# 每条腿 6 个关节，索引 0..5 是代码内部的统一顺序。
# 名字只是占位符：请按实际机械结构修改，不要靠猜。
JOINT_NAMES: Tuple[str, ...] = (
    "hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll",
)
LEFT_IDS: Tuple[int, ...] = (8, 9, 10, 11, 12, 13)
RIGHT_IDS: Tuple[int, ...] = (2, 3, 4, 5, 6, 7)
ALL_IDS: Tuple[int, ...] = (*RIGHT_IDS, *LEFT_IDS)


class SafetyError(RuntimeError):
    """任何不满足安全前置条件的情况都直接中止，不做“尽力而为”的补偿动作。"""


@dataclass(frozen=True)
class BusConfig:
    port: str = "/dev/ttyUSB0"
    baudrate: int = 1_000_000
    read_timeout_ms: int = 1000
    moving_threshold: int = 8
    temperature_limit_c: float = 60.0
    voltage_min_v: float = 6.0
    voltage_max_v: float = 12.6
    position_tolerance_steps: int = 12
    settle_timeout_s: float = 5.0
    speed: int = 600
    acceleration: int = 40

    def validate(self) -> "BusConfig":
        if not 0 <= self.speed <= 32767:
            raise SafetyError("speed 必须在 0..32767；0 代表不限速，站立时不建议使用")
        if not 0 <= self.acceleration <= 254:
            raise SafetyError("acceleration 必须在 0..254")
        if self.voltage_min_v >= self.voltage_max_v:
            raise SafetyError("电压下限必须小于上限")
        if self.position_tolerance_steps < 0:
            raise SafetyError("位置容差不能为负")
        return self


@dataclass(frozen=True)
class Pose:
    """关节目标：绝对编码器计数，允许叠加相对腿零位的偏移。"""
    absolute: Mapping[int, int] = field(default_factory=dict)
    relative: Mapping[int, int] = field(default_factory=dict)

    def resolve(self, zero: Mapping[int, int]) -> Dict[int, int]:
        target = {sid: int(zero[sid]) for sid in zero}
        target.update({int(sid): int(v) & 0xFFFF for sid, v in self.absolute.items()})
        for sid, delta in self.relative.items():
            sid = int(sid)
            target[sid] = (target[sid] + int(delta)) & 0xFFFF
        out: Dict[int, int] = {}
        for sid, value in target.items():
            if not 0 <= value <= 4095:
                raise SafetyError(f"ID{sid} 目标位置 {value} 超出 0..4095")
            out[sid] = value
        return out


@dataclass(frozen=True)
class Action:
    name: str
    pose: Pose
    hold_s: float = 0.0
    return_to_zero: bool = True
    description: str = ""


def deg_to_steps(deg: float) -> int:
    return int(round(deg / DEG_PER_STEP))


def steps_to_deg(steps: int) -> float:
    return steps * DEG_PER_STEP


def wrap_signed_deg(new_steps: int, old_steps: int) -> float:
    """按最短方向计算位移，避免 0/4095 边界处误判为整圈转动。"""
    delta = (int(new_steps) - int(old_steps) + 2048) % 4096 - 2048
    return delta * DEG_PER_STEP


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_calibration(path: Path) -> Tuple[Dict[int, int], Dict]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise SafetyError("标定文件必须是 JSON 对象")

    zero_raw = raw.get("zero_counts", raw.get("reference_counts"))
    if not isinstance(zero_raw, dict):
        raise SafetyError('标定文件缺少 "zero_counts"')

    zero: Dict[int, int] = {}
    for sid in ALL_IDS:
        if str(sid) not in zero_raw and sid not in zero_raw:
            raise SafetyError(f"标定文件缺少 ID{sid} 的零位")
        value = zero_raw.get(str(sid), zero_raw.get(sid))
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 4095:
            raise SafetyError(f"ID{sid} 零位必须是 0..4095 的整数，当前值：{value!r}")
        zero[sid] = value

    if raw.get("support_required") is False:
        raise SafetyError("标定记录声明该零位不需要支撑；双腿站立标定必须在机构受支撑时完成")
    if raw.get("autonomous_balance_verified") is True:
        # 这不是错误，但必须让人知道该字段不能由脚本自行宣称。
        print("警告：标定文件声称已验证自主平衡；本程序不会继承该结论。", file=sys.stderr)
    return zero, raw


def save_json(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)


# ── 动作库 ────────────────────────────────────────────────────────────────
# 这里默认全部是“相对已验证零位的偏移”。角度符号含义必须由实际安装方向确定；
# 没有完成方向标定前，只允许运行 zero_hold，不要假设正角度就是屈膝。
def build_actions(max_knee_deg: float, max_ankle_deg: float) -> Dict[str, Action]:
    knee = deg_to_steps(max(0.0, min(max_knee_deg, 30.0)))
    ankle = deg_to_steps(max(0.0, min(max_ankle_deg, 20.0)))

    def rel(offsets: Mapping[int, int]) -> Pose:
        return Pose(relative={JOINT_NAMES.index(name) + base: value for (name, base), value in offsets.items()})

    return {
        "zero_hold": Action("zero_hold", Pose(), hold_s=0.0, return_to_zero=False,
                            description="只保持已验证零位，不产生关节偏移"),
        "knee_small": Action("knee_small", rel({("knee", 0): knee}), hold_s=3.0,
                             description="双侧膝关节小角度偏移后回到零位"),
        "ankle_small": Action("ankle_small", rel({("ankle_pitch", 0): ankle}), hold_s=3.0,
                              description="双侧踝关节小角度偏移后回到零位"),
        "left_knee_small": Action("left_knee_small", rel({("knee", 8): knee}), hold_s=3.0,
                                  description="仅左腿膝关节小角度偏移；另一条腿保持零位"),
        "right_knee_small": Action("right_knee_small", rel({("knee", 2): knee}), hold_s=3.0,
                                   description="仅右腿膝关节小角度偏移；另一条腿保持零位"),
    }


# ── 总线封装 ──────────────────────────────────────────────────────────────
class LegBus:
    def __init__(self, config: BusConfig):
        self.config = config.validate()
        self.port = PortHandler(self.config.port)
        self.sts = sms_sts(self.port)
        self._sync_readers: Dict[Tuple[int, int], GroupSyncRead] = {}
        self._sync_writers: Dict[Tuple[int, int], GroupSyncWrite] = {}
        self._open = False

    def __enter__(self) -> "LegBus":
        if not self.port.openPort():
            raise SafetyError(f"无法打开串口 {self.config.port}")
        self._open = True
        try:
            if not self.port.setBaudRate(self.config.baudrate):
                raise SafetyError(f"无法设置波特率 {self.config.baudrate}")
            if not hasattr(self.port, "setTimeout"):
                raise SafetyError("当前 PortHandler 不支持 setTimeout；请更新官方 SDK")
            self.port.setTimeout(self.config.read_timeout_ms)
        except Exception:
            self.close()
            raise
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        for reader in self._sync_readers.values():
            reader.clearParam()
        for writer in self._sync_writers.values():
            writer.clearParam()
        self._sync_readers.clear()
        self._sync_writers.clear()
        if self._open:
            self.port.closePort()
            self._open = False

    # -- 底层结果检查 ---------------------------------------------------
    def _check(self, comm_result: int, error: int, what: str, sid: int | None = None) -> None:
        target = f" ID{sid}" if sid is not None else ""
        if comm_result != COMM_SUCCESS:
            detail = self.sts.getTxRxResult(comm_result)
            raise SafetyError(f"{what}{target} 通信失败：{detail}")
        if error:
            detail = self.sts.getRxPacketError(error)
            raise SafetyError(f"{what}{target} 舵机返回错误：{detail}")

    # -- 单播读写 --------------------------------------------------------
    def ping(self, sid: int) -> int:
        model, comm, error = self.sts.ping(sid)
        self._check(comm, error, "Ping", sid)
        return int(model)

    def read_1(self, sid: int, addr: int) -> int:
        value, comm, error = self.sts.read1ByteTxRx(sid, addr)
        self._check(comm, error, f"读寄存器 {addr}", sid)
        return int(value)

    def read_2(self, sid: int, addr: int) -> int:
        value, comm, error = self.sts.read2ByteTxRx(sid, addr)
        self._check(comm, error, f"读寄存器 {addr}", sid)
        return int(value)

    def write_1(self, sid: int, addr: int, value: int) -> None:
        comm, error = self.sts.write1ByteTxRx(sid, addr, int(value) & 0xFF)
        self._check(comm, error, f"写寄存器 {addr}={value}", sid)

    def write_2(self, sid: int, addr: int, value: int) -> None:
        v = int(value)
        if not 0 <= v <= 0xFFFF:
            raise SafetyError(f"ID{sid} 写 2 字节值越界：{v}")
        comm, error = self.sts.write2ByteTxRx(sid, addr, v)
        self._check(comm, error, f"写寄存器 {addr}={v}", sid)

    # -- 同步读写 --------------------------------------------------------
    def _reader(self, addr: int, length: int) -> GroupSyncRead:
        key = (addr, length)
        if key not in self._sync_readers:
            reader = GroupSyncRead(self.port, self.sts, addr, length)
            if not hasattr(reader, "isAvailable"):
                raise SafetyError("当前 GroupSyncRead 缺少 isAvailable；请更新官方 SDK")
            self._sync_readers[key] = reader
        return self._sync_readers[key]

    def _writer(self, addr: int, length: int) -> GroupSyncWrite:
        key = (addr, length)
        if key not in self._sync_writers:
            self._sync_writers[key] = GroupSyncWrite(self.port, self.sts, addr, length)
        return self._sync_writers[key]

    @staticmethod
    def _pack(value: int, length: int) -> List[int]:
        v = int(value)
        size = 2 if length == LEN_POSITION or length == LEN_SPEED else 1
        return [(v >> (8 * i)) & 0xFF for i in range(size)]

    def sync_read(self, ids: Sequence[int], addr: int, length: int) -> Dict[int, int]:
        reader = self._reader(addr, length)
        reader.clearParam()
        for sid in ids:
            if not reader.addParam(int(sid)):
                raise SafetyError(f"GroupSyncRead 添加 ID{sid} 失败")

        comm = reader.txRxPacket()
        if comm != COMM_SUCCESS:
            reader.clearParam()
            raise SafetyError(f"GroupSyncRead({addr}) 通信失败：{self.sts.getTxRxResult(comm)}")

        result: Dict[int, int] = {}
        missing: List[int] = []
        for sid in ids:
            if reader.isAvailable(int(sid), addr, length):
                result[int(sid)] = int(reader.getData(int(sid), addr, length))
            else:
                missing.append(int(sid))
        reader.clearParam()
        if missing:
            raise SafetyError(f"GroupSyncRead({addr}) 未收到 ID{missing} 的数据")
        return result

    def sync_write(self, values: Mapping[int, int], addr: int, length: int) -> None:
        if not values:
            return
        writer = self._writer(addr, length)
        writer.clearParam()
        try:
            for sid, value in values.items():
                if not writer.addParam(int(sid), self._pack(value, length)):
                    raise SafetyError(f"GroupSyncWrite 添加 ID{sid} 失败")
            comm = writer.txPacket()
            if comm != COMM_SUCCESS:
                raise SafetyError(f"GroupSyncWrite({addr}) 通信失败：{self.sts.getTxRxResult(comm)}")
        finally:
            writer.clearParam()

    # -- 高层操作 --------------------------------------------------------
    def scan(self, ids: Iterable[int] = ALL_IDS) -> Dict[int, int]:
        found: Dict[int, int] = {}
        for sid in ids:
            try:
                found[int(sid)] = self.ping(int(sid))
            except SafetyError:
                continue
        return found

    def read_state(self, ids: Sequence[int] = ALL_IDS) -> Dict[int, Dict[str, int]]:
        pos = self.sync_read(ids, ADDR_PRESENT_POSITION, LEN_POSITION)
        speed = self.sync_read(ids, ADDR_PRESENT_SPEED, LEN_SPEED)
        load = self.sync_read(ids, ADDR_PRESENT_LOAD, LEN_SPEED)
        temp = self.sync_read(ids, ADDR_PRESENT_TEMPERATURE, LEN_1)
        volt = self.sync_read(ids, ADDR_PRESENT_VOLTAGE, LEN_1)
        mode = self.sync_read(ids, ADDR_MODE, LEN_1)
        torque = self.sync_read(ids, ADDR_TORQUE_ENABLE, LEN_1)
        moving = self.sync_read(ids, ADDR_MOVING, LEN_1)
        state: Dict[int, Dict[str, int]] = {}
        for sid in ids:
            state[int(sid)] = dict(
                position=pos[sid], speed=speed[sid], load=load[sid],
                temperature_c=temp[sid], voltage_raw=volt[sid], mode=mode[sid],
                torque=torque[sid], moving=moving[sid],
            )
        return state

    def verify_live_state(self, state: Mapping[int, Mapping[str, int]], ids: Sequence[int]) -> None:
        cfg = self.config
        problems: List[str] = []
        for sid in ids:
            s = state[int(sid)]
            if s["torque"] not in (TORQUE_OFF, TORQUE_ON, TORQUE_DAMP):
                problems.append(f"ID{sid} 扭矩寄存器异常值 {s['torque']}")
            if s["mode"] != POSITION_MODE:
                problems.append(f"ID{sid} 模式={s['mode']}，不是位置模式")
            if s["temperature_c"] >= cfg.temperature_limit_c:
                problems.append(f"ID{sid} 温度 {s['temperature_c']}°C 超限")
            v = s["voltage_raw"] / 10.0
            if not cfg.voltage_min_v <= v <= cfg.voltage_max_v:
                problems.append(f"ID{sid} 电压 {v:.1f}V 超出 {cfg.voltage_min_v}~{cfg.voltage_max_v}V")
        if problems:
            raise SafetyError("；".join(problems))

    def set_torque(self, ids: Sequence[int], value: int) -> None:
        if value not in (TORQUE_OFF, TORQUE_ON, TORQUE_DAMP):
            raise SafetyError(f"非法扭矩寄存器值：{value}")
        self.sync_write({int(sid): value for sid in ids}, ADDR_TORQUE_ENABLE, LEN_1)

    def prime_targets(self, ids: Sequence[int], positions: Mapping[int, int]) -> None:
        """先让目标位置等于当前已验证零位，再打开扭矩。"""
        self.sync_write({int(sid): int(positions[int(sid)]) for sid in ids}, ADDR_GOAL_POSITION, LEN_POSITION)

    def configure_motion(self, ids: Sequence[int]) -> None:
        self.sync_write({int(sid): self.config.speed for sid in ids}, ADDR_GOAL_SPEED, LEN_SPEED)
        self.sync_write({int(sid): self.config.acceleration for sid in ids}, ADDR_ACCELERATION, LEN_1)

    def command_positions(self, positions: Mapping[int, int]) -> None:
        if not positions:
            return
        self.sync_write({int(sid): int(v) for sid, v in positions.items()}, ADDR_GOAL_POSITION, LEN_POSITION)

    def wait_until_settled(self, ids: Sequence[int], targets: Mapping[int, int]) -> Dict[int, Dict[str, int]]:
        deadline = time.monotonic() + self.config.settle_timeout_s
        last: Dict[int, Dict[str, int]] = {}
        while True:
            state = self.read_state(ids)
            self.verify_live_state(state, ids)
            last = state
            done = True
            for sid in ids:
                err = abs(wrap_signed_deg(state[sid]["position"], targets[sid]))
                if err > self.config.position_tolerance_steps * DEG_PER_STEP or state[sid]["moving"]:
                    done = False
                    break
            if done:
                return state
            if time.monotonic() >= deadline:
                detail = ", ".join(
                    f"ID{sid} 目标{targets[sid]}/当前{last[sid]['position']}/moving={last[sid]['moving']}"
                    for sid in ids
                )
                raise SafetyError(f"到位等待超时（{self.config.settle_timeout_s}s）：{detail}")
            time.sleep(0.02)


def side_ids(side: str) -> Tuple[int, ...]:
    side = side.lower()
    if side == "left":
        return LEFT_IDS
    if side == "right":
        return RIGHT_IDS
    if side == "both":
        return ALL_IDS
    raise SafetyError('--side 只能是 left、right 或 both')


def format_state(state: Mapping[int, Mapping[str, int]], zero: Mapping[int, int]) -> str:
    lines = ["ID   关节             位置   相对零位(°)   速度   负载  温度  电压  模式 扭矩 moving"]
    for sid in sorted(state):
        s = state[sid]
        name = JOINT_NAMES[sid % 6] if sid in ALL_IDS else "?"
        side = "L" if sid in LEFT_IDS else ("R" if sid in RIGHT_IDS else "?")
        rel = wrap_signed_deg(s["position"], zero.get(sid, s["position"]))
        lines.append(
            f"{sid:<4} {side}-{name:<14} {s['position']:>5} {rel:>13.2f} {s['speed']:>7} "
            f"{s['load']:>6} {s['temperature_c']:>4}°C {s['voltage_raw'] / 10:>5.1f}V "
            f"{s['mode']:>4} {s['torque']:>4} {s['moving']:>6}"
        )
    return "\n".join(lines)


def require_hardware_confirmation(args: argparse.Namespace, message: str) -> None:
    if not args.yes:
        raise SafetyError(f"{message}；确认机构已固定支撑、脚部离地/有支撑、周边无干涉后，追加 --yes")
    if not args.arm:
        raise SafetyError("此操作会写舵机；必须显式追加 --arm")
    if args.production and not args.i_accept_standing_risk:
        raise SafetyError("生产站立模式还需追加 --i-accept-standing-risk")


def settle_after_power(bus: LegBus, ids: Sequence[int], zero: Mapping[int, int]) -> Dict[int, Dict[str, int]]:
    state = bus.read_state(ids)
    bus.verify_live_state(state, ids)
    moved = [sid for sid in ids if abs(wrap_signed_deg(state[sid]["position"], zero[sid])) > 3.0]
    if moved:
        detail = ", ".join(f"ID{sid} 偏离 {wrap_signed_deg(state[sid]['position'], zero[sid]):.1f}°" for sid in moved)
        raise SafetyError(f"当前位置不是已标定零位，拒绝通电锁位：{detail}")
    if any(state[sid]["moving"] for sid in ids):
        raise SafetyError("存在 moving 标志，拒绝通电锁位")
    return state


def stand(bus: LegBus, ids: Sequence[int], zero: Mapping[int, int], args: argparse.Namespace) -> Dict:
    require_hardware_confirmation(args, "站立需要把选中的舵机切换到位置保持（扭矩开）")
    before = settle_after_power(bus, ids, zero)
    bus.prime_targets(ids, zero)
    bus.configure_motion(ids)
    bus.set_torque(ids, TORQUE_ON)
    time.sleep(0.05)
    after = bus.read_state(ids)
    bus.verify_live_state(after, ids)
    engaged = [sid for sid in ids if after[sid]["torque"] != TORQUE_ON]
    if engaged:
        raise SafetyError(f"扭矩使能回读失败：ID{engaged}")
    return dict(mode="position_hold_zero", ids=list(ids), before=before, after=after,
                note="位置环已保持标定零位；这不是自主平衡证明")


def damp(bus: LegBus, ids: Sequence[int], zero: Mapping[int, int], args: argparse.Namespace) -> Dict:
    require_hardware_confirmation(args, "阻尼模式会改变保持力矩")
    before = bus.read_state(ids)
    bus.verify_live_state(before, ids)
    busy = [sid for sid in ids if before[sid]["moving"]]
    if busy:
        raise SafetyError(f"仍有舵机 moving={busy}，先等动作结束或断电处理")
    bus.prime_targets(ids, zero)
    bus.set_torque(ids, TORQUE_DAMP)
    time.sleep(0.05)
    after = bus.read_state(ids)
    return dict(mode="damping", ids=list(ids), before=before, after=after,
                note="阻尼不等于断电；机构仍需机械支撑，程序退出后不会自动改变状态")


def release(bus: LegBus, ids: Sequence[int], args: argparse.Namespace) -> Dict:
    require_hardware_confirmation(args, "释放会关闭扭矩，受重力影响的关节可能立刻下落")
    before = bus.read_state(ids)
    bus.set_torque(ids, TORQUE_OFF)
    time.sleep(0.05)
    after = bus.read_state(ids)
    still_on = [sid for sid in ids if after[sid]["torque"] != TORQUE_OFF]
    if still_on:
        raise SafetyError(f"扭矩关闭回读失败：ID{still_on}")
    return dict(mode="released", ids=list(ids), before=before, after=after)


def run_action(bus: LegBus, action: Action, ids: Sequence[int], zero: Mapping[int, int],
               args: argparse.Namespace) -> Dict:
    require_hardware_confirmation(args, f"动作 {action.name} 会产生关节运动")
    if action.hold_s < 0 or action.hold_s > 30:
        raise SafetyError("hold 时间必须处于 0..30s")

    # 1) 先在零位建立位置保持。
    stand(bus, ids, zero, args)

    active = sorted(set(ids) & set(action.pose.absolute) | set(ids) & set(action.pose.relative))
    if not active:
        return dict(action=action.name, mode="zero_hold", ids=list(ids), note="没有产生关节偏移")

    # 2) 所有选中关节在同一同步包里出发；未参与动作的关节继续锁定零位。
    start = bus.read_state(ids)
    bus.verify_live_state(start, ids)
    payload = {sid: int(zero[sid]) for sid in ids}
    payload.update(action.pose.resolve(zero))
    for sid in ids:
        if sid not in payload:
            raise SafetyError(f"ID{sid} 缺少目标位置")

    t0 = time.monotonic()
    bus.command_positions(payload)
    reached = bus.wait_until_settled(ids, payload)
    hold_started = time.monotonic()
    if action.hold_s:
        time.sleep(action.hold_s)
    hold_ended = time.monotonic()

    if action.return_to_zero:
        final_target = {sid: int(zero[sid]) for sid in ids}
        bus.command_positions(final_target)
        reached = bus.wait_until_settled(ids, final_target)
    else:
        final_target = payload

    final = bus.read_state(ids)
    bus.verify_live_state(final, ids)
    worst = max(abs(wrap_signed_deg(final[sid]["position"], final_target[sid])) for sid in ids)
    if worst > self_tolerance_deg(bus):
        raise SafetyError(f"最终位置偏差 {worst:.2f}° 超容差")
    if any(final[sid]["torque"] != TORQUE_ON for sid in ids):
        raise SafetyError("动作结束时存在未保持位置闭环的关节")

    return dict(
        action=action.name, description=action.description, ids=list(ids),
        targets=payload, return_to_zero=action.return_to_zero,
        start=start, reached=reached, final=final,
        move_s=hold_started - t0, hold_s=hold_ended - hold_started,
        final_target=final_target, max_final_error_deg=worst,
        autonomous_balance_verified=False,
    )


def self_tolerance_deg(bus: LegBus) -> float:
    return bus.config.position_tolerance_steps * DEG_PER_STEP


def calibrate_current(bus: LegBus, ids: Sequence[int], zero: Mapping[int, int], args: argparse.Namespace) -> Dict:
    """把当前位置写成编码器 2048（STS 校准命令，扭矩寄存器写 128）。

    这会改变舵机的零点解释，属于不可逆的硬件配置。它不修改 ID、波特率、
    角度限位，也不写 EEPROM 锁；但仍必须让机构完全无载、可自由转动。
    """
    if not args.arm or not args.yes or not args.calibrate_current:
        raise SafetyError("缺少 --arm --yes --calibrate-current")
    if args.production:
        raise SafetyError("生产模式禁止使用自动校准；请用官方调试工具逐台确认")

    before = bus.read_state(ids)
    moved = [sid for sid in ids if abs(wrap_signed_deg(before[sid]["position"], zero[sid])) > 3.0]
    if moved:
        raise SafetyError(f"当前位置偏离标定零位 ID{moved}；先回到机械零位，不要在这里重写编码器零位")
    bus.set_torque(ids, TORQUE_OFF)
    time.sleep(0.1)
    bus.set_torque(ids, TORQUE_CALIBRATE)
    time.sleep(0.3)
    after = bus.read_state(ids)
    new_zero = {sid: 2048 for sid in ids}
    return dict(mode="encoder_center_calibrated", ids=list(ids), before=before, after=after,
                new_zero_counts=new_zero,
                warning="旧 legs_calibration.json 已失效；必须重新测量并人工确认机械零位")


def cmd_scan(bus: LegBus, _zero: Mapping[int, int], _args: argparse.Namespace) -> Dict:
    found = bus.scan(range(1, 254))
    missing = [sid for sid in ALL_IDS if sid not in found]
    unexpected = [sid for sid in found if sid not in ALL_IDS]
    return dict(found={sid: model for sid, model in sorted(found.items())},
                missing_expected=missing, unexpected=unexpected,
                note="未发现舵机不代表不存在；检查供电、总线方向、波特率和接线")


def cmd_check(bus: LegBus, zero: Mapping[int, int], _args: argparse.Namespace) -> Dict:
    state = bus.read_state(ALL_IDS)
    bus.verify_live_state(state, ALL_IDS)
    parts: List[str] = []
    for sid in ALL_IDS:
        rel = wrap_signed_deg(state[sid]["position"], zero[sid])
        flag = "OK" if abs(rel) <= bus.config.position_tolerance_steps * DEG_PER_STEP else "偏离"
        parts.append(f"ID{sid} {flag} {rel:+.2f}° torque={state[sid]['torque']}")
    return dict(state=state, summary=parts)


def cmd_stand(bus: LegBus, zero: Mapping[int, int], args: argparse.Namespace) -> Dict:
    return stand(bus, side_ids(args.side), zero, args)


def cmd_damp(bus: LegBus, zero: Mapping[int, int], args: argparse.Namespace) -> Dict:
    return damp(bus, side_ids(args.side), zero, args)


def cmd_release(bus: LegBus, zero: Mapping[int, int], args: argparse.Namespace) -> Dict:
    return release(bus, side_ids(args.side), args)


def cmd_move(bus: LegBus, zero: Mapping[int, int], args: argparse.Namespace) -> Dict:
    actions = build_actions(args.max_knee_deg, args.max_ankle_deg)
    action = actions.get(args.action)
    if action is None:
        raise SafetyError(f"未知动作 {args.action}；可用：{', '.join(actions)}")
    return run_action(bus, action, side_ids(args.side), zero, args)


def cmd_zero(bus: LegBus, zero: Mapping[int, int], args: argparse.Namespace) -> Dict:
    action = Action("zero", Pose(), hold_s=args.hold_s, return_to_zero=False, description="显式回零并保持")
    return run_action(bus, action, side_ids(args.side), zero, args)


COMMANDS = {
    "scan": cmd_scan,
    "check": cmd_check,
    "stand": cmd_stand,
    "damp": cmd_damp,
    "release": cmd_release,
    "move": cmd_move,
    "zero": cmd_zero,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="飞特 STS3250 双腿位置控制（左 8-13，右 2-7）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--port", default="/dev/ttyUSB0", help="串口，例如 /dev/ttyUSB0 或 COM3")
    parser.add_argument("--baudrate", type=int, default=1_000_000, help="总线波特率，默认 1000000")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION, help="零位标定 JSON")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR, help="运行日志目录")
    parser.add_argument("--side", default="both", choices=("left", "right", "both"), help="作用腿")
    parser.add_argument("--speed", type=int, default=600, help="同步运动速度寄存器值")
    parser.add_argument("--acceleration", type=int, default=40, help="加速度寄存器值 0..254")
    parser.add_argument("--position-tolerance", type=int, default=12, help="到位容差，单位编码器步")
    parser.add_argument("--temperature-limit", type=float, default=60.0, help="温度上限 °C")
    parser.add_argument("--voltage-min", type=float, default=6.0, help="电压下限 V")
    parser.add_argument("--voltage-max", type=float, default=12.6, help="电压上限 V")
    parser.add_argument("--settle-timeout", type=float, default=5.0, help="等待到位超时 s")
    parser.add_argument("--arm", action="store_true", help="允许对舵机执行写操作")
    parser.add_argument("--yes", action="store_true", help="确认机构已支撑、无干涉且有人值守")
    parser.add_argument("--production", action="store_true",
                        help="生产运行标记；禁止自动校准，并要求额外确认站立风险")
    parser.add_argument("--i-accept-standing-risk", action="store_true",
                        help="确认机械结构、供电和支撑能承受站立，且无法自动证明平衡")
    parser.add_argument("--calibrate-current", action="store_true",
                        help="危险：把当前位置写成编码器 2048；仅在完全无载时使用")
    parser.add_argument("--json", action="store_true", help="只输出 JSON")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scan", help="扫描总线 ID 和型号，不做任何写操作")
    sub.add_parser("check", help="读取全部关节状态并与标定零位比较")
    sub.add_parser("stand", help="目标位置设为零位，然后使能位置闭环保持")
    sub.add_parser("damp", help="零位附近切到阻尼模式；不是站立")
    sub.add_parser("release", help="关闭选定腿的扭矩")
    sub.add_parser("zero", help="回到标定零位并保持").add_argument("--hold-s", type=float, default=3.0)

    move = sub.add_parser("move", help="执行受限动作并自动回零")
    move.add_argument("action", choices=sorted(build_actions(30, 20)))
    move.add_argument("--max-knee-deg", type=float, default=15.0, help="动作膝关节上限，硬上限 30°")
    move.add_argument("--max-ankle-deg", type=float, default=8.0, help="动作踝关节上限，硬上限 20°")
    return parser


def config_from_args(args: argparse.Namespace) -> BusConfig:
    return BusConfig(
        port=args.port, baudrate=args.baudrate, speed=args.speed, acceleration=args.acceleration,
        position_tolerance_steps=args.position_tolerance, temperature_limit_c=args.temperature_limit,
        voltage_min_v=args.voltage_min, voltage_max_v=args.voltage_max, settle_timeout_s=args.settle_timeout,
    ).validate()


def emit(result: Mapping, args: argparse.Namespace, json_only: bool = False) -> None:
    if json_only or args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return
    if "state" in result and isinstance(result["state"], Mapping):
        zero = result.get("zero_counts") if isinstance(result.get("zero_counts"), Mapping) else {}
        print(format_state(result["state"], zero))
        return
    if "summary" in result:
        print("\n".join(result["summary"]))
        return
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = config_from_args(args)
    started = utc_now()

    if args.calibrate_current:
        # 这个分支不依赖旧零位是否可信；但必须重新落盘，避免旧文件继续被使用。
        zero: Dict[int, int] = {sid: 2048 for sid in ALL_IDS}
        calibration_meta: Dict = {}
    else:
        zero, calibration_meta = load_calibration(args.calibration)

    result: Dict = {"command": args.command, "time_utc": started, "ids": list(side_ids(args.side)),
                    "autonomous_balance_verified": False}
    exit_code = 0

    try:
        with LegBus(config) as bus:
            if args.calibrate_current:
                result.update(calibrate_current(bus, side_ids(args.side), zero, args))
            else:
                result.update(COMMANDS[args.command](bus, zero, args))
                if args.command in {"check", "scan"}:
                    result["zero_counts"] = dict(zero)
            result["ok"] = True
    except SafetyError as exc:
        result.update(ok=False, error=f"SafetyError: {exc}")
        exit_code = 2
    except (KeyboardInterrupt, Exception) as exc:
        result.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        exit_code = 130 if isinstance(exc, KeyboardInterrupt) else 1
    finally:
        result["finished_utc"] = utc_now()
        result["calibration_source"] = str(args.calibration)
        result["calibration_meta"] = calibration_meta
        safe_name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in args.command)
        log_path = args.log_dir / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}_{safe_name}.json"
        try:
            save_json(log_path, result)
            result["log_path"] = str(log_path)
        except Exception as exc:
            result["log_path"] = None
            result["log_error"] = f"{type(exc).__name__}: {exc}"
        emit(result, args)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
