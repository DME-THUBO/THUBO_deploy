#!/usr/bin/env python3
"""Qt control panel for the separate MuJoCo Rainbow viewer."""
from __future__ import annotations

import json
import socket
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QProcess, QTimer
from PySide6.QtWidgets import QApplication, QCheckBox, QLabel, QMainWindow, QMessageBox, QPushButton, QVBoxLayout, QWidget

ROOT = Path(__file__).resolve().parents[1]
RUNNER = Path(__file__).resolve().with_name("run_biped.py")
READER = Path(__file__).resolve().with_name("read_positions.py")
COMMAND_ADDR = ("127.0.0.1", 18742)
STATUS_ADDR = ("127.0.0.1", 18743)


class ControlWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("RAINBOW 12 DOF 仿真控制")
        self.setMinimumWidth(360)
        self.process = QProcess(self)
        self.reader = QProcess(self)
        self.reader_operation = ""
        self.reader.readyReadStandardOutput.connect(self.read_reader_output)
        self.reader.readyReadStandardError.connect(self.read_reader_output)
        self.reader.finished.connect(self.on_reader_finished)
        self.reader.errorOccurred.connect(lambda: self.status.setText("真机操作进程失败：" + self.reader.errorString()))
        self.process.setWorkingDirectory(str(ROOT))
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.readyReadStandardError.connect(self.read_error)
        self.process.finished.connect(self.on_finished)

        self.status = QLabel("MuJoCo 窗口未启动")
        self.log = QLabel("模型：RAINBOW.xml | 右腿 ID 2-7 | 左腿 ID 8-13")
        self.log.setWordWrap(True)
        self.start_button = QPushButton("启动 MuJoCo 仿真")
        self.stand_button = QPushButton("0 位置站立")
        self.standing_checkbox = QCheckBox("站立使能：关闭")
        self.standing_checkbox.setToolTip("真机 ID2-13：开启时保持当前位置，关闭时关闭扭矩")
        self.reset_button = QPushButton("重置到 home")
        self.stop_button = QPushButton("关闭仿真")
        self.gravity_checkbox = QCheckBox("重力：关闭")
        self.gravity_checkbox.setChecked(False)
        self.gravity_checkbox.toggled.connect(self.set_gravity)
        self.read_button = QPushButton("读取真机当前位置（只读）")
        self.zero_button = QPushButton("将当前真机位置设为仿真零位")
        self.hardware_button = QPushButton("硬件校准：当前位置 -> 2048")
        self.stand_button.setEnabled(False)
        self.reset_button.setEnabled(False)
        self.stop_button.setEnabled(False)

        self.start_button.clicked.connect(self.start_simulation)
        self.stand_button.clicked.connect(lambda: self.send_command("stand_zero"))
        self.standing_checkbox.toggled.connect(self.set_standing_enabled)
        self.reset_button.clicked.connect(lambda: self.send_command("reset"))
        self.stop_button.clicked.connect(self.stop_simulation)
        self.read_button.clicked.connect(self.read_real_positions)
        self.zero_button.clicked.connect(self.set_real_zero)
        self.hardware_button.clicked.connect(self.calibrate_hardware)

        layout = QVBoxLayout()
        layout.addWidget(self.status)
        layout.addWidget(self.start_button)
        layout.addWidget(self.gravity_checkbox)
        layout.addWidget(self.stand_button)
        layout.addWidget(self.standing_checkbox)
        layout.addWidget(self.reset_button)
        layout.addWidget(self.stop_button)
        layout.addWidget(self.read_button)
        layout.addWidget(self.zero_button)
        layout.addWidget(self.hardware_button)
        layout.addWidget(self.log)
        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)
        self.health_timer = QTimer(self)
        self.health_timer.timeout.connect(self.update_state)
        self.health_timer.start(500)
        self.status_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.status_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.status_socket.bind(STATUS_ADDR)
        self.status_socket.setblocking(False)
        self.position_timer = QTimer(self)
        self.position_timer.timeout.connect(self.read_positions)
        self.position_timer.start(100)
        QTimer.singleShot(0, self.start_simulation)
        QTimer.singleShot(1800, lambda: self.send_command("stand_zero"))

    def start_simulation(self) -> None:
        if self.process.state() != QProcess.NotRunning:
            return
        python = str(ROOT / ".venv/bin/python")
        args = [str(RUNNER)]
        if self.gravity_checkbox.isChecked():
            args.append("--gravity")
        self.process.start(python, args)
        self.status.setText("正在启动 MuJoCo 窗口…")

    def set_gravity(self, enabled: bool) -> None:
        self.gravity_checkbox.setText("重力：开启" if enabled else "重力：关闭")
        if self.process.state() != QProcess.NotRunning:
            self.send_command("set_gravity", enabled=enabled)

    def send_command(self, action: str, **parameters: object) -> None:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.sendto(json.dumps({"action": action, **parameters}).encode("utf-8"), COMMAND_ADDR)
            if action == "set_gravity":
                self.status.setText("已发送仿真命令：" + self.gravity_checkbox.text())
            else:
                self.status.setText("已发送仿真命令：0 位置站立" if action == "stand_zero" else "仿真已重置")
        except OSError as exc:
            self.status.setText(f"发送命令失败：{exc}")

    def stop_simulation(self) -> None:
        if self.process.state() != QProcess.NotRunning:
            self.process.terminate()
            if not self.process.waitForFinished(1500):
                self.process.kill()

    def read_real_positions(self) -> None:
        if self.reader.state() != QProcess.NotRunning:
            return
        python = str(ROOT / ".venv/bin/python")
        self.reader_operation = "读取真机位置"
        self.reader.start(python, [str(READER), "--no-viewer"])
        self.status.setText("正在读取真机位置（只读）…")

    def set_real_zero(self) -> None:
        if self.reader.state() != QProcess.NotRunning:
            return
        python = str(ROOT / ".venv/bin/python")
        self.reader_operation = "设置仿真零位"
        self.reader.start(python, [str(READER), "--no-viewer", "--as-zero"])
        self.status.setText("正在读取并设为仿真软件零位（不写舵机）…")

    def calibrate_hardware(self) -> None:
        if self.reader.state() != QProcess.NotRunning:
            return
        answer = QMessageBox.warning(
            self,
            "确认硬件校准",
            "这会向 ID2-13 写入硬件校准命令，将当前机械位置定义为编码器 2048。\n"
            "请确认机构已卸载、不会运动，并接受修改真机零点。继续吗？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        python = str(ROOT / ".venv/bin/python")
        self.reader_operation = "硬件校准"
        self.reader.start(python, [str(READER), "--no-viewer", "--hardware-calibrate", "--confirm-hardware-calibration"])
        self.status.setText("正在执行硬件校准，请勿触碰机构…")

    def set_standing_enabled(self, enabled: bool) -> None:
        self.standing_checkbox.setText("站立使能：开启" if enabled else "站立使能：关闭")
        if self.reader.state() != QProcess.NotRunning:
            return
        self.reader_operation = "开启站立使能" if enabled else "关闭站立使能"
        action = "--enable-standing" if enabled else "--disable-standing"
        self.reader.start(str(ROOT / ".venv/bin/python"), [str(READER), "--no-viewer", action])
        self.status.setText("正在读取当前位置并开启真机扭矩…" if enabled else "正在关闭 ID2-13 真机扭矩…")
        self.update_state()

    def on_reader_finished(self, code: int, exit_status: QProcess.ExitStatus) -> None:
        success = code == 0 and exit_status == QProcess.NormalExit
        if not success and self.reader_operation in ("开启站立使能", "关闭站立使能"):
            self.standing_checkbox.blockSignals(True)
            self.standing_checkbox.setChecked(self.reader_operation == "关闭站立使能")
            self.standing_checkbox.blockSignals(False)
            self.standing_checkbox.setText(
                "站立使能：开启" if self.standing_checkbox.isChecked() else "站立使能：关闭"
            )
        self.status.setText(self.reader_operation + ("完成" if success else "失败，请查看日志"))
        self.update_state()

    def read_reader_output(self) -> None:
        output = bytes(self.reader.readAllStandardOutput()).decode(errors="replace")
        error = bytes(self.reader.readAllStandardError()).decode(errors="replace")
        text = (output + error).strip()
        if text:
            self.log.setText(text[-1600:])

    def read_output(self) -> None:
        output = bytes(self.process.readAllStandardOutput()).decode(errors="replace").strip()
        if output:
            self.log.setText(output[-1600:])

    def read_error(self) -> None:
        output = bytes(self.process.readAllStandardError()).decode(errors="replace").strip()
        if output:
            self.log.setText(output[-1600:])

    def update_state(self) -> None:
        running = self.process.state() != QProcess.NotRunning
        self.start_button.setEnabled(not running)
        self.stand_button.setEnabled(running)
        self.reset_button.setEnabled(running)
        self.stop_button.setEnabled(running)
        self.read_button.setEnabled(running and self.reader.state() == QProcess.NotRunning)
        self.zero_button.setEnabled(running and self.reader.state() == QProcess.NotRunning)
        self.hardware_button.setEnabled(running and self.reader.state() == QProcess.NotRunning)
        self.standing_checkbox.setEnabled(self.reader.state() == QProcess.NotRunning)

    def read_positions(self) -> None:
        try:
            raw, _ = self.status_socket.recvfrom(4096)
        except BlockingIOError:
            return
        try:
            data = json.loads(raw.decode("utf-8"))
            self.log.setText(
                "真机当前位置（编码器计数）\n"
                f"right_leg={data['right_leg']}\n"
                f"left_leg={data['left_leg']}\n"
                "已按 ID 顺序映射到 MuJoCo。"
            )
            self.status.setText("真机位置已映射到 MuJoCo 仿真")
        except (KeyError, ValueError):
            self.log.setText("收到无法解析的真机位置数据")

    def on_finished(self, _code: int, _status: QProcess.ExitStatus) -> None:
        self.status.setText("MuJoCo 窗口已关闭")

    def closeEvent(self, event) -> None:
        self.stop_simulation()
        if self.reader.state() != QProcess.NotRunning:
            self.reader.kill()
        self.status_socket.close()
        event.accept()


def main() -> int:
    app = QApplication(sys.argv)
    window = ControlWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
