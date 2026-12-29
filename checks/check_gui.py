"""Desktop smoke test for service modes, reconnect, and minimum window size."""

from pathlib import Path
import sys
import subprocess
import tempfile
import time
import tkinter as tk
from tkinter import font, ttk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from logikTHubo import App


FIXTURE = """
import json
import socketserver
from contextlib import ExitStack
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path.cwd() / 'HARDWARE'))
from operator_service import Operator, PROTOCOL, simulated_imu

class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            kind = Path(sys.argv[1]).read_text()
            if kind == 'drop':
                return
            if kind == 'silent':
                time.sleep(3)
                return
            op = json.loads(line)['op']
            if kind == 'imu_only':
                state = imu_operator.handle(dict(op=op))
            elif op == 'policies':
                state = [dict(name='tested.npz', error='', hzw_variant='with_imu')]
            elif op == 'calibration':
                from robot_core import NAMES
                state = dict(joints={name: dict(id=index + 1, direction=1, zero_count=2048)
                                     for index, name in enumerate(NAMES)})
            else:
                sample = dict(age=.01, ok=True, tilt=0., roll=0., pitch=0., yaw=0., gx=0., gy=0., gz=0.)
                state = dict(protocol=PROTOCOL, simulation=False, state=kind, torque=True,
                             servo=True, servo_ready=True, imu=sample, calibrated=True,
                             voltage=12., detail='', walk_ready=True, walking=None)
            self.wfile.write(json.dumps(dict(ok=True, result=state)).encode() + b'\\n')

with ExitStack() as stack:
    config = Path(sys.argv[1]).parent
    imu_operator = Operator(None, config / 'zeros.json', config / 'mount.json', config)
    imu_operator.hw.imu = simulated_imu(stack)
    for operation in ('torque_on', 'torque_off', 'walk'):
        try:
            imu_operator.handle(dict(op=operation))
        except ValueError as exc:
            assert 'IMU-only' in str(exc)
        else:
            raise AssertionError(f'IMU-only mode accepted {operation}')
    assert imu_operator.hw.bus is None
    server = stack.enter_context(socketserver.TCPServer(('127.0.0.1', 0), Handler))
    print(server.server_address[1], flush=True)
    server.serve_forever()
"""


def wait(root, predicate, description, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        root.update()
        if predicate():
            print(f'PASS {description}', flush=True)
            return
        time.sleep(.025)
    raise AssertionError(description)


def assert_visible(root, widget):
    left = widget.winfo_rootx() - root.winfo_rootx()
    top = widget.winfo_rooty() - root.winfo_rooty()
    assert widget.winfo_viewable() and left >= 0 and top >= 0
    assert left + widget.winfo_width() <= root.winfo_width()
    assert top + widget.winfo_height() <= root.winfo_height()


def assert_panel_ratio(app):
    left = app.robot_view.winfo_width()
    right = app.controls.winfo_width()
    assert abs(right - .4 * (left + right)) <= 1, (left, right)


def assert_setup_fits(root, app):
    app.show_setup.set(True)
    app.toggle_setup()
    root.update()
    assert app.setup_panel.master is app.controls
    assert app.setup_panel.winfo_rooty() > app.walk_button.winfo_rooty()
    assert_visible(root, app.setup_panel)
    assert_panel_ratio(app)
    for tab_id in app.setup_panel.tabs():
        app.setup_panel.select(tab_id)
        root.update()
        tab = root.nametowidget(tab_id)
        canvas = next(widget for widget in tab.winfo_children() if isinstance(widget, tk.Canvas))
        first, last = canvas.yview()
        assert 0.0 <= first < last <= 1.0, (app.setup_panel.tab(tab_id, 'text'), canvas.yview())
    assert len(app.fields) == 12
    app.setup_panel.select(0)
    app.show_setup.set(False)
    app.toggle_setup()


def check(root, simulation, fixture, mode):
    sim_port = simulation.stdout.readline().strip().rsplit(':', 1)[-1]
    fixture_port = fixture.stdout.readline().strip()
    assert sim_port.isdecimal() and fixture_port.isdecimal()
    app = App(root, f'127.0.0.1:{sim_port}', ROOT / 'POLICY')
    def connect(port):
        app.address.set(f'127.0.0.1:{port}')
        app.change_endpoint()

    try:
        wait(root, lambda: app.connection.get() == 'Local Simulation' and app.robot_view.image is not None,
             'local simulation and MJCF renderer')
        assert app.walk_button.cget('text') == 'Dry Run Preview'
        style = ttk.Style(root)
        fonts = [font.nametofont(style.lookup(name, 'font'), root)
                 for name in ('TLabel', 'Title.TLabel', 'State.TLabel', 'Primary.TButton', 'Off.TButton')]
        popdown = root.tk.call('ttk::combobox::PopdownWindow', app.dropdown)
        menu_font = root.tk.call(f'{popdown}.f.l', 'cget', '-font')
        fonts.extend(font.nametofont(str(name), root) for name in (app.dropdown.cget('font'), menu_font))

        def font_sizes():
            return tuple(abs(item.cget('size')) for item in fonts)

        base_sizes = font_sizes()
        assert min(base_sizes) >= 18
        assert 'Ready' in app.servo_status.get() and 'Off' in app.torque_status.get()
        wait(root, lambda: set(app.options) == {
            'With IMU · hzw49_with_imu_2000.npz',
            'Without IMU · hzw49_without_imu_2000.npz',
        }, 'HZW49 .npz policies load in the dropdown')
        assert all(label.endswith('.npz') for label in app.options)
        assert_panel_ratio(app)
        assert_setup_fits(root, app)
        initial = root.winfo_width(), root.winfo_height()
        root.attributes('-fullscreen', True)
        wait(root, lambda: all(current > base for current, base in zip(font_sizes(), base_sizes)),
             'fullscreen enlarges GUI fonts')
        assert_panel_ratio(app)
        assert_visible(root, app.off_button)
        assert_visible(root, app.walk_button)
        assert_setup_fits(root, app)
        root.attributes('-fullscreen', False)
        wait(root, lambda: (root.winfo_width(), root.winfo_height()) == initial and font_sizes() == base_sizes,
             'restoring the window restores its fonts')
        root.geometry('1100x960')
        app.command('torque_on')
        assert 'waiting for the Orange Pi' in app.notice.get()
        wait(root, lambda: 'Confirmed · standing at mechanical zero' in app.notice.get(),
             'Torque On reports confirmed mechanical zero')
        for mode_label in ('With IMU', 'Without IMU'):
            selection = next(label for label in app.options if label.startswith(f'{mode_label} ·'))
            app.dropdown.set(selection)
            app.dropdown.event_generate('<<ComboboxSelected>>')
            wait(root, lambda: app.walk_button.instate(['!disabled']), f'{mode_label} preview available')
            app.walk()
            wait(root, lambda: 'Dry Run ·' in app.robot_state.get(),
                 f'{mode_label} preview streams frames', seconds=30)
            wait(root, lambda: app.preview_process is None, f'{mode_label} preview completes', seconds=30)
            assert app.notice.get().startswith(('Dry Run finished.', 'The training simulator ended'))

        connect(fixture_port)
        installed = 'With IMU · tested.npz'
        wait(root, lambda: app.connection.get() == 'Orange Pi Online' and installed in app.options,
             'hardware protocol status and deployment policy')
        assert app.walk_button.instate(['disabled'])
        app.selection.set(installed)
        app.select_policy()
        assert app.walk_button.cget('text') == 'RL Walk' and app.walk_button.instate(['!disabled'])
        app.execution_mode.set('Live Robot')
        app.refresh_controls()
        assert '15°' in app.policy_status.get()
        app.execution_mode.set('Dry Run')
        app.refresh_controls()

        mode.write_text('drop')
        wait(root, lambda: app.connection.get() == 'Orange Pi Offline', 'link loss resets hardware state')
        assert app.torque_status.get() == 'Torque · Unknown'
        assert all(button.instate(['disabled']) for button in (app.on_button, app.off_button, app.walk_button))

        mode.write_text('imu_only')
        wait(root, lambda: app.connection.get() == 'Orange Pi Online'
             and app.robot_state.get() == 'IMU readout only', 'automatic reconnect to IMU-only mode')
        assert app.servo_status.get() == 'Servo bus · Unavailable' and 'Pelvis frame' in app.imu_readings.get()
        assert all(button.instate(['disabled']) for button in (app.on_button, app.off_button, app.walk_button))

        mode.write_text('silent')
        wait(root, lambda: app.connection.get() == 'Orange Pi Offline', 'a silent link times out')
        assert app.torque_status.get() == 'Torque · Unknown'
        assert app.walk_button.instate(['disabled'])

        connect(sim_port)
        wait(root, lambda: app.connection.get() == 'Local Simulation', 'switch back to local simulation')
    finally:
        app.close()


def main():
    with tempfile.TemporaryDirectory() as directory:
        mode = Path(directory) / 'state'
        mode.write_text('standing')
        tasks = (
            [sys.executable, '-u', 'thubo_pi.py', '--sim', '--tcp', '0'],
            [sys.executable, '-u', '-c', FIXTURE, str(mode)],
        )
        processes = [subprocess.Popen(command, stdout=subprocess.PIPE, text=True, cwd=ROOT) for command in tasks]
        try:
            check(tk.Tk(), *processes, mode)
        finally:
            for process in processes:
                process.terminate()
                process.wait(timeout=5)


if __name__ == '__main__':
    main()
