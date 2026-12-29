"""The single THUBO I35 operator window."""

import argparse
from datetime import datetime
import json
import math
import os
import queue
import socket
import subprocess
import sys
import threading
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import font, messagebox, ttk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'HARDWARE'))

from operator_policy import walking_policy
from operator_service import PORT, PROTOCOL
from robot_core import NAMES
import safety_switches as switches
from robot_view import RobotView


class Link:
    def __init__(self):
        self.socket = None
        self.stream = None
        self.address = None

    def close(self):
        if self.stream:
            self.stream.close()
        if self.socket:
            self.socket.close()
        self.socket = self.stream = self.address = None

    def request(self, endpoint, op, **fields):
        if endpoint != self.address:
            self.close()
            host, separator, port = endpoint.rpartition(':')
            self.socket = socket.create_connection(
                (host if separator else endpoint, int(port) if separator else PORT), timeout=2.
            )
            self.stream = self.socket.makefile('rwb')
            self.address = endpoint
        try:
            body = dict(op=op, **fields)
            self.stream.write(json.dumps(body).encode() + b'\n')
            self.stream.flush()
            line = self.stream.readline(65537)
            if not line or len(line) > 65536:
                raise OSError('The Orange Pi service returned an invalid response.')
            reply = json.loads(line)
        except (OSError, ValueError):
            self.close()
            raise
        if not reply.get('ok'):
            raise RuntimeError(reply.get('error', 'Command failed.'))
        return reply['result']


class App:
    FONT_REFERENCE_WIDTH = 1100
    FONT_REFERENCE_HEIGHT = 680
    FONT_SIZES = {'body': 18, 'button': 19, 'state': 22, 'title': 32}

    STATES = {
        'released': 'Torque released',
        'positioning': 'Moving to mechanical zero',
        'standing': 'Standing at mechanical zero',
        'walking': 'RL Walk',
        'fault': 'Motion fault',
        'unknown': 'Torque state unconfirmed',
        'imu_only': 'IMU readout only',
    }

    def __init__(self, root, endpoint, policy_dir, ssh_target=None, remote_dir=None):
        self.root = root
        self.root.title('THUBO I35')
        self.root.minsize(720, 480)
        self.root.geometry('1100x960')
        self.root.configure(background='#edf2f7')
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.style()
        self.link = Link()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='thubo-link')
        self.pending = []
        self.polling = False
        self.working = False
        self.torque_on_pending = False
        self.torque_on_moving = False
        self.closed = False
        self.walk_log = None
        self.walk_log_path = None
        self.walk_log_id = None
        self.walk_log_seen = False
        self.walk_sync_started = False
        self.ssh_target = ssh_target or os.environ.get('THUBO_SSH_TARGET') or 'orangepi@192.168.68.68'
        self.remote_dir = remote_dir or os.environ.get('THUBO_REMOTE_DIR') or 'workspace/RAINBOW_I35_deploy_phh'
        self.status = None
        self.installed = {}
        self.options = {}
        self.policy_dir = Path(policy_dir).expanduser().resolve()
        self.policy_details = {}
        self.execution_mode = tk.StringVar(value='Dry Run')
        self.support_mode = tk.StringVar(value='Ground')
        self.speed = tk.StringVar(value='0.10')
        self.duration = tk.StringVar(value='1.20')
        self.preview_process = None
        self.preview_results = queue.SimpleQueue()

        self.endpoint = endpoint
        self.address = tk.StringVar(value=endpoint)
        self.last_simulation = None
        self.connection = tk.StringVar(value='Connecting…')
        self.servo_status = tk.StringVar(value='Servo bus · Unknown')
        self.torque_status = tk.StringVar(value='Torque · Unknown')
        self.robot_state = tk.StringVar(value='Reading robot status')
        self.telemetry = tk.StringVar(value='Waiting for the Orange Pi service')
        self.imu_readings = tk.StringVar(value='Waiting for IMU readings')
        self.selection = tk.StringVar()
        self.policy_status = tk.StringVar()
        self.notice = tk.StringVar(value='Support the robot before enabling torque.')
        self.show_setup = tk.BooleanVar()
        self.calibration = {}
        self.fields = {}
        self.build()
        self.speed.trace_add('write', lambda *_: self.refresh_controls())
        self.duration.trace_add('write', lambda *_: self.refresh_controls())
        self.root.bind('<Configure>', self.resize_fonts)
        self.update_policies([])
        self.root.after(50, self.drain)
        self.root.after(50, self.poll)

    def style(self):
        style = ttk.Style(self.root)
        style.theme_use('clam')
        self.fonts = {
            name: font.Font(self.root, family='Inter', size=-size,
                            weight='normal' if name == 'body' else 'bold')
            for name, size in self.FONT_SIZES.items()
        }
        self.font_sizes = self.FONT_SIZES.copy()
        self.root.option_add('*Font', self.fonts['body'])
        self.root.option_add('*TCombobox*Listbox.font', self.fonts['body'])
        style.configure('.', font=self.fonts['body'])
        style.configure('TFrame', background='#edf2f7')
        style.configure('Card.TFrame', background='#ffffff')
        style.configure('TLabel', background='#edf2f7', foreground='#15263a')
        style.configure('Card.TLabel', background='#ffffff', foreground='#15263a')
        style.configure('Title.TLabel', background='#edf2f7', foreground='#15263a', font=self.fonts['title'])
        style.configure('State.TLabel', background='#ffffff', foreground='#173454', font=self.fonts['state'])
        style.configure('Muted.TLabel', background='#ffffff', foreground='#52647a')
        style.configure('TButton', background='#e5edf7', foreground='#15263a', padding=(14, 8))
        style.map('TButton', background=[('active', '#d7e4f4'), ('disabled', '#e5eaf0')])
        style.configure('Primary.TButton', background='#174d85', foreground='#ffffff', font=self.fonts['button'], padding=(8, 8))
        style.map('Primary.TButton', background=[('disabled', '#d9e3ee'), ('active', '#2160a1')],
                  foreground=[('disabled', '#4a617a')])
        style.configure('Off.TButton', background='#92363c', foreground='#ffffff', font=self.fonts['button'], padding=(8, 8))
        style.map('Off.TButton', background=[('disabled', '#e9d6d7'), ('active', '#a73d45')],
                  foreground=[('disabled', '#6f474b')])
        style.configure('TCheckbutton', background='#edf2f7', foreground='#15263a')
        style.configure('TRadiobutton', background='#ffffff', foreground='#15263a')
        style.configure('Small.TButton', padding=(9, 3))

    def resize_fonts(self, event):
        if event.widget is not self.root:
            return
        scale = max(1, min(event.width / self.FONT_REFERENCE_WIDTH, event.height / self.FONT_REFERENCE_HEIGHT))
        for name, base_size in self.FONT_SIZES.items():
            size = round(base_size * scale)
            if size != self.font_sizes[name]:
                self.fonts[name].configure(size=-size)
                self.font_sizes[name] = size

    def build(self):
        page = ttk.Frame(self.root, padding=12)
        page.pack(fill='both', expand=True)
        page.columnconfigure(0, weight=3, uniform='main')
        page.columnconfigure(1, minsize=12)
        page.columnconfigure(2, weight=2, uniform='main')
        page.rowconfigure(0, weight=1)

        self.robot_view = RobotView(page, NAMES)
        self.robot_view.grid(row=0, column=0, sticky='nsew')
        self.controls = side = ttk.Frame(page)
        side.grid(row=0, column=2, sticky='nsew')
        side.rowconfigure(5, weight=1)
        side.columnconfigure(0, weight=1)
        wrapping_labels = []
        ttk.Label(side, text='THUBO I35', style='Title.TLabel').grid(row=0, sticky='w')

        card = ttk.Frame(side, padding=12, style='Card.TFrame')
        card.grid(row=1, sticky='ew', pady=(6, 8))
        for col in (0, 1):
            card.columnconfigure(col, weight=1, uniform='torque')
        for row, (variable, style) in enumerate((
            (self.connection, 'Card.TLabel'), (self.robot_state, 'State.TLabel'),
            (self.servo_status, 'Muted.TLabel'), (self.torque_status, 'Muted.TLabel'),
            (self.telemetry, 'Muted.TLabel'),
        )):
            label = ttk.Label(card, textvariable=variable, style=style, wraplength=240)
            label.grid(row=row, column=0, columnspan=2, sticky='w', pady=(0, 3))
            wrapping_labels.append(label)
        self.on_button = ttk.Button(card, text='Torque On', command=self.torque_on, style='Primary.TButton')
        self.off_button = ttk.Button(card, text='Torque Off', command=lambda: self.command('torque_off'), style='Off.TButton')
        self.on_button.grid(row=5, column=0, sticky='ew', padx=(0, 4), pady=(4, 0))
        self.off_button.grid(row=5, column=1, sticky='ew', padx=(4, 0), pady=(4, 0))

        policy = ttk.Frame(side, padding=12, style='Card.TFrame')
        policy.grid(row=2, sticky='ew')
        policy.columnconfigure(0, weight=1)
        ttk.Label(policy, text='Walking Policy', style='Card.TLabel').grid(row=0, sticky='w', pady=(0, 4))
        self.dropdown = ttk.Combobox(policy, state='readonly', textvariable=self.selection,
                                     exportselection=False, width=27, font=self.fonts['body'])
        self.dropdown.grid(row=1, sticky='ew')
        self.dropdown.bind('<<ComboboxSelected>>', lambda event: self.select_policy(log=True))
        mode_row = ttk.Frame(policy, style='Card.TFrame')
        mode_row.grid(row=2, sticky='ew', pady=(7, 0))
        mode_row.columnconfigure(1, weight=1)
        ttk.Label(mode_row, text='Mode', style='Card.TLabel').grid(row=0, column=0, sticky='w', padx=(0, 6))
        self.mode_dropdown = ttk.Combobox(
            mode_row, state='readonly', textvariable=self.execution_mode,
            values=('Dry Run', 'Live Robot'), width=12, font=self.fonts['body'],
        )
        self.mode_dropdown.grid(row=0, column=1, sticky='ew')
        self.mode_dropdown.bind('<<ComboboxSelected>>', lambda event: self.execution_mode_changed())

        controls = ttk.Frame(policy, style='Card.TFrame')
        controls.grid(row=3, sticky='ew', pady=(6, 0))
        controls.columnconfigure(1, weight=1)
        controls.columnconfigure(3, weight=1)
        ttk.Label(controls, text='Support', style='Card.TLabel').grid(row=0, column=0, sticky='w', padx=(0, 5))
        self.support_dropdown = ttk.Combobox(
            controls, state='readonly', textvariable=self.support_mode,
            values=('Ground', 'Suspended'), width=10, font=self.fonts['body'],
        )
        self.support_dropdown.grid(row=0, column=1, sticky='ew', padx=(0, 8))
        self.support_dropdown.bind('<<ComboboxSelected>>', lambda event: self.refresh_controls())
        ttk.Label(controls, text='m/s', style='Card.TLabel').grid(row=0, column=2, sticky='e', padx=(0, 4))
        self.speed_input = ttk.Spinbox(
            controls, from_=.10, to=.30, increment=.01, format='%.2f',
            textvariable=self.speed, width=5, font=self.fonts['body'],
        )
        self.speed_input.grid(row=0, column=3, sticky='ew')
        ttk.Label(controls, text='Seconds', style='Card.TLabel').grid(row=1, column=0, sticky='w', pady=(5, 0))
        self.duration_input = ttk.Spinbox(
            controls, from_=.02, to=60, increment=.02, format='%.2f',
            textvariable=self.duration, width=7, font=self.fonts['body'],
        )
        self.duration_input.grid(row=1, column=1, sticky='ew', pady=(5, 0))
        self.walk_button = ttk.Button(policy, text='Dry Run Preview', command=self.walk, style='Primary.TButton')
        self.walk_button.grid(row=4, sticky='ew', pady=(7, 0))
        policy_label = ttk.Label(policy, textvariable=self.policy_status, style='Muted.TLabel', wraplength=240)
        policy_label.grid(row=5, sticky='w', pady=(6, 0))
        wrapping_labels.append(policy_label)
        ttk.Checkbutton(side, text='Connection and Calibration', variable=self.show_setup,
                        command=self.toggle_setup).grid(row=4, sticky='w', pady=6)
        notice = ttk.Label(side, textvariable=self.notice, wraplength=240)
        notice.grid(row=3, sticky='w')
        wrapping_labels.append(notice)

        def wrap_controls(event):
            for label in wrapping_labels:
                label.configure(wraplength=max(80, event.width - 24))

        side.bind('<Configure>', wrap_controls)

        self.setup_panel = ttk.Notebook(side)
        self.setup_panel.grid(row=5, sticky='nsew', pady=(8, 0))
        self.build_setup()
        self.setup_panel.grid_remove()
        self.refresh_controls()

    def setup_tab(self, title):
        tab = ttk.Frame(self.setup_panel)
        self.setup_panel.add(tab, text=title)
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)
        canvas = tk.Canvas(tab, width=1, height=1, highlightthickness=0, background='#ffffff')
        scrollbar = ttk.Scrollbar(tab, orient='vertical', command=canvas.yview)
        canvas.grid(row=0, column=0, sticky='nsew')
        scrollbar.grid(row=0, column=1, sticky='ns')
        tab.columnconfigure(1, minsize=scrollbar.winfo_reqwidth())

        def update_scrollbar(first, last):
            scrollbar.set(first, last)
            if float(first) == 0 and float(last) == 1:
                scrollbar.grid_remove()
            else:
                scrollbar.grid()

        canvas.configure(yscrollcommand=update_scrollbar)

        body = ttk.Frame(canvas, padding=8, style='Card.TFrame')
        window = canvas.create_window(0, 0, window=body, anchor='nw')
        labels = []

        def fit_width(event):
            canvas.itemconfigure(window, width=event.width)
            for label in labels:
                label.configure(wraplength=max(1, event.width - 16))

        def fit_height(event):
            canvas.configure(scrollregion=(0, 0, event.width, event.height))

        def add_text(**options):
            label = ttk.Label(body, style='Muted.TLabel', wraplength=220, **options)
            label.pack(anchor='w', pady=(0, 6))
            labels.append(label)

        canvas.bind('<Configure>', fit_width)
        body.bind('<Configure>', fit_height)
        return body, add_text

    def build_setup(self):
        connection, connection_text = self.setup_tab('Connection')
        ttk.Label(connection, text='Service Address', style='Card.TLabel').pack(anchor='w')
        bar = ttk.Frame(connection, style='Card.TFrame')
        bar.pack(fill='x', pady=(2, 6))
        ttk.Button(bar, text='Connect', command=self.change_endpoint, style='Small.TButton').pack(side='right')
        ttk.Entry(bar, textvariable=self.address, width=1, font=self.fonts['body']).pack(
            side='left', fill='x', expand=True, padx=(0, 6))
        connection_text(text='Direct Ethernet · PC 192.168.68.x/24 · Pi 192.168.68.68/24')
        connection_text(text='ssh -N -L 127.0.0.1:8766:127.0.0.1:8766 orangepi@192.168.68.68')
        ttk.Button(connection, text='Refresh Policies', command=lambda: self.submit('policies', self.update_policies),
                   style='Small.TButton').pack(anchor='w')

        joints_tab, _ = self.setup_tab('Joints')
        self.build_joint_fields(joints_tab)
        actions = ttk.Frame(joints_tab, style='Card.TFrame')
        actions.pack(fill='x', pady=(6, 0))
        self.setup_buttons = []
        for index, (label, callback) in enumerate((
            ('Read Joints', self.read_joints), ('Capture Zeros', self.capture_zero),
            ('Save', self.save_calibration), ('Restore', self.restore_calibration),
        )):
            button = ttk.Button(actions, text=label, command=callback, style='Small.TButton')
            row, col = divmod(index, 2)
            button.grid(row=row, column=col, sticky='w', padx=(0, 4), pady=(0, 4))
            self.setup_buttons.append(button)

        imu, imu_text = self.setup_tab('IMU')
        imu_text(textvariable=self.imu_readings)
        for label, operation, notice in (
            ('Record IMU Upright', 'imu_level', 'Upright pose recorded. Tilt the robot forward and record the second pose.'),
            ('Record IMU Forward Tilt', 'imu_forward', 'IMU mount calibration saved.'),
        ):
            button = ttk.Button(imu, text=label, style='Small.TButton',
                                command=lambda op=operation, message=notice: self.command(op, message))
            button.pack(anchor='w', pady=(0, 4))
            self.setup_buttons.append(button)

    def build_joint_fields(self, parent):
        leg = tk.StringVar(value='left')
        selector = ttk.Frame(parent, style='Card.TFrame')
        selector.pack(fill='x', pady=(0, 4))
        tables = {}
        table_area = ttk.Frame(parent, style='Card.TFrame')
        table_area.pack(fill='x')

        def select_leg():
            for side, table in tables.items():
                if side == leg.get():
                    table.pack(fill='x')
                else:
                    table.pack_forget()

        def wrap_joint_names(event, names):
            table = event.widget
            numeric_width = table.grid_bbox(1, 0, 4, 0)[2]
            for label in names:
                label.configure(wraplength=max(1, event.width - numeric_width))

        for side in ('left', 'right'):
            ttk.Radiobutton(selector, text=f'{side.title()} Leg', value=side, variable=leg,
                            command=select_leg).pack(side='left', padx=(0, 8))
            table = tables[side] = ttk.Frame(table_area, style='Card.TFrame')
            table.columnconfigure(0, weight=1)
            joint_labels = []
            columns = ('Joint', 'ID', 'Dir.', 'Zero', 'Reading')
            for col, name in enumerate(columns):
                ttk.Label(table, text=name, style='Muted.TLabel').grid(row=0, column=col, sticky='w')
            for row, name in enumerate((name for name in NAMES if name.startswith(side + '_')), start=1):
                joint = name.split('_', 1)[1].replace('_', ' ').capitalize()
                label = ttk.Label(table, text=joint, style='Card.TLabel')
                label.grid(row=row, column=0, sticky='w')
                joint_labels.append(label)
                values = [tk.StringVar() for _ in range(4)]
                self.fields[name] = values
                for col, width in enumerate((3, 3, 5), start=1):
                    ttk.Entry(table, textvariable=values[col - 1], width=width,
                              font=self.fonts['body']).grid(row=row, column=col, sticky='ew', padx=(0, 2), pady=1)
                ttk.Label(table, textvariable=values[3], width=5, style='Muted.TLabel').grid(row=row, column=4, sticky='w')
            table.bind('<Configure>', lambda event, labels=joint_labels: wrap_joint_names(event, labels))
        select_leg()

    def toggle_setup(self):
        if self.show_setup.get():
            self.setup_panel.grid()
            if self.status and not self.calibration:
                self.submit('calibration', self.populate_calibration)
        else:
            self.setup_panel.grid_remove()

    def populate_calibration(self, calibration):
        self.calibration = calibration
        for key, record in calibration['joints'].items():
            for value, field in zip(self.fields[key], ('id', 'direction', 'zero_count')):
                value.set(record[field])

    def read_joints(self, capture=False):
        try:
            ids = [int(self.fields[name][0].get()) for name in NAMES]
        except ValueError:
            self.notice.set('Enter all 12 servo IDs.')
            return

        def apply(positions):
            for name, count in zip(NAMES, positions):
                self.fields[name][3].set('N/A' if count is None else count)
            if capture and all(count is not None for count in positions):
                for name, count in zip(NAMES, positions):
                    self.fields[name][2].set(count)
                self.notice.set('Zeros captured. Verify directions, limits, and readings before saving.')
            elif capture:
                self.notice.set('Zero capture requires a response from all 12 servos.')

        self.submit('joints', apply, ids=ids)

    def capture_zero(self):
        if messagebox.askokcancel('Capture Zeros', 'Confirm the robot is supported and all 12 joints are at mechanical zero.', parent=self.root):
            self.read_joints(capture=True)

    def save_calibration(self):
        try:
            joints = {
                name: {key: int(value.get()) for key, value in zip(('id', 'direction', 'zero_count'), fields)}
                for name, fields in self.fields.items()
            }
        except ValueError:
            self.notice.set('IDs, directions, and zero counts must be integers.')
            return
        if messagebox.askokcancel('Save Calibration', 'Confirm the IDs, directions, and mechanical zeros of all 12 servos.', parent=self.root):
            self.command('save_calibration', 'Mechanical zeros saved.', joints=joints)

    def restore_calibration(self):
        if not messagebox.askokcancel('Restore Calibration', 'Restore the previously saved mechanical zeros?', parent=self.root):
            return

        def restored(status):
            self.apply_status(status)
            self.submit('calibration', self.populate_calibration)
            self.notice.set('Previous calibration restored.')

        self.submit('restore_calibration', restored)

    def update_policies(self, policies):
        selected = self.selection.get()
        self.installed = {}
        self.options = {}
        self.policy_details = {}
        for entry in policies:
            name = entry.get('name', '')
            if Path(name).name != name or Path(name).suffix != '.npz':
                continue
            path = self.policy_dir / name
            variant = entry.get('hzw_variant')
            error = entry.get('error', '')
            if path.is_file():
                try:
                    policy, _ = walking_policy(path)
                    variant = getattr(policy, 'variant', variant)
                except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
                    error = error or str(exc)
            if variant not in ('with_imu', 'without_imu'):
                continue
            mode = 'With IMU' if variant == 'with_imu' else 'Without IMU'
            label = f'{mode} · {name}'
            self.options[label] = dict(name=name, path=path if path.is_file() else None,
                                       variant=variant, error=error, remote=True)
            self.installed[name] = entry
            self.policy_details[name] = variant
        self.dropdown.configure(values=list(self.options))
        if selected not in self.options:
            selected = next(iter(self.options), '')
        self.selection.set(selected)
        self.select_policy(log=False)

    def refresh_controls(self):
        status = self.status or {}
        selected = self.options.get(self.selection.get())
        if (switches.CHECK_REQUEST_CONSTRAINTS and selected
                and selected['variant'] == 'with_imu'):
            self.support_mode.set('Ground')
        if self.preview_process is not None:
            message = 'Dry Run is running in the local MuJoCo simulator.'
        elif selected is None:
            message = 'Refresh Orange Pi policies to load the With IMU and Without IMU .npz files.'
        elif selected['error']:
            message = selected['error']
        elif self.execution_mode.get() == 'Dry Run' and selected['path'] is None:
            message = 'This .npz is installed on the Orange Pi but is not cached locally for Dry Run.'
        elif self.execution_mode.get() == 'Live Robot' and status.get('state') == 'walking':
            message = 'A walk is in progress.'
        elif self.execution_mode.get() == 'Live Robot':
            message = status.get('walk_problem', '') or 'Live Walk requires mechanical zero and the hardware interlocks.'
            if selected['variant'] == 'with_imu' and self.support_mode.get() != 'Ground':
                message = 'With IMU requires Ground support.'
            elif status.get('walk_ready'):
                message = (f'{selected["name"]} · {self.support_mode.get()} · '
                           f'{self.speed.get()} m/s · {self.duration.get()} s · start tilt ≤ 15°')
        elif selected['path'] is not None:
            message = (f'{selected["variant"].replace("_", " ").title()} · local MuJoCo Dry Run · '
                       f'{self.speed.get()} m/s · {self.duration.get()} s')
        self.policy_status.set(message)
        self.on_button.state(['!disabled'] if status.get('servo') and status.get('torque') is False
                             and status.get('calibrated') and not self.working else ['disabled'])
        self.off_button.state(['!disabled'] if status.get('servo') else ['disabled'])
        valid_speed, valid_duration = self.valid_walk_parameters()
        if self.execution_mode.get() == 'Dry Run':
            can_walk = bool(selected and not selected['error'] and selected['path'] and valid_speed and valid_duration)
            self.walk_button.configure(text='Dry Run Preview')
        else:
            can_walk = bool(
                selected and not selected['error'] and not status.get('simulation')
                and status.get('servo') and status.get('walk_ready') and not self.working
                and valid_speed and valid_duration
                and (not switches.CHECK_REQUEST_CONSTRAINTS or selected['variant'] != 'with_imu'
                     or self.support_mode.get() == 'Ground')
            )
            self.walk_button.configure(text='RL Walk')
        if self.preview_process is not None or not valid_speed or not valid_duration:
            can_walk = False
        self.walk_button.state(['!disabled'] if can_walk else ['disabled'])
        self.dropdown.state(['disabled'] if self.preview_process is not None or self.working else ['!disabled'])
        self.mode_dropdown.state(['disabled'] if self.preview_process is not None or self.working else ['!disabled'])
        self.support_dropdown.state(['disabled'] if self.preview_process is not None or self.working else ['!readonly'])
        for control in (self.speed_input, self.duration_input):
            control.state(['disabled'] if self.preview_process is not None or self.working else ['!disabled'])
        if (switches.CHECK_REQUEST_CONSTRAINTS and selected
                and selected['variant'] == 'with_imu'):
            self.support_dropdown.state(['disabled'])
        editable = status.get('servo') and status.get('state') in ('released', 'unknown', 'fault') and not self.working
        for index, button in enumerate(getattr(self, 'setup_buttons', [])):
            enabled = editable and (index < 4 or status.get('torque') is False)
            button.state(['!disabled'] if enabled else ['disabled'])

    def valid_walk_parameters(self):
        try:
            speed = float(self.speed.get())
            seconds = float(self.duration.get())
        except ValueError:
            return False, False
        valid_speed = math.isfinite(speed) and (
            not switches.CHECK_REQUEST_CONSTRAINTS or .10 <= speed <= .30
        )
        steps = round(seconds / .02) if math.isfinite(seconds) else 0
        valid_duration = steps >= 1 and (
            not switches.CHECK_REQUEST_CONSTRAINTS or
            (steps <= 3000 and math.isclose(steps * .02, seconds, abs_tol=1e-8))
        )
        return valid_speed, valid_duration

    def select_policy(self, log=False):
        selected = self.options.get(self.selection.get())
        if selected and log and self.execution_mode.get() == 'Dry Run':
            line = (f'Dry Run selected · {selected["variant"]} · {selected["name"]} · '
                    f'{self.speed.get()} m/s · {self.duration.get()} s')
            print(line, flush=True)
            self.notice.set(line)
        self.refresh_controls()

    def execution_mode_changed(self):
        selected = self.options.get(self.selection.get())
        if selected:
            mode = 'Dry Run' if self.execution_mode.get() == 'Dry Run' else 'Live Robot'
            print(f'{mode} selected · {selected["name"]}', flush=True)
        self.refresh_controls()

    def apply_status(self, value):
        if value.get('protocol') != PROTOCOL:
            self.poll_error(ValueError('The Orange Pi service version is incompatible with this console.'))
            return
        first = self.status is None
        previous_walk = (self.status or {}).get('walking') or {}
        self.status = value
        if first and self.notice.get() != 'Support the robot before enabling torque.':
            self.notice.set('')
        if self.preview_process is None:
            self.robot_view.set_pose(value.get('joint_angles'), value['simulation'])
        self.last_simulation = value['simulation']
        self.connection.set('Local Simulation' if self.last_simulation else 'Orange Pi Online')
        bus = 'Unavailable'
        if value['servo']:
            bus = 'Ready' if value.get('servo_ready', value['torque'] is not None) else 'Unverified'
        self.servo_status.set(f'Servo bus · {bus}')
        torque = {True: 'On', False: 'Off', None: 'Unknown'}[value['torque']]
        self.torque_status.set(f'Torque · {torque}')
        state = self.STATES.get(value['state'], value['state'])
        walking = value.get('walking') or {}
        if self.walk_log is not None and walking.get('run_id') == self.walk_log_id:
            if walking.get('active'):
                self.walk_log_seen = True
                self.write_walk_log('status', {
                    'state': value.get('state'), 'walking': walking,
                    'imu': value.get('imu'), 'voltage': value.get('voltage'),
                    'torque': value.get('torque'), 'joint_angles': value.get('joint_angles'),
                    'detail': value.get('detail'),
                })
            elif self.walk_log_seen or walking.get('text'):
                self.write_walk_log('finished', {
                    'state': value.get('state'), 'walking': walking,
                    'detail': value.get('detail'),
                })
                self.sync_remote_walk_log(self.walk_log_id, walking.get('log_file'))
                self.close_walk_log()
        elif self.walk_log is not None and value.get('state') == 'fault' and value.get('detail'):
            self.write_walk_log('fault', {'detail': value.get('detail'), 'walking': walking})
            self.sync_remote_walk_log(self.walk_log_id)
            self.close_walk_log()
        if value['state'] == 'walking' and walking.get('active'):
            phase = {'in': 'Preparing', 'walk': 'Running policy', 'out': 'Returning to zero'}.get(walking['phase'])
            if phase:
                state = f'{state} · {phase}'
        if self.preview_process is None:
            self.robot_state.set(state)
        imu = self.update_imu_status(value['imu'], value.get('imu_problem', ''))
        voltage = f'{value["voltage"]:.1f} V' if value['voltage'] is not None else 'Voltage unavailable'
        cal = 'Zeros calibrated' if value['calibrated'] else 'Zeros uncalibrated'
        telemetry = imu if value['state'] == 'imu_only' else f'{cal}   ·   {imu}   ·   {voltage}'
        self.telemetry.set(telemetry)
        if value['detail']:
            self.notice.set(value['detail'])
        elif previous_walk.get('active') and not walking.get('active') and walking.get('text'):
            self.notice.set(walking['text'])
        if self.torque_on_pending:
            self.handle_torque_on_status(value)
        if first:
            self.submit('policies', self.update_policies)
            if self.show_setup.get():
                self.submit('calibration', self.populate_calibration)
        self.refresh_controls()

    def update_imu_status(self, sample, problem):
        if not sample:
            self.imu_readings.set(problem or 'Waiting for live orientation and gyro readings')
            return 'IMU unavailable'
        age = sample['age']
        if age >= .1:
            self.imu_readings.set(f'IMU data stale · {age * 1000:.0f} ms since last sample')
            return 'IMU data stale'

        frame = 'Pelvis frame' if sample['ok'] else 'Sensor frame (mount uncalibrated)'
        roll, pitch, yaw = (math.degrees(sample[axis]) for axis in ('roll', 'pitch', 'yaw'))
        gx, gy, gz = (sample[axis] for axis in ('gx', 'gy', 'gz'))
        self.imu_readings.set(
            f'{frame} · Roll {roll:+.1f}° · Pitch {pitch:+.1f}° · Yaw {yaw:+.1f}°'
            f' · Gyro ({gx:+.2f}, {gy:+.2f}, {gz:+.2f}) rad/s · Age {age * 1000:.0f} ms'
        )
        return f'IMU {math.degrees(sample["tilt"]):.1f}°' if sample['ok'] else 'IMU raw readings'

    def submit(self, op, callback, error_callback=None, **fields):
        future = self.worker.submit(self.link.request, self.endpoint, op, **fields)
        self.pending.append((future, callback, error_callback))

    def drain(self):
        if self.closed:
            return
        while not self.preview_results.empty():
            source, frame = self.preview_results.get_nowait()
            if self.preview_process is not source:
                continue
            if 'joints' in frame:
                self.robot_view.set_pose(frame['joints'], simulated=True, base=frame['base'])
                self.robot_state.set(f'Dry Run · {frame["time"]:.1f} s')
                forward, lateral = frame['distance']
                self.notice.set(f'Forward {forward:+.2f} m · Lateral {lateral:+.3f} m')
            else:
                self.preview_process = None
                self.notice.set(frame.get('done') or frame['error'])
                if self.status is not None:
                    self.apply_status(self.status)
                self.refresh_controls()
        for item in self.pending[:]:
            future, callback, error_callback = item
            if not future.done():
                continue
            self.pending.remove(item)
            try:
                result = future.result()
            except (OSError, ValueError, RuntimeError) as exc:
                if error_callback:
                    error_callback(exc)
                else:
                    self.notice.set(str(exc))
            else:
                callback(result)
        self.root.after(50, self.drain)

    def poll(self):
        if self.closed:
            return
        if not self.polling and not self.working:
            self.polling = True
            self.submit('status', self.poll_ok, self.poll_error)
        self.root.after(350, self.poll)

    def poll_ok(self, value):
        self.polling = False
        self.apply_status(value)

    def poll_error(self, exc):
        self.polling = False
        self.status = None
        self.stop_preview()
        self.robot_view.set_pose()
        label = 'Local Simulation Offline' if self.last_simulation else 'Orange Pi Offline'
        self.connection.set(label)
        self.robot_state.set('Status unavailable')
        self.servo_status.set('Servo bus · Unknown')
        self.torque_status.set('Torque · Unknown')
        self.telemetry.set('IMU unavailable')
        self.imu_readings.set('Waiting for the Orange Pi service')
        self.notice.set(str(exc))
        if self.walk_log is not None:
            self.write_walk_log('connection_lost', {'error': str(exc)})
            self.close_walk_log()
        if self.torque_on_pending:
            self.torque_on_pending = False
            self.report_torque_on(f'Confirmation lost · {exc}')
        self.refresh_controls()

    def change_endpoint(self):
        value = self.address.get().strip()
        if not value:
            self.notice.set('Enter the Orange Pi service address.')
            return
        if self.working or self.polling:
            self.root.after(150, self.change_endpoint)
            return
        self.stop_preview()
        self.endpoint = value
        self.last_simulation = None
        self.poll_error('Checking service…')
        self.connection.set('Connecting…')
        self.calibration = {}
        self.update_policies([])
        self.polling = True
        self.submit('status', self.poll_ok, self.poll_error)

    def command(self, op, message='', **fields):
        if self.working and op != 'torque_off':
            return
        if op == 'torque_off':
            self.stop_preview()
            if self.torque_on_pending:
                self.torque_on_pending = False
                self.report_torque_on('Interrupted by Torque Off request.')
        elif op == 'torque_on':
            self.torque_on_moving = False
            self.report_torque_on('Request sent · waiting for the Orange Pi.')
        self.working = True
        self.refresh_controls()

        def done(status):
            self.working = False
            if op == 'walk':
                self.write_walk_log('accepted', {
                    'state': status.get('state'), 'detail': status.get('detail'),
                    'walking': status.get('walking'),
                })
            if op == 'torque_on':
                self.torque_on_pending = True
            self.notice.set(message or ('Torque release confirmed on all 12 servos.' if op == 'torque_off' and status['torque'] is False else ''))
            self.apply_status(status)

        def failed(exc):
            self.working = False
            if op == 'walk':
                self.write_walk_log('request_failed', {'error': str(exc)})
                self.sync_remote_walk_log(self.walk_log_id)
                self.close_walk_log()
            if isinstance(exc, OSError):
                self.poll_error(exc)
            else:
                self.notice.set(str(exc))
                self.refresh_controls()
            if op == 'torque_on':
                result = 'Unconfirmed' if isinstance(exc, OSError) else 'Failed'
                self.report_torque_on(f'{result} · {exc}')

        self.submit(op, done, failed, **fields)

    def torque_on(self):
        if messagebox.askokcancel(
            'Torque On',
            'The joints will move slowly to mechanical zero. Confirm the robot is supported '
            'and the mounted IMU tilt is within 15°.', parent=self.root,
        ):
            self.command('torque_on')

    def report_torque_on(self, text):
        message = f'Torque On · {text}'
        self.notice.set(message)
        print(message, flush=True)

    def handle_torque_on_status(self, status):
        state = status['state']
        if state == 'positioning':
            message = 'Moving to mechanical zero.'
            if not self.torque_on_moving:
                self.report_torque_on(message)
            elif not status.get('detail'):
                self.notice.set(f'Torque On · {message}')
            self.torque_on_moving = True
            return
        self.torque_on_pending = False
        if state == 'standing' and status['torque'] is True:
            self.report_torque_on('Confirmed · standing at mechanical zero.')
        else:
            detail = status.get('detail') or self.STATES.get(state, state)
            self.report_torque_on(f'Could not confirm standing · {detail}')

    def walk(self):
        entry = self.options.get(self.selection.get())
        if self.walk_button.instate(['disabled']):
            return
        if entry is None:
            return
        speed = float(self.speed.get())
        seconds = float(self.duration.get())
        support = self.support_mode.get().lower()
        if self.execution_mode.get() == 'Dry Run':
            self.start_preview(entry, speed, seconds)
            return
        if (switches.CHECK_REQUEST_CONSTRAINTS and entry['variant'] == 'with_imu'
                and support != 'ground'):
            self.notice.set('With IMU requires Ground support.')
            return
        if not messagebox.askokcancel(
            'Start Live RL Walk',
            f'Run {entry["name"]} on the robot at {speed:.2f} m/s for {seconds:.2f} s?\n'
            f'Support mode: {self.support_mode.get()}. Confirm the robot is supported, '
            'standing at mechanical zero, and the mounted IMU tilt is within 15°.',
            parent=self.root,
        ):
            return
        line = (f'RL Walk request · {entry["name"]} · support={support} · '
                f'speed={speed:.2f} m/s · duration={seconds:.2f} s')
        print(line, flush=True)
        run_id = datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')
        self.open_walk_log(run_id, {
            'policy': entry['name'], 'variant': entry['variant'], 'support': support,
            'speed_m_s': speed, 'duration_s': seconds, 'endpoint': self.endpoint,
        })
        self.notice.set('RL Walk · Request sent · waiting for Orange Pi preflight.')
        self.command(
            'walk', 'RL Walk accepted by Orange Pi.',
            name=entry['name'], support=support, forward=speed, seconds=seconds, run_id=run_id,
        )

    def open_walk_log(self, run_id, request):
        self.close_walk_log()
        directory = HERE / 'LOGS'
        directory.mkdir(parents=True, exist_ok=True)
        self.walk_log_path = directory / f'rl_walk_{run_id}.jsonl'
        self.walk_log_id = run_id
        self.walk_log_seen = False
        self.walk_sync_started = False
        self.walk_log = self.walk_log_path.open('a', encoding='utf-8', buffering=1)
        self.write_walk_log('request', request)
        print(f'RL Walk local log · {self.walk_log_path}', flush=True)

    def write_walk_log(self, event, data):
        if self.walk_log is None:
            return
        record = {
            'timestamp_local': datetime.now().astimezone().isoformat(timespec='milliseconds'),
            'run_id': self.walk_log_id, 'event': event, 'data': data,
        }
        try:
            self.walk_log.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')
            self.walk_log.flush()
        except OSError as exc:
            print(f'RL Walk local log write failed: {exc}', flush=True)
            self.close_walk_log()

    def close_walk_log(self):
        if self.walk_log is not None:
            self.walk_log.close()
        self.walk_log = None

    def sync_remote_walk_log(self, run_id, csv_path=None):
        if self.walk_sync_started or not run_id:
            return
        self.walk_sync_started = True
        local_dir = HERE / 'LOGS'
        target = self.ssh_target
        remote_dir = self.remote_dir
        if not remote_dir.startswith('/'):
            remote_dir = '~/' + remote_dir.lstrip('/')
        sources = [f'{remote_dir}/LOGS/policy_{run_id}_events.jsonl']
        if csv_path:
            sources.insert(0, csv_path)

        def copy_logs():
            for source in sources:
                destination = local_dir / Path(source).name
                try:
                    result = subprocess.run(
                        ['scp', '-q', '-o', 'BatchMode=yes', f'{target}:{source}', str(destination)],
                        capture_output=True, text=True, timeout=20,
                    )
                    if result.returncode:
                        raise OSError(result.stderr.strip() or f'scp exited {result.returncode}')
                    print(f'Orange Pi policy log copied · {destination}', flush=True)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    print(f'Orange Pi policy log copy failed · {source} · {exc}', flush=True)

        threading.Thread(target=copy_logs, name=f'walk-log-copy-{run_id}', daemon=True).start()

    def start_preview(self, entry, speed, seconds):
        path = entry['path']
        if path is None or not path.is_file():
            self.notice.set('The selected .npz is not cached locally for Dry Run.')
            return
        line = (f'Dry Run started · {entry["name"]} · '
                f'{speed:.2f} m/s · {seconds:.2f} s · actuator output disabled')
        print(line, flush=True)
        try:
            process = subprocess.Popen(
                [sys.executable, '-u', str(HERE / 'hzw_preview.py'), str(path.resolve()),
                 '--speed', f'{speed:.2f}', '--seconds', f'{seconds:.2f}'],
                cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )
        except OSError as exc:
            self.notice.set(f'Unable to start Dry Run: {exc}')
            return
        self.preview_process = process
        self.robot_state.set('Loading Dry Run')
        self.notice.set(line)
        self.refresh_controls()
        threading.Thread(target=self.read_preview, args=(process,), daemon=True,
                         name='thubo-hzw-preview').start()

    def read_preview(self, process):
        result = {'error': 'The Dry Run exited before producing a result.'}
        prefix = 'THUBO_PREVIEW '
        try:
            with process.stdout:
                for line in process.stdout:
                    if not line.startswith(prefix):
                        continue
                    frame = json.loads(line[len(prefix):])
                    if 'joints' in frame:
                        self.preview_results.put((process, frame))
                    else:
                        result = frame
        except (OSError, ValueError) as exc:
            result = {'error': f'Unable to read Dry Run: {exc}'}
        finally:
            process.wait()
        self.preview_results.put((process, result))

    def stop_preview(self):
        process = self.preview_process
        self.preview_process = None
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass

    def close(self):
        self.closed = True
        if self.walk_log is not None:
            self.write_walk_log('gui_closed', {'note': 'Local monitoring ended.'})
            self.close_walk_log()
        self.stop_preview()
        self.robot_view.close()
        self.worker.submit(self.link.close)
        self.worker.shutdown(wait=False)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint', default=f'127.0.0.1:{PORT}')
    parser.add_argument('--policy-dir', type=Path, default=HERE / 'POLICY')
    parser.add_argument('--ssh-target', default=os.environ.get('THUBO_SSH_TARGET') or 'orangepi@192.168.68.68')
    parser.add_argument('--remote-dir', default=os.environ.get('THUBO_REMOTE_DIR') or 'workspace/RAINBOW_I35_deploy_phh')
    args = parser.parse_args()
    root = tk.Tk()
    App(root, args.endpoint, args.policy_dir, args.ssh_target, args.remote_dir)
    root.mainloop()
    return 0


if __name__ == '__main__':
    sys.exit(main())
