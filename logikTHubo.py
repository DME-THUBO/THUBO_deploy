"""The single THUBO I35 operator window."""

import argparse
import json
import math
import queue
import socket
import subprocess
import sys
import threading
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, font, messagebox, ttk
from zipfile import BadZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'HARDWARE'))

from operator_policy import (
    HZW_WOIMU_EXPERIMENT, checkpoint_experiment, default_checkpoint, default_no_imu_checkpoint, inspect_actor,
)
from operator_service import PORT, PROTOCOL
from robot_core import NAMES, POL_TMAX
from robot_view import RobotView
from joint_panel import JointPanel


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

    def __init__(self, root, endpoint, checkpoint):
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
        self.closed = False
        self.status = None
        self.installed = {}
        self.options = {}
        self.checkpoint = checkpoint
        self.with_imu_checkpoint = default_checkpoint()
        self.no_imu_checkpoint = default_no_imu_checkpoint()
        self.inspected_checkpoint = None
        self.inspection = ''
        self.inspection_results = queue.SimpleQueue()
        self.local_policy_inputs = None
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
        title = ttk.Frame(side)
        title.grid(row=0, sticky='ew')
        self.zeros = JointPanel(page, self)
        self.zero_button = ttk.Button(title, text='Joint Calibration', style='Small.TButton',
                                      command=self.zeros.show)
        self.zero_button.pack(side='right')
        ttk.Label(title, text='THUBO I35', style='Title.TLabel').pack(side='left')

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
        self.dropdown.bind('<<ComboboxSelected>>', lambda event: self.select_policy())
        self.vx = tk.StringVar(value='0.10')
        self.duration = tk.StringVar(value='1.20')
        self.support = tk.StringVar(value='Suspended')
        self.hzw_controls = ttk.Frame(policy, style='Card.TFrame')
        self.hzw_controls.grid(row=2,sticky='ew',pady=(6,0))
        self.mode_box = ttk.Combobox(self.hzw_controls,values=('Suspended','Ground'),
                                     state='readonly',textvariable=self.support,width=12)
        self.hzw_controls.columnconfigure(1,weight=1)
        self.mode_box.grid(row=0,column=0,columnspan=2,sticky='ew')
        self.mode_box.bind('<<ComboboxSelected>>',lambda event:self.refresh_controls())
        self.speed_box = ttk.Spinbox(self.hzw_controls,from_=.10,to=.30,increment=.01,
                                     format='%.2f',textvariable=self.vx,width=7)
        self.duration_box = ttk.Spinbox(self.hzw_controls,from_=.02,to=POL_TMAX,increment=.02,
                                        format='%.2f',textvariable=self.duration,width=7)
        for row,(label,widget) in enumerate((('Speed (m/s)',self.speed_box),
                                             ('Walk time (s)',self.duration_box)),1):
            ttk.Label(self.hzw_controls,text=label,style='Muted.TLabel').grid(row=row,column=0,sticky='w')
            widget.grid(row=row,column=1,sticky='ew',padx=(8,0),pady=(4,0))
        self.walk_button = ttk.Button(policy, text='RL Walk', command=self.walk, style='Primary.TButton')
        self.walk_button.grid(row=3, sticky='ew', pady=(6, 0))
        policy_label = ttk.Label(policy, textvariable=self.policy_status, style='Muted.TLabel', wraplength=240)
        policy_label.grid(row=4, sticky='w', pady=(6, 0))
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
        ttk.Button(connection, text='Open Local Policy', command=self.choose_file,
                   style='Small.TButton').pack(anchor='w', pady=(0, 4))
        ttk.Button(connection, text='Refresh Policies', command=lambda: self.submit('policies', self.update_policies),
                   style='Small.TButton').pack(anchor='w')

        joints_tab, _ = self.setup_tab('Joints')
        self.build_joint_fields(ttk.Frame(joints_tab))
        actions = ttk.Frame(joints_tab, style='Card.TFrame')
        actions.pack(fill='x', pady=(6, 0))
        self.setup_buttons = []
        for index, (label, callback) in enumerate((
            ('관절 영점 화면', self.zeros.show), ('Restore', self.restore_calibration),
        )):
            button = ttk.Button(actions, text=label, command=callback, style='Small.TButton')
            row, col = divmod(index, 2)
            button.grid(row=row, column=col, sticky='w', padx=(0, 4), pady=(0, 4))
            self.setup_buttons.append(button)

        imu, imu_text = self.setup_tab('IMU')
        imu_text(textvariable=self.imu_readings)
        self.imu_zero_button = ttk.Button(
            imu, text='Zero IMU Level', command=self.zero_imu_level, style='Small.TButton')
        self.imu_zero_button.pack(anchor='w', pady=(0, 4))
        self.setup_buttons.append(self.imu_zero_button)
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
        self.zeros.telemetry()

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
        if (self.status or {}).get('zero_calibration'):
            self.zeros.show()
            self.zeros.request('capture')
            return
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

    def choose_file(self):
        if self.preview_process is not None:
            return
        path = filedialog.askopenfilename(parent=self.root, filetypes=[('Policy', '*.pt *.npz')])
        if path:
            self.checkpoint = Path(path)
            self.update_policies(list(self.installed.values()), select_local=True)

    def select_policy(self):
        selected = self.options.get(self.selection.get())
        if isinstance(selected, Path) and selected != self.inspected_checkpoint:
            self.inspect(selected)
        else:
            self.refresh_controls()

    def inspect(self, path):
        self.inspected_checkpoint = path
        self.local_policy_inputs = None
        self.inspection = 'Reading local policy.'
        self.refresh_controls()

        def run():
            inputs = None
            try:
                inputs, iteration, peak = inspect_actor(path)
                step = '' if iteration is None else f' · Iteration {iteration}'
                purpose = 'Local training checkpoint' if path.suffix == '.pt' else 'Local policy'
                message = f'{purpose} · {inputs} → 12{step}\nZero-input output peak {peak:.3f}'
            except (OSError, ValueError, RuntimeError, TypeError, KeyError, ImportError, IndexError, EOFError, BadZipFile) as exc:
                message = f'Unable to read policy · {exc}'
            self.inspection_results.put((path, message, inputs))

        threading.Thread(target=run, daemon=True, name='thubo-policy').start()

    def update_policies(self, policies, select_local=False):
        selected = self.selection.get()
        self.installed = {entry['name']: entry for entry in policies}
        self.options = {}
        for path in (self.checkpoint, self.with_imu_checkpoint, self.no_imu_checkpoint):
            if path is not None:
                mode = 'Without IMU' if checkpoint_experiment(path) == HZW_WOIMU_EXPERIMENT else 'With IMU'
                self.options.setdefault(f'{mode} · {path.name} · Local', path)
        for entry in policies:
            mode = 'Without IMU' if entry.get('hzw_variant')=='without_imu' else 'With IMU'
            self.options.setdefault(f'{mode} · {entry["name"]}', entry)
        self.dropdown.configure(values=list(self.options))
        if select_local or selected not in self.options:
            selected = next(iter(self.options), 'No local policy')
        self.selection.set(selected)
        if select_local:
            self.inspected_checkpoint = None
        self.select_policy()

    def refresh_controls(self):
        status = self.status or {}
        self.zeros.refresh()
        selected = self.options.get(self.selection.get())
        if self.preview_process is not None:
            message = 'Local HZW preview is running.'
        elif isinstance(selected, Path):
            message = self.inspection if selected == self.inspected_checkpoint else 'Reading local policy.'
            if self.local_preview_ready(selected) and status.get('simulation'):
                message += '\nPreview starts at mechanical zero.'
            elif status and not status.get('simulation'):
                message += '\nFor robot walking, select an installed deployment .npz.'
        elif selected is None:
            message = 'Open a local policy or select an installed deployment .npz.'
        elif selected['error']:
            message = selected['error']
        elif status.get('state') == 'walking':
            message = 'A walk is in progress.'
        elif status.get('state') == 'fault':
            message = status.get('detail') or 'Controller fault. Check the Orange Pi status.'
        elif status.get('walk_ready'):
            message = f'{selected["name"]} ready.'
        elif status.get('state') == 'positioning':
            message = 'Moving to the saved standing pose.'
        elif status.get('state') == 'released':
            message = status.get('start_problem') or 'Torque released.'
        else:
            message = status.get('walk_problem') or status.get('detail') or 'Waiting for controller status.'
        variant = selected.get('hzw_variant') if isinstance(selected,dict) else None
        unsupported = variant=='with_imu' and self.support.get()!='Ground'
        if variant:
            self.hzw_controls.grid()
            if unsupported:
                message = 'With IMU requires ground contact. Select Without IMU for suspension.'
            elif status.get('calibrated') is False and status.get('state') != 'fault':
                message = 'Joint Calibration · save the 12 joint zeros.'
        else:
            self.hzw_controls.grid_remove()
        self.policy_status.set(message)
        self.on_button.state(['!disabled'] if status.get('servo') and status.get('torque') is False
                             and status.get('calibrated') and not status.get('start_problem')
                             and not self.working and self.zeros.draft is None else ['disabled'])
        self.off_button.state(['!disabled'] if status.get('servo') else ['disabled'])
        deployable = isinstance(selected, dict) and not selected['error']
        local_preview = status.get('simulation') and self.local_preview_ready(selected)
        can_walk = (deployable or local_preview) and not unsupported and status.get('servo') and status.get('walk_ready') and not self.working
        self.walk_button.configure(text='RL Walk Preview' if status.get('simulation') else 'RL Walk')
        self.walk_button.state(['!disabled'] if can_walk and self.preview_process is None else ['disabled'])
        self.dropdown.state(['disabled'] if self.preview_process is not None else ['!disabled'])
        editable = status.get('servo') and status.get('state') in ('released', 'unknown', 'fault') and not self.working
        for index, button in enumerate(getattr(self, 'setup_buttons', [])):
            enabled = editable and status.get('torque') is False
            button.state(['!disabled'] if enabled else ['disabled'])
        imu = status.get('imu') or {}
        ready = status.get('state') == 'released' and status.get('torque') is False and imu.get('ok')
        self.imu_zero_button.state(['!disabled'] if ready and not self.working else ['disabled'])

    def zero_imu_level(self):
        if messagebox.askokcancel('Zero IMU Level',
                'Is the pelvis physically level and held still? This saves the current level without moving the robot.',
                parent=self.root, default='cancel'):
            self.command('imu_zero_level', 'IMU level saved.')

    def local_preview_ready(self, selected):
        return isinstance(selected, Path) and selected == self.inspected_checkpoint and self.local_policy_inputs == 49

    def apply_status(self, value):
        if value.get('protocol') != PROTOCOL:
            self.poll_error(ValueError('The Orange Pi service version is incompatible with this console.'))
            return
        first = self.status is None
        previous_walk = (self.status or {}).get('walking') or {}
        self.status = value
        if first and self.notice.get() != 'Support the robot before enabling torque.':
            self.notice.set('')
        if not value['simulation'] or value['state'] != 'standing':
            self.stop_preview()
        if self.preview_process is None:
            self.robot_view.set_pose(value.get('joint_angles'), value['simulation'])
        self.last_simulation = value['simulation']
        self.connection.set('Local Simulation' if self.last_simulation else 'Orange Pi Online')
        bus = 'Unavailable'
        if value['servo']:
            bus = 'Ready' if value.get('servo_ready', value['torque'] is not None) else 'Unverified'
        self.servo_status.set(f'Servo bus · {bus}')
        if 'servos' in value:
            self.servo_status.set(f"Servo bus · {len(value['servos'])}/12 responding")
        torque = {True: 'On', False: 'Off', None: 'Unknown'}[value['torque']]
        self.torque_status.set(f'Torque · {torque}')
        state = self.STATES.get(value['state'], value['state'])
        walking = value.get('walking') or {}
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
        if first:
            self.submit('policies', self.update_policies)
            if self.show_setup.get() or self.zeros.active:
                self.submit('calibration', self.populate_calibration)
        self.zeros.telemetry()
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
        while not self.inspection_results.empty():
            path, message, inputs = self.inspection_results.get_nowait()
            if path == self.inspected_checkpoint:
                self.inspection = message
                self.local_policy_inputs = inputs
                self.refresh_controls()
        while not self.preview_results.empty():
            source, frame = self.preview_results.get_nowait()
            if self.preview_process is not source:
                continue
            if 'joints' in frame:
                self.robot_view.set_pose(frame['joints'], simulated=True, base=frame['base'])
                self.robot_state.set(f'Local HZW preview · {frame["time"]:.1f} s')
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
        self.calibration = {}
        self.zeros.reset('Connection lost. Capture again after reconnecting.')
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
        self.working = True
        self.refresh_controls()

        def done(status):
            self.working = False
            self.notice.set(message or ('Torque release confirmed on all 12 servos.' if op == 'torque_off' and status['torque'] is False else ''))
            self.apply_status(status)

        def failed(exc):
            self.working = False
            if isinstance(exc, (OSError, ValueError)):
                self.poll_error(exc)
            else:
                self.notice.set(str(exc))
                self.refresh_controls()

        self.submit(op, done, failed, **fields)

    def torque_on(self):
        if messagebox.askokcancel('Torque On', 'The joints will move slowly to mechanical zero. Confirm the robot is supported.', parent=self.root):
            self.command('torque_on', 'Moving to mechanical zero.')

    def hzw_parameters(self,entry):
        from hzw_stream import validate_speed, duration_steps
        try:
            speed = float(self.vx.get())
            seconds = float(self.duration.get())
        except ValueError:
            raise ValueError('Enter numbers for speed and walk time.') from None
        validate_speed(speed)
        duration_steps(seconds)
        if not self.status.get('adjustable_hzw') and seconds != 1.2:
            raise ValueError('This Pi service supports only 1.2 s.')
        return dict(name=entry['name'],forward=speed,seconds=seconds,support=self.support.get().lower())

    def walk(self):
        entry = self.options.get(self.selection.get())
        if self.walk_button.instate(['disabled']):
            return
        if isinstance(entry, dict) and not entry['error']:
            if entry.get('hzw_variant'):
                try:
                    fields = self.hzw_parameters(entry)
                except ValueError as exc:
                    self.notice.set(str(exc))
                    return
                support = fields['support']
                if entry['hzw_variant']=='with_imu' and support!='ground':
                    return
                detail = ('Both feet clear and the suspension secured' if support=='suspended'
                          else 'Both feet in contact on level ground for the start')
                if not messagebox.askokcancel('Confirm physical motion',
                        f'{detail}? Confirm a clear area and a person at the power cutoff.\n'
                        f'{entry["name"]} · {fields["forward"]:g} m/s · {fields["seconds"]:g} s plus transitions.',
                        parent=self.root,default='cancel'):
                    return
                self.command('walk','HZW velocity trial requested.',**fields)
                return
            self.command('walk', 'RL Walk started.', name=entry['name'])
        elif self.status and self.status['simulation'] and self.local_preview_ready(entry):
            self.start_preview(entry)

    def start_preview(self, checkpoint):
        try:
            process = subprocess.Popen(
                [sys.executable, '-u', str(HERE / 'hzw_preview.py'), str(checkpoint.resolve())],
                cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )
        except OSError as exc:
            self.notice.set(f'Unable to start HZW preview: {exc}')
            return
        self.preview_process = process
        self.robot_state.set('Loading HZW preview')
        self.notice.set('Using the local training simulator.')
        self.refresh_controls()
        threading.Thread(target=self.read_preview, args=(process,), daemon=True,
                         name='thubo-hzw-preview').start()

    def read_preview(self, process):
        result = {'error': 'The HZW preview exited before producing a result.'}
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
            result = {'error': f'Unable to read HZW preview: {exc}'}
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
        self.stop_preview()
        self.robot_view.close()
        self.worker.submit(self.link.close)
        self.worker.shutdown(wait=False)
        self.root.destroy()


class WalkingConsole(App):
    """Start with the installed suspended-test profile and wait for the operator."""
    pending_walk = None

    def refresh_controls(self):
        status = self.status or {}
        ground = self.support.get() == 'Ground' and status.get('allow_ground')
        if ground:
            self.status = {**status, 'start_problem':status.get('ground_start_problem'),
                           'walk_ready':status.get('ground_walk_ready'),
                           'walk_problem':status.get('ground_walk_problem')}
        try:
            super().refresh_controls()
        finally:
            if ground:
                status_for_mode = self.status
                self.status = status
                status = status_for_mode
        if not status.get('suspended_test'):
            return
        entry = self.options.get(self.selection.get())
        busy = self.pending_walk is not None or self.working or status.get('state') in ('walking','positioning')
        for widget in (self.dropdown, self.mode_box, self.speed_box, self.duration_box):
            widget.state(['disabled'] if busy else ['!disabled'])
        if self.pending_walk:
            self.walk_button.configure(text='Positioning · Torque Off cancels')
            self.walk_button.state(['disabled'])
            return
        if not isinstance(entry,dict) or entry.get('error') or status.get('simulation'):
            return
        self.walk_button.configure(text='Start Ground walking' if ground else 'Start suspended test')
        reason = ''
        if status.get('state') == 'fault':
            reason = status.get('detail') or 'Controller fault.'
        elif not ground and (entry.get('hzw_variant') != 'without_imu' or self.support.get() != 'Suspended'):
            reason = 'Suspended requires Without IMU. Select Ground for With IMU.' if status.get('allow_ground') else 'Pi in suspended mode · select Suspended and Without IMU.'
        elif self.zeros.draft is not None:
            reason = 'Joint Calibration · save the draft or discard it to use the saved zeros.'
        elif status.get('state') == 'released':
            if self.on_button.instate(['disabled']):
                reason = status.get('start_problem') or self.policy_status.get() or 'Waiting for controller status.'
        elif not status.get('walk_ready'):
            reason = status.get('walk_problem') or self.policy_status.get()
        ready = not busy and not reason and self.preview_process is None
        self.walk_button.state(['!disabled'] if ready else ['disabled'])
        if reason:
            self.policy_status.set(reason)
        elif ready:
            self.policy_status.set(f'0.10–0.30 m/s · 0.02–{POL_TMAX:g} s plus transitions. Ends holding zero.')

    def walk(self):
        if self.pending_walk or self.walk_button.instate(['disabled']):
            return
        if not (self.status or {}).get('suspended_test') or self.status.get('simulation'):
            return super().walk()
        try:
            fields = self.hzw_parameters(self.options[self.selection.get()])
        except ValueError as exc:
            self.notice.set(str(exc))
            return
        if self.status['state'] == 'released':
            self.pending_walk = fields
            self.command('torque_on','Moving to zero')
        elif self.status.get('ground_walk_ready' if fields['support']=='ground' else 'walk_ready'):
            self.command('walk','Walking requested',**fields)

    def command(self,op,*args,**kwargs):
        if op=='torque_off':
            self.pending_walk = None
        elif op=='torque_on' and (self.status or {}).get('allow_ground') and self.support.get()=='Ground':
            kwargs['support'] = 'ground'
        super().command(op,*args,**kwargs)

    def submit(self,op,callback,error_callback=None,**fields):
        if self.pending_walk and op=='torque_on':
            def failed(exc):
                self.pending_walk = None
                error_callback(exc)
            return super().submit(op,callback,failed,**fields)
        return super().submit(op,callback,error_callback,**fields)

    def change_endpoint(self):
        if not self.pending_walk:
            super().change_endpoint()

    def poll_error(self,exc):
        self.pending_walk = None
        super().poll_error(exc)

    def apply_status(self,value):
        super().apply_status(value)
        if not self.pending_walk or self.working:
            return
        if value.get('state')=='positioning':
            return
        fields, self.pending_walk = self.pending_walk, None
        ground = fields['support']=='ground'
        ready = value.get('ground_walk_ready' if ground else 'walk_ready')
        allowed = value.get('allow_ground') if ground else value.get('suspended_test')
        if ready and allowed and value.get('torque') is True:
            self.command('walk','Walking requested',**fields)
        else:
            self.refresh_controls()
            self.notice.set(value.get('detail') or value.get('walk_problem') or 'Positioning cancelled.')

    def inspect(self,path):
        self.inspected_checkpoint=path
        self.local_policy_inputs=None
        self.inspection='Select a Pi policy'
        self.refresh_controls()

    def update_policies(self, policies, select_local=False):
        if not policies and not select_local:
            self.initial_selection=False
        super().update_policies(policies,select_local)
        if policies and not select_local and not getattr(self,'initial_selection',False):
            for name,item in self.options.items():
                if (isinstance(item,dict) and item.get('hzw_variant')=='without_imu'
                        and not item.get('error')):
                    self.initial_selection=True
                    self.selection.set(name)
                    self.select_policy()
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint', default=f'127.0.0.1:{PORT}')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--control', action='store_true', help='Use the physical I35 walking console')
    args = parser.parse_args()
    root = tk.Tk()
    console = WalkingConsole if args.control else App
    console(root, args.endpoint, args.checkpoint or default_checkpoint())
    root.mainloop()
    return 0


if __name__ == '__main__':
    sys.exit(main())
