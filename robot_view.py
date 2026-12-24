"""Read-only MuJoCo viewport for the THUBO joint pose."""

import tkinter as tk
from pathlib import Path
from tkinter import ttk


MODEL_PATH = Path(__file__).resolve().parent / 'MODEL_I35_FOOT88' / 'thubo_i35.xml'
WIDTH, HEIGHT = 220, 180


class RobotView(ttk.Frame):
    def __init__(self, parent, joints):
        super().__init__(parent, padding=12, style='Card.TFrame')
        self.joints = joints
        self.renderer = None
        self.pose = None
        self.base_pose = None
        self.image = None
        self.drag = None
        self.redraw = None
        self.frame_size = None
        self.resize = None

        header = ttk.Frame(self, style='Card.TFrame')
        header.pack(fill='x')
        ttk.Label(header, text='Robot Model', style='Card.TLabel').pack(side='left')
        ttk.Button(header, text='Reset View', command=self.reset_view,
                   style='Small.TButton').pack(side='right')

        self.canvas = tk.Canvas(self, width=WIDTH, height=HEIGHT, background='#e5edf7',
                                highlightthickness=0)
        self.canvas.pack(fill='both', expand=True, pady=(6, 4))
        self.canvas.bind('<Configure>', self.on_resize)
        self.canvas.bind('<ButtonPress-1>', self.begin_orbit)
        self.canvas.bind('<B1-Motion>', self.orbit)
        self.canvas.bind('<MouseWheel>', self.zoom)
        self.canvas.bind('<Button-4>', self.zoom)
        self.canvas.bind('<Button-5>', self.zoom)
        self.canvas_image = self.canvas.create_image(0, 0, anchor='nw')
        self.caption = ttk.Label(self, text='Loading I35 model…', style='Muted.TLabel', wraplength=WIDTH)
        self.caption.pack(anchor='w')
        self.after_idle(self.load)

    def load(self):
        try:
            import mujoco as mj
            from PIL import Image, ImageTk

            self.mj = mj
            self.Image = Image
            self.ImageTk = ImageTk
            self.model = mj.MjModel.from_xml_path(str(MODEL_PATH))
            self.data = mj.MjData(self.model)
            self.addresses = [int(self.model.joint(name).qposadr[0]) for name in self.joints]
            root_address = int(self.model.joint('root').qposadr[0])
            self.root_positions = slice(root_address, root_address + 7)
            self.neutral_base = self.model.qpos0[self.root_positions].copy()
            self.camera = mj.MjvCamera()
            self.options = mj.MjvOption()
            self.options.sitegroup[:] = 0
            self.resize_renderer()
            self.reset_view()
        except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
            self.caption.configure(text='Model preview unavailable.')
            self.canvas.create_text(WIDTH / 2, HEIGHT / 2, text=str(exc), width=WIDTH - 32,
                                    fill='#15263a', justify='center')

    def on_resize(self, event):
        self.caption.configure(wraplength=event.width)
        if self.resize is not None:
            self.after_cancel(self.resize)
        if self.renderer is not None:
            self.resize = self.after(100, self.resize_renderer)

    def resize_renderer(self):
        self.resize = None
        width, height = max(2, self.canvas.winfo_width()), max(2, self.canvas.winfo_height())
        limits = self.model.vis.global_
        scale = min(1., limits.offwidth / width, limits.offheight / height)
        size = (max(2, int(width * scale)), max(2, int(height * scale)))
        if size != self.frame_size:
            if self.renderer is not None:
                self.renderer.close()
            self.renderer = self.mj.Renderer(self.model, height=size[1], width=size[0])
            self.frame_size = size
        self.schedule_draw()

    def set_pose(self, angles=None, simulated=False, base=None):
        pose = tuple(angles) if angles is not None else None
        source = 'Neutral pose preview'
        base_pose = tuple(base) if base is not None else None
        if base_pose is not None:
            source = 'Simulated pelvis and joint pose'
        elif pose is not None:
            source = 'Simulated joint readings' if simulated else 'Live joint readings'
        if self.renderer is not None:
            self.caption.configure(text=f'{source} · Drag to orbit · Scroll to zoom')
        if pose != self.pose or base_pose != self.base_pose:
            self.pose = pose
            self.base_pose = base_pose
            self.schedule_draw()

    def reset_view(self):
        if self.renderer is None:
            return
        self.camera.azimuth = 135
        self.camera.elevation = -13
        self.camera.distance = 1.02
        self.camera.lookat[:] = (0., 0., .23)
        self.schedule_draw()

    def begin_orbit(self, event):
        self.drag = (event.x, event.y)

    def orbit(self, event):
        if self.renderer is None or self.drag is None:
            return
        x, y = self.drag
        self.drag = (event.x, event.y)
        self.camera.azimuth = (self.camera.azimuth - .6 * (event.x - x)) % 360
        self.camera.elevation = min(80, max(-80, self.camera.elevation + .6 * (event.y - y)))
        self.schedule_draw()

    def zoom(self, event):
        if self.renderer is None:
            return
        closer = event.num == 4 or event.delta > 0
        self.camera.distance = min(2.5, max(.38, self.camera.distance * (.9 if closer else 1 / .9)))
        self.schedule_draw()

    def schedule_draw(self):
        if self.renderer is not None and self.redraw is None:
            self.redraw = self.after_idle(self.draw)

    def draw(self):
        self.redraw = None
        self.data.qpos[self.addresses] = self.pose if self.pose is not None else 0.
        base = self.neutral_base if self.base_pose is None else self.base_pose
        self.data.qpos[self.root_positions] = base
        self.camera.lookat[:2] = base[:2]
        self.mj.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.options)
        frame = self.Image.fromarray(self.renderer.render())
        size = self.canvas.winfo_width(), self.canvas.winfo_height()
        if frame.size != size:
            frame = frame.resize(size, self.Image.Resampling.BILINEAR)
        self.image = self.ImageTk.PhotoImage(frame, master=self.canvas)
        self.canvas.itemconfigure(self.canvas_image, image=self.image)
        if self.caption.cget('text') == 'Loading I35 model…':
            self.set_pose(self.pose, base=self.base_pose)

    def close(self):
        if self.resize is not None:
            self.after_cancel(self.resize)
        if self.redraw is not None:
            self.after_cancel(self.redraw)
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
