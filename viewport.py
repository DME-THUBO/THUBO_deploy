"""Display-only lighting, camera presets and adaptive MuJoCo rendering."""
import math
import time

import mujoco as mj
import numpy as np
from PIL import Image, ImageTk


def light_studio(m):
    # Do not change the MJCF, inertias, collision geometry, or the simulation clock.
    m.vis.headlight.ambient[:] = (.39, .40, .43)
    m.vis.headlight.diffuse[:] = (.42, .42, .42)
    m.vis.headlight.specular[:] = .06
    m.vis.rgba.fog[:] = (.073, .108, .156, 1.)
    m.vis.map.fogstart = 1.27 / m.stat.extent
    m.vis.map.fogend = 2.7 / m.stat.extent
    m.vis.quality.shadowsize = 2048
    m.light_specular[:] = .12
    m.light_diffuse[:] = .36
    if m.nlight:
        m.light_diffuse[0] = (.48, .48, .46)
    if m.nlight > 1:
        m.light_diffuse[1] = (.26, .36, .51)
    # Keep the ground fixed in world coordinates while the camera follows the pelvis.
    floor = m.geom_matid[m.geom('floor').id]
    if floor >= 0 and m.ntex and m.tex_nchannel[0] == 3:
        h, w = int(m.tex_height[0]), int(m.tex_width[0])
        y, x = np.indices((h, w))
        grid = np.empty((h, w, 3), dtype=np.uint8)
        grid[:] = (26, 35, 47)
        grid[(x % (w // 4) == 0) | (y % (h // 4) == 0)] = (46, 61, 76)
        grid[(x == 0) | (y == 0)] = (63, 79, 95)
        m.tex_data[:grid.size] = grid.ravel()
        m.mat_texrepeat[floor] = (26., 26.)
        m.mat_reflectance[floor] = 0.
        m.mat_specular[floor] = .02


def background(scene, camera):
    """A distant, fog-coloured backdrop for the horizon, in the renderer only."""
    scene.flags[mj.mjtRndFlag.mjRND_FOG] = True
    a = math.radians(camera.azimuth)
    x, y = math.cos(a), math.sin(a)
    if scene.ngeom < scene.maxgeom:
        wall = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(wall, mj.mjtGeom.mjGEOM_BOX, np.array([.01, 40., 20.]),
                        camera.lookat + np.array([x*7, y*7, 0.]),
                        np.array([x, -y, 0., y, x, 0., 0., 0., 1.]),
                        np.array([.073, .108, .156, 1.], dtype=np.float32))
        wall.category = mj.mjtCatBit.mjCAT_DECOR
        scene.ngeom += 1


class Viewport:
    def __init__(self, view):
        self.view = view
        self.camera = mj.MjvCamera()
        mj.mjv_defaultCamera(self.camera)
        self.renderer = self.model = self.image = None
        self.size = None
        self.changed = 0.
        self.pending = None
        self.last_pose = None
        self.choose('iso')
        view.bind('<Configure>', self.resize)

    def choose(self, angle):
        self.camera.azimuth, self.camera.elevation = {
            'iso': (149, -24), 'front': (180, -7), 'side': (90, -7), 'top': (180, -89)
        }[angle]
        self.camera.distance = .95

    def resize(self, event):
        self.pending = (event.width, event.height)
        self.changed = time.monotonic()

    def draw(self, sim):
        if self.renderer is None or self.model is not sim.m:
            self.close()
            self.model = sim.m
            light_studio(sim.m)
        if self.renderer is None or (self.pending and time.monotonic() - self.changed > .18):
            w, h = self.pending or getattr(self, 'output', (760, 560))
            self.pending = None
            w, h = max(32, w), max(32, h)
            scale = min(1., self.model.vis.global_.offwidth / w, self.model.vis.global_.offheight / h)
            target = (round(w * scale), round(h * scale))
            if self.renderer is None or self.size != target:
                self.close()
                self.size = target
                self.renderer = mj.Renderer(sim.m, target[1], target[0])
                self.image = None
            self.output = (w, h)
            self.last_pose = None
        # Reuse the last frame at rest. Simulation and telemetry still run on every tick.
        c = self.camera
        pose = np.concatenate((sim.d.qpos, c.lookat, [c.azimuth, c.elevation, c.distance]))
        if self.last_pose is not None and np.max(np.abs(self.last_pose - pose)) < 1e-5:
            return
        self.last_pose = pose
        self.renderer.update_scene(sim.d, self.camera)
        background(self.renderer.scene, self.camera)
        frame = Image.fromarray(self.renderer.render())
        if frame.size != self.output:
            frame = frame.resize(self.output, Image.Resampling.BILINEAR)
        if self.image is None or (self.image.width(), self.image.height()) != self.output:
            self.image = ImageTk.PhotoImage(frame)
            self.view.configure(image=self.image)
        else:
            self.image.paste(frame)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
