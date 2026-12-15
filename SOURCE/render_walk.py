"""Render a recorded simulation (qpos log at the command rate) to MP4 and a still image."""
from pathlib import Path
import numpy as np
import mujoco as mj
import imageio.v2 as imageio
from thubo_walk import MODEL


def render(qpos, dt, path, fps=50, size=(1280, 720), still=None, azimuth=135, distance=1.25, speed=1.0):
    m = mj.MjModel.from_xml_path(str(MODEL)); d = mj.MjData(m)
    r = mj.Renderer(m, height=size[1], width=size[0])
    cam = mj.MjvCamera(); cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth = azimuth; cam.elevation = -14; cam.distance = distance
    stride = max(1, int(round(speed / (fps * dt))))
    look = np.array([qpos[0, 0], qpos[0, 1], .24])
    with imageio.get_writer(str(path), fps=fps, quality=8, macro_block_size=None) as w:
        for i in range(0, len(qpos), stride):
            d.qpos[:] = qpos[i]; mj.mj_forward(m, d)
            look += .08 * (np.array([d.qpos[0], d.qpos[1], .24]) - look)
            cam.lookat[:] = look
            r.update_scene(d, cam); frame = r.render(); w.append_data(frame)
            if still and i == (len(qpos) // 2 // stride) * stride:
                imageio.imwrite(str(still), frame)
    r.close()


def still_pose(qpos, path, size=(1280, 960), azimuth=140, distance=1.0, elevation=-12):
    m = mj.MjModel.from_xml_path(str(MODEL)); d = mj.MjData(m)
    r = mj.Renderer(m, height=size[1], width=size[0])
    cam = mj.MjvCamera(); cam.azimuth = azimuth; cam.elevation = elevation; cam.distance = distance
    d.qpos[:] = qpos; mj.mj_forward(m, d); cam.lookat[:] = [d.qpos[0], d.qpos[1], .26]
    r.update_scene(d, cam); imageio.imwrite(str(path), r.render()); r.close()


if __name__ == '__main__':
    import sys
    m = mj.MjModel.from_xml_path(str(MODEL)); d = mj.MjData(m)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('assembly_neutral.png')
    still_pose(d.qpos.copy(), out)
    still_pose(d.qpos.copy(), out.with_name(out.stem + '_back.png'), azimuth=-40)
