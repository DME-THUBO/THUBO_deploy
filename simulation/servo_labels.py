"""Draw servo IDs at MuJoCo joint anchors without changing the model."""
import mujoco
import numpy as np


def draw_servo_labels(viewer, data, joint_ids, servo_ids):
    with viewer.lock():
        scene = viewer.user_scn
        scene.ngeom = 0
        for joint_id, servo_id in zip(joint_ids, servo_ids):
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                geom, mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([0.006, 0.006, 0.006], dtype=np.float64), data.xanchor[joint_id],
                np.eye(3, dtype=np.float64).reshape(9),
                np.array([1.0, 0.75, 0.1, 1.0], dtype=np.float32),
            )
            geom.label = f"ID{servo_id}"
            scene.ngeom += 1
