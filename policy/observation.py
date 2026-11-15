import numpy as np

class ObservationBuilder:
    def __init__(self, config):
        self.default = np.asarray(config['default_joint_pos'], dtype=np.float32)
        self.reset()

    def reset(self):
        self.previous_action = np.zeros(12, dtype=np.float32)

    def record_action(self, action):
        a = np.asarray(action, dtype=np.float32)
        if a.shape != (12,) or not np.isfinite(a).all():
            raise ValueError("Invalid previous action")
        self.previous_action = a.copy()

    def build(self, state, command, episode_step, phase_offset=0.0):
        parts = [np.asarray(state.joint_pos)-self.default, state.joint_vel,
                 state.base_ang_vel, state.projected_gravity, self.previous_action, command]
        if [np.shape(p) for p in parts] != [(12,), (12,), (3,), (3,), (12,), (3,)]:
            raise ValueError("Invalid observation term shape")
        phase = np.float32((np.float32(episode_step)*np.float32(0.02)/np.float32(0.8)+np.float32(phase_offset)) % 1)
        angle = phase * np.float32(2*np.pi)
        obs = np.concatenate([*parts, [np.sin(angle), np.cos(angle)]]).astype(np.float32)
        if obs.shape != (47,) or not np.isfinite(obs).all():
            raise ValueError("Invalid observation")
        return obs
