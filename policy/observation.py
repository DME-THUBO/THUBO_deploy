import numpy as np

class ObservationBuilder:
    def __init__(self, config):
        self.config = config
        self.default = np.asarray(config['default_joint_pos'], dtype=np.float32)
        self.terms = config.get('observation_order', ['joint_pos_rel', 'joint_vel_rel', 'last_action'])
        self.reset()

    def reset(self):
        self.previous_action = np.zeros(12, dtype=np.float32)

    def record_action(self, action):
        a = np.asarray(action, dtype=np.float32)
        if a.shape != (12,) or not np.isfinite(a).all():
            raise ValueError("Invalid previous action")
        self.previous_action = a.copy()

    def build(self, state, command=None, episode_step=0, phase_offset=0.0):
        available = {
            'joint_pos_rel': np.asarray(state.joint_pos, dtype=np.float32) - self.default,
            'joint_vel_rel': np.asarray(state.joint_vel, dtype=np.float32),
            'last_action': self.previous_action,
            'base_ang_vel': state.base_ang_vel,
            'projected_gravity': state.projected_gravity,
        }
        if command is not None:
            available['command'] = np.asarray(command, dtype=np.float32)
        if 'gait_phase' in self.terms:
            period = np.float32(0.8)
            dt = np.float32(self.config.get('policy_dt', 0.02))
            phase = np.float32((np.float32(episode_step)*dt/period+np.float32(phase_offset)) % 1)
            angle = phase * np.float32(2*np.pi)
            available['gait_phase'] = np.array([np.sin(angle), np.cos(angle)], dtype=np.float32)
        parts = [np.asarray(available[name], dtype=np.float32) for name in self.terms]
        if any(not np.isfinite(part).all() for part in parts):
            raise ValueError("Invalid observation term")
        obs = np.concatenate(parts).astype(np.float32)
        expected_dim = int(self.config.get('observation_dim', obs.size))
        if obs.shape != (expected_dim,) or not np.isfinite(obs).all():
            raise ValueError("Invalid observation")
        return obs
