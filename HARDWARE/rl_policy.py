"""The walking policy trained by reinforcement learning (THUBO_rl_mjlab, task THUBO-Flat-Velocity), as the robot runs it.

A policy file (POLICY/*.npz, written by SOURCE/export_policy.py) holds the actor network and the numbers of its
observation and action. Every 20 ms the robot gives it 47 values and gets 12 joint targets back:

  joint position - default pose (12) · joint velocity (12) · pelvis turn rate from the IMU gyro (3) ·
  direction of gravity in the pelvis (3) · its own last output (12) · command vx, vy, turn rate (3) · sin, cos of the step clock (2)

  joint target = default pose + action_scale * output, kept inside the joint range; policies trained with filtered targets
  ('target_filter' in the file, the 'gentle' stage) get the same low-pass here:  y += filter * (target - y)

Walking straight (vx > 0, vy = turn rate = 0) the turn-rate command is replaced, as in training, by a correction that
holds the heading the IMU had when the straight command began.

Needs only numpy and stays within Python 3.9 syntax (Orange Pi). Checked against the training simulator's own
observations and by walking the MuJoCo robot through this code. First run on the real robot 2026-12-15 (policy 16999,
no filter): the trunk shook at 5.5 Hz and a sole bracket broke; that file is marked 'not_for_robot'.
"""
import io, json
import numpy as np

LAYOUT = ['joint_pos', 'joint_vel', 'base_ang_vel', 'projected_gravity', 'last_action', 'command', 'gait_phase']


def gravity(roll, pitch):
    """Unit vector of 'down' in pelvis coordinates (x forward, y left, z up) from the lean to the right and to the front (rad)."""
    return np.array([np.sin(pitch), -np.cos(pitch) * np.sin(roll), -np.cos(pitch) * np.cos(roll)])


def forward_actor(weights, biases, observation):
    value = np.asarray(observation, dtype=np.float32)
    for index, (layer, bias) in enumerate(zip(weights, biases)):
        value = layer @ value + bias
        if index < len(weights) - 1:
            value = np.where(value > 0, value, np.expm1(np.minimum(value, 0)))
    if not np.isfinite(value).all():
        raise ValueError('The actor produced non-finite outputs.')
    return value


class Policy:
    def __init__(self, weights, biases, meta):
        self.W = [np.asarray(w, np.float32) for w in weights]; self.b = [np.asarray(b, np.float32) for b in biases]; self.meta = dict(meta)
        if list(meta['layout']) != LAYOUT or meta.get('activation') != 'elu' or self.W[0].shape[1] != 47 or self.W[-1].shape[0] != 12:
            raise ValueError('Unsupported policy observation layout or actor dimensions.')
        self.q0 = np.array(meta['default_q'], float); self.scale = self.scale0 = float(meta['action_scale']); self.dt = float(meta['dt']); self.period = float(meta['gait_period'])
        self.lo = np.array(meta['q_lo'], float); self.hi = np.array(meta['q_hi'], float); self.smooth = float(meta.get('target_filter', 1.)); self.clip = meta.get('action_clip'); self.rate = meta.get('target_rate'); self.wn = meta.get('target_wn'); self.reset()   # rate: fastest a joint target may move, rad/s

    @classmethod
    def load(cls, src):
        """src = path of a policy file, or its bytes."""
        z = np.load(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src, allow_pickle=False); meta = json.loads(str(z['meta'])); n = sum(k.startswith('W') for k in z.files)
        return cls([z[f'W{i}'] for i in range(n)], [z[f'b{i}'] for i in range(n)], meta)

    def size(self, scale=None):
        """Use a smaller action scale than the policy was trained with (None: the trained one). First trials on the robot:
        0.10, then 0.05 more each time - the steps grow from almost nothing to the trained size. Returns the scale in use."""
        self.scale = self.scale0 if scale is None else float(np.clip(scale, .05, self.scale0)); return self.scale

    def reset(self):
        self.k = 0; self.last = np.zeros(12, np.float32); self.head_ref = None; self.head_keep = None; self.obs = None; self.y = self.q0.copy(); self.v = np.zeros(12)

    def forward(self, x):
        return forward_actor(self.W, self.b, x)

    def act(self, x):
        """Network output as the training used it: limited to +-action_clip when the policy was trained that way."""
        a = self.forward(x); return a if self.clip is None else np.clip(a, -self.clip, self.clip)

    def command(self, cmd, yaw, hold=False):
        """The command the network sees: on a straight command the turn rate holds the heading of its beginning. With hold
        (the walk is stopping) the zero command keeps holding the heading of the straight walk before it: left alone, a
        policy turned 16 deg while braking."""
        cmd = np.array(cmd, float)
        if self.meta.get('vx_range'):
            cmd[0] = min(cmd[0], float(self.meta['vx_range'][1]))                # never faster than the policy was trained for
        straight = cmd[0] > self.meta.get('straight_min_vx', .05) - 1e-6 and abs(cmd[1]) < 1e-4 and abs(cmd[2]) < 1e-4   # 0.05 itself, the slowest step of the speed box, is a straight walk too
        if hold and self.head_keep is not None and yaw is not None and not cmd.any():
            self.head_ref = None; ref = self.head_keep
        elif not straight or yaw is None:
            self.head_ref = None; return cmd
        else:
            if self.head_ref is None:
                self.head_ref = yaw
            ref = self.head_keep = self.head_ref
        e = (ref - yaw + np.pi) % (2 * np.pi) - np.pi; m = self.meta['heading_max_rate']
        cmd[2] = float(np.clip(self.meta['heading_gain'] * e, -m, m)); return cmd

    def observe(self, q, dq, gyro, grav, cmd, yaw, hold=False):
        ph = 2 * np.pi * ((self.k * self.dt / self.period) % 1.0)
        return np.concatenate([np.asarray(q, float) - self.q0, dq, gyro, grav, self.last, self.command(cmd, yaw, hold), [np.sin(ph), np.cos(ph)]]).astype(np.float32)

    def step(self, q, dq, gyro, grav, cmd, yaw, hold=False):
        """One 20 ms period: measured joint angles and speeds (rad, rad/s, model order and signs), gyro (rad/s) and
        gravity direction in the pelvis, command (vx m/s, vy m/s, turn rad/s), IMU heading (rad); hold: see command(). Returns the joint targets (rad)."""
        self.obs = self.observe(q, dq, gyro, grav, cmd, yaw, hold); self.last = self.act(self.obs); self.k += 1
        goal = np.clip(self.q0 + self.scale * self.last, self.lo, self.hi)
        if self.wn:                                          # 'slow' stage: critically damped second-order low-pass (target_wn rad/s), then the speed limit.
            v = self.v + (self.wn ** 2 * (goal - self.y) - 2 * self.wn * self.v) * self.dt   # A network output that flips every 20 ms (shaking) leaves 0.1 deg of it
            self.v = np.clip(v, -self.rate, self.rate) if self.rate else v; self.y = self.y + self.v * self.dt; return self.y.copy()
        d = self.smooth * (goal - self.y)
        if self.rate:
            d = np.clip(d, -self.rate * self.dt, self.rate * self.dt)
        self.y = self.y + d; return self.y.copy()


SETTLE, REST, FADE = 0.0, 1.0, 0.8       # s: zero command before the walk command (0: training episodes begin with the command already there),
                                         # zero command after it (the policy brakes), then its steps are faded out into the default pose
N_IN, N_HOLD, N_OUT = 150, 50, 100        # 10 ms periods: glide from the stand pose to the policy's default pose, wait there, glide back at the end


def smooth(s):
    s = min(max(s, 0.), 1.); return 3 * s * s - 2 * s ** 3


class Walk:
    """One walk with a policy, as a sequence of 10 ms periods; the robot (robot_core.Hardware.run_policy) and the screen
    simulation of logikTHubo both step through it, so they do the same thing:

      in    glide from the stand pose `base` to the policy's default pose and wait
      walk  the policy runs every second period (50 Hz): `seconds` with the command, then at least REST s with the zero
            command (also after quit; the heading of the walk is held) until the gait phase is the policy's `fade_phase`,
            then one gait cycle in which its output shrinks to the default pose: a policy keeps stepping on the spot,
            and the glide below must begin with both feet on the floor. Faded from another phase the two last steps
            come out unequal and turn the robot (up to 20 deg in simulation)
      out   glide to the stand pose `back`
    """
    def __init__(self, pol, base, back=None, seconds=8.):
        self.pol = pol; pol.reset(); self.base = np.array(base, float); self.back = self.base.copy() if back is None else np.array(back, float); self.seconds = float(seconds)
        self.fade = float(pol.meta.get('gait_period', FADE)); self.rest = REST   # one gait cycle of this policy; zero command before the fade
        self.phase = 'in'; self.n = 0; self.j = 0; self.m = 0; self.stop_at = None; self.target = self.base.copy(); self.qp = None; self.out0 = None; self.done = False; self.time = 0.; self.rec = []

    def leave(self):
        self.phase = 'out'; self.m = 0; self.out0 = self.target.copy()

    def tick(self, sense, cmd, quit=False):
        """Joint targets (rad) of the next 10 ms period. sense() -> (joint angles, gyro, gravity direction, heading) is
        called when the policy needs them; cmd = (vx, vy, turn rate); quit ends the walk in an orderly way."""
        pol = self.pol
        if self.phase == 'in':
            self.n += 1; self.target = self.base + smooth(self.n / N_IN) * (pol.q0 - self.base)
            if quit:
                self.leave()
            elif self.n >= N_IN + N_HOLD:
                self.phase = 'walk'
            return self.target
        if self.phase == 'walk':
            j = self.j; self.j += 1
            if j % 2:
                return self.target
            t = self.time = j * .01
            if self.stop_at is None and (quit or t >= SETTLE + self.seconds):
                self.stop_at = t; ph = pol.meta.get('fade_phase')
                if ph is not None:
                    self.rest = REST + ((ph - (pol.k * pol.dt + REST) / pol.period) % 1.) * pol.period
            if self.stop_at is None or t < self.stop_at + self.rest + self.fade:
                q, gyro, grav, yaw = sense(); q = np.asarray(q, float); dq = np.zeros(12) if self.qp is None else (q - self.qp) / pol.dt; self.qp = q
                c = np.asarray(cmd, float) if t >= SETTLE and self.stop_at is None else np.zeros(3)
                self.target = pol.step(q, dq, gyro, grav, c, yaw, hold=self.stop_at is not None); self.rec.append(np.concatenate([[t], pol.obs, self.target]))
                if self.stop_at is not None and t > self.stop_at + self.rest:
                    self.target = pol.q0 + (1. - smooth((t - self.stop_at - self.rest) / self.fade)) * (self.target - pol.q0)
                return self.target
            self.leave()
        self.m += 1; self.target = self.out0 + smooth(self.m / N_OUT) * (self.back - self.out0); self.done = self.m >= N_OUT
        return self.target
