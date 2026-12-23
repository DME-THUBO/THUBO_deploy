"""I35 HZW for the robot's local 100 Hz servo thread. No networking or simulation."""
import math
import time

import numpy as np
from .controller import Driver, tick
from .clearance import unsafe_path
from .parameters import q0, PERIOD, low, high

from .parameters import PERIOD_COEFFICIENTS
from .profile import Profile, velocity, CYCLES

PROFILE = Profile()
CEM_WEIGHTS = PROFILE.weights
NEUTRAL = q0[7:].copy()
STALE = .050
LEASE = .75


def sensor(hw):
    imu = hw.hzw_imu()
    s = imu.sample() if imu is not None else None
    keys = ("roll","pitch","yaw","gx","gy","gz","tilt","age")
    if not s or not s.get("ok") or not all(math.isfinite(s.get(k, math.nan)) for k in keys):
        raise ValueError("HZW · BNO085 calibration or attitude unavailable")
    if not 0 <= s["age"] <= STALE:
        raise ValueError("HZW · IMU sample older than 50 ms")
    return s


def check(hw):
    cal = hw.cal()
    if not cal.get("calibrated") or cal.get("variant") != "I35":
        raise ValueError("HZW · I35 calibration required")
    if not (hw.bus and hw.alive() and hw.torque_on and hw.standing and hw.fb_on):
        raise ValueError("HZW · stand first and enable IMU feedback")
    if len(set(hw.ids)) != 12 or not np.all(np.isin(hw.sign, (-1,1))):
        raise ValueError("HZW · check servo IDs and directions")
    if not 0 < hw.servo_speed <= 1200 or hw.servo_dead != 2:
        raise ValueError("HZW · use a speed limit of 1200 counts/s and dead zone 2 before standing")
    if hw.zero_goal is not None or hw.trim_req or hw.nod_now or np.any(hw.shift):
        raise ValueError("HZW · finish calibration first")
    if hw.tel is None or not np.isfinite(hw.tel["volt"]).all():
        raise ValueError("HZW · invalid voltage reading")
    s = sensor(hw)
    if s["tilt"] > np.deg2rad(5) or max(abs(s[x]) for x in ("gx","gy","gz")) > .35:
        raise ValueError("HZW · wait for a stable upright stance")
    start = (hw.last - hw.zero) * hw.sign * tick
    if np.max(np.abs(start - NEUTRAL)) > .14 or unsafe_path((start, NEUTRAL)):
        raise ValueError("HZW · incompatible initial posture or I35 clearance")
    return s


class Gait:
    """Use the original oscillator with IMU feedback and only the yaw steering term."""
    def __init__(self, yaw, mode="imu", speed=.14, weights=None):
        self.mode = mode
        self.yaw0 = yaw
        self.driver = Driver(1)
        self.k = 0
        self.weights = CEM_WEIGHTS if weights is None else weights
        self.speed = velocity(speed)
        self.base_tuning = self.driver.tuning.copy()
        self.driver.tuning = self.base_tuning.copy()

    def command(self, s, angles, speed=None):
        # Keep the gait clock continuous. Smooth changes across 0.8 s at full range.
        target = self.speed if speed is None else velocity(speed)
        self.speed += max(-.002,min(.002,target-self.speed))
        factor = 8.0*self.speed - .15
        self.driver.tuning[14] = self.base_tuning[14]+PERIOD_COEFFICIENTS[4]*(factor-1.)
        self.driver.tuning[16] = self.base_tuning[16]-PERIOD_COEFFICIENTS[5]*(factor-1.)
        y = s["yaw"] - self.yaw0
        yaw = math.atan2(math.sin(y), math.cos(y))
        if abs(yaw) > math.radians(20):
            raise ValueError("HZW · heading error above 20 degrees")
        r, p, h = s["roll"]/2, s["pitch"]/2, yaw/2
        cr, cp, ch = math.cos(r), math.cos(p), math.cos(h)
        sr, sp, sh = math.sin(r), math.sin(p), math.sin(h)
        q = q0.copy()
        q[3:7] = (cr*cp*ch+sr*sp*sh, sr*cp*ch-cr*sp*sh,
                  cr*sp*ch+sr*cp*sh, cr*cp*sh-sr*sp*ch)
        q[7:] = angles
        v = np.zeros(18)
        v[3:6] = s["gx"], s["gy"], s["gz"]
        u = np.zeros((1,12))
        u[0,0] = -.4 * max(-3.,min(3.,yaw/.1)) * math.sin(2*math.pi*self.k*.02/PERIOD)
        u[0,6] = -u[0,0]
        if self.mode == "cem":
            phase = 2*math.pi*self.k*.02/PERIOD
            a,b = math.sin(phase), math.cos(phase)
            c,d = max(-1.,min(1.,20*s["roll"])), max(-1.,min(1.,2*s["gx"]))
            for i,side in ((0,1.),(6,-1.)):
                u[0,i+1],u[0,i+5] = np.clip(self.weights @ [a,b,c,d,side],-.8,.8)
        # Omitting unavailable terms: q[1]-q0[1] and both load terms stay zero.
        out = self.driver.step(q[None],v[None],np.array([float(self.k)]),u,np.zeros((1,2)))[0]
        self.k += 1
        return out


def stream(hw, job):
    """Only the Pi sends actual goals. A missing heartbeat ends stepping locally."""
    from robot_core import POL_TILT, POL_VOLT
    info = hw.pol_info = dict(active=True, mode="hzw", gait=job.get("mode","imu"), phase="in", t=0., late=0, text="")
    hw.head_ref = None
    hw.yoff[:] = 0.
    hw.peak_tilt = 0.
    hw.miss = np.zeros(12, int)
    hw.tel["peak_err"][:] = 0
    hw.tel["peak_load"][:] = 0
    last = (hw.last-hw.zero)*hw.sign*tick
    actual = last.copy()
    initial = hw.hold_q().copy()
    due = time.monotonic()
    deadline_misses = 0
    cycles = job["cycles"]
    reason = "completed"
    k = 0
    try:
        check(hw)
        if hw.pol_quit or time.monotonic()-hw.hzw_live > LEASE:
            reason="cancelled"
            return initial
        gait = None
        def issue(target, phase):
            nonlocal actual, last, due, deadline_misses, k
            if hw.stop.is_set():
                raise InterruptedError
            if phase != "out" and (hw.pol_quit or time.monotonic()-hw.hzw_live > LEASE):
                return False
            if k % 2 == 0:
                old = actual
                actual = hw.joints(old)
                if np.any(hw.miss) or not np.isfinite(actual).all():
                    raise ValueError("servo feedback lost")
                if np.max(np.abs(last-actual)) > math.radians(12):
                    raise ValueError("joint tracking error above 12 degrees")
            else:
                old = actual
            s = hw.att = sensor(hw)
            hw.peak_tilt = max(hw.peak_tilt,s["tilt"])
            if s["tilt"] >= hw.tilt_limit:
                hw.fall()
                raise InterruptedError
            if s["tilt"] > POL_TILT or math.sqrt(sum(s[j]**2 for j in ("gx","gy","gz"))) > 2.:
                raise ValueError("tilt or angular velocity limit")
            if not hw.fb_on or min(hw.tel["volt"]) < POL_VOLT:
                raise ValueError("IMU disabled or supply too low")
            if not np.isfinite(target).all():
                raise ValueError("invalid position target")
            counts = hw.counts(target)
            bounded = (counts-hw.zero)*hw.sign*tick
            units = np.rint(bounded/tick)
            if ((units<low).any() or (units>high).any() or np.max(abs(target-bounded)) > tick or
                    np.max(abs(counts-hw.last)) > 12 or unsafe_path((old,actual),(actual,bounded),(last,bounded))):
                raise ValueError("I35 clearance, angle or slew limit")
            now=time.monotonic()
            if now-due > .012:
                info["late"] += 1
                deadline_misses += 1
                if deadline_misses >= 3 or now-due > .045:
                    raise ValueError("servo deadline missed")
            else:
                deadline_misses = 0
            if hw.stop.is_set():
                raise InterruptedError
            if phase != "out" and (hw.pol_quit or now-hw.hzw_live > LEASE):
                return False
            hw.send(counts,step=12)
            last = bounded
            hw.sample("hzw_"+phase)
            k += 1
            info.update(phase=phase)
            due = max(due+.01,now+.008)
            time.sleep(max(0.,due-time.monotonic()))
            return True

        def blend(dst, n, phase):
            src = last.copy()
            for i in range(1,n+1):
                t = i/n
                if not issue(src+(dst-src)*t*t*(3-2*t),phase):
                    return False
            return True

        due = time.monotonic()
        if blend(NEUTRAL,90,"in"):
            gait = Gait(sensor(hw)["yaw"], job.get("mode","imu"), hw.hzw_speed)
            for j in range(round(cycles*PERIOD/.02)):
                if hw.pol_quit or time.monotonic()-hw.hzw_live > LEASE:
                    reason="stop / link timeout"
                    break
                pair = gait.command(sensor(hw),actual,hw.hzw_speed)
                info.update(speed=gait.speed,request=hw.hzw_speed)
                if not issue(pair[0],"walk") or not issue(pair[1],"walk"):
                    reason="stop / link timeout"
                    break
                info["t"] = (j+1)*.02
        else:
            reason="stopped during entry"
        blend(NEUTRAL,55,"out")
        blend(initial,90,"out")
        return initial
    except InterruptedError:
        reason="emergency stop"
        return None
    except Exception as exc:
        # No blind return motion after loss of sensors or a clearance failure.
        reason="guard stop · "+str(exc)
        hw.stop.set()
        hw.clear()
        if hw.torque_on:
            reason+=" · holding last goal, torque ON"
        return None
    finally:
        hw.hzw_active=False
        hw.head_ref=None
        info.update(active=False,phase="",text="HZW · "+reason)
        hw.log(info["text"])
        hw.flush()
