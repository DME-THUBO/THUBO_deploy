"""I35 velocity policy execution. Only the PHH servo thread may run stream()."""
from collections import deque
from functools import lru_cache
import math
import os
import threading
import struct
import runtime_i35 as rt
import time

import numpy as np

import servo_bus as sb
import robot_core as rc
from hzw49 import JOINTS, attitude, encoder_angles
from hzw_velocity import TICK_RAD, NEUTRAL_JOINTS, STEP_S, VELOCITY_RANGE
from hzw_clearance import unsafe_path
from hzw_odometry import StanceOdometry


def require(ok, message):
    if not ok:
        raise ValueError('HZW49: '+message)


def validate_speed(speed):
    require(type(speed) in (float,int) and VELOCITY_RANGE[0] <= speed <= VELOCITY_RANGE[1],
            'command must be 0.10–0.30 m/s.')
    return float(speed)


def duration_steps(seconds):
    require(type(seconds) in (float,int) and STEP_S <= seconds <= rc.POL_TMAX,
            f'duration must be 0.02–{rc.POL_TMAX:g} s.')
    steps = round(seconds / STEP_S)
    require(math.isclose(steps * STEP_S, seconds, abs_tol=1e-9),
            'use multiples of 0.02 s for duration.')
    return steps


def motion_request(policy, speed, support):
    require(support in ('suspended','ground'), 'confirm the physical support mode.')
    require(not policy.with_imu or support=='ground',
            'With IMU needs confirmed ground contact for stance odometry.')
    return validate_speed(speed)


def start_tilt_limit(hw, support=None):
    if support == "ground":
        return min(math.degrees(hw.tilt_limit), 18.)
    return hw.start_tilt_limit


def sensor(hw, starting=False, support=None):
    s = hw.imu.sample() if hw.imu is not None else None
    fields = ('roll','pitch','yaw','gx','gy','gz','tilt','age')
    require(s and s.get('ok') and all(math.isfinite(s.get(k,math.nan)) for k in fields)
            and 0 <= s['age'] <= .05, 'missing, invalid or stale mounted IMU.')
    limit = math.radians(start_tilt_limit(hw,support)) if starting else min(hw.tilt_limit,math.radians(18))
    require(0 <= s['tilt'] <= limit, 'tilt exceeds the pose limit.')
    require(math.sqrt(sum(s[k]**2 for k in ('gx','gy','gz'))) <= (.35 if starting else 2.),
            'pelvis angular velocity too high.')
    return s


@lru_cache(maxsize=8)
def _requests(ids,n):
    # I35 USB adapter: avoid the observed fifth-reply checksum pattern.
    # Only the read order changes. feedback() maps by ID back to joint order.
    if ids == (8,9,10,11,12,13,2,3,4,5,6,7):
        ids = (12,9,10,11,8,13,2,3,4,5,6,7)
    return tuple((g,sb.packet(sb.BROADCAST,sb.SYNC_READ,[sb.TORQUE,n,*g]))
                 for g in (ids[:6],ids[6:]))


_STATUS = struct.Struct('<BB4xH8xH4xBB')  # registers 40,41,46,56,62,63


def _decode_group(group, raw, rows, powered):
    size = _STATUS.size + 6
    for i in range(0,len(raw),size):
        f = raw[i:i+size]
        sid = f[2]
        if f[:2]!=b'\xff\xff' or f[3]!=size-4:
            require(False,f'bad frame at byte {i} in {group}.')
        if sum(f[2:])%256!=255:
            raise ChecksumError(group[i//size],i//size,sid)
        if sid not in group or sid in rows:
            require(False,f'unexpected or duplicate ID {sid} in {group}.')
        if f[4]:
            require(False,f'servo {sid} status 0x{f[4]:02x}.')
        torque,acc,speed,pos,volt,temp = _STATUS.unpack_from(f,5)
        require(torque==powered,'unexpected motor torque state.')
        if powered:
            require(acc==0 and speed==rc.SERVO_SPEED==1200,'check servo speed and acceleration registers.')
            require(volt/10.>=rc.POL_VOLT,'low supply voltage.')
        if not rc.servo_temperature_ok(sid,temp):
            require(False,f'check temperature on IDs [{sid}]')
        rows[sid] = pos,volt/10.,temp


class ChecksumError(ValueError):
    def __init__(self,expected,index,reported):
        self.key=f'checksum slot {index+1} expected {expected} reported {reported}'
        super().__init__('HZW49: checksum error, '+self.key)


@sb.transaction
def feedback(bus,ids,powered,*,idle_retry=False):
    # Never resend a motion frame. Only retry a fully drained idle checksum failure.
    now=rt.ns()
    deadline=now+(10_000_000 if powered else 22_000_000)
    for attempt in range(2):
        try:
            result=_read_frame(bus,ids,powered,deadline)
            if rt.ns()>deadline:
                raise TimeoutError('HZW49: expired servo frame')
            return result
        except ChecksumError as exc:
            bus.rx_stats[exc.key]+=1
            if powered or not idle_retry or attempt or deadline-rt.ns()<9_000_000:
                raise
            bus.rx_stats['idle retries']+=1
        except (OSError,ValueError) as exc:
            reason=str(exc)
            kind=next((label for label in ('timeout','duplicate ID','bad frame','echo mismatch','expired','status') if label in reason),type(exc).__name__)
            bus.rx_stats[kind]+=1
            raise


def _read_frame(bus,ids,powered,deadline):
    """Two 180-byte bursts. Validate the first while the second is arriving."""
    require(len(ids)==12 and len(set(ids))==12 and all(type(i) is int and 1<=i<=253 for i in ids),
            'invalid servo IDs.')
    rows = {}
    previous = None
    for index,(group,request) in enumerate(_requests(tuple(ids),_STATUS.size)):
        if rt.ns()>=deadline:
            raise TimeoutError('HZW49: expired read budget')
        sent=rt.ns()
        end=min(deadline,sent+(5_000_000 if powered else 10_000_000))
        bus._tx(request)
        if bus.echo:
            require(bus.burst(index,len(request),end)==request,'serial echo mismatch.')
        expected = (_STATUS.size+6)*len(group)
        try:
            if previous is not None:
                _decode_group(*previous,rows,powered)
        finally:
            # Drain the in-flight response even if group one was corrupt.
            raw = bus.burst(index,expected,end)
        received=rt.ns()
        if len(raw)!=expected or received>end:
            bus.rx_stats[f'group {index+1} {"short" if len(raw)!=expected else "late"}']+=1
            require(False,f'SYNC_READ timeout {group}: {len(raw)}/{expected} bytes, {(received-sent)/1e6:.2f} ms.')
        previous = group,raw
    _decode_group(*previous,rows,powered)
    pos,volt,temp = zip(*(rows[i] for i in ids))
    return np.asarray(pos,dtype=np.int32),np.asarray(volt),np.asarray(temp,dtype=np.int32)


def before_stand(hw, cal, support=None):
    """Read-only check before PHH is allowed to start its mechanical-zero ramp."""
    require(cal.get('variant')=='I35' and cal.get('calibrated') is True,'confirm I35 mechanical zeros.')
    sensor(hw,starting=True,support=support)
    rows = [cal['joints'][n] for n in JOINTS]
    ids = [j['id'] for j in rows]
    signs = np.array([j['direction'] for j in rows])
    zero = np.array([j['zero_count'] for j in rows])
    require(np.isin(signs,(-1,1)).all() and np.all((zero>=0)&(zero<=4095)), 'invalid mechanical zeros.')
    feedback(hw.bus,ids,False)


def preflight(hw,support=None):
    require(not unsafe_path((np.zeros(12),NEUTRAL_JOINTS)),
            'joint range or clearance on the transition to the walking pose.')
    cal = hw.cal()
    require(cal.get('variant')=='I35' and cal.get('calibrated') is True,
            'verify I35 mechanical zeros.')
    require(hw.alive() and hw.standing and hw.at_stand_target(), 'mechanical zero unconfirmed.')
    require(all(rc.servo_temperature_ok(i,t) for i,t in zip(hw.ids,hw.tel['temp'])),
            'check servo temperatures.')
    sensor(hw,starting=True,support=support)


def transition(a,b,fraction):
    t = min(1.,max(0.,fraction))
    return a+(b-a)*(t*t*(3-2*t))


class Trajectory:
    """One 20 ms policy frame -> two separate 10 ms position commands."""
    def __init__(self, policy, speed, support, duration, start_tilt_limit=rc.POL_TILT_START):
        self.speed = motion_request(policy,speed,support)
        self.start_tilt_limit = math.radians(start_tilt_limit)
        self.ground = StanceOdometry(ground_confirmed=True) if policy.with_imu else None
        self.pol = policy
        policy.reset()
        self.steps = duration_steps(duration)
        self.origin = None
        self.previous = self.end = None
        self.index = 0
        self.phase = 'in'
        self.frame = None
        self.done = False

    def next(self, q, stamp, imu):
        require(not self.done,'trajectory already complete.')
        if self.previous is None:
            dq = np.zeros(12)
        else:
            old,when = self.previous
            require(.010 <= stamp-when <= .030,'invalid encoder sample interval.')
            dq = (q-old)/(stamp-when)
        self.previous = (q.copy(),stamp)
        self.frame = None
        i = self.index
        self.index += 1
        # The PHH zero pose and the training reference differ by ~47 degrees at the knees.
        if i<100:
            return np.array([transition(np.zeros(12),self.pol.q0,(2*i+j)/150) for j in (1,2)])
        i -= 100
        if i < self.steps+50:
            if self.origin is None:
                require(np.max(abs(q-self.pol.q0))<.08, 'training start pose not reached.')
                require(imu['tilt']<=self.start_tilt_limit,'unstable training start pose.')
                self.origin = imu['yaw']
            speed = self.speed if i<self.steps else 0.
            self.phase = 'walk' if speed else 'stop'
            quat = attitude(imu,self.origin) if self.pol.with_imu else None
            gyro = np.array([imu['gx'],imu['gy'],imu['gz']]) if self.pol.with_imu else None
            lateral = self.ground.update(q,quat,self.pol.k,speed) if self.ground else None
            pair = self.pol.pair(q,dq,gyro,quat,lateral,speed)
            self.frame = (self.pol.obs.copy(), self.pol.last.copy(), pair.copy())
            self.end = pair[-1].copy()
            return pair
        self.phase = 'out'
        j = i-self.steps-50
        self.done = j==74
        return np.array([transition(self.end,np.zeros(12),(2*j+l)/150) for l in (1,2)])


def _clock_ns():
    return time.perf_counter_ns() if hasattr(time,'perf_counter_ns') else round(time.monotonic()*1e9)


def _wait_for(stop,due_ns):
    remaining=due_ns-_clock_ns()
    if not isinstance(stop,threading.Event):
        stop.wait(max(0,remaining)/1e9)
        return
    # On the dedicated core the last slice uses the monotonic clock directly.
    if remaining>4_800_000:
        stop.wait((remaining-4_800_000)/1e9)
    while not stop.is_set() and _clock_ns()<due_ns:
        pass


def stream(hw,job):
    with rt.on_cpu(4):
        return _stream(hw,job)


def _stream(hw,job):
    """Faults reach Hardware.run's torque-release path, never a blind return glide."""
    policy = job['policy']
    support = job['support']
    preflight(hw,support)
    walk = Trajectory(policy,job['speed'],support,job['seconds'],start_tilt_limit(hw,support))
    resets = hw.imu.resets
    last = encoder_angles(np.asarray(hw.last,dtype=int),hw.zero,hw.sign)
    rec, shake, jumps = [], deque(maxlen=25), deque(maxlen=25)
    info = hw.pol_info = dict(active=True,phase='in',t=0.,text='',late=0)
    timing = np.zeros((2*(walk.steps+225),6))
    ticks = 0
    started = time.monotonic()
    due_ns = _clock_ns()+10_000_000
    previous_send = None
    success = False

    def guard():
        require(not hw.stop.is_set() and not hw.pol_quit, 'stopped by operator.')
        require(time.monotonic()-hw.console_seen < .9, 'console heartbeat lost.')
        require(hw.imu.resets==resets,'IMU restarted.')

    try:
        while not walk.done:
            guard()
            read_start = time.monotonic()
            carry = (_clock_ns()-due_ns+10_000_000)/1e9
            pos,volt,temp = feedback(hw.bus,hw.ids,True)
            stamp = time.monotonic()
            q = encoder_angles(pos,hw.zero,hw.sign)
            require(np.max(abs(q-last))<=math.radians(12), 'joint tracking error.')
            hw.tel.update(pos=pos,volt=volt,temp=temp,seen=np.full(12,stamp))
            s = hw.att = sensor(hw)
            infer = time.monotonic()
            pair = walk.next(q,stamp,s)
            require(np.isfinite(pair).all() and (pair>=hw.lo).all() and (pair<=hw.hi).all(),
                    'outside calibrated range.')
            screen = time.monotonic()
            first,second = pair
            require(not unsafe_path((q,last),(last,first),(first,second)),
                    'joint limit or leg clearance.')
            checked = time.monotonic()
            shake.append(s['gx']**2+s['gy']**2)
            jumps.append(float(np.abs(pair[1]-last).mean()))
            require(math.sqrt(sum(shake)/(2*len(shake)))<=rc.POL_SHAKE and sum(jumps)/len(jumps)<=rc.POL_JUMP,
                    'excessive shake or target jumps.')
            # Validate both commands once before dispatch, outside the wake-up path.
            counts = hw.counts(pair)
            decoded = (counts-hw.zero)*hw.sign*TICK_RAD
            require(np.abs(decoded-pair).max()<=TICK_RAD*.51,'unsafe count saturation.')
            require(max(abs(counts[0]-hw.last).max(),abs(counts[1]-counts[0]).max())<=rc.MAX_STEP,
                    'PHH target jump limit.')
            computed = time.monotonic()
            info.update(read_ms=(stamp-read_start)*1000,compute_ms=(computed-stamp)*1000,
                        clearance_ms=(checked-screen)*1000,inference_ms=(screen-infer)*1000)
            for target,goal in zip(pair,counts):
                # Read and calculate during the first half of each 20 ms frame.
                # Never catch up by sending two overdue targets back-to-back.
                # Recover up to 0.5 ms of wake-up jitter per tick without drifting.
                scheduled = due_ns if previous_send is None else max(due_ns,previous_send+9_500_000)
                _wait_for(hw.stop,scheduled)
                guard()
                hw.att = sensor(hw)
                previous_send = _clock_ns()
                late = (previous_send-due_ns)/1e9
                info['late'] = max(info['late'],max(0.,late))
                if late >= .010:
                    require(False,f'missed motor deadline by {late*1000:.1f} ms '
                            f'(carry {carry*1000:.1f}, read {(stamp-read_start)*1000:.1f}, '
                            f'compute {(computed-stamp)*1000:.1f}, wake {(previous_send-scheduled)/1e6:.1f} ms).')
                hw.send(goal)
                last = target
                info['send_ms']=(_clock_ns()-previous_send)/1e6
                timing[ticks]=(info['read_ms'],info['inference_ms'],info['clearance_ms'],
                               info['compute_ms'],info['send_ms'],late*1000)
                ticks+=1
                due_ns += 10_000_000
            if walk.frame is not None:
                rec.append(walk.frame)
            info.update(phase=walk.phase,t=stamp-started)
        success = True
        return hw.hold_q().copy()
    finally:
        info.update(active=False,text='Completed' if success else 'Stopped')
        if hw.csv and rec and success:
            try:
                obs,actions,targets = map(np.stack,zip(*rec))
                rt.archive(hw.csv.with_name('hzw49_'+str(time.time_ns())+'.npz'),hw.log,
                                    obs=obs,actions=actions,targets=targets,variant=policy.variant,
                                    timing_ms=timing[:ticks],
                                    columns=list("read infer clearance compute send late".split()))
            except OSError as exc:
                hw.log(str(exc))
