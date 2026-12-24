"""PC-only tests. No remote connection, servo device or real sensor samples."""
from pathlib import Path
import math
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'HARDWARE'))
import hzw_stream as hs
import operator_policy as op
import robot_core as rc
import servo_bus as sb
from hzw49 import Policy49, attitude
from hzw_velocity import TICK_RAD
from operator_service import Operator


def export(variant='without_imu'):
    return ROOT/'POLICY'/f'hzw49_{variant}_2000.npz'


def imu(**kwargs):
    return dict(dict(ok=True,age=.004,tilt=0.,gx=0.,gy=0.,gz=0.,roll=0.,pitch=0.,yaw=0.),**kwargs)


class Clock:
    now=5.
    def monotonic(self):
        return self.now

    def wait(self,dt):
        self.now+=dt

    def is_set(self):
        return False


class OfflineTest(unittest.TestCase):
    def test_goal_bytes_and_order(self):
        rng = np.random.default_rng(35)
        ids = list(range(2,14))
        for _ in range(100):
            rng.shuffle(ids)
            counts = rng.integers(4096,size=12).astype(float)
            data = [sb.GOAL,2]
            for sid,count in zip(ids,counts):
                data.extend([sid,*sb.le16(count)])
            self.assertEqual(sb.goal_packet(ids,counts),sb.packet(sb.BROADCAST,sb.SYNC_WRITE,data))
        with self.assertRaises(ValueError):
            sb.goal_packet(ids,counts[:-1])
        with self.assertRaises(ValueError):
            sb.goal_packet([2]*12,counts)

    def test_short_write_preserves_last(self):
        hw = self.hardware(Clock())
        previous = hw.last.copy()
        with patch.object(hw.bus,'s') as serial:
            serial.write.return_value = 10
            with self.assertRaises(IOError):
                hw.send(previous+100)
            np.testing.assert_array_equal(hw.last,previous)
            serial.write.assert_called_once()
        hw.send(previous+100)
        np.testing.assert_array_equal(hw.last,previous+rc.MAX_STEP)

    def test_contract(self):
        w,b,m=op.load_actor(export())
        for changes in ({'not_for_robot':True},{'variant':'with_imu'},{'dt':.01},{'joints':rc.NAMES[::-1]}):
            with self.assertRaises(ValueError):
                Policy49(w,b,dict(m,**changes))
        w[0][1,0] += .1
        with self.assertRaises(ValueError):
            Policy49(w,b,m)

    def test_modes(self):
        a,s=op.walking_policy(export('with_imu'))
        b,_=op.walking_policy(export())
        with self.assertRaises(ValueError):
            hs.motion_request(a,s,'suspended')
        for bad in [0.,.5,None,True,float('nan')]:
            with self.assertRaises(ValueError):
                hs.motion_request(b,bad,'ground')
        quat=attitude(imu(yaw=-math.pi+.01),math.pi-.02)
        obs=a.observation(a.q0,np.zeros(12),[.01,.02,.03],quat,.025,.1)
        self.assertEqual(obs.shape,(49,))
        np.testing.assert_allclose(obs[42:],[.1,0,0,0,1,.5,.3],atol=1e-6)
        np.testing.assert_allclose(obs[24:27],[.01,.02,.03],atol=1e-6)
        obs=b.observation(b.q0,np.zeros(12),[1.,2.,3.],quat,.05,0.)
        np.testing.assert_array_equal(obs[24:30],[0,0,0,0,0,-1])
        np.testing.assert_array_equal(obs[-7:],np.zeros(7))

    def test_server_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            s=Operator(None,Path(tmp)/'empty.json',None,ROOT/'POLICY')
            entries=[x for x in s.list_policies() if x['name'].startswith('hzw49_')]
            self.assertEqual({x['hzw_variant'] for x in entries},{'with_imu','without_imu'})
            self.assertTrue(all(not x['error'] for x in entries))
            with self.assertRaises(ValueError):
                s.handle(dict(op='walk',name=entries[0]['name']))

    def test_ground_allowlist_and_start_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            s=Operator(None,Path(tmp)/'empty.json',None,ROOT/'POLICY')
            hw=s.hw=self.hardware(Clock())
            s.suspended_test=True
            hw.start_tilt_limit=10.
            hw.imu.sample=lambda:imu(tilt=math.radians(11))
            self.assertIsNotNone(hs.sensor(hw,starting=True,support='ground'))
            with self.assertRaisesRegex(ValueError,'pose limit'):
                hs.sensor(hw,starting=True,support='suspended')
            hw.imu.sample=lambda:imu(tilt=math.radians(19))
            with self.assertRaisesRegex(ValueError,'pose limit'):
                hs.sensor(hw,starting=True,support='ground')
            for ground_enabled, variant, support, allowed in (
                (False,'with_imu','ground',False),
                (True,'with_imu','ground',True),
                (True,'without_imu','ground',True),
                (True,'with_imu','suspended',False),
                (True,'without_imu','suspended',True),
            ):
                s.allow_ground=ground_enabled
                with patch.object(hw,'at_stand_target',return_value=True),patch.object(hw,'policy') as start:
                    if allowed:
                        s.walk(export(variant).name,forward=.1,support=support)
                        self.assertEqual(start.call_args.kwargs['support'],support)
                    else:
                        with self.assertRaisesRegex(ValueError,'allowed'):
                            s.walk(export(variant).name,forward=.1,support=support)
                        start.assert_not_called()

    def test_split_feedback(self):
        bus=sb.Bus(sb.SIM_PORT)
        ids=list(range(7,13))+list(range(1,7))
        bus.echo=bus.s.echo=True
        with patch.object(bus,'_tx',wraps=bus._tx) as tx:
            pos,_,_=hs.feedback(bus,ids,False)
            self.assertEqual([list(c.args[0][7:-1]) for c in tx.call_args_list],[ids[:6],ids[6:]])
            self.assertEqual(pos.tolist(),[2048+7*i for i in ids])
        read=bus.s.read
        def corrupt(n):
            data=read(n)
            if n==180 and data[2]==1:
                return data[:-1]+bytes([data[-1]^1])
            return data
        with patch.object(bus.s,'read',corrupt), self.assertRaisesRegex(ValueError,'checksum error'):
            hs.feedback(bus,ids,False)

    def test_i35_read_order_preserves_joint_mapping(self):
        bus = sb.Bus(sb.SIM_PORT)
        ids = [8,9,10,11,12,13,2,3,4,5,6,7]
        bus.s.mem[13] = bus.s.mem[1].copy()
        for sid in ids:
            row = bus.s.mem[sid]
            row[sb.PRESENT:sb.PRESENT+2] = bytes(sb.le16(2000+sid))
            row[sb.TEMP] = 20+sid
            row[sb.VOLT] = 100+sid
        with patch.object(bus,'_tx',wraps=bus._tx) as tx:
            pos,volt,temp = hs.feedback(bus,ids,False)
        self.assertEqual(list(tx.call_args_list[0].args[0][7:-1]),[12,9,10,11,8,13])
        self.assertEqual(pos.tolist(),[2000+i for i in ids])
        self.assertEqual(temp.tolist(),[20+i for i in ids])
        self.assertEqual(volt.tolist(),[(100+i)/10 for i in ids])

    def test_retry_budget(self):
        ids=list(range(1,13))
        for idle,powered,elapsed,expected in [(True,False,0,2),(False,False,0,1),(True,True,0,1),(True,False,15_000_000,1)]:
            bus=sb.Bus(sb.SIM_PORT)
            error=hs.ChecksumError(5,4,5)
            result=object()
            with patch.object(hs,'_read_frame',side_effect=[error,result]) as f, patch.object(hs.rt,'ns',side_effect=[0,elapsed,elapsed]):
                if expected==2:
                    self.assertIs(hs.feedback(bus,ids,powered,idle_retry=idle),result)
                else:
                    with self.assertRaises(hs.ChecksumError):
                        hs.feedback(bus,ids,powered,idle_retry=idle)
                self.assertEqual(f.call_count,expected)
                self.assertEqual(bus.rx_stats[error.key],1)

    def test_reject_expired_feedback(self):
        bus=sb.Bus(sb.SIM_PORT)
        with patch.object(hs.rt,'ns',side_effect=[0,10_000_001]),patch.object(hs,'_read_frame',return_value=object()):
            with self.assertRaises(TimeoutError):
                hs.feedback(bus,list(range(1,13)),True)

    def test_serial_owner(self):
        import threading
        bus=sb.Bus(sb.SIM_PORT)
        entered=threading.Event()
        def reader():
            entered.set()
            bus.ping(1)
        with patch.object(bus,'_tx',wraps=bus._tx) as tx:
            with bus.io_lock:
                thread=threading.Thread(target=reader)
                thread.start()
                self.assertTrue(entered.wait(.5))
                tx.assert_not_called()
            thread.join(1)
            self.assertFalse(thread.is_alive())
            tx.assert_called_once()

    def test_bad_first_group_is_drained(self):
        bus=sb.Bus(sb.SIM_PORT)
        ids=list(range(1,13))
        original=bus.s.read
        def corrupt(n):
            r=original(n)
            if r[2]==1:
                return r[:-1]+bytes([r[-1]^1])
            return r
        with patch.object(bus.s,'read',side_effect=corrupt):
            with self.assertRaises(hs.ChecksumError):
                hs.feedback(bus,ids,False)
        self.assertFalse(bus.s.out)
        self.assertEqual(len(hs.feedback(bus,ids,False)[0]),12)

    def test_guarded_packet(self):
        bus=sb.Bus(sb.SIM_PORT)
        ids=list(range(1,13))
        self.assertEqual(hs.feedback(bus,ids,False)[1].min(),12)
        bus.s.mem[5][sb.VOLT]=100
        self.assertEqual(hs.feedback(bus,ids,False)[1].min(),10)
        bus.s.mem[5][sb.VOLT]=120
        for address,value in [(sb.TEMP,70),(sb.TORQUE,1)]:
            prev=bus.s.mem[5][address]
            bus.s.mem[5][address]=value
            with self.assertRaises(ValueError):
                hs.feedback(bus,ids,False)
            bus.s.mem[5][address]=prev
        del bus.s.mem[12]
        with self.assertRaises(ValueError):
            hs.feedback(bus,ids,False)

    def hardware(self,clock):
        hw=rc.Hardware(lambda _:None,None,cal=lambda:dict(variant='I35',calibrated=True))
        hw.bus=sb.Bus(sb.SIM_PORT)
        hw.ids=list(range(1,13))
        hw.lo=-np.ones(12)*2
        hw.hi=-hw.lo
        hw.zero=np.full(12,2048)
        hw.sign=np.array([1,1,-1,-1,-1,1]+[1]*6)
        hw.last=hw.zero.copy()
        hw.bus.prepare(hw.ids,1200)
        for m in hw.bus.s.mem.values():
            m[sb.TORQUE]=1
            m[sb.PRESENT:sb.PRESENT+2]=bytes([0,8])
        hw.bus.s.log.clear()
        hw.bus.s._store_original=hw.bus.s._store

        def follow(i,addr,buf):
            m=hw.bus.s.mem[i]
            old=int.from_bytes(m[sb.PRESENT:sb.PRESENT+2],'little')
            hw.bus.s._store_original(i,addr,buf)
            if addr==sb.GOAL:
                goal=int.from_bytes(buf[:2],'little')
                m[sb.PRESENT:sb.PRESENT+2]=bytes(sb.le16(max(old-12,min(goal,old+12))))
        hw.bus.s._store=follow
        hw.stop=clock
        hw.imu=type('MockIMU',(),{'sample':staticmethod(imu),'resets':0})()
        hw.tel=dict(pos=hw.last,volt=np.full(12,12.),temp=np.full(12,30.),seen=np.full(12,clock.now))
        hw.alive=lambda: True
        hw.standing=True
        hw.console_seen=clock.now
        hw.csv=None
        return hw

    def test_stream(self):
        clock=Clock()
        hw=self.hardware(clock)
        hw.bus.s.mem[5][sb.TEMP]=0
        hw.tel['temp'][4]=0
        p,s=op.walking_policy(export())
        def wait(dt):
            clock.now+=dt
            hw.console_seen=clock.now
        hw.stop.wait=wait
        with patch.object(hs,'time',clock),patch.object(rc,'time',clock):
            hw.policy(p,(s,0.,0.),seconds=1.2,support='suspended')
            hw.run_policy(hw.jobs.pop(),hw.hold_q())
        np.testing.assert_array_equal(hw.last,hw.zero)
        self.assertEqual(len(hw.bus.s.log),570)
        self.assertEqual(p.k,110)
        self.assertEqual(hw.pol_info['text'],'Completed')
        self.assertFalse(hw.pol_info['active'])

    def test_no_output_on_control_fault(self):
        for kind in ('stale','timeout','tilt','missing_temperature','high_temperature','disconnected','calibration','reset'):
            clock=Clock()
            hw=self.hardware(clock)
            if kind=='stale': hw.imu.sample=lambda:imu(age=.11)
            if kind=='tilt': hw.imu.sample=lambda:imu(tilt=.3)
            if kind=='timeout': hw.console_seen=0.
            if kind=='missing_temperature': hw.bus.s.mem[6][sb.TEMP]=0
            if kind=='high_temperature': hw.bus.s.mem[5][sb.TEMP]=70
            if kind=='disconnected': hw.pol_quit=True
            if kind=='calibration': hw.cal=lambda:dict(calibrated=False)
            if kind=='reset':
                def restart():
                    hw.imu.resets+=1
                    return imu()
                hw.imu.sample=restart
            p,s=op.walking_policy(export())
            with patch.object(hs,'time',clock),patch.object(rc,'time',clock):
                with self.assertRaises(ValueError,msg=kind):
                    hs.stream(hw,dict(policy=p,speed=s,support='suspended',seconds=1.2))
            self.assertEqual(hw.bus.s.log,[],kind)

    def test_feedback_time_has_budget(self):
        clock=Clock()
        hw=self.hardware(clock)
        p,s=op.walking_policy(export())
        original_feedback=hs.feedback
        stamps=[]
        original_send=hw.send
        def feedback(*args):
            result=original_feedback(*args)
            clock.now+=.007
            return result
        def send(goal):
            stamps.append(clock.now)
            original_send(goal)
        def wait(dt):
            clock.now+=dt+.0003
            hw.console_seen=clock.now
        hw.stop.wait=wait
        hw.send=send
        with patch.object(hs,'time',clock),patch.object(rc,'time',clock),patch.object(hs,'feedback',feedback):
            hs.stream(hw,dict(policy=p,speed=s,support='suspended',seconds=1.2))
        self.assertEqual(hw.pol_info['text'],'Completed')
        self.assertTrue(np.all(np.diff(stamps)>=.0095-1e-9))

        self.assertAlmostEqual(stamps[-1]-stamps[0],(len(stamps)-1)*.010,delta=.001)

if __name__=='__main__':
    unittest.main()
