from pathlib import Path
import time
import numpy as np
import pytest
import yaml
from robot.robot_state import RobotState
from robot.joint_mapping import JointMapping
from policy.observation import ObservationBuilder
from policy.action_processor import ActionProcessor
from policy.onnx_runner import OnnxRunner
from hardware.mock_robot import MockRobot
from control.control_loop import ControlLoop
from control.safety_controller import SafetyController
ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT/'models/rainbow_stand_flat_woimu/model_config.yaml').read_text())

def test_rainbow_no_imu_contract():
    assert CONFIG['observation_dim'] == 36
    assert CONFIG['observation_order'] == ['joint_pos_rel', 'joint_vel_rel', 'last_action']
    assert CONFIG['imu_enabled'] is False
    model = ROOT/'models/rainbow/RAINBOW.xml'
    assert model.is_file()
    assert not (ROOT/'models/THUBO/THUBO.xml').exists()

def test_mapping_roundtrip():
    mapping = JointMapping(list(reversed(range(12))), [-1,1]*6, np.arange(12)*0.01)
    q = np.linspace(-0.5,0.5,12,dtype=np.float32)
    np.testing.assert_allclose(mapping.to_policy(mapping.to_device(q)),q,atol=1e-7)
    np.testing.assert_allclose(mapping.to_policy(q[mapping.indices]*mapping.signs,velocity=True),q)

def test_gravity_and_reset():
    robot = MockRobot(CONFIG)
    state = robot.get_state()
    np.testing.assert_array_equal(state.projected_gravity,[0,0,-1])
    state.base_quat = np.array([np.sqrt(0.5),0,np.sqrt(0.5),0],dtype=np.float32)
    np.testing.assert_allclose(state.projected_gravity,[1,0,0],atol=2e-7)
    b = ObservationBuilder(CONFIG)
    b.record_action(np.ones(12)); b.reset()
    np.testing.assert_array_equal(b.previous_action,np.zeros(12))

@pytest.mark.parametrize('fault',['timeout','motor_fault'])
def test_fault_closes_robot(fault):
    robot = MockRobot(CONFIG)
    setattr(robot,fault,True)
    with pytest.raises(RuntimeError):
        ControlLoop(robot,lambda obs:np.zeros(12),CONFIG).run(1,[0,0,0],False)
    assert robot.closed

@pytest.mark.parametrize('bad',[np.full(12,np.nan),np.full(12,np.inf),np.zeros(11),np.full(12,100)])
def test_reject_bad_action(bad):
    with pytest.raises(ValueError): ActionProcessor(CONFIG).process(bad)

def test_reject_bad_observation():
    robot = MockRobot(CONFIG)
    state = robot.get_state(); state.joint_vel[0] = np.nan
    with pytest.raises(ValueError): ObservationBuilder(CONFIG).build(state,[0,0,0],0)
    with pytest.raises(ValueError): SafetyController(CONFIG).check(state)

def test_no_imu_observation_and_safety():
    config = CONFIG
    state = RobotState(np.asarray(config['default_joint_pos'],dtype=np.float32), np.zeros(12,dtype=np.float32), timestamp=time.monotonic())
    state.base_quat = None
    state.base_ang_vel = None
    SafetyController(config).check(state)
    obs = ObservationBuilder(config).build(state)
    assert obs.shape == (36,)
    np.testing.assert_array_equal(obs[24:36], np.zeros(12, dtype=np.float32))

def test_mock_runtime():
    robot = MockRobot(CONFIG)
    result = ControlLoop(robot,OnnxRunner(ROOT/'models/rainbow_stand_flat_woimu/policy.onnx'),CONFIG).run(100,[0,0,0],False)
    assert result['steps'] == 100 and robot.closed
