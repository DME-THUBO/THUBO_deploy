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
CONFIG = yaml.safe_load((ROOT/'models/dme_thubo_flat_velocity/model_config.yaml').read_text())

def test_training_replay():
    data = np.load(ROOT/'tests/data/training_replay.npz')
    builder = ObservationBuilder(CONFIG)
    runner = OnnxRunner(ROOT/'models/dme_thubo_flat_velocity/policy.onnx')
    processor = ActionProcessor(CONFIG)
    assert len(data['step']) >= 96
    for i, step in enumerate(data['step']):
        state = RobotState(data['joint_pos'][i],data['joint_vel'][i],data['quat'][i],data['ang_vel'][i],time.monotonic())
        builder.record_action(data['previous_action'][i])
        obs = builder.build(state,data['command'][i],step)
        np.testing.assert_allclose(obs,data['observation'][i],rtol=0,atol=1e-5)
        np.testing.assert_allclose(runner(obs),data['action'][i],rtol=0,atol=1e-4)
        np.testing.assert_allclose(processor.targets(data['action'][i]),data['target'][i],atol=1e-6)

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

def test_mock_runtime():
    robot = MockRobot(CONFIG)
    result = ControlLoop(robot,OnnxRunner(ROOT/'models/dme_thubo_flat_velocity/policy.onnx'),CONFIG).run(100,[0,0,0],False)
    assert result['steps'] == 100 and robot.closed
