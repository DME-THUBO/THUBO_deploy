import argparse
import json
from pathlib import Path
import yaml
from hardware.mock_robot import MockRobot
from policy.onnx_runner import OnnxRunner
from control.control_loop import ControlLoop

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['mock'], default='mock')
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--fast', action='store_true')
    a = p.parse_args()
    if a.steps <= 0:
        p.error('--steps must be positive')
    deployment = yaml.safe_load((ROOT/'config/deployment.yaml').read_text())
    config = yaml.safe_load((ROOT/deployment['model_config']).read_text())
    config['imu_enabled'] = bool(deployment.get('imu_enabled', config.get('imu_enabled', True)))
    result = ControlLoop(MockRobot(config), OnnxRunner(ROOT/deployment['model']), config).run(a.steps, [0, 0, 0], not a.fast)
    print(json.dumps(result))

if __name__ == '__main__':
    main()
