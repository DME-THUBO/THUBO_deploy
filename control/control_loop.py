import time
from policy.observation import ObservationBuilder
from policy.action_processor import ActionProcessor
from control.safety_controller import SafetyController

class ControlLoop:
    def __init__(self, robot, policy, config):
        self.robot, self.policy = robot, policy
        self.builder = ObservationBuilder(config)
        self.processor = ActionProcessor(config)
        self.safety = SafetyController(config)

    def run(self, steps, command, realtime=True):
        self.builder.reset()
        start = time.monotonic()
        try:
            for step in range(steps):
                state = self.robot.get_state()
                self.safety.check(state)
                obs = self.builder.build(state, command, step)
                action = self.policy(obs)
                self.robot.send_command(self.processor.process(action, saturate=True))
                self.builder.record_action(action)
                if realtime:
                    time.sleep(max(0, start+(step+1)*0.02-time.monotonic()))
            return {'steps': steps, 'elapsed_s': time.monotonic()-start}
        finally:
            self.robot.close()
