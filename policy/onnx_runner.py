import numpy as np
import onnxruntime as ort

class OnnxRunner:
    def __init__(self, path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        i, = self.session.get_inputs()
        o, = self.session.get_outputs()
        if i.name != 'observation' or i.shape[0] != 1 or o.name != 'action' or o.shape != [1,12]:
            raise ValueError("Unexpected model interface")
        self.observation_dim = int(i.shape[1])

    def __call__(self, observation):
        obs = np.asarray(observation, dtype=np.float32)
        if obs.shape != (self.observation_dim,) or not np.isfinite(obs).all():
            raise ValueError("Invalid inference input")
        a = self.session.run(['action'], {'observation': obs[None]})[0][0]
        if a.shape != (12,) or not np.isfinite(a).all():
            raise ValueError("Invalid inference output")
        return a
