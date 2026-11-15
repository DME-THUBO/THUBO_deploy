import argparse
import json
import torch

def inspect(path):
    p = torch.load(path, map_location='cpu', weights_only=False)
    return {'keys': list(p), 'iteration': p['iter'], 'actor': {k:list(v.shape) for k,v in p['actor_state_dict'].items()},
            'critic': {k:list(v.shape) for k,v in p['critic_state_dict'].items()}, 'infos': p['infos']}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inspect a trusted local PyTorch checkpoint')
    parser.add_argument('checkpoint')
    print(json.dumps(inspect(parser.parse_args().checkpoint), indent=2))
