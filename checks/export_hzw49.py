"""Reproducible PC-only export. No inference, no transport, no active calibration."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'HARDWARE'))
from operator_policy import load_actor
from hzw49 import ACTORS, Policy49, metadata


def export(out):
    out.mkdir(exist_ok=True,parents=True)
    for variant in ACTORS:
        source = ROOT/'POLICY'/variant/'model_2000.pt'
        weights, biases, info = load_actor(source)
        if info['iteration']!=2000 or info['activation']!='elu':
            raise ValueError('Unexpected checkpoint.')
        meta = metadata(variant)
        Policy49(weights,biases,meta)
        path = out/f'hzw49_{variant}_2000.npz'
        np.savez_compressed(path,meta=json.dumps(meta,allow_nan=False),
                            **{f'W{i}':v for i,v in enumerate(weights)},
                            **{f'b{i}':v for i,v in enumerate(biases)})
        w,b,m = load_actor(path)
        Policy49(w,b,m)
        for a,reloaded in zip(weights+biases,w+b):
            np.testing.assert_array_equal(a,reloaded)
        print(path.name, meta['actor_sha256'], 'lossless export')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'POLICY')
    export(parser.parse_args().out)
