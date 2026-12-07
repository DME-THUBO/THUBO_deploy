# RAINBOW deployment runtime

This repository targets the 12-DoF RAINBOW robot and its `RAINBOW-Stand-Flat-woIMU` policy. The first runtime has no IMU input and uses a 36-element actor observation. The model artifact and interface are under `models/rainbow_stand_flat_woimu/`; the only robot description is `models/rainbow/RAINBOW.xml` with its mesh assets.

Run the mock runtime on the development PC:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python main.py --mode mock --steps 100 --fast
.venv/bin/python -m pytest -q
```

To export the selected checkpoint from the training checkout:

```bash
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python tools/inspect_checkpoint.py "$TRAINING_REPO/logs/RAINBOW/rainbow_stand_flat_woimu/2026-11-23_22-10-25_thubo_hotload_20261123_221022/model_100.pt"
.venv/bin/python tools/export_onnx.py --training-repo "$TRAINING_REPO" --checkpoint "$TRAINING_REPO/logs/RAINBOW/rainbow_stand_flat_woimu/2026-11-23_22-10-25_thubo_hotload_20261123_221022/model_100.pt"
```

Use only trusted local PyTorch checkpoints for inspection and export. Runtime inference uses ONNX Runtime CPU and does not import PyTorch or MJLab. `config/deployment.yaml` selects the model. Real servo access remains disabled until motor IDs, direction, offsets, limits, and a hardware driver are verified. See `docs/model_interface.md` and `AAAmigration/暂时忽略_TODO.md`.
