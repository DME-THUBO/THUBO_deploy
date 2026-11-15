# THUBO deployment — development PC Phases 1–4

Independent deployment runtime for the 12-DoF flat velocity actor. Hardware drivers and robot operation are deferred. Runtime dependencies exclude PyTorch and MJLab.

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python main.py --mode mock --steps 100
.venv/bin/python main.py --mode mock --command 0.2 0 0 --steps 100
```

Development and export (set TRAINING_REPO to your training checkout):

```bash
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python tools/inspect_checkpoint.py "$TRAINING_REPO/logs/rsl_rl/dme_thubo_flat_velocity/model_3500.pt"
.venv/bin/python tools/export_onnx.py --training-repo "$TRAINING_REPO" --checkpoint "$TRAINING_REPO/logs/rsl_rl/dme_thubo_flat_velocity/model_3500.pt"
.venv/bin/python tools/replay_validation.py --training-repo "$TRAINING_REPO" --checkpoint "$TRAINING_REPO/logs/rsl_rl/dme_thubo_flat_velocity/model_3500.pt"
.venv/bin/python -m pytest -q
.venv/bin/python -m compileall -q main.py robot policy hardware control tools tests
(cd models/dme_thubo_flat_velocity && sha256sum -c SHA256SUMS)
```

Only load trusted local PyTorch checkpoints: inspection/export use pickle loading. Model paths resolve relative to this repository; no runtime import of the training repository is required. `config/deployment.yaml` selects model artifacts. The initial mock pose and model limits come from model_config.yaml. Mock sensors hold the configured pose and record sent commands; this fixture is not a physics simulator. The loop saturates motor targets to XML joint ranges, while raw policy actions remain unchanged. Mock timeout and motor faults can be injected through MockRobot flags and are tested. Joint mapping uses mock identity calibration; real motor mapping and mechanical-limit calibration belong to later phases.

See [model interface](docs/model_interface.md), [execution record](docs/phase_1_4_results.md), `models/dme_thubo_flat_velocity/export_info.json`, and `tests/data/replay_report.json`. Phases 5 onward, long-duration integration qualification and physical deployment remain outside this delivery.
