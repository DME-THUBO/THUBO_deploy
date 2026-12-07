# RAINBOW Deployment Preparation

Implemented on the development PC, 2026-11-23.

- Registered the RAINBOW MJCF and referenced mesh assets as the only robot model in this deployment repository.
- Selected checkpoint `model_100.pt` for `RAINBOW-Stand-Flat-woIMU`.
- Actor contract: 36 observations to 12 raw joint actions; no IMU, velocity command, or gait phase terms.
- Training action transform: default joint pose plus 0.35 times raw action.
- Development checks and ONNX/PyTorch parity are recorded in `models/rainbow_stand_flat_woimu/export_info.json` after export.
- Orange Pi remote provisioning is pending because the configured `orangepi` SSH hostname does not currently resolve from the development PC.
- Hardware drivers, servo mapping/calibration, and physical motion tests are not part of this model-export step.
