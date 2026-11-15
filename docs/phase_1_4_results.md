# Phase 1–4 execution record

Implemented and validated on the development PC, 2026-11-16.

- Phase 1: inspected checkpoint and current training source; documented 47-input/12-output interface, critic, identity normalization, phase, raw previous actions, actuator semantics, units and source hashes.
- Phase 2: unified state/command interfaces, mock-only CLI, sensor fixture, mapping, observation builder, ONNX runner, target processing and safety checks.
- Phase 3: ONNX checker passed; 256 fixed random samples: max absolute error 4.76837158203125e-6, mean 5.007702270631853e-7. CPU inference mean 0.006697 ms, p99 0.008375 ms (local microbenchmark only).
- Phase 4: actual MJLab CPU rollout, 96 samples/four commands. Reconstructed observation error 5.960464477539063e-8; original RSL-RL versus export actor error 1.1920928955078125e-7; ONNX action error 4.76837158203125e-7; action target error 0.0. Fixture retains state, command, step, previous action, actor observation, training action and targets.
- Validation: 11 pytest cases passed; Python compile check passed; two 100-step real-time mock runs (zero and forward command) completed; model artifact checksums verified.

Historical provenance limitation: original training PyTorch version and training-time commit are absent from checkpoint metadata and cannot be confirmed. Export versions and the inspected current source commit are recorded. The checklist leaves the original-version item open rather than inventing provenance.

The mock fixture holds the default sensor pose and records targets; it does not demonstrate robot balance. Runtime target saturation is a separate output guard, not part of the training action transform. Model limits and identity mapping are not hardware calibration. No hardware drivers or physical robot execution were performed. Phase 5 onward is pending.
