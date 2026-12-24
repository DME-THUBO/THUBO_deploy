# Walking policies

- `with_imu/model_2000.pt` is the default **With IMU** preview checkpoint.
- `without_imu/model_2000.pt` is the **Without IMU** preview checkpoint.

On the PC, run `python checks/export_hzw49.py` from the project root to generate `hzw49_with_imu_2000.npz` and `hzw49_without_imu_2000.npz`. The two files have distinct weight fingerprints. Only the verified deployment exports are accepted by the 49-input path. See [the controller and test notes](../docs/hzw49.md).
