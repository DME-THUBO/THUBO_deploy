"""Write calibration.json as a template: ids 1..12 in joint order, direction +1, zero 2048. Edit after measuring."""
import json
from pathlib import Path
NAMES = [f'{s}_{j}' for s in ('left', 'right') for j in ('hip_yaw', 'hip_roll', 'hip_pitch', 'knee_pitch', 'ankle_pitch', 'ankle_roll')]
cal = dict(calibrated=False,
           note='Template. Set "calibrated": true only after id, direction and zero_count of all 12 servos are measured on the robot. '
                'Model axes: yaw +Z (up), roll +X (forward), pitch +Y (left); positive knee = flexion; right-hand rule.',
           limits_deg=dict(hip_yaw=[-15, 15], hip_roll=[-30, 30], hip_pitch=[-60, 45], knee_pitch=[0, 100], ankle_pitch=[-60, 60], ankle_roll=[-30, 30]),
           joints={n: dict(id=i + 1, direction=1, zero_count=2048) for i, n in enumerate(NAMES)})
Path(__file__).with_name('calibration.json').write_text(json.dumps(cal, indent=1), encoding='utf8')
