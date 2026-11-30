# RAINBOW 12 DOF MuJoCo 仿真

仿真直接加载从 `THUBO_deploy` 复制的真实模型：`models/rainbow/RAINBOW.xml` 及其 `visual/`、`collision/` 网格。

关节与舵机 ID 按当前约定绑定：右腿 `ID2-ID7`，左腿 `ID8-ID13`。模型的 `home` keyframe 作为 0 位站立目标。

## 安装

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r simulation/requirements.txt
```

## 启动 Qt 控制窗

```bash
.venv/bin/python simulation/control_gui.py
```

在 Qt 窗口中点击“启动 MuJoCo 仿真”，会打开独立的 MuJoCo 可视化窗口；点击“0 位置站立”可将 `home` 目标发送给仿真位置控制器。确认 URT2、供电和总线接线无误后，点击“读取真机当前位置（只读）”：Qt 会显示 `right_leg=[ID2..ID7]`、`left_leg=[ID8..ID13]`，并把同一数据通过本地仿真端口映射到 MuJoCo。

读取真机只读寄存器，不写目标位置、不使能扭矩；仿真映射暂以每个舵机 `2048` 为中心，正式使用前应替换为逐关节实测零位标定值。

点击“站立使能”会检查真机 ID2-13 均为位置模式，读取全部当前位置，先将读数写入各舵机目标位置，再开启扭矩以保持当前位姿。该操作不修改零点，也不会自动移动到标准站姿；请先将机器人扶稳在需要保持的姿态。无需启动仿真即可使用，操作期间与其他真机操作互斥；失败时请查看日志并检查实际使能状态。

Qt 中的“硬件校准：当前位置 -> 2048”会向全部 ID2-13 写入 STS 硬件校准命令（寄存器 40 = 128），改变真机编码器零点。只有机构卸载并确认风险后才能使用；仿真软件零位按钮不会写硬件。
