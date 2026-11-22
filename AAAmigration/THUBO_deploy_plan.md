以下为转换后的任务清单，使用 `- [ ]` 表示 TODO `[]`。

# THUBO_deploy：完整实施 TODO List

核心原则：

- [ ] 先在开发电脑证明模型部署正确，再在 Orange Pi 证明硬件部署正确。
- [ ] 不在 Orange Pi 上开发模型导出逻辑。
- [ ] 不在模型尚未验证时直接连接电机运行 Policy。

项目最终交付目标：

- [ ] Development PC 100%：模型接口、导出、离线验证。
- [ ] Orange Pi 5 100%：驱动、通信、推理、实机验证。
- [ ] 最终通过统一 Deployment Runtime，运行 `dme_thubo_flat_velocity` Policy，控制 12-DoF THUBO 实机。

# Phase 0 — 项目准备与仓库创建

Development PC

目标：建立独立的部署仓库，不修改原始训练仓库。

- [ ] 0.1 确认开发电脑可以正常访问 `THUBO_rl_mjlab`
- [ ] 0.2 确认训练仓库工作区干净，记录当前 Git commit
- [ ] 0.3 创建独立仓库 `THUBO_deploy`
- [ ] 0.4 创建 Python 虚拟环境
- [ ] 0.5 创建基础目录结构
- [ ] 0.6 编写 `README.md`
- [ ] 0.7 编写 `requirements.txt`
- [ ] 0.8 编写 `.gitignore`
- [ ] 0.9 建立开发环境和部署环境的依赖隔离

建议先执行：

```bash
mkdir THUBO_deploy
cd THUBO_deploy

git init

mkdir -p \
    config \
    models/dme_thubo_flat_velocity \
    hardware/sts3250 \
    hardware/bno085 \
    robot \
    state_estimation \
    policy \
    control \
    tools \
    tests \
    scripts

touch README.md requirements.txt .gitignore
```

# Phase 1 — 训练仓库分析（最重要）

Development PC

目标：从 `THUBO_rl_mjlab` 提取模型的真实接口。

- [x] 本阶段暂时不写实机驱动。
- [x] 本阶段不运行机器人。

## 1.1 Checkpoint 分析

- [x] 1.1.1 找到 `model_3500.pt`
- [x] 1.1.2 使用 PyTorch 加载 Checkpoint
- [x] 1.1.3 检查 Checkpoint 所包含的 Key
- [x] 1.1.4 确认 Actor 网络结构
- [x] 1.1.5 确认是否存在 Critic 网络
- [x] 1.1.6 确认是否包含 Observation Normalizer
- [x] 1.1.7 确认 Actor 是否依赖历史观测或其他网络模块
- [ ] 1.1.8 确认训练使用的 PyTorch 版本（原始环境缺失，checkpoint 未记录；导出版本已记录）

## 1.2 Observation 分析

- [x] 1.2.1 找到 Flat Velocity Task 配置
- [x] 1.2.2 找到 Actor Observation Group
- [x] 1.2.3 列出所有 Observation Term
- [x] 1.2.4 确认每个 Term 的维度
- [x] 1.2.5 确认 Term 的排列顺序
- [x] 1.2.6 确认 Observation Scaling
- [x] 1.2.7 确认是否存在 Observation Normalization
- [x] 1.2.8 确认是否使用 Observation History
- [x] 1.2.9 确认哪些数据实机能够直接获得
- [x] 1.2.10 确认哪些数据需要额外状态估计

特别关注：

- [x] Base Angular Velocity
- [x] Projected Gravity
- [x] Joint Position
- [x] Joint Velocity
- [x] Previous Action
- [x] Velocity Command
- [x] Base Linear Velocity（如果实际 Actor 使用）

## 1.3 Action 分析

- [x] 1.3.1 确认 Action Dimension
- [x] 1.3.2 确认 Action 对应的关节顺序
- [x] 1.3.3 确认 Action Scale
- [x] 1.3.4 确认 Default Joint Position
- [x] 1.3.5 确认 Action Offset
- [x] 1.3.6 确认 Action Clipping
- [x] 1.3.7 确认仿真执行器模型
- [x] 1.3.8 确认训练时 Policy 控制频率

## 1.4 建立模型接口文档

- [x] 1.4.1 创建 `docs/model_interface.md`
- [x] 1.4.2 记录 Observation 完整定义
- [x] 1.4.3 记录 Action 完整定义
- [x] 1.4.4 记录 Joint Order
- [x] 1.4.5 记录 Normalization
- [x] 1.4.6 记录控制周期
- [x] 1.4.7 记录训练仓库 Git commit 和 Checkpoint 来源

Phase 1 验收标准：

- [x] 能够明确回答：`N_obs -> Actor -> 12`
- [x] 知道这 12 个输出究竟代表什么。

# Phase 2 — 建立 THUBO_deploy 的基础代码

Development PC

目标：搭建完整软件框架，但暂时不连接真实电机。

## 2.1 建立代码模块

- [x] 2.1.1 创建 `main.py`
- [x] 2.1.2 创建 `robot/robot_interface.py`
- [x] 2.1.3 创建 `robot/robot_state.py`
- [x] 2.1.4 创建 `robot/robot_command.py`
- [x] 2.1.5 创建 `robot/joint_mapping.py`
- [x] 2.1.6 创建 `policy/onnx_runner.py`
- [x] 2.1.7 创建 `policy/observation.py`
- [x] 2.1.8 创建 `policy/action_processor.py`
- [x] 2.1.9 创建 `control/control_loop.py`
- [x] 2.1.10 创建 `control/safety_controller.py`
- [x] 2.1.11 创建 `config/robot.yaml`
- [x] 2.1.12 创建 `config/deployment.yaml`

## 2.2 设计统一数据接口

- [x] 2.2.1 定义 `RobotState`
- [x] 2.2.2 定义 `RobotCommand`
- [x] 2.2.3 统一关节数组的数据类型（`float32` 或明确转换）
- [x] 2.2.4 统一角度单位（内部统一使用 rad）
- [x] 2.2.5 统一角速度单位（rad/s）
- [x] 2.2.6 统一 IMU 四元数排列和坐标系
- [x] 2.2.7 定义传感器时间戳
- [x] 2.2.8 定义通信异常状态

建议最终的状态接口：

```python
@dataclass
class RobotState:
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    base_quat: np.ndarray
    base_ang_vel: np.ndarray
    projected_gravity: np.ndarray
    timestamp: float
    valid: bool
```

- [x] `projected_gravity` 应通过姿态和坐标系计算得到，而不是假设 IMU 直接输出了训练所需的全部字段。

## 2.3 实现 Mock Hardware

- [x] 2.3.1 创建 `hardware/mock_robot.py`
- [x] 2.3.2 模拟 12 个关节的 Joint Position
- [x] 2.3.3 模拟 12 个关节的 Joint Velocity
- [x] 2.3.4 模拟 IMU Quaternion
- [x] 2.3.5 模拟 Angular Velocity
- [x] 2.3.6 支持输入 Velocity Command
- [x] 2.3.7 支持模拟通信超时
- [x] 2.3.8 支持模拟电机异常

Phase 2 验收标准：

- [x] 不连接任何硬件，也可以启动 `main.py`。
- [x] 通过 Mock Hardware 完成完整的软件模块调用。

# Phase 3 — 模型导出与 ONNX 验证

Development PC

目标：将训练 Checkpoint 转换成独立的推理模型。

## 3.1 导出脚本

- [x] 3.1.1 创建 `tools/inspect_checkpoint.py`
- [x] 3.1.2 创建 `tools/export_onnx.py`
- [x] 3.1.3 加载 `model_3500.pt`
- [x] 3.1.4 提取 Actor 网络
- [x] 3.1.5 恢复必要的 Normalization
- [x] 3.1.6 确认 Actor 输入维度
- [x] 3.1.7 确认 Actor 输出维度
- [x] 3.1.8 设置正确的 Dummy Input
- [x] 3.1.9 导出 `policy.onnx`
- [x] 3.1.10 保存模型接口配置
- [x] 3.1.11 记录导出所用的软件版本

## 3.2 ONNX 基础验证

- [x] 3.2.1 使用 ONNX Checker 检查模型
- [x] 3.2.2 使用 ONNX Runtime 加载模型
- [x] 3.2.3 检查 Input Name
- [x] 3.2.4 检查 Input Shape
- [x] 3.2.5 检查 Output Name
- [x] 3.2.6 检查 Output Shape
- [x] 3.2.7 使用随机 Observation 测试
- [x] 3.2.8 检查输出是否包含 NaN / Inf
- [x] 3.2.9 检查 CPU 推理延迟

## 3.3 PyTorch 与 ONNX 一致性验证

- [x] 3.3.1 准备一组固定 Observation
- [x] 3.3.2 使用 PyTorch Actor 推理
- [x] 3.3.3 使用 ONNX Runtime 推理
- [x] 3.3.4 对比两边输出
- [x] 3.3.5 计算最大绝对误差
- [x] 3.3.6 计算平均绝对误差
- [x] 3.3.7 使用不同 Observation 重复验证
- [x] 3.3.8 验证 Normalization 一致性

一致性公式：

`E_max = max |a_PT - a_ONNX|`

建议初期 FP32 测试目标：

- [x] `E_max < 1e-4`
- [x] 注意：这是工程验收目标，不是对所有网络都适用的固定保证；如果算子或执行精度有差异，需要结合具体网络确定容差。

## 3.4 模型产物管理

- [x] 3.4.1 保存 `policy.onnx`
- [x] 3.4.2 保存 `model_config.yaml`
- [x] 3.4.3 保存模型 SHA256
- [x] 3.4.4 保存训练 Checkpoint 来源
- [x] 3.4.5 保存导出脚本
- [x] 3.4.6 保存测试结果

建议模型目录：

```text
models/
└── dme_thubo_flat_velocity/
    ├── policy.onnx
    ├── model_config.yaml
    ├── export_info.json
    └── SHA256SUMS
```

Phase 3 验收标准：

- [x] 给定同一份 Observation，PyTorch 与 ONNX 能够得到符合预设误差范围的 Action。

# Phase 4 — Observation / Action 完整适配

Development PC

目标：确保部署端与训练端的数据处理完全一致。

## 4.1 Observation Builder

- [x] 4.1.1 实现每个 Observation Term
- [x] 4.1.2 实现 Observation 排列
- [x] 4.1.3 实现 Observation Scaling
- [x] 4.1.4 实现 Normalization
- [x] 4.1.5 实现历史观测缓存（如需要）
- [x] 4.1.6 实现 Previous Action
- [x] 4.1.7 实现 Velocity Command
- [x] 4.1.8 实现 Projected Gravity
- [x] 4.1.9 实现关节状态转换
- [x] 4.1.10 实现 Observation Shape 检查

## 4.2 Action Processor

- [x] 4.2.1 实现 Actor 输出读取
- [x] 4.2.2 实现 Action Scaling
- [x] 4.2.3 实现 Default Joint Position Offset
- [x] 4.2.4 实现 Joint Mapping
- [x] 4.2.5 实现关节方向转换
- [x] 4.2.6 实现机械限位检查
- [x] 4.2.7 实现输出异常检测

## 4.3 离线数据回放测试

- [x] 4.3.1 从训练环境获取真实 Observation 样本
- [x] 4.3.2 保存对应的训练端 Action
- [x] 4.3.3 使用部署端 Observation Builder 重建输入
- [x] 4.3.4 对比重建 Observation
- [x] 4.3.5 对比 PyTorch Action
- [x] 4.3.6 对比 ONNX Action
- [x] 4.3.7 验证不同时间步的 Previous Action
- [x] 4.3.8 验证不同速度指令下的输出

特别注意：

- [x] 随机输入只能验证网络是否能运行，不能验证 Observation 是否正确。
- [x] 必须增加真实训练数据的回放测试。

Phase 4 验收标准：

- [x] 从训练环境导出的真实状态数据，经过部署端 Observation Builder 后，能够正确重建训练端 Actor 的输入。

# Phase 5 — 硬件驱动开发

Development PC：代码开发  
Orange Pi 5：硬件验证

目标：先在开发电脑写好驱动代码，后续再在 Orange Pi 上验证 UART。

## 5.1 STS3250 Driver

From Feetech wiki :
git clone --recurse-submodules https://github.com/ftservo/ftservo-wiki.git
That gives you docs + memory tables + SDK references.

- [ ] 5.1.1 确认 STS3250 官方通信协议
- [ ] 5.1.2 确认使用的串口转接硬件
- [ ] 5.1.3 确认 TTL 半双工收发方向控制方式
- [ ] 5.1.4 确认波特率
- [ ] 5.1.5 确认电机 ID 分配
- [ ] 5.1.6 实现 UART 初始化
- [ ] 5.1.7 实现 Ping
- [ ] 5.1.8 实现读取位置
- [ ] 5.1.9 实现读取速度
- [ ] 5.1.10 实现读取电流
- [ ] 5.1.11 实现读取温度和电压
- [ ] 5.1.12 实现同步读取（Sync Read）
- [ ] 5.1.13 实现同步位置写入（Sync Write）
- [ ] 5.1.14 实现通信超时检测
- [ ] 5.1.15 实现数据包校验
- [ ] 5.1.16 实现电机掉线检测
- [ ] 5.1.17 实现 Torque Enable / Disable
- [ ] 5.1.18 实现安全关闭

注意：

- [ ] 确认所使用的 STS3250 通信协议版本和实际控制板。
- [ ] 不要直接假设任意 USB-UART 转接器都能完成半双工总线收发。

## 5.2 BNO085 Driver

- [ ] 5.2.1 确认 BNO085 模块的 UART 接线
- [ ] 5.2.2 确认 UART-RVC 或 SHTP 模式
- [ ] 5.2.3 确认波特率
- [ ] 5.2.4 实现串口初始化
- [ ] 5.2.5 实现数据包接收
- [ ] 5.2.6 实现四元数解析
- [ ] 5.2.7 实现角速度解析
- [ ] 5.2.8 实现加速度解析
- [ ] 5.2.9 实现坐标系转换
- [ ] 5.2.10 实现 IMU 数据时间戳
- [ ] 5.2.11 实现数据超时检测
- [ ] 5.2.12 实现 IMU 数据有效性检查

## 5.3 Joint Mapping 和 Calibration

- [ ] 5.3.1 建立 12 个电机 ID 与仿真关节的映射
- [ ] 5.3.2 确认左右腿关节排列
- [ ] 5.3.3 确认每个关节正方向
- [ ] 5.3.4 确认电机零位
- [ ] 5.3.5 确认仿真默认姿态
- [ ] 5.3.6 标定实机默认姿态
- [ ] 5.3.7 建立编码器位置到 rad 的转换
- [ ] 5.3.8 建立 rad 到电机位置指令的转换
- [ ] 5.3.9 检查所有关节机械限位
- [ ] 5.3.10 保存标定结果

## 5.4 Mock Hardware 测试

- [ ] 5.4.1 编写 STS3250 协议单元测试
- [ ] 5.4.2 编写 UART Mock 测试
- [ ] 5.4.3 编写 BNO085 数据包解析测试
- [ ] 5.4.4 测试异常数据包
- [ ] 5.4.5 测试电机掉线
- [ ] 5.4.6 测试串口超时
- [ ] 5.4.7 测试 ID 错误
- [ ] 5.4.8 测试关节映射

Phase 5 验收标准：

- [ ] 驱动代码已经完成。
- [ ] 可以通过 Mock Serial、协议测试验证。
- [ ] 真正的串口硬件测试留到 Orange Pi 阶段。

# Phase 6 — 开发电脑完整集成测试

Development PC

目标：在没有真实硬件的情况下，完成整个 Deployment Runtime 的测试。

## 6.1 集成测试

- [ ] 6.1.1 启动 `main.py`
- [ ] 6.1.2 初始化 Mock Robot
- [ ] 6.1.3 加载 ONNX Policy
- [ ] 6.1.4 构造 Observation
- [ ] 6.1.5 执行 ONNX Inference
- [ ] 6.1.6 执行 Action Processing
- [ ] 6.1.7 输出 12 个关节目标
- [ ] 6.1.8 检查数据维度
- [ ] 6.1.9 检查数据单位
- [ ] 6.1.10 检查数据范围
- [ ] 6.1.11 检查异常输入处理
- [ ] 6.1.12 检查异常输出处理

## 6.2 控制循环测试

- [ ] 6.2.1 实现固定频率控制循环
- [ ] 6.2.2 测量单次推理耗时
- [ ] 6.2.3 测量完整控制周期耗时
- [ ] 6.2.4 检查控制周期抖动
- [ ] 6.2.5 检查连续运行稳定性
- [ ] 6.2.6 检查 CPU 使用率
- [ ] 6.2.7 检查内存使用率
- [ ] 6.2.8 测试 10 分钟连续运行
- [ ] 6.2.9 测试异常停止
- [ ] 6.2.10 测试重新启动

## 6.3 安全机制测试

- [ ] 6.3.1 Observation NaN 检测
- [ ] 6.3.2 Action NaN 检测
- [ ] 6.3.3 关节位置越界检测
- [ ] 6.3.4 关节状态超时检测
- [ ] 6.3.5 IMU 数据超时检测
- [ ] 6.3.6 控制循环超时检测
- [ ] 6.3.7 急停机制
- [ ] 6.3.8 启动前状态检查
- [ ] 6.3.9 安全退出机制

## 6.4 开发电脑验收

- [ ] 6.4.1 所有 Python 文件通过编译
- [ ] 6.4.2 所有测试通过
- [ ] 6.4.3 ONNX 模型能够正常加载
- [ ] 6.4.4 PyTorch / ONNX 一致性通过
- [ ] 6.4.5 Observation / Action 测试通过
- [ ] 6.4.6 Mock Hardware 测试通过
- [ ] 6.4.7 完整 Runtime 测试通过
- [ ] 6.4.8 README 和部署说明完成

基础检查：

- [ ] `python -m compileall -q .`
- [ ] `ruff check .`
- [ ] `pytest -v tests/`
- [ ] `python tools/test_inference.py`
- [ ] 将 `ruff` 和 `pytest` 加入开发依赖。

Phase 6 验收标准：

- [ ] 开发电脑能够在 Mock Hardware 模式下完整运行：

```text
Mock Robot
    ↓
Observation Builder
    ↓
ONNX Runtime
    ↓
Action Processor
    ↓
Safety Controller
    ↓
Mock Motor Commands
```

- [ ] 此时才允许进入部署打包阶段。

# Phase 7 — 打包并传输到 Orange Pi 5

Development PC → Orange Pi 5

目标：把开发电脑上已经验证的项目，制作成可以独立运行的部署包。

## 7.1 部署包准备

- [ ] 7.1.1 确认代码没有开发电脑专用路径
- [ ] 7.1.2 检查模型文件是否完整
- [ ] 7.1.3 检查 YAML 配置是否完整
- [ ] 7.1.4 检查所有必要依赖
- [ ] 7.1.5 区分开发依赖和运行依赖
- [ ] 7.1.6 生成 `requirements-deploy.txt`
- [ ] 7.1.7 锁定经过验证的依赖版本
- [ ] 7.1.8 生成 SHA256 校验文件
- [ ] 7.1.9 编写 Orange Pi 部署说明
- [ ] 7.1.10 创建部署 Git Tag

## 7.2 ARM64 兼容性检查

- [ ] 7.2.1 确认 Orange Pi 的 CPU 架构
- [ ] 7.2.2 确认 Orange Pi 的操作系统版本
- [ ] 7.2.3 确认 Python 版本
- [ ] 7.2.4 确认 ONNX Runtime 存在适用的 ARM64 安装包
- [ ] 7.2.5 确认串口依赖支持 ARM64
- [ ] 7.2.6 确认所有依赖可以在 Orange Pi 安装
- [ ] 7.2.7 不复制开发电脑的 `.venv`
- [ ] 7.2.8 不复制 x86_64 的二进制库到 Orange Pi

建议：

- [ ] 不要直接把整个开发电脑 Python 环境复制过去。
- [ ] 传输源码、模型、配置和依赖清单。
- [ ] 在 Orange Pi 上重新建立虚拟环境。

## 7.3 项目传输

- [ ] 推荐通过 Git 或 SSH 传输。

示例：

```bash
# Development PC
cd THUBO_deploy

git add .
git commit -m "feat: initial THUBO deployment runtime"

git tag v0.1.0
git push origin main --tags
```

Orange Pi：

```bash
git clone <YOUR_THUBO_DEPLOY_REPOSITORY>

cd THUBO_deploy

python3 -m venv .venv

source .venv/bin/activate

pip install -r requirements-deploy.txt
```

- [ ] 如果暂时不想使用 GitHub，也可以通过局域网 SSH/SCP 传输。

## 7.4 Orange Pi 软件环境检查

- [ ] 7.4.1 检查 `uname -m`
- [ ] 7.4.2 检查 Ubuntu 版本
- [ ] 7.4.3 检查 Python 版本
- [ ] 7.4.4 安装 Python 依赖
- [ ] 7.4.5 安装 ONNX Runtime
- [ ] 7.4.6 测试 ONNX Runtime CPU Provider
- [ ] 7.4.7 检查串口设备权限
- [ ] 7.4.8 检查串口设备名称
- [ ] 7.4.9 检查系统时间与日志功能
- [ ] 7.4.10 成功运行 `python main.py --mode mock`

Phase 7 验收标准：

- [ ] Orange Pi 5 可以独立加载 ONNX。
- [ ] 可以执行 Mock 推理。
- [ ] 不需要连接电机或 IMU。

# Phase 8 — Orange Pi 5 硬件 Bring-up

Orange Pi 5

目标：先让 Orange Pi 能够独立控制硬件，但不运行 RL Policy。

## 8.1 STS3250 实机测试

- [ ] 8.1.1 检查 UART 接线
- [ ] 8.1.2 检查半双工收发电路
- [ ] 8.1.3 检查电源和共地
- [ ] 8.1.4 确认串口设备路径
- [ ] 8.1.5 确认波特率
- [ ] 8.1.6 扫描电机 ID
- [ ] 8.1.7 确认 12 个电机全部在线
- [ ] 8.1.8 读取所有电机位置
- [ ] 8.1.9 读取所有电机速度
- [ ] 8.1.10 读取电机温度、电压
- [ ] 8.1.11 验证同步读取
- [ ] 8.1.12 验证同步位置写入
- [ ] 8.1.13 测量实际通信延迟
- [ ] 8.1.14 测试通信掉线和恢复

## 8.2 BNO085 实机测试

- [ ] 8.2.1 检查 UART 接线
- [ ] 8.2.2 确认通信协议
- [ ] 8.2.3 确认波特率
- [ ] 8.2.4 成功读取四元数
- [ ] 8.2.5 成功读取角速度
- [ ] 8.2.6 成功读取加速度
- [ ] 8.2.7 验证静止状态下的姿态
- [ ] 8.2.8 验证前后倾斜方向
- [ ] 8.2.9 验证左右倾斜方向
- [ ] 8.2.10 验证坐标系和四元数顺序
- [ ] 8.2.11 验证数据频率
- [ ] 8.2.12 验证数据超时处理

## 8.3 实机关节标定

- [ ] 8.3.1 逐个确认 12 个电机 ID
- [ ] 8.3.2 标定每个电机的零位
- [ ] 8.3.3 标定每个电机的方向
- [ ] 8.3.4 检查每个关节机械限位
- [ ] 8.3.5 计算编码器到关节角度的转换
- [ ] 8.3.6 验证实机默认姿态
- [ ] 8.3.7 保存标定文件
- [ ] 8.3.8 断电重启后重新读取验证

Phase 8 验收标准：

- [ ] Orange Pi 5 能够通过统一接口读取真实机器人状态并发送安全的位置指令：

```python
state = robot.get_state()
robot.set_joint_positions(targets)
```

- [ ] 此时仍然不启用 RL Policy。

# Phase 9 — Orange Pi 5 + RL Policy 集成

Orange Pi 5

目标：将已经验证的模型与真实硬件连接起来。

## 9.1 Observation 实机验证

- [ ] 9.1.1 读取真实关节位置
- [ ] 9.1.2 读取真实关节速度
- [ ] 9.1.3 读取真实 IMU 姿态
- [ ] 9.1.4 读取真实角速度
- [ ] 9.1.5 计算 Projected Gravity
- [ ] 9.1.6 获取 Velocity Command
- [ ] 9.1.7 维护 Previous Action
- [ ] 9.1.8 实现必要的状态估计
- [ ] 9.1.9 构建完整 Observation
- [ ] 9.1.10 检查 Observation Dimension
- [ ] 9.1.11 检查 Observation 数值范围
- [ ] 9.1.12 对比开发电脑的相同输入输出

## 9.2 ONNX 实机推理

- [ ] 9.2.1 加载 `policy.onnx`
- [ ] 9.2.2 使用真实 Observation 执行推理
- [ ] 9.2.3 检查 Action 输出
- [ ] 9.2.4 检查 NaN / Inf
- [ ] 9.2.5 测量 Orange Pi 推理延迟
- [ ] 9.2.6 测量完整控制循环延迟
- [ ] 9.2.7 检查 CPU 使用率
- [ ] 9.2.8 检查温度和持续运行稳定性

## 9.3 Action 到电机指令

- [ ] 9.3.1 实现 Action Scaling
- [ ] 9.3.2 实现 Default Joint Position
- [ ] 9.3.3 实现关节方向转换
- [ ] 9.3.4 实现编码器目标位置转换
- [ ] 9.3.5 实现动作幅度限制
- [ ] 9.3.6 实现关节位置限制
- [ ] 9.3.7 实现异常动作拒绝
- [ ] 9.3.8 验证目标位置与实际电机位置一致

## 9.4 控制循环

- [ ] 9.4.1 配置 Policy Frequency
- [ ] 9.4.2 配置 Motor Communication Frequency
- [ ] 9.4.3 实现实时控制循环
- [ ] 9.4.4 实现控制周期统计
- [ ] 9.4.5 实现超时处理
- [ ] 9.4.6 实现控制状态管理
- [ ] 9.4.7 实现启动与停止
- [ ] 9.4.8 实现急停
- [ ] 9.4.9 实现异常安全状态

# Phase 10 — 实机运动验证与最终交付

Orange Pi 5 + THUBO

目标：验证 Sim-to-Real。

## 10.1 第一次实机测试

- [ ] 10.1.1 检查供电和急停
- [ ] 10.1.2 检查全部电机状态
- [ ] 10.1.3 检查 IMU 状态
- [ ] 10.1.4 确认所有关节默认姿态
- [ ] 10.1.5 确认 Policy 输入正常
- [ ] 10.1.6 悬空机器人运行 Policy
- [ ] 10.1.7 检查 12 个关节输出方向
- [ ] 10.1.8 检查 Action 连续性
- [ ] 10.1.9 检查电机目标与实际位置
- [ ] 10.1.10 验证异常停止

## 10.2 站立与运动

- [ ] 10.2.1 有机械支撑地验证默认姿态
- [ ] 10.2.2 逐步进行站立测试
- [ ] 10.2.3 检查机器人重心与姿态
- [ ] 10.2.4 测试零速度指令
- [ ] 10.2.5 测试低速前进
- [ ] 10.2.6 测试低速后退
- [ ] 10.2.7 测试左右移动（如果训练支持）
- [ ] 10.2.8 测试转向
- [ ] 10.2.9 评估运动稳定性
- [ ] 10.2.10 记录 Sim-to-Real 差异

注意：

- [ ] 从悬空测试转到落地测试前，需要有独立的机械支撑、限位和急停方案。
- [ ] STS3250 的位置闭环并不等于整机具备平衡保护。
- [ ] 首次站立测试应有人随时能够切断电机供电。

## 10.3 最终交付

- [ ] 10.3.1 完成 `README.md`
- [ ] 10.3.2 完成 Orange Pi 安装指南
- [ ] 10.3.3 完成硬件接线文档
- [ ] 10.3.4 完成电机标定文档
- [ ] 10.3.5 完成模型接口文档
- [ ] 10.3.6 完成故障排查文档
- [ ] 10.3.7 完成实机测试记录
- [ ] 10.3.8 固定模型版本
- [ ] 10.3.9 固定部署代码版本
- [ ] 10.3.10 创建正式 Release

# 11. 最终项目目录

```text
THUBO_deploy/
│
├── main.py
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── requirements-deploy.txt
├── pyproject.toml
├── .gitignore
│
├── config/
│   ├── robot.yaml
│   ├── hardware.yaml
│   └── deployment.yaml
│
├── models/
│   └── dme_thubo_flat_velocity/
│       ├── policy.onnx
│       ├── model_config.yaml
│       └── SHA256SUMS
│
├── hardware/
│   ├── sts3250/
│   │   ├── driver.py
│   │   ├── protocol.py
│   │   └── bus.py
│   │
│   ├── bno085/
│   │   ├── driver.py
│   │   └── protocol.py
│   │
│   └── mock_robot.py
│
├── robot/
│   ├── robot_interface.py
│   ├── robot_state.py
│   ├── robot_command.py
│   └── joint_mapping.py
│
├── state_estimation/
│   ├── attitude_estimator.py
│   └── base_velocity_estimator.py
│
├── policy/
│   ├── onnx_runner.py
│   ├── observation.py
│   ├── action_processor.py
│   └── history_buffer.py
│
├── control/
│   ├── control_loop.py
│   ├── command_manager.py
│   └── safety_controller.py
│
├── tools/
│   ├── inspect_checkpoint.py
│   ├── export_onnx.py
│   ├── test_inference.py
│   ├── benchmark.py
│   └── calibrate_motors.py
│
├── scripts/
│   ├── setup_dev.sh
│   ├── setup_orangepi.sh
│   └── deploy.sh
│
├── docs/
│   ├── model_interface.md
│   ├── hardware_setup.md
│   ├── calibration.md
│   ├── deployment.md
│   └── troubleshooting.md
│
└── tests/
    ├── test_observation.py
    ├── test_action.py
    ├── test_onnx.py
    ├── test_joint_mapping.py
    ├── test_sts3250.py
    ├── test_bno085.py
    ├── test_safety.py
    └── test_control_loop.py
```

# 12. 总体进度追踪表

| Phase | 工作内容 | 开发位置 | 完成标志 |
| ----- | -------- | -------- | -------- |
| 0 | 仓库创建 | Development PC | 仓库初始化 |
| 1 | 训练模型分析 | Development PC | Model Interface |
| 2 | 软件架构搭建 | Development PC | Mock Runtime |
| 3 | ONNX 导出 | Development PC | ONNX 可推理 |
| 4 | Observation / Action | Development PC | 离线一致性 |
| 5 | 硬件驱动开发 | Development PC | Mock 协议测试 |
| 6 | 完整集成测试 | Development PC | 全流程通过 |
| 7 | 项目打包传输 | PC → Orange Pi | ARM64 推理通过 |
| 8 | 硬件 Bring-up | Orange Pi | IMU / Motor 正常 |
| 9 | RL 实机集成 | Orange Pi | 实际控制链路通过 |
| 10 | 实机运动验证 | Orange Pi | Sim-to-Real 验证 |

项目三个关键 Gate：

- [ ] Gate 1：Development PC Ready
  - [ ] ONNX 与 PyTorch 一致
  - [ ] Observation / Action 完整
  - [ ] Mock Runtime 可以运行
- [ ] Gate 2：Orange Pi Ready
  - [ ] ARM64 环境可推理
  - [ ] 12 个电机和 BNO085 均能正常通信
- [ ] Gate 3：Robot Ready
  - [ ] 完整 RL 控制循环通过安全测试
  - [ ] 最终实现实机运动

# 13. 实际执行优先级

- [ ] 第一批：Phase 0 → Phase 1 → Phase 2
  - [ ] 创建仓库
  - [ ] 搞清楚训练模型的真实接口
  - [ ] 建立基础框架
- [ ] 第二批：Phase 3 → Phase 4
  - [ ] 把 `.pt` 成功转换成 ONNX
  - [ ] 解决训练端与部署端的接口一致性
- [ ] 第三批：Phase 5 → Phase 6
  - [ ] 完善驱动代码和 Mock Hardware
  - [ ] 确保开发电脑能够独立运行整个推理流程
- [ ] 第四批：Phase 7 → Phase 8 → Phase 9 → Phase 10
  - [ ] 传输到 Orange Pi
  - [ ] 逐步接入真实硬件

工程实践借鉴：

- [ ] 将模型、参数配置、控制器和硬件 SDK 分开管理。
- [ ] 在连接真机之前进行静态检查和仿真验证。
- [ ] 不继承 LimX 专用控制代码。

# 14. 下一步：直接开始 Phase 0 和 Phase 1

- [ ] 不一次性生成全部代码。
- [ ] 逐阶段执行。
- [ ] 每个阶段有明确验收标准，通过后再进入下一阶段。
- [ ] 在开发电脑上执行 Phase 0。
- [ ] 逐个检查 `THUBO_rl_mjlab` 的实际源码。
- [ ] 完成 Phase 1 的模型接口分析。
- [ ] 生成 `THUBO_deploy/` 初始仓库。
- [ ] 生成 `docs/model_interface.md`。
- [ ] 生成 `tools/inspect_checkpoint.py`。
- [ ] 生成 Phase 1 验收记录。

当前第一目标：

- [ ] 先让开发电脑能够正确加载 `model_3500.pt`。
- [ ] 明确 Policy 的输入和输出。
- [ ] 这是整个项目的地基。