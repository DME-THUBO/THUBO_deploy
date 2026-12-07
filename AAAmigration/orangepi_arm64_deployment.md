# Orange Pi ARM64 部署记录

## 当前设备

- 主机：`orangepi5`
- 系统：Orange Pi 1.2.4 Bookworm，Debian 12
- 架构：`aarch64`
- Python：系统 Python 3.11
- Wi-Fi：`vivo S18`
- Orange Pi 地址：`192.168.134.124`
- 开发机地址：`192.168.134.131`
- SSH：`ssh orangepi@192.168.134.124`

## 固定部署目录

所有部署内容必须放在：

```text
/home/orangepi/DME_THUBO/THUBO_deploy
```

错误目录 `/home/orangepi/THUBO_deploy` 已删除，后续禁止使用。

## 网络与下载策略

Orange Pi 可直连 PyPI，但下载大型 ARM wheel 速度不稳定。开发机的 Clash Verge 默认只监听 `127.0.0.1:7897`，Orange Pi 不能直接访问这个地址。

验证过的方案是：

1. 开发机通过 Tsinghua PyPI 镜像下载 ARM64 wheel。
2. 使用 `pip download` 的跨平台参数指定 Python 3.11/aarch64。
3. 通过 SCP 将 wheelhouse 传到 Orange Pi。
4. Orange Pi 使用 `--no-index` 离线安装，不依赖板端代理。

开发机下载命令：

```bash
mkdir -p /tmp/orangepi_wheels
uv tool run --from pip pip download \
  --only-binary=:all: \
  --platform manylinux_2_28_aarch64 \
  --platform manylinux_2_27_aarch64 \
  --implementation cp \
  --python-version 311 \
  --abi cp311 \
  --dest /tmp/orangepi_wheels \
  -r requirements.txt
```

传输并安装：

```bash
ssh orangepi@192.168.134.124 \
  'mkdir -p /home/orangepi/DME_THUBO/THUBO_deploy/wheelhouse'
scp /tmp/orangepi_wheels/*.whl \
  orangepi@192.168.134.124:/home/orangepi/DME_THUBO/THUBO_deploy/wheelhouse/
ssh orangepi@192.168.134.124 \
  'cd /home/orangepi/DME_THUBO/THUBO_deploy && \
   python3 -m venv .venv && \
   .venv/bin/pip install --no-index --find-links=wheelhouse -r requirements.txt'
```

本次使用的 ARM64 依赖为 NumPy 2.4.6、PyYAML 6.0.4、ONNX Runtime 1.32.0 及其依赖。不要把开发机 x86 `.venv` 直接复制到 Orange Pi。

## 项目传输

源码和模型可以先在开发机打包，再传输到固定目录。打包时排除 `.venv`、`.git` 和 Python 缓存；虚拟环境必须在板端重新创建。

## 验证

```bash
cd /home/orangepi/DME_THUBO/THUBO_deploy
.venv/bin/python -c \
  'import platform,numpy,yaml,onnxruntime; \
   print(platform.machine(), numpy.__version__, yaml.__version__, onnxruntime.__version__)'
.venv/bin/python main.py --mode mock --steps 100 --fast
```

验证结果：`aarch64`，NumPy `2.4.6`，PyYAML `6.0.4`，ONNX Runtime `1.32.0`，100 步 mock 推理成功。

## 可选局域网代理

如果必须使用开发机 Clash，可在开发机局域网地址上临时转发：

```bash
socat TCP-LISTEN:7898,bind=192.168.134.131,reuseaddr,fork TCP:127.0.0.1:7897
```

Orange Pi 测试代理：

```bash
curl -x http://192.168.134.131:7898 https://pypi.org/simple/onnxruntime/
```

该转发不是持久服务；本次大 wheel 安装采用开发机下载后 SCP 的离线方式，更可靠。
