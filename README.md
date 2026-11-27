# DeskMate — 基于边缘视觉的儿童书桌陪伴系统

Jetson Nano 上运行的本地视觉陪伴系统：摄像头检测人体 → 行为状态机判定 → OLED 上的一对眼睛 + LED 暖光，家长手机扫码查看状态摘要。
全部推理在本地完成，图像不出设备、不存储、不上传。

**全系统（视觉、状态机、OLED 双眼、LED 暖光、蜂鸣器、网页工作台、家长端）已完成实机联调。**

## 功能一览

- **六种行为状态**：睡眠 / 醒来 / 陪伴 / 打盹 / 担心 / 寻找，由框面积 + 滞回 + 中位数滤波判定，动画与检测频率解耦、独立插值，眼睛动作平滑
- **TensorRT 加速**：裸 `.engine` 引擎 + pycuda 前后处理，不依赖 torch 运行时，峰值内存省约 1.7 GB
- **家长端**：手机扫码（局域网 HTTP / 外网 MQTT over WSS），只收结构化状态（在座时长、离开次数、凑近提醒），**不传任何画面**
- **一键启停**：`start_all.sh` / `stop_all.sh`，桌面双击图标启动，无开机自启

---

## 目录结构

```
DeskMate/
├── src/
│   ├── config.py         全局配置（路径、阈值、分辨率、引脚）
│   ├── camera.py         摄像头封装（CSI / USB 统一接口）
│   ├── vision.py         YOLOv5 人体检测（PyTorch + 官方推理链路）
│   ├── trt_runner.py     TensorRT 推理（tensorrt + pycuda + numpy，不导入 torch）
│   ├── state.py          行为状态机（六状态 + 滞回 + 面积中位数滤波）
│   ├── eye.py            眼部渲染（杏仁眼廓+大虹膜+双高光+眉毛，六种形态，纯 PIL）
│   ├── oled_pair.py      双 SSD1306 分屏眼睛（脏页写入，numpy 位打包）
│   ├── buzzer.py         蜂鸣器（sysfs GPIO，节拍）
│   ├── led_client.py     灯带控制客户端（连 ledpwm 守护进程）
│   ├── status_bus.py     状态快照（tmpfs 原子写，不落盘）
│   ├── software_pwm.py   软件 PWM（Pin 12 非硬件 PWM 通道）
│   ├── ssd1306.py        OLED 驱动（I2C，兼容 smbus / smbus2）
│   └── ledpwm.c          灯带 PWM 守护进程（C，clock_nanosleep 精确节拍）
├── scripts/
│   ├── tk_desk.py          工作台主程序（检测→状态机→眼睛+灯光+二维码）
│   ├── web_live.py         网页监视服务（8080 端口）
│   ├── parent_hub.py       家长端网关（状态快照 → HTTP API + MQTT 推送）
│   ├── convert_trt2.py     PyTorch → TensorRT 引擎转换（修 Detect 原地切片）
│   ├── test_trt.py         PyTorch / TRT 输出对比验证
│   ├── run_app.py          无工作台的完整系统（检测→眼睛+灯光）
│   ├── run_vision_demo.py  只跑视觉识别，出标注图
│   ├── run_sim.py          无硬件仿真（假数据驱动状态机）
│   ├── show_ip.py          OLED 显示本机 IP
│   ├── gpio_quiet.sh       开机静音（GPIO194 拉低）
│   ├── make_gif.py / test_*.py / diag_*.py   工具与诊断脚本
├── web/                  工作台页面 index.html + 家长端状态页 parent.html
├── deploy/               systemd 服务与 udev 权限规则
├── tools/                Windows 侧工具（校园网扫描定位板子 IP）
├── start_all.sh          一键启动（灯带→摄像头→家长网关→工作台）
├── stop_all.sh           一键停止
└── output/               效果展示图（OLED 渲染）
```

运行时模型（`*.engine` / `yolov5s.pt`）不入库，转换方法见 `scripts/convert_trt2.py`。

## 实测性能（2026-10-29，本板）

| 项目 | 数值 | 条件 |
|---|---|---|
| 推理耗时 | 87.6 ms | 256×256，GPU FP16 |
| 端到端帧率 | **10.4 FPS** | 640×480 采集 + 256 输入 + 画框 |
| 检出置信度 | 0.88–0.91 | 人占画面 90% 时 |
| 状态迁移 | SLEEP→WAKE→ACCOMPANY→CARE | 实测通过，时刻与设计一致 |

## 一键启动 / 停止

```bash
./start_all.sh    # 灯带守护 → 蜂鸣器静音 → 家长网关 → 工作台主程序
./stop_all.sh     # 全部停止
```

启动后工作台底部会显示家长端地址二维码，手机扫码即看状态。

## 常驻服务（systemd，可选）

`deploy/` 下提供四个 systemd 单元，按需安装（本项目**默认不开机自启**，主程序走一键启动）：

| 服务 | 作用 | 失败时 |
|---|---|---|
| `buzzer-quiet` | 上电尽早拉低蜂鸣器引脚（静音） | 最多吵，不阻塞启动 |
| `deskmate-ip` | 在 OLED 上显示本机 IP，最多等 60 秒 | 跳过，不影响系统 |
| `ledpwm` | 灯带 PWM 守护进程（root，写 sysfs GPIO） | 2 秒后自动重启 |
| `deskmate` | 网页监视服务（8080 端口） | 6 秒后自动重启 |

之所以把 IP 打在屏上：校园网只给动态 IP，且实测**禁止静态 IP**（手工配的地址
会被交换机丢弃）、**阻断 mDNS 多播**（`*.local` 解析不了）。断电重启后地址会变，
屏幕是最省事的定位方式。

```bash
sudo systemctl status deskmate-ip     # IP 显示服务的运行记录
sudo systemctl restart deskmate-ip    # 手动重刷一次屏幕
python3 scripts/show_ip.py --no-wait  # 不经服务，立刻显示
python3 scripts/show_ip.py --test     # 测试图案，查缺行缺列
journalctl -u deskmate -f             # 网页服务实时日志
```

`deskmate-ip` 刻意不依赖 `network-online.target`——那个目标默认要等 90 秒才放行，
屏幕会空白很久。改由脚本内部轮询，先把"等待网络"画出来，拿到地址再刷新。

## 家长端与隐私边界

家长端是纯状态页：在座时长、离开次数、凑近提醒、离屏距离条——**摄像头画面不经过任何网络路径**。

```
Jetson ──局域网 HTTP──▶ 手机浏览器          （同一 WiFi，扫码直连）
Jetson ──MQTT──▶ broker.emqx.io ──WSS──▶ 手机（外网也能看，只传状态 JSON）
```

**隐私与安全说明（部署前请读）：**

- 摄像头数据只在板端内存里完成检测，状态快照写 tmpfs（`/dev/shm`），不落盘、不上传图像
- 默认走公共 MQTT broker（`broker.emqx.io`），**无认证**：topic 里的 device ID 是唯一隔离手段。
  部署前务必修改 `scripts/parent_hub.py` 里的 `DEFAULT_DEVICE`（或配置文件中的 `device` 字段）为自己的随机串，
  否则与默认值相同的设备状态会互相可见。对隐私要求高时，建议自建 broker（mosquitto + 密码 + TLS）
- 局域网 HTTP 端口（8080）无鉴权，仅适合可信内网

## 运行

```bash
cd ~/deskmate

# 完整系统（40 秒，每 10 帧存一张合成图）
python3 scripts/run_app.py --seconds 40 --save-every 10

# 不限时运行，Ctrl+C 停
python3 scripts/run_app.py --seconds 0

# 只跑视觉识别
python3 scripts/run_vision_demo.py --frames 30 --every 10 --grid

# 无硬件仿真
python3 scripts/run_sim.py --gif --sheet

# 把某次运行的存图拼成 GIF
python3 scripts/make_gif.py output/run_xxxx
```

## 硬件接入（OLED / LED 到货后照做）

### 1. LED

```
Pin 12 (GPIO79) ──[100 Ω]──▶|── Pin 14 (GND)
```

LED 长脚接电阻侧，短脚接 GND。**断电接线**。

验证：

```bash
sudo chmod 666 /dev/gpiochip0      # 或把用户加入 gpio 组后重新登录
cd ~/deskmate && python3 scripts/test_gpio.py
```

看到 `[OK] setup(12, OUT)` 与 `[OK] output(HIGH)` 即可。PWM 那项会报 `Channel 12 is not a PWM`，**这是正常的**——Pin 12 不是硬件 PWM 通道，程序内部用 `software_pwm.py` 的 200 Hz 软件 PWM 代替。

### 2. OLED

| OLED 引脚 | Jetson 40-pin |
|---|---|
| VCC | Pin 1（3.3 V） |
| GND | Pin 6 |
| SDA | Pin 3 |
| SCL | Pin 5 |

验证：

```bash
sudo i2cdetect -y -r 1        # 应看到 0x3C
cd ~/deskmate && python3 -c "
import sys; sys.path.insert(0,'src')
from ssd1306 import SSD1306
from eye import EyeRenderer
o=SSD1306(); o.display(EyeRenderer().render(0.9,0.2,0)); print('OLED OK')
"
```

屏幕上出现一对睁开的眼睛就成功了。

### 3. 接入后跑完整系统

```bash
python3 scripts/run_app.py --seconds 0
```

启动日志里应看到：

```
OLED 已连接
LED 已连接（Pin 12，软件 PWM 200 Hz）
```

若仍显示"不可用"，检查：`i2cdetect` 是否扫到 0x3C、`/dev/gpiochip0` 权限是否放开。

## 关键实现说明

**视觉识别为什么照抄官方链路。**
自己手写后处理曾出现"画面里明明有人，却稳定检出 0"——yolov5 输出张量的列布局与自写 NMS 的假设不一致。现在直接用官方的 `letterbox` + `non_max_suppression` + `scale_coords`，可靠且省事。

**为什么用 GPU 而不是 CPU。**
CPU 上 1500 ms/帧，GPU 上 112 ms/帧，相差 13 倍。Nano 的 Maxwell GPU 配 FP16 是唯一的实用选择。

**为什么 Pin 12 需要软件 PWM。**
Jetson Nano 的 40-pin 里只有 Pin 32/33 是硬件 PWM 通道，`Jetson.GPIO.PWM()` 对 Pin 12 会抛 `ValueError`。为不改动接线方案，用线程模拟 200 Hz 方波。频率远高于人眼闪烁融合阈值，视觉上无差别。

## 已知限制

| 限制 | 说明 | 改进方向 |
|---|---|---|
| 10.4 FPS < 设计目标 12 FPS | 瓶颈在采集与预处理（约 60 ms），非模型推理 | 用 tensorrtx 的 C++ 引擎可到 15+ FPS（需另写解码） |
| 人离镜头过近时 h_rel≈0.98 | 正常坐姿应在 0.3–0.4 | 调整摄像头角度与安装高度 |
| 软件 PWM 占空比精度约 ±10 % | Python 调度抖动 | 改用 Pin 32 硬件 PWM |
| 连续开关 CSI 后可能取帧失败 | argus 状态卡住 | `sudo systemctl restart nvargus-daemon` |
| 系统时间重启后回到 2021 年 | 无 RTC 电池 | 装软件前先 `sudo date -s "..."` 校时 |

## 环境备注

- JetPack 4.6.3（L4T 32.7.3）/ Python 3.6.9 / PyTorch 1.8.0 / TensorRT 8.2.1 / OpenCV 4.1.1
- numpy **1.19.5（自行编译，ARMv8.0 兼容）**。原 pip 版用 ARMv8.2 指令，在 Cortex-A57 上直接 `Illegal instruction` 崩溃
- apt 源已换清华 `ubuntu-ports`（ARM64 必须用这个），NVIDIA r32.7 源已归档并禁用
- SWAP 为 0；磁盘剩余约 7 G，注意清理 `output/`
