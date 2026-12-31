# Robot Vision V3 — 桌面陪伴机器人的云端视觉服务

本服务在 GPU 上分析机器人的摄像头画面，完成人物检测、姿态、人脸识别和多人注意力判断，然后输出两路结果：

- **看到了什么**：`vision_feedback`，用户每说完一句话就看一次图，由视觉大模型给出回答、画面描述和情绪，发给对话大脑。没人说话时，画面有变化也会更新。
- **谁在哪里**：`gaze_target`，每处理一帧发一条，说明正在跟踪谁，以及每个人的位置、人脸坐标和状态（是否正对机器人、在挥手、拿着什么），发给对话大脑和机器人。头怎么转由板载算法计算，V3 不输出转头角度。

每台机器人把摄像头推到自己的 LiveKit 房间，V3 去取；也可以直接推给 V3。用户说的话由大脑推送。

面向固定在桌面上的社交陪伴机器人，交互距离 0.25–3.5 m。不做移动导航，也不做机械臂抓取。

## 当前部署形态

| 项 | 默认 | 可选 |
| :--- | :--- | :--- |
| 相机 | 单目 RGB，1280×720 | 全局快门双目并排（SxS） |
| 画面来源 | 每台机器人一个 LiveKit 房间，V3 去取，见[配置方法](#从-livekit-取画面) | 机器人通过 WebSocket 直接推给 V3，只适合局域网 |
| 发送坐标 | 打开，大脑和机器人都能收到 | [可以关掉](#坐标) |
| 服务配置 | `config/server.5090_mono_rgb.json` | `config/server.5090_full_gpu.json` |
| 快层（每帧运行） | 5 个 TensorRT FP16 引擎：RF-DETR Small、RTMW-L 133 点、SCRFD-10G、ArcFace R50、OSNet-AIN | 另加 Fast-FoundationStereo |
| 慢层（每句话或画面变化时触发） | llama.cpp 上的 Qwen4-35B-A3B，端口 8888 | 其他 OpenAI 兼容的视觉模型 |
| 硬件 | 单张 RTX 5090，Windows Server 2022 | — |

单目和双目的能力差别很大：

| 能力 | 单目 RGB（默认） | 双目 SxS |
| :--- | :--- | :--- |
| 距离 | 由眼距、脸高、肩宽反推，按成人体型标定；儿童会被估远（按 6–7 岁体型估算约两成） | 由视差计算的米制深度 |
| 防照片 / 屏幕翻拍 | **没有**。`liveness_ok` 始终为 `true`，不代表检测通过 | 按人脸区域的深度起伏判断 |
| 手里拿着什么 | 手部关键点与物体框在画面上的距离 | 手腕与物体的三维距离 |

## 与 v2 的主要差别

| 维度 | v2（`standalone_vision`） | V3 |
| :--- | :--- | :--- |
| 部署 | 一台机器人独占一个进程和一份显存 | 模型只加载一份，多台机器人共享 GPU 并自动合批；每台机器人只有一个轻量会话 |
| 模型 | 7 个模型、5 套框架，CPU / GPU 混用 | 快层全部在 GPU 上，慢层统一为 1 个视觉大模型 |
| 跟踪谁 | 画面里最大的脸 | 声源方向、唇动、朝向、距离和声纹姓名共同打分，由 6 态状态机防抖 |
| 画面理解 | 每秒轮询一次，每次裁图 1+N 张 | 用户说完一句话或画面有变化时，整张图一次请求 |
| 对接 | 协议分散 | “2 进 2 出”契约，并内置 v2 报文兼容（`compat/v2_adapter.py`） |

## 架构

```mermaid
flowchart TB
    subgraph Edge["机器人端（多台）"]
        CAM["摄像头：单目 RGB 或双目 SxS"]
        BOARD["板载算法：按坐标转头"]
    end
    LK["LiveKit 房间"]
    subgraph Brain["对话大脑（AnnieHarbor）"]
        ASR["ASR 文本 / 声纹姓名 / 指令"]
    end
    subgraph Cloud["Robot Vision V3"]
        ING["ingest/<br/>订阅摄像头"]
        GW["gateway/<br/>WebSocket + HTTP"]
        MGR["session/<br/>每台机器人一个会话"]
        subgraph FastPool["inference/pool.py：每个分支一个工作线程，跨机器人合批"]
            B1["DetPose：RF-DETR + RTMW-L"]
            B2["StereoDepth：Fast-FoundationStereo（仅双目）"]
            B3["FaceReID：SCRFD + ArcFace + OSNet"]
        end
        FUS["perception/<br/>身份融合、距离、唇动 / 挥手 / 表情"]
        ATT["attention/<br/>6 态多人注意力"]
        SEM["semantic/<br/>触发策略 + 编号框 + Qwen4"]
        GAL["gallery/<br/>人脸库"]
    end

    CAM --> LK --> ING --> MGR
    CAM -. "或直接推送" .-> GW
    ASR --> GW
    GW --> MGR
    MGR <--> FastPool
    MGR --> FUS
    FUS <--> GAL
    FUS --> ATT
    ATT --> SEM
    ATT -- "gaze_target：坐标" --> Brain
    ATT -. "机器人直接连 V3 时也发" .-> BOARD
    SEM -- "vision_feedback：描述和情绪" --> Brain
```

| 目录 | 内容 |
| :--- | :--- |
| `vision_v3/` | 服务端 |
| `edge_sender/` | 机器人端推流程序：把摄像头或视频文件推到 LiveKit，或直接推给 V3 |
| `brain_sdk/` | 大脑端 Python SDK |
| `config/` | 服务配置、热更新标定、机器人登记表 |
| `scripts/` | 5090 启动、看门狗、开机自启、TensorRT 引擎构建 |
| `benchmarks/` | 压测、真实视频回放及历史结果 |

## 快速开始（不需要 GPU）

需要 Python 3.11 及以上。以下命令使用假的 GPU 和大模型后端，不会访问外部服务：

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,vision,serve]"

python3 -m pytest -q                                 # 离线测试
python3 -m vision_v3 check-config                    # 校验默认的服务、标定、机器人三份配置
python3 -m vision_v3 export-schema                   # 导出三端 JSON Schema，供联调方做契约校验
python3 -m vision_v3 bench --robots 16 --frames 12   # 离线并发演练，延迟是模拟值，不代表 GPU 性能
```

> `python3 -m vision_v3 serve` 默认读取 `config/server.json`。这份配置的本地视觉模型不可用时，会把**画面发送到阿里云 DashScope**，即使没有配置密钥也会发出请求。不希望画面离开本机时，请把其中的 `fallback_base_url` 和 `fallback_model` 设为 `null`。四份 `server.5090_*.json` 都已关闭这项兜底。

## 配置文件

| 服务配置 | 用途 |
| :--- | :--- |
| `server.5090_mono_rgb.json` | 生产默认：单目，5 个引擎 |
| `server.5090_full_gpu.json` | 生产可选：双目，6 个引擎 |
| `server.5090_qwen4.json`、`server.5090_qwen35_9b.json` | 只联调大模型，快层是假后端 |
| `server.json` | 本地开发：快层是假后端，大模型指向本机 SGLang，带云端兜底 |

另有 `calibration.json`（可热更新的业务阈值）和机器人登记表：`robots.example.json` 演示租户、麦克风位置和相机标定，`robots.live.example.json` 是三台机器人从 LiveKit 取画面的例子。

## 在 RTX 5090 上运行

先用 `scripts/build_trt_engines.py` 生成 `models/*.engine`，然后：

```bat
set VISION_V3_API_TOKEN=换成你自己的长随机串
scripts\start_vision_v3_5090.bat --with-qwen4
```

- 切换到双目：启动前执行 `set SERVER_CONFIG=config\server.5090_full_gpu.json`，并在机器人登记表里填写真实标定。
- 常驻运行：`scripts\run_watchdog_5090.bat` 负责崩溃重启，`scripts\install_autostart_5090.bat` 注册开机自启。令牌等本地设置写在 `runtime_state\env.5090.bat`，该目录不进 git。
- 用真实视频验证：`python -m vision_v3 replay --video 你的视频.mp4`，输出指标报告和标注视频。加上 `--async-semantic --realtime-pacing` 会按真实速度播放，能看出提问、挥手的实际响应时间。

### 从 LiveKit 取画面

每台机器人一个 LiveKit 房间，**房间名就是机器人名**。板子把摄像头推进自己的房间，V3 到同名的房间去取，大脑用同一个名字连 V3，三方就对上了，多台同时推也不会串。不做这一步时，画面由机器人通过 WebSocket 直接推送。

1. 在 `.venv` 里安装客户端：`pip install -e ".[live]"`。
2. 把 `config\robots.live.example.json` 复制为 `runtime_state\robots.json`，列出所有机器人，名字要和大脑使用的 `robot_id` 完全一致。
   - 房间名和机器人名不同时，写成 `"live_camera": {"room": "现有的房间名"}`。
   - 画面直接推给 V3 的机器人也要列出来，写 `{}` 就行。
3. 设置以下变量。手动启动时在同一个窗口里执行；常驻运行时写进 `runtime_state\env.5090.bat`。

   ```bat
   set "ROBOTS_CONFIG=runtime_state\robots.json"
   set "LIVEKIT_URL=ws://你的LiveKit地址:7880"
   set "LIVEKIT_API_KEY=你的Key"
   set "LIVEKIT_API_SECRET=你的Secret"
   ```

4. 在同一个窗口里给每块板子生成一个令牌，发给嵌入式：

   ```bat
   .venv\Scripts\python.exe -m vision_v3 camera-token annie-b --robots runtime_state\robots.json
   ```

   它只能往 `annie-b` 的房间推流，不能看画面，也进不了别的房间。默认一年有效，用 `--days` 修改。板子怎么推，见[嵌入式接入](docs/EMBEDDED_LIVEKIT.md)。

**V3 只认登记过的名字。** 登记表里有机器人用 LiveKit 时，用别的名字来连会被拒绝，握手返回 404。新增机器人要改登记表，然后重启 V3。

**没有板子时**，用视频文件代替，播完会从头再放。画面保持原比例，超过 1280×720 才缩小，竖屏视频也可以用。三台就开三个窗口，各用各的令牌：

```bat
.venv\Scripts\python.exe -m edge_sender.livekit_camera --url ws://你的LiveKit地址:7880 --token 令牌 --camera-index D:\test.mp4
```

**有没有接通**，看 `GET /api/v3/metrics` 的 `live_cameras`：

| `state` | 含义 |
| :--- | :--- |
| `connecting` | 正在连接 LiveKit，失败后每 5 秒重试，原因在 V3 日志里 |
| `waiting_for_camera` | 已进入房间，摄像头还没有开始推流 |
| `streaming` | 正常 |
| `failing` | 收到了画面，但处理出错，原因在 V3 日志里 |

LiveKit 重启或断网后会自动恢复。摄像头显示在推流、却连续 10 秒没有画面时，V3 会退出房间重新进入。

V3 以隐藏身份进入房间，只订阅这一路视频，不取声音，也不发布任何内容。运行 V3 的机器必须能访问 LiveKit 服务器。LiveKit 放在公网时需要域名和证书，见[官方部署文档](https://docs.livekit.io/transport/self-hosting/deployment/)。

### 大脑在另一台机器，走公网连 V3

大脑主动连 V3，所以只有 V3 这边要开端口。在 V3 这台机器上做一次：

1. 生成证书和令牌：

   ```bat
   .venv\Scripts\python.exe -m pip install cryptography
   .venv\Scripts\python.exe -m vision_v3 make-cert 你的公网IP
   ```

   它打印两段设置，一段写进 `runtime_state\env.5090.bat`，一段写进大脑的 `.env`。已经有令牌的，两边都保留原来的。再运行一次，打印的内容不变；换了公网 IP 要加 `--renew` 重新生成，大脑那边也跟着换。
2. 在云平台的防火墙和 Windows 防火墙里放行 TCP 8780，来源最好只填大脑那台机器的公网 IP。**不要放行 8888**：那是大模型的端口，默认没有密码。
3. 重启 V3：`scripts\run_watchdog_5090.bat`。不用看门狗时，先在同一个窗口里执行打印出来的那两行 `set`。

通不通，在大脑那台机器上试：`curl -k https://你的公网IP:8780/health`。

- **加密后只有 `https://` 和 `wss://`。** 本机和局域网里直接连 8780 的程序也要改地址，看门狗会自动改。证书是自己签的，用自带工具时先执行 `set SSL_CERT_FILE=runtime_state\tls\cert.pem`，地址写 `wss://127.0.0.1:8780`。
- **有域名和正式证书时**，把证书和私钥命名为 `cert.pem`、`key.pem`，放在同一个文件夹，用 `VISION_V3_TLS_DIR` 指向它。大脑那边不用再填证书。
- **不加密也能连**：不设 `VISION_V3_TLS_DIR`，大脑用 `ws://`。用户说的话、人名和令牌在路上都是明文，只适合临时联调。

### 坐标

默认打开。每处理一帧，大脑通道和机器人通道都会收到一条 `gaze_target`：正在跟踪谁，画面里每个人的人物框和人脸框。格式见[通信协议](docs/PROTOCOL_V3.md#谁在画面里-gaze_target)。

不需要时可以关掉。关掉后机器人通道不再收到 `gaze_target`；大脑仍会收到，知道画面里有谁，只是人物框和人脸框为空。画面描述和情绪不受影响：

- **临时**：执行下面这条命令，立即生效，不用重启；V3 重启后恢复打开。

  ```bash
  curl -X PATCH http://127.0.0.1:8780/api/v3/calibration -H "Authorization: Bearer 你的令牌" -H "Content-Type: application/json" -d "{\"attention\": {\"send_gaze_target\": false}}"
  ```

- **长期**：把 `config/calibration.json` 里的 `send_gaze_target` 改成 `false`，然后重启 V3。

### 人脸库

用户说“记住我”时，大脑发一条 `remember_face`，V3 直接从摄像头画面里学会这张脸，约 2 秒；说“忘掉我”时发 `forget_face`，立即生效。指令见[通信协议](docs/PROTOCOL_V3.md#记住和忘掉一个人)。

- 只保存姓名和人脸特征，**不保存照片**，都在 `data/faces.sqlite3` 一个文件里。复制它就是备份，删掉它并重启 V3 就是清空。
- 同一租户的机器人共用一份，不同租户互相看不到。租户在机器人登记表的 `tenant_id` 里设置，默认都是 `default`。
- 旧版的 `data/galleries/` 和 `runtime_state/galleries/` 不再使用，也不会迁移。里面有照片，请手动删除。

有画面时，可以用大脑 SDK 自检。输出里的 `directive_result` 是记住的结果，`last_positions` 是最新一帧，`people` 里应出现这个名字：

```bash
python -m brain_sdk.ws_client --url ws://127.0.0.1:8780 --robot annie-a --remember 小明
python -m brain_sdk.ws_client --url ws://127.0.0.1:8780 --robot annie-a --forget 小明
```

### 相机标定

默认内参是 1280×720、`fx=fy=960`，只是典型值。请在机器人登记表（格式见 `config/robots.example.json`）里填写实测的 `fx / fy / cx / cy`，以及标定时单目的宽高 `eye_width / eye_height`，双目还要填 `baseline_m`。实际画面分辨率不同时，内参会按长边比例自动缩放。前提是相机在两种分辨率下视角相同；如果低分辨率模式是裁切出来的，需要单独标定。

**没有标定工具时**，这样也能把距离校准到够用：

1. 请一位成年人在镜头前 **2 米** 处正对镜头坐好或站好，用卷尺量。
2. 用大脑 SDK 看 V3 报的 `distance_m`：`python -m brain_sdk.ws_client --robot annie-a`，在输出的 `last_positions` 里。
3. 新焦距 = 960 × 2 ÷ 报的距离。例如报 3 米，新焦距就是 640。在这台机器人的登记项里加上 `"stereo": {"fx": 640, "fy": 640}`，然后重启 V3。

镜头不标定时，广角镜头报的距离会偏大，坐在跟前的人可能被当成在远处。

## 对外开放前必须处理

- **鉴权默认关闭。** 没有设置 `VISION_V3_API_TOKEN` 时，所有接口都不校验身份，而服务监听 `0.0.0.0:8780`，启动时会打印一行 `[WARN]`。
- **令牌全局共用。** 持有令牌就能访问任意机器人和任意租户的人脸库，也能修改全局阈值。请只发给可信的后端，不要放进机器人固件。板子只需要它自己的 LiveKit 令牌，也不要放 LiveKit 的 API Secret。
- **加密默认关闭。** 没有设置 `VISION_V3_TLS_DIR` 时只有 `http://` 和 `ws://`。大脑和 V3 之间走公网时请打开，见[大脑在另一台机器](#大脑在另一台机器走公网连-v3)。
- **Qwen4 端口默认无鉴权。** `start_qwen4_5090.bat` 监听 `0.0.0.0:8888`。只供本机使用时先 `set HOST=127.0.0.1`；需要共享时设置 `API_KEY`，并把同一个值写入网关的 `VLM_API_KEY`。
- **人脸库没有加密。** `data/faces.sqlite3` 里有姓名和人脸特征，也没有保留期限和授权记录。人脸特征属于敏感个人信息，上线前需要自行补上这些措施。

其余限制见[架构文档的“已知限制”](docs/ARCHITECTURE_V3.md#8-已知限制)。

## 文档

- [架构设计](docs/ARCHITECTURE_V3.md)：模型与部署、并发机制、身份判定、注意力、什么时候看图、已知限制
- [通信协议](docs/PROTOCOL_V3.md)：WebSocket / HTTP 接口、报文格式、v2 迁移
- [嵌入式接入](docs/EMBEDDED_LIVEKIT.md)：板子怎么把摄像头推到 LiveKit
- [v2 资产复用清单](docs/ASSET_REUSE_MATRIX.md)
- [RTX 5090 压测报告](docs/RTX_5090_32G_QWEN4_BENCHMARK_REPORT.md)：历史实测记录，请先读开头的“阅读说明”
