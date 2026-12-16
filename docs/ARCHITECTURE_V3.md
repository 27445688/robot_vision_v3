# V3 架构设计详解（云端 RTX 4090 多机并发纯视觉架构）

## 1. 物理场景与硬边界

- **目标形态**：桌面固定式社交陪伴机器人（核心交互区 `0.25m–2.0m`，近场感知上限 `3.5m`）。
- **明确不做**：全屋移动 SLAM、2D 导航 Costmap（Nvblox/Nav2）、机械臂抓取 VLA（System 1 灵巧手策略）。
- **相机输入**：全局快门双目相机，由嵌入式硬同步拼接为单路 **Side-by-Side (SxS)** 帧（例如 `1280×480` = 左 `640×480` + 右 `640×480`），确保左右目零帧差；单目模式（`layout="mono"`）仍作为兼容降级路径保留。

## 2. 模型收敛与商用协议选型

彻底告别“一个新需求挂一个小模型”，全栈收敛为 **3 个 GPU 快层核 + 1 个统一语义 VLM**：

| 层级 | 模块 | 推荐生产模型（精确型号与参数） | 替代的旧模型 / 能力 | RTX 4090 FP16/FP8 显存估算 |
| :--- | :--- | :--- | :--- | :--- |
| **快层 Branch 1a** | 通用人/物检测 | **`RF-DETR Small`** (32.1M, DINOv2+Deformable Decoder, `512×512`, Apache-2.0) 或 `Nano` (30.5M, `384×384`) / `RT-DETRv2-S` (~20M, Apache-2.0)；可插拔 `YOLO26s`（注意 AGPL-3.0 需商授） | 替代 `YOLO26s` 固定依赖 | ~0.6 GB |
| **快层 Branch 1b** | 全身 133 点（挥手/朝向/唇动/微表情几何） | **`RTMW-m`** (~20–25M, `256×192`, 58.2 AP, Apache-2.0，单卡高并发首选) 或 **`RTMW-l`** (~50–55M, `384×288`, 70.1 AP, Apache-2.0) | 替代 **MediaPipe (CPU)** + 独立头部朝向 + 独立唇动 + 独立手势/挥手 + 快层表情变化检测 | ~0.8 GB（含 batch=16 buffer） |
| **快层 Branch 2** | 双目 3D 深度（5–8Hz） | **`Fast-FoundationStereo`** (~14.6M, 蒸馏 EdgeNeXt + NAS Cost Filtering + 剪枝 ConvGRU, `480×270`, TRT FP16 ~4–7ms, NVIDIA Open Model) | 替代“2D 框面积猜远近”、新增 **3D 平面防伪活体** 与 **3D 手物真实接触** | ~1.2 GB |
| **快层 Branch 3** | 人脸识别 + 全身 ReID | 人脸：`InsightFace buffalo_l` (`scrfd_10g` ~3–4M + `w600k_r50` IResNet-50 ~24–26M, `112×112→512d`，⚠️官方预训练权重仅限非商用，商用需授权或换 Apache-2.0 权重)<br>ReID：**`osnet_ain_x1_0`** (~2.2M, 0.98 GFLOPs, `256×128→512d`, **MIT 可商用**) | 替代 **YuNet(CPU) + SFace(CPU)** + 纯框脆弱缓存，实现转身/遮挡/重入找回身份 | ~0.8 GB |
| **慢层统一语义与表情** | 唯一视觉语义与表情大模型 | **`Qwen/Qwen3-VL-4B-Instruct-FP8`** (~5B总参, 36层, `hidden_size=2560`, `F8_E4M3`, Apache-2.0) 或 **`Qwen/Qwen3-VL-8B-Instruct-FP8`** (~9B总参, 36层, `hidden_size=4096`, Apache-2.0)，部署于 **SGLang / vLLM** | 一次性替代 **EmotiEff** + **MiniCPM-V 1+N 裁图轮询** + **固定 16 词表** + **COCO 白名单** + 日常 `qwen3.8-flash` | 4B FP8: ~5GB 权重 + 12GB KV<br>8B FP8: ~9GB 权重 + 12GB KV |

> **部署拓扑建议**：
> - **开发 / 小规模（单卡 4090，扛 8–15 台）**：快层总计约 `5GB` + `Qwen3-VL-4B (FP8)` 约 `17GB`，单卡可从容混部。
> - **正式规模并发（多卡分离，推荐）**：1 张 4090 专跑 TensorRT 快层池（可扛 25–40+ 台机器人 15Hz），1 张 4090 专跑 SGLang `Qwen3-VL-8B (FP8)` 服务事件/ASR 语义请求，互不抢占显存与延迟。

## 3. 核心并发与低延迟机制

1. **无状态共享 GPU 池 × 有状态轻量 Session 解耦**（`vision_v3/inference/` & `vision_v3/session/`）
   - 模型权重在进程内仅加载一份；每个连接的机器人仅占一个纯内存 `RobotSession`（`FrameRing` + 追踪记忆 + 注意力状态机，约几 MB）。
2. **独立 Worker 线程 + 静态分桶微批（`DynamicMicroBatcher`）**
   - `DetPose`、`StereoDepth`、`FaceReID` 各自运行在独立 Worker 线程，利用 `asyncio.gather` 让 `DetPose` 与 `StereoDepth` 真并行提交，避免单线程多 CUDA Stream 的 CPU kernel dispatch 阻塞。
   - 批大小严格对齐到静态 TensorRT 分桶（如 `[1, 4, 8, 16]`），通过 `max_wait_ms`（默认 `6ms`）在单机低延迟与多机高吞吐间自动自适应。
3. **Raw Scores 与 Host 热校准彻底解耦（`LiveCalibrationStore`）**
   - GPU 推理后端只吐原始框、133 关键点、向量与深度图；所有业务阈值（活体深度标准差、3D 手物距离、DOA 锥角、迟滞驻留时间、语义触发词）集中保存在 `config/calibration.json`，支持 `PATCH /api/v3/calibration` 线上热调而无需重编引擎。
4. **采集时钟对齐的 `FrameRing` 与 6 段单调时钟（`core/frame_ring.py`, `core/clock.py`）**
   - `FrameRing.shows_after(device_ts_ms)` / `wait_after()` 保证 ASR 与转头后的 VLM 语义分析永远抓取真实新帧而非网络旧帧。
   - `ClockRecorder` 记录每帧的 `capture_age_ms`、`batch_queue_ms`、`fast_infer_ms`、`fusion_attn_ms`、`semantic_ms`、`dispatch_ms` 六段耗时并输出 P50/P95/P99。

## 4. 多人 6 态社交注意力与快慢协同表情/挥手机制（`vision_v3/attention/engine.py`）

- **坐标系对齐**：支持 `mic_mount="base"`（视觉方位角 + `neck_yaw_deg` 对齐底座麦克风 DOA）和 `mic_mount="head"`（相机方位角直接对齐随头麦克风 DOA）。
- **近邻多人说话人消歧**：综合 `DOA 夹角权重(0.35) + RTMW 68点唇动方差(0.30) + 正脸朝向(0.20) + 双目近场距离(0.15)`，叠加声纹姓名匹配加分；同时过滤双目深度判定为平面照片/屏幕的伪造人脸（`liveness_ok=False`）。
- **时序挥手检测（`WaveActivityTracker`）**：基于 RTMW 133 点监测手腕举高 + 水平摆动方向反转 ≥2 次 + 幅值 ≥0.15 倍肩宽，并排除手腕贴近鼻/耳的挠头或接电话误触。
- **快慢协同实时表情反馈（`FacialCueTracker` → `Qwen3-VL FP8`）**：快层由 68 个面部关键点实时监测嘴角上扬/眉眼距离/眼纵横比突变，一旦越过 `expr_delta_threshold` 立刻发出 `expression_changed` 事件唤醒慢层 `Qwen3-VL FP8`，单次请求输出全画面逐人情绪映射 `person_emotions` 与主互动者 `emotion`。
- **6 态防抖状态机优先级**：
  1. `LOCKED_DIRECTIVE`：大脑显式指令锁定（`look_at`），带 TTL 与 `waiting` 容错；
  2. `LOCKED_SPEAKER`（正在说话）：活跃说话人锁定，绝不在人说话途中粗暴扭头；
  3. **`WAVE_GREET`（`mode="wave"`）**：检测到明确挥手人物时**优先切向具体挥手人**（多人同时挥手按正脸 + 挥手强度 + 双目近距离排序），驻留 `wave_greet_dwell_ms`（默认 2.5 秒）并立刻唤醒 `Qwen3-VL FP8` 主动问候，附带逐人冷却防循环锁死；
  4. `LOCKED_SPEAKER`（沉默驻留）：说话结束后的 3 秒礼貌眼神保持（无人挥手时生效）；
  5. `GLANCE_NEWCOMER`：新人步入桌面近场（≤2.0m）时的 1.2 秒礼貌扫视；
  6. `AMBIENT_ENGAGED` / `IDLE`：带 20% 迟滞边际与 1.5 秒驻留确认的空闲注视，无人时交还嵌入式待机动画。
