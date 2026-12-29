# RTX 5090 32GB — Qwen4-35B-A3B 部署、调优与多机器人并发压测报告

> **阅读说明（2026-12-23 补充）**
>
> 本文是 2026-12-17 至 12-24 的实测记录，数字保持原样。引用前请注意：
>
> 1. **画面输入是一张静态合成图。** 所有压测都用 `benchmarks/assets/desktop_two_people.jpg`；右目由左图平移 20 像素、再在人脸位置叠加起伏生成。吞吐、延迟和显存数据有效；检出人数、姓名绑定率 100%、测距误差和活体结论只说明程序在这张图上工作正常，不代表真实场景的准确率。
> 2. **“理论真值 2.015 m”是公式算出来的**（620 × 0.065 ÷ 20），不是实际测量的距离。当时的默认标定是 640×480、`fx=620`，且双目分支没有按实际画面宽度缩放焦距。现在默认标定是 1280×720、`fx=960`，缩放问题已修复；同一对合成图的理论值变为 1.87 m，尚未在 5090 上重测。
> 3. **“10 台稳态 1.5–2.5 QPS”是假设，当时的代码并不满足。** 有人一直拿着杯子或举着手时，每台会持续产生约 0.8 次/秒的调用，一直挥手时更高。触发策略已修复（通用 `event_rearm_ms=3000ms` + 持续态去重 + 防抖），离线仿真降到约 `0.17–0.18` 次/秒，30 秒真实办公视频实测降至 `9` 次（`0.30` 次/秒）。
> 4. **“零连接泄漏”不准确。** 当时关闭大模型 HTTP 连接池的方法被一个同名空方法覆盖，连接池没有真正关闭，现已修复。显存归还的结论不受影响。
> 5. **鉴权失败时，WebSocket 客户端看到的是握手返回 HTTP 403**，收不到文中的 `4401` 关闭码。
> 6. **第 6、7.1–7.4 节测的是双目 6 引擎配置**（`server.5090_full_gpu.json`）；默认单目 5 引擎配置（`server.5090_mono_rgb.json`）的实测显存与真实视频回测见 **第 7.5 节**，多机并发见 **第 7.6 节**。

> 测试日期：2026-12-17 | 仓库目录：`C:\robot_vision_v3` | 模型根目录：`C:\models\` | 运行时：`C:\llama.cpp\`

---

## 1. 实测硬件与运行环境

| 项 | 实测配置 |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5090（`32,607 MiB` VRAM，SM120 Blackwell，WDDM 空闲 ~32.1 GiB） |
| **驱动 / CUDA** | Driver `610.47`（CUDA UMD `13.3`），本地 CUDA Toolkit `13.1` |
| **CPU / RAM** | Intel Xeon Gold 6530（8C/16T）/ **96.0 GiB RAM**（初始可用 ~90.4 GiB） |
| **OS 与虚拟化** | Windows Server 2022 Datacenter（Red Hat KVM 虚拟机，`VirtualizationFirmwareEnabled=False`，无 WSL2/Hyper-V） |
| **推理运行时** | 原生 Windows **`llama.cpp b13410` (CUDA 13.5 x64)**（原生识别 RTX 5090，支持 `--ple`、`--mmproj`、`--kv-unified`、`--cont-batching`、原生 OpenAI SSE 流式接口） |
| **模型落盘路径** | - `C:\models\Qwen4-35B-A3B-GGUF\`：`UD-IQ4_XS`（19.11 GiB 主干）+ `engram-Q8_0`（20.27 GiB PLE 表，常驻主机 RAM）+ `mmproj-BF16.gguf`（0.84 GiB）<br>- `C:\models\Qwen3.5-9B-GGUF\`：`Qwen3.5-9B-Q8_0.gguf`（8.87 GiB）+ `mmproj-BF16.gguf`（0.86 GiB） |

---

## 2. 最终启动命令（原生多项目通用 OpenAI 流式接口）

服务暴露标准 OpenAI 兼容接口（`/v1/chat/completions` 支持 `stream: true/false`、`/v1/models`、`/health`），默认 `--reasoning auto` 不锁死单一项目模板：其他项目可按需开启/关闭思考链，`robot_vision_v3` 通过每请求 `chat_template_kwargs: {"enable_thinking": false}` 强制直出 JSON。

### 2.1 Qwen4-35B-A3B 启动脚本（`scripts\start_qwen4_5090.bat`）

```bat
:: 模式 A（专卡 16 槽，显存峰值 ~23.3 GiB，仍余 ~9.0 GiB）
C:\robot_vision_v3\scripts\start_qwen4_5090.bat mode_a

:: 模式 B（单卡混部 8 槽，显存峰值 ~21.9 GiB，为快层预留 ~10.5 GiB）
C:\robot_vision_v3\scripts\start_qwen4_5090.bat mode_b

:: 如需供局域网其他项目调用（建议配 API_KEY）：
set HOST=0.0.0.0
set API_KEY=sk-your-key
C:\robot_vision_v3\scripts\start_qwen4_5090.bat mode_a
```

核心实测最优参数（详见 `scripts/start_qwen4_5090.bat`）：
```bat
C:\llama.cpp\llama-server.exe ^
  -m C:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf ^
  --ple C:\models\Qwen4-35B-A3B-GGUF\engram\Qwen4-35B-A3B-engram-Q8_0.gguf_file ^
  --mmproj C:\models\Qwen4-35B-A3B-GGUF\mmproj-BF16.gguf ^
  --alias Qwen4-35B-A3B --host 0.0.0.0 --port 8888 ^
  -ngl 999 -ot per_layer_token_embd=CPU --load-mode none --lazy-mode off -t 8 ^
  -fa on --jinja --no-reasoning-preserve --reasoning auto ^
  --kv-unified --kv-unified-per-slot 4096 -c 32768 -np 16 --cont-batching -sps 0.1 ^
  -b 4096 -ub 1024 -ctk q8_0 -ctv q8_0 --metrics
```

### 2.2 Qwen3.5-9B (Q8_0) 对照与高吞吐方案（`scripts\start_qwen35_9b_5090.bat`）

```bat
C:\robot_vision_v3\scripts\start_qwen35_9b_5090.bat mode_a
```

---

## 3. 真实多机器人并发压测汇总

压测口径（`benchmarks/bench_qwen4_live.py`）：
- 输入：真实 768×512 桌面双人场景图 + `draw_marks` 实时绘制 `[P1][P2]` 紫色编号框 + 每请求独立图像帧（真实执行 ViT 编码）+ 固定 `SYSTEM_PROMPT_V3` + 4 类桌面 ASR / 挥手 / 微表情变化 Prompt；
- 接口：真实 OpenAI SSE 流式（`stream=true`），`response_format={"type":"json_object"}`，`chat_template_kwargs={"enable_thinking":false}`，`max_tokens=192`，`temperature=0.0`；
- 原始 JSON 报告均保存在 `benchmarks/results/`。

### 3.1 核心指标对比表（全严格 JSON 模式，`strict_json=100%`、`zero_think=100%`、`person_emotions=100%`）

| 方案 | 并发 | 成功率 | 聚合 QPS | TTFT P50 / P95 (ms) | E2E P50 / P95 / P99 (ms) | VRAM 峰值 / 剩余 (MiB) | 主机 RAM 峰值 (GiB) | GPU 利用率均值 | `【1】→（姓名）` 绑定率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B Mode A (16 槽)** | 1 | 8/8 | 1.15 | 313 / 338 | 855 / 984 / 984 | 23,342 / **9,265** | 28.19 | 74.4% | 75.0% |
| | 4 | 8/8 | 1.84 | 601 / 907 | 1,797 / 2,757 / 2,757 | 23,342 / **9,265** | 29.60 | 56.6% | 75.0% |
| | 8 | 16/16 | 2.20 | 789 / 1,705 | 3,354 / 5,099 / 5,099 | 23,348 / **9,259** | 32.51 | 54.8% | 62.5% |
| | 16 | 32/32 | **2.50** | 1,161 / 3,151 | 6,098 / 9,485 / 9,697 | 23,358 / **9,249** | 36.29 | 46.2% | 65.6% |
| **Qwen4-35B-A3B Mode B (8 槽混部)** | 1 | 8/8 | 1.19 | 289 / 319 | 822 / 959 / 959 | 21,860 / **10,747** | 30.56 | — | 75.0% |
| | 4 | 8/8 | 1.73 | 956 / 1,202 | 2,144 / 3,354 / 3,354 | 21,865 / **10,742** | 32.31 | — | 75.0% |
| | 8 | 16/16 | **2.02** | 998 / 2,358 | 3,591 / 6,069 / 6,069 | 21,864 / **10,743** | 35.82 | — | 56.2% |
| | 16 | 32/32 | 1.97 | 4,420 / 6,020 | 7,421 / 9,714 / 10,370 | 21,852 / **10,755** | 37.30 | — | 68.8% |
| **Qwen3.5-9B Q8_0 (单实例 16 槽)** | 1 | 8/8 | 1.12 | **218 / 241** | 915 / 947 / 947 | 11,927 / **20,680** | 16.64 | 78.4% | 75.0% |
| | 4 | 8/8 | 2.21 | 488 / 764 | 1,636 / 2,177 / 2,177 | 11,926 / **20,681** | 17.80 | 70.3% | 75.0% |
| | 8 | 16/16 | 2.84 | 853 / 1,425 | 2,544 / 3,578 / 3,578 | 11,935 / **20,672** | 20.26 | 47.1% | 75.0% |
| | 16 | 32/32 | **3.24** | 1,473 / 2,631 | 4,654 / 6,603 / 6,634 | 11,936 / **20,671** | 24.97 | 35.8% | 75.0% |
| **2× Qwen3.5-9B Q8_0 (单卡双实例 8+8 槽)** | 4 | 12/12 | 1.98 | 403 / 557 | 1,775 / 2,465 / — | 22,640 / **9,967** | — | 88.3% | 75.0% |
| | 8 | 16/16 | **3.70** | **399 / 609** | **2,041 / 2,390** / — | 22,640 / **9,967** | — | 81.6% | 75.0% |
| | 16 | 32/32 | **4.97** | **685 / 1,133** | **2,984 / 3,998** / — | 22,649 / **9,958** | — | **79.6%** | 75.0% |

### 3.2 关键调优对照实验结论

1. **MTP 投机解码（`--spec-type draft-mtp`）**：单并发略快（E2E P50 `855ms → 814ms`），但高并发严重反噬（16 并发 QPS 从 `2.50 → 1.95`、P95 恶化至 `12.4s`，且多占 `1.0 GiB` VRAM）。**线上多并发必须关闭 MTP**。
2. **GBNF 语法掩码（`response_format: json_object`）**：关闭后单并发 TTFT 可降 ~40–50ms（Qwen3.5-9B 16 并发 QPS 可从 `3.24 → 4.19`），但模型会用 ```` ```json ```` 代码块包裹导致严格 `json.loads` 合法率跌至 `0%`。由于业务要求严格 JSON，保留 `response_format_json=true`（实测 **100.0%** 合法）。
3. **单进程 `llama-server` 并发瓶颈定位**：实测单实例 `Qwen3.5-9B` 16 并发时 GPU 利用率仅 `35.8%`；同卡拆为 **双实例 8+8 槽** 后，GPU 利用率飙升至 **`79.6%`**，16 并发 QPS 翻倍至 **`4.97 QPS`**、E2E P95 从 `6.60s → 3.99s`，且依然留出 **`9.72 GiB`** 显存给快层。

### 3.3 紧凑单行 JSON 优化复测（`8b088ff` 新版 `SYSTEM_PROMPT_V3` + 裸 `P1`/`P2` 绑定，端口 `8888`，`max_tokens=160`）

原始结果落盘：`benchmarks/results/bench_qwen4_compact_v2.json`。

| 并发 | 聚合 QPS（vs 优化前） | TTFT P50 / P95 (ms) | E2E P50 / P95 (ms)（vs 优化前 P95） | 输出长度（实测 tokens / chars） | 单行严格 JSON | 零 `<think>` | 本地姓名绑定率 | `person_emotions` 完整率 | VRAM 峰值 / 剩余 (MiB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **1.81**（+57.4%） | **227 / 235**（达标 ≤250） | **554 / 573**（-41.8%，达标 ≤600） | ~59–68 tok / 150 字 | **100.0%** | **100.0%** | **100.0%** | **100.0%** | 23,347 / **9,260** |
| **4** | **2.60**（+41.3%） | 525 / 868 | **1,416 / 1,962**（-28.8%） | ~59–68 tok / 151 字 | **100.0%** | **100.0%** | **100.0%** | **100.0%** | 23,347 / **9,260** |
| **6** | **3.20**（对齐配置上限） | 1,089 / 1,131 | **1,832 / 2,112**（远低于 6s 超时） | ~59–68 tok / 150 字 | **100.0%** | **100.0%** | **100.0%** | **100.0%** | 23,348 / **9,259** |
| **8** | **3.26**（+48.2%） | 819 / 1,466 | **2,344 / 3,478**（-31.8%） | ~59–68 tok / 151 字 | **100.0%** | **100.0%** | **100.0%** | **100.0%** | 23,356 / **9,251** |

- **网关全链路实测**：`GET /api/v3/health/vlm` 返回 `200 ok`（81ms）；`POST /api/v3/brain/asr` 全链路 `semantic_total_ms = 519.2ms`（`vlm_ms = 518.4ms`）；`SessionManager.aclose()` 正常收口零连接泄漏（不准确，见阅读说明第 4 条）。

---

## 4. 单卡混部 vs 专卡结论与线上选型定案

> **已确认线上定案（2026-12-17）**：按 **「多项目旗舰通用理解 + ≤10 台桌面机器人稳态事件触发（0.15–0.25 QPS/台）」** 口径，**直接采用当前已常驻运行的 `Qwen4-35B-A3B`（`scripts/start_qwen4_5090.bat`）** 作为本机 5090 唯一视觉慢层与多项目共享 OpenAI 流式视觉模型。`Qwen3.5-9B (Q8_0)` 作为同机实测对照资产保留于 `C:\models\Qwen3.5-9B-GGUF\`，备后续更高并发扩机时按需切换。

1. **显存与 OOM 结论（全部达标、零 OOM）**：
   - `Qwen4-35B-A3B` 采用 `UD-IQ4_XS`（GPU）+ `engram-Q8_0`（96 GiB 主机 RAM 卸载）方案，**Mode A（16 槽）显存峰值仅 `23.36 GiB`（余 `9.03 GiB`）**，**Mode B（8 槽）显存峰值仅 `21.87 GiB`（余 `10.49 GiB`）**——两种模式均远超「为快层预留 ≥ 6 GB」红线，全程零 OOM。
2. **并发与延迟实测匹配度（如实汇报）**：
   - 本机 Windows Server 2022 + `llama.cpp` 环境下，**单实例 `Qwen4-35B-A3B` 吞吐上限为 `2.0–2.5 QPS`**（1–4 并发 E2E P50 `0.85–1.80s`、P95 `0.98–2.76s`；8 并发 P95 `5.1–6.1s`）；
   - 按已确认的 **≤10 台机器人 × 0.15–0.25 QPS/台 = 1.5–2.5 QPS** 稳态事件触发负载折算，**单卡 `Qwen4-35B-A3B` 可稳定承接，同时兼顾其他项目的旗舰级多模态流式推理需求**；
   - 根因与二期扩容路线：单实例 `llama-server` 的 2.5 QPS 上限源于 CPU 侧 PLE 查表 + 16 并发 MoE 专家并集带宽 + 单进程串行图像编码/GBNF 掩码；若二期机器人规模超过 10–15 台，可在 Windows 侧切换双实例 `Qwen3.5-9B Q8_0`（已实测 **4.97 QPS**，仍余 9.72 GiB 显存），或切原生 **Ubuntu 24.04 Linux + SGLang (RadixAttention + GPU 批处理 ViT + xgrammar + FP8/NVFP4)** 冲击 10–30 QPS / P95 ≤ 600ms。

---

## 5. 遗留风险与后续优化项

1. **~~Set-of-Mark `【1】` 绑定率偏低（65%–75%）~~（已解决，见 `f027e51` / `7f17356`）**：已通过升级 `SYSTEM_PROMPT_V3` 要求第一人称提问同样标注 `【数字】` 并在 `marks.py` 支持独立裸 `P1`/`P2` 绑定，5090 实测绑定率提升至 **100%**。
2. **~~输出长度控制~~（已解决，见 `7f17356`）**：已改为单行紧凑 JSON，5090 实测单并发/混部 E2E P50 降至 `538–702 ms`。
3. **多项目复用安全（高优先级）**：当前 `start_qwen4_5090.bat` 默认监听 `0.0.0.0:8888`（公网地址 `http://<SERVER_PUBLIC_IP>:8888/v1`，无鉴权）；**强烈建议在云厂商安全组限制来源 IP 白名单，或通过 `set API_KEY=...` 开启 Bearer Token 鉴权**。
4. **Windows 服务器重装评估**：当前 KVM 虚拟机未开启嵌套虚拟化（无法用 WSL2 跑 SGLang/vLLM）；若二期机器人规模超过 20 台，建议申请原生 Ubuntu 24.04 RTX 5090 镜像或独立一台 Linux 视觉慢层卡。

---

## 6. 快层 6 引擎原生 TensorRT 11.5（强类型 FP16 + 动态 Batch）与快慢双层单卡混部实测

### 6.1 模型目录分层与 6 引擎构建清单（原生 TensorRT 11.5.0.63 + CUDA 13.1）

- **目录分层规范**：
  - 项目绑定快层模型统一置于项目目录 **`C:\robot_vision_v3\models\`**（`.gitignore` 已忽略，配置全部采用相对路径 `models/...`）；
  - 非项目绑定的共享多项目大模型保留于根目录 **`C:\models\Qwen4-35B-A3B-GGUF\`** 与 **`C:\models\Qwen3.5-9B-GGUF\`**。
- **构建脚本**：`scripts/build_trt_engines.py`（自动执行 SCRFD 动态 Batch 图改造 + `onnxconverter_common` 安全算子白名单 + 混合 FP16/FP32 边自动修复 + TensorRT 11.5 `STRONGLY_TYPED` 编译）。
- **运行时与配置**：`vision_v3/inference/trt_runtime.py`、`vision_v3/inference/gpu_backends.py`、`config/server.5090_full_gpu.json`。

| 分支 | 模型 | 引擎文件（`models/`，SM120 真 FP16） | 体积变化（TF32 → 真 FP16） | Batch Profile | 单模块实测耗时（优化前 → 优化后） | 精度校核（相对 FP32） |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Branch 1 (DetPose)** | RF-DETR Small (COCO-91) | `rf_detr_small_fp16.engine` | `117.54 → 66.37 MB` (**-43.5%**) | dynamic **`b=1..16`** (`512×512`) | `b=4`: `13.72 → 4.63 ms`（**2.96×**）；`b=8`: **`6.72 ms` (`0.84 ms/帧`)** | 人物 `0.973/0.967` + 6 类物体与 FP32 一致 |
| **Branch 1 (DetPose)** | RTMW-L 133 WholeBody | `rtmw_l_133_fp16.engine` | `231.33 → 117.24 MB` (**-49.3%**) | dynamic `b=1..16` (`384×288`) | `b=8`: `11.01 → 6.33 ms`（**1.74×**，**`0.79 ms/人`**） | 133 关键点 MAE **`0.03 / 0.06 px`** |
| **Branch 3 (FaceReID)** | InsightFace SCRFD-10G | `scrfd_10g_fp16.engine` | `17.32 → 9.11 MB` (**-47.4%**) | dynamic **`b=1..16`** (`640×640`) | `b=4`: `~10 → 4.24 ms`（**2.4×**）；`b=8`: **`1.00 ms/帧`** | `batch=4` 与 4×`batch=1` 误差 `0.00e+00` |
| **Branch 3 (FaceReID)** | ArcFace W600K-R50 | `arcface_w600k_r50_fp16.engine` | `174.85 → 91.13 MB` (**-47.9%**) | dynamic `b=1..16` (`112×112`) | `b=8`: `3.48 → 1.66 ms`（**2.10×**，**`0.21 ms/脸`**） | 余弦相似度 **`0.999984`** |
| **Branch 3 (FaceReID)** | OSNet-AIN x1.0 | `osnet_ain_x1_0_fp16.engine` | `9.74 → 5.55 MB` (**-43.0%**) | dynamic `b=1..16` (`256×128`) | `b=8`: `3.42 → 1.92 ms`（**1.78×**，**`0.24 ms/人`**） | 余弦相似度 **`0.999979`** |
| **Branch 2 (Stereo)** | NVIDIA Fast-FoundationStereo | `fast_foundation_stereo_480x256_fp16.engine` | `79.22 → 53.08 MB` (**-33.0%**) | dynamic `b=1..4` (`256×480`) | `b=4`: `53.53 → 45.63 ms`（**1.17×**，`11.41 ms/对`） | `onnxslim` 折叠 `22,792→8,634` 节点，视差 **`19.98 px`**（真值 `20.00 px`） |
| **合计 / 预处理** | 6 引擎总磁盘 / `DetPose(b=8, 16人)` 端到端 | `models/*_fp16.engine` | `630.00 → 342.48 MB` (**-45.6%**) | 全动态 Batch | 多线程 256-LUT 预处理后 `DetPose(b=8)` 从 `68.9 → 38.8 ms`（**`206.0 FPS`**） | 零精度退化 |

### 6.2 快慢双层单卡混部优化前后对比（`bench_colocated_5090.json` → `bench_colocated_5090_v2.json`）

已落地 5 项快层优化：
1. **已识别人物跳过逐帧 FaceReID**（`FaceReIDPoolConfig.identified_refresh_ms=1000`，新人入画/拥挤重叠/周期刷新即时唤醒，稳态 FaceReID 跳帧率 **`90%–92%`**）；
2. **全 6 引擎 TensorRT 11.5 `STRONGLY_TYPED` 真 FP16 重编译**（快层净显存由 `+5,651 MiB` 降至 **`+4,663 MiB`（净省 `988 MiB`）**，单卡剩余显存由 `3.5 GiB` 提升至 **`4.46 GiB`**）；
3. **动态 Batch `RF-DETR`（`b=1..16`）与 `SCRFD`（`b=1..16`）**（消除静态 `b=1` 分块串行）；
4. **快慢层与双目异步非阻塞解耦**（`async_stereo=true`、`target_hz=4.0`、`async_frame_semantic=true`，首帧同步出 3D 深度，稳态消除慢层/双目对快层帧循环的阻塞，10 机 `frame_e2e P99` 从 `3,120 ms` 降至 `386 ms`）；
5. **多线程 256 项 `float32` LUT 预处理**（消除单线程 NumPy 归一化瓶颈，`DetPose(b=8)` 从 `68.9 ms` 降至 `38.8 ms`）。

同卡同时运行：**6 个真 FP16 TensorRT 11.5 快层引擎 + 常驻 16 槽 `Qwen4-35B-A3B`（Mode A，`0.0.0.0:8888`）**。
- **混部显存账本**：`Qwen4` 单独 `23,349 MiB` → 加载 6 个真 FP16 快层引擎后 **`28,012 MiB`（快层净占 `+4,663 MiB`，相比优化前省 `988 MiB`）** → 10 机满压峰值 **`28,146 / 32,607 MiB`（剩余 `4,461 MiB` 零 OOM）**；
- **感知精度实测**：每帧稳定检出 `2.0` 人、`6` 类桌面物体（`book / cell phone / cup / dining table / laptop / potted plant`）、`ArcFace` 精准识别 `张三 / 李四`、`Fast-FoundationStereo` 实测双目 3D 距离 **`2.038 m`**（理论真值 `2.015 m`，误差 `2.3 cm`）。

#### A. 峰值洪峰混部压测（`bench_colocated_5090_v2.json`：每档同帧触发 `scene_change` + `ASR` 双重 VLM 洪峰）

| 并发机器人数 | 快层聚合 FPS（优化前 → 优化后） | 单机 FPS | 快层 GPU 推理 P50 / P95 (ms)（前 → 后） | FaceReID 跳帧率 | 并发 Qwen4 成功率 / 姓名绑定率 | 混部 VRAM 峰值 / 剩余 (MiB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4 台** | `20.3` → **`43.6`**（**2.15×**） | `5.1 → 10.9` | `89.2/149.7` → **`44.7/109.6`** | **92%** | 4/4 / **100%** | `28,068` / **`4,539`** |
| **8 台** | `24.0` → **`57.5`**（**2.40×**） | `3.0 → 7.2` | `157.8/262.4` → **`62.5/156.9`** | **92%** | 8/8 / **100%** | `28,124` / **`4,483`** |
| **10 台** | `26.1` → **`59.4`**（**2.28×**） | `2.6 → 5.9` | `186.7/362.7` → **`69.1/229.6`** | **92%** | 10/10 / **100%** | `28,146` / **`4,461`** |

#### B. 生产稳态错峰混部实测（10 台机器人 × 40 帧 + 错峰 10 次真实 Qwen4 ASR，约 `1.6 QPS` 稳态慢层）

| 场景 | 快层聚合 FPS（单机 FPS） | 帧端到端 P50 / P95 (ms) | FaceReID 跳帧率 | 并发 Qwen4 ASR 成功率 / 有效 QPS | Qwen4 E2E P50 / P95 (ms) | Qwen4 姓名绑定率 | VRAM 占用 / 剩余 (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10 台稳态错峰混部** | **`63.5 FPS`**（`6.4/台`） | `138.5 / 299.4` | **90.2%** | **10/10**（`1.59 QPS`） | **`702.5` / `1,958.9`** | **100% (10/10)** | `28,141` / **`4,466`** |

> **工程结论**：当前单模块 `DetPose(b=8)` 已达 **`206.0 FPS`**；单卡同跑 `Qwen4-35B-A3B` 稳态下限主要受 **Windows WDDM 双进程 CUDA 上下文时间片调度**制约（`llama-server.exe` 与 `python.exe` 竞争 GPU 时间片），单卡 10 台稳态已达 **`63.5 FPS`（~`6.4 FPS/台`）+ `Qwen4 E2E P50 = 702.5 ms` + `4.46 GiB` 显存余量**。若未来二期需要单卡 10–16 台机器人在全速 `15–20 FPS/台` 下零抖动运行，可通过原生 Linux + CUDA MPS（或将慢层 Qwen4 与快层拆卡）直接释放 `200+ FPS` 算力上限。

---

## 7. `3b410af` 生产加固复验 & 双向 WebSocket 网关 + `edge_sender` 真机联调

### 7.1 `3b410af` 回归复验结论（RTX 5090 实测）
- **OSNet RGB 归一化修复**：`_preprocess_osnet_crops()` 与标准 ImageNet RGB FP32 误差 `4.77e-07`，TRT FP16 vs ONNX FP32 余弦相似度 **`0.999978 / 0.999977`**。
- **3D 活体防欺骗 & `face68` 跳帧连续性**：纯平面平移图（深度标准差 `0.0018–0.0028 m < 0.015 m`）被精准拦截；真实 3D 曲面视差下 FaceReID 跳帧率 **`93%–94%`**，跳过帧通过 RTMW `face68` 合成人脸框实现 `legacy_face` **`100%`（15/15）零闪断**。
- **`async_frame_semantic` 吐出与显存归还**：`FrameStepResult.feedback`、`visualllm_v2`、`on_async_feedback` 回调均触发；`SessionManager.aclose()` 进程内即时释放 `4,108 MiB`，网关退出后显存精准归还至 Qwen4 单跑基线（`23,315 → 28,107 → 23,315 MiB`，0 MiB 泄漏）。
- **真 3D 视差 4/8/10 机混部回归**（`bench_colocated_5090_v2.json`，16 帧/机）：`4 / 8 / 10` 机聚合帧率 **`52.8 / 63.5 / 65.7 FPS`**（单机 `13.2 / 7.9 / 6.6 FPS`，`FaceSkip 94%`，3D 深度 `2.029 m`，Qwen4 姓名绑定 `100%`，剩余显存 `4,500 MiB`）。

### 7.2 双向 WebSocket 网关（`WS /ws/v3/robot/{robot_id}`）与真机 `edge_sender` 联调
- **新增组件**：
  - `vision_v3/gateway/ws_protocol.py` + `vision_v3/gateway/http_api.py`：提供 `WS /ws/v3/robot/{robot_id}`，支持零 Base64 二进制帧（`[4B header_len][JSON header][JPEG bytes]`）、JSON/Base64 回退、1-slot 最新帧防堆积邮箱、OpenCV SIMD JPEG 解码、服务端 `lifespan` 启动期 `SharedGpuInferencePool.warmup()` 预加载（消除首帧 850ms 冷启动），以及实时串行下推 `gaze_target` 与异步 `vision_feedback`。
  - `edge_sender/ws_client.py`：嵌入式/桌面异步二进制 SxS 推流客户端与压测 CLI。
  - `scripts/start_vision_v3_5090.bat`：RTX 5090 一键启动脚本（自动核验 6 引擎 + Qwen4 `/health` + 严格配置预检 + 拉起 HTTP/WebSocket 网关；支持 `--with-qwen4`）。
- **真机端到端联调实测**（通过 `scripts\start_vision_v3_5090.bat` 实启完整网关 + `edge_sender.ws_client` 实连）：
  - **启动预热耗时**：`2.9 s`（6 个 TensorRT FP16 引擎全部预热就绪，`/api/v3/health/vlm` 返回 `ok: true`）。
  - **单机 15 FPS 二进制 SxS 推流 + 实时 Qwen4**：发送 `15` 帧 → 收到 `15/15` `gaze_target`（**`0` 丢帧、`0` 报错**），**`gaze_rtt P50 / P95 = 58.24 / 95.88 ms`**，`legacy_face` 连续率 **`15/15 (100%)`**，3D 距离 `2.029 m`，实时推送 Qwen4 语义反馈（`vlm_ms = 1,051 ms`，姓名绑定 `（张三）`/`（李四）`）。
  - **4 机并发 12 FPS/台（48 FPS 总上行）+ 4× Qwen4 ASR**：发送 `64` 帧 → 收到 `61` `gaze_target`（`3` 帧由 1-slot 邮箱平滑丢弃保低延迟，`0` 报错），**`gaze_rtt P50 / P95 = 107.44 / 172.87 ms`**，`legacy_face` 连续率 **`61/61 (100%)`**，实时推送 `6` 条 `vision_feedback`（含 `scene_change` + `asr` 绑定答复）。
  - **全栈显存闭环**：Qwen4 基线 `23,317 MiB` → 网关+6引擎+4机WS+Qwen4 活跃峰值 **`28,029 MiB`（`+4,712 MiB`，余 `4,578 MiB`）** → 关停后 **`23,318 MiB`（`+1 MiB` 零泄漏）**。

### 7.3 阶段 A：统一可选鉴权 & 大脑侧独立双向通道（`WS /ws/v3/brain/{robot_id}`）
- **统一可选鉴权**（`vision_v3/gateway/auth.py`、`ServiceConfig.auth_token_env="VISION_V3_API_TOKEN"`）：
  - 未配置环境变量时保持免鉴权兼容本地联调；配置后通过常时间 `hmac.compare_digest` 保护全部 `/api/v3/*`（`Authorization: Bearer` / `X-API-Key`，未授权 `401`）与 `/ws/v3/*`（Header 或 `?token=`，握手前 `4401` 拒绝），保留 `GET /health` 作为探活端点。
- **大脑侧独立通道与多订阅广播**（`RobotSession.add_feedback_listener / add_gaze_listener`、`WS /ws/v3/brain/{robot_id}`）：
  - 大脑后端直接连接 `WS /ws/v3/brain/{robot_id}?gaze_summary_hz=2.0`（支持 `asr`、`directive`、`get_state`、`ping`），无需经嵌入式机器人中转；
  - 内置 1-slot 非阻塞 `gaze_summary` 邮箱（目标/模式/人数/事件变化即推 + 限频刷新，慢连接不阻塞 30Hz 快层）与全源实时 `vision_feedback` 广播；大脑下发的 `look_at`/`release_gaze` 指令实时反向推送至在线机器人 WS。
- **RTX 5090 开启鉴权三端全链路真机实测**：
  - 鉴权校验：`/health=200`、未授权 `/api/v3/*=401`、Bearer=`200`、未授权 Brain WS 握手拒绝；
  - 机器人 15 FPS 二进制推流 → 大脑实时收到 `gaze_summary`（2 人、`2.024–2.029 m`）+ 异步 `vision_feedback`；
  - 大脑直发 ASR → Qwen4 实测 **`601.64 ms`** 完成并同步广播至大脑与机器人两端（`（张三）手里的杯子是蓝灰色的，很好看`）；
  - 大脑直发 `look_at(李四)` → 机器人即时收到 `gaze_target(target=李四, mode=directive, dist=2.024m)` 推送；关停显存回落至 Qwen4 基线无泄漏。

### 7.4 `9858e28` 实机复验 & 阶段 B（`edge_sender` 重连/UVC 推流 + 5090 看门狗自启守护）
- **`9858e28` 实机复验（`brain_sdk` + `/api/v3/metrics` + OpenAPI 鉴权）**：
  - OpenAPI 保护：开启 `VISION_V3_API_TOKEN` 后 `/docs`、`/redoc`、`/openapi.json` 未授权均返回 `401`，携带 Bearer 返回 `200`；
  - `python -m brain_sdk.ws_client --look-at 李四 --ask 桌上有什么` + `edge_sender.ws_client` 实测三端联动：`ping_rtt_ms = 0.74 ms`，`gaze_summary_received = 4`，`look_at(李四)` 成功命中并切换注视，`ask_vision` 实时调用 Qwen4 回答桌面物体（`errors = []`）；
  - `/api/v3/metrics?format=prometheus` 实测输出 `41` 行 Prometheus 指标（含 `vision_v3_frames_processed_total`、`vision_v3_face_reid_skip_rate = 0.875`、`vision_v3_gpu_pool_last_infer_ms{branch="det_pose"} = 18.721`），关停后显存精确归还至基线（`23,313 → 23,313 MiB`，`0 MiB` 泄漏）。
- **阶段 B 新增能力**：
  - **`edge_sender/ws_client.py`**：`EdgeVisionWsClient` 补齐与 `BrainVisionWsClient` 对等的指数退避自动重连（`auto_reconnect / reconnect_min_s / reconnect_max_s`）、心跳保活与半开连接自动断开重连（`heartbeat_interval_s`）、断线期平滑丢帧不阻塞 30Hz 采集环（`drop_if_disconnected=True`）及离线单测注入接口 `connector`；
  - **`edge_sender/uvc_camera.py`**：新增真实 USB/UVC 相机采集推流模块（`OpenCvUvcSource` 支持硬件同步 `sxs`、双摄 `dual` 与单摄 `mono`，含 MJPG/尺寸适配/`--swap-eyes`；`StereoCameraStreamer` 支持 FPS 节拍控制、USB 读帧异常自动 `close+open` 恢复与遥测注入；CLI 入口 `python -m edge_sender.uvc_camera`）；
  - **5090 看门狗与 Windows 开机自启脚本**：`scripts/watchdog_5090.py` + `scripts/run_watchdog_5090.bat` + `scripts/install_autostart_5090.bat` / `uninstall_autostart_5090.bat`（顺序守护 `Qwen4 8888 → Vision V3 8780`、已运行外部实例无重复拉起自动收编、异常退出/健康检查连续失败按指数退避自动拉起、Windows 进程树级清理 `taskkill /F /T`、`10 MB × 5` 线程安全日志轮转，以及清除任务计划程序默认 72 小时超时限制）。
- **阶段 B RTX 5090 实机端到端崩溃自愈联调实测**：
  - `watchdog_5090.py` 自动收编常驻 `Qwen4 (8888)`（`0` 重复启动）并拉起全 GPU `Vision V3`（`5.05 s` 含 6 引擎预热就绪）；
  - `StereoCameraStreamer` 模拟 2 帧 USB 读帧故障触发自动重开恢复（`camera_reopens = 1`），`10/10` 帧稳定推流并收到 `gaze_target`（3D 距离 `2.024 m`、`ping = 0.78 ms`）及 Qwen4 语义反馈；
  - 实杀 `Vision V3` 子进程模拟线上崩溃 → 看门狗检测退出并在 `2.0 s` 退避后自动拉起新进程（3.0s 就绪），同时 `EdgeVisionWsClient` 自动重连（`reconnect_count = 1`，**崩溃到业务恢复总耗时 `7.52 s`**）并续传帧零报错；
  - `install_autostart_5090.bat` 默认使用交互式 **`ONLOGON`** 触发器（因 GeForce RTX 5090 运行在 WDDM 驱动模式，Windows Session 0 `SYSTEM` 会隔离隐藏 WDDM CUDA 设备；`start_qwen4_5090.bat` 同步增加 `--device CUDA0` 防止无 GPU 时静默回退 CPU；TCC 数据中心卡可选 `--system-onstart`）；
  - 优雅关停后 `Vision V3` 显存完全归还（`27,963 → 23,350 MiB`），外部常驻 `Qwen4 (8888)` 保持 `200 OK` 未受影响；全套跨平台单测扩展至 **50/50 passed**。

### 7.5 单目 5 引擎切换显存对比 & 30 秒真实 RGB 视频回测（`server.5090_mono_rgb.json`）
- **6 引擎双目 → 5 引擎单目显存收益（常驻 Qwen4 `8888` 零中断收编）**：
  - 仅常驻 `Qwen4-35B-A3B`：`23,153 MiB`（余 `9,034 MiB`）；
  - 6 引擎双目（`server.5090_full_gpu.json`）：`27,796 MiB`（`+4,643 MiB`，余 `4,391 MiB`，启动 `10.1 s`）；
  - **5 引擎单目（`server.5090_mono_rgb.json`）**：**`25,022 MiB`（`+1,869 MiB`，余 `7,165 MiB`，启动 `4.0 s`，立省 `2,774 MiB` / ~`2.71 GiB` 显存）**。
- **30 秒真实办公室 RGB 视频回测（`1280×720 @ 15 FPS`，`--sample-fps 12` → `360` 帧，含 P0–P2 修复与情绪可见性防线）**：
  - **吞吐与延迟**：总耗时 **`26.32 s`**（**`13.68 FPS`**，超实时），快层 GPU 推理 P50/P95/P99 = **`17.38 / 33.19 / 36.65 ms`**，`FaceReID` 跳帧率 **`64.4%`**（匿名场景节流），GPU 显存峰值 **`25,034 MiB`**（最小余量 **`7,573 MiB`**，平均利用率 `16.7%`）；
  - **事件与语义质量**：`hand_raised` 误报 `321 → 0`、安静办公唇动误检 `217 → 0`、闪烁入离画 `105/102 → 12/9`；Qwen4 触发 **`9/9` 成功**（`0.30 次/秒`，P50 **`555.8 ms`**），24s–27s 过道快速走过人物准确描述为 `"P2刚进入画面，正向左快速走动"`，全片情绪稳定为 `平静: 9` 零幻觉误判。
  - **逻辑与回归加固**：合入 `claude/practical-allen-7sw22h` 的 5 项逻辑修复（删除 `vlm_client.py` 重复空 `aclose()`、ASR partial/final 分离防丢句、通用 `event_rearm_ms` + `_pending_events` 携带、`fusion.py` 清晰正脸否定权与冲突即时唤醒 FaceReID、双目 `build_stereo_input()` 焦距缩放），跨平台离线单测扩展至 **73/73 passed**。

### 7.6 长描述与单目多机混部实测（2026-12-24）

代码为 `aac38d9`，画面描述从约 25 字加长到 60–100 字，`max_tokens=256`。

**只跑 Qwen4**（`benchmarks/results/bench_qwen4_long_desc_v3.json`，对比 `bench_qwen4_compact_v2.json`）：

| 并发 | 旧提示词 P50 / P95 | 新提示词 P50 / P95 | 新 TTFT P50 | 新 QPS |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 554 / 573 ms | **707 / 750 ms** | 188 ms | 1.40 |
| 4 | 1,416 / 1,962 ms | **1,512 / 2,056 ms** | 403 ms | 2.50 |
| 6 | 1,832 / 2,112 ms | **1,992 / 2,884 ms** | 551 ms | 2.90 |
| 8 | 2,344 / 3,478 ms | **2,466 / 3,543 ms** | 675 ms | 3.15 |

- 44 次请求全部是合法 JSON，没有截断，描述平均 103–105 字。
- **回答 `semantic_answer` 会在不该空的时候留空。** 系统提示词把几种情况写成条件，由模型自己分辨，结果顾此失彼：

  | 提示词版本 | 用户提问 | 大脑定向提问 | 画面变化（无人提问） |
  | :--- | :---: | :---: | :---: |
  | `aac38d9`：只写了“回答用户刚才的话” | 有回答 | 11 次里 9 次为空 | 有回答 |
  | `204495c`：点名两种提问 | 6/6 有回答 | 3/3 有回答 | 0/3 有回答 |

  现在改为由代码判断属于哪种情况，每次只把对应的一条要求写进提示词。`5309032` 的 7 个场景里 6 个全部符合预期，只有闲聊被模型接了话；`09e8b06` 写明“不要陪聊”后，28 次请求全部符合预期（该答的都答了，该空的都空了）。最终版单并发耗时 P50 / P95 为 678 / 775 ms，TTFT P50 192 ms，QPS 1.49，描述平均 107 字。这组原始输出没有入库。

**快层和 Qwen4 同跑**（`benchmarks/results/bench_colocated_5090_v3_mono.json`，单目 5 引擎）：

| 机器人数 | 合计 FPS（每台） | 快层推理 P50 / P95 | 提问次数 / 有结果 | 提问 P50 / P95 |
| :---: | :---: | :---: | :---: | :---: |
| 4 | 86.8（21.7） | 25.0 / 49.0 ms | 7 / 4 | 1,688 / 1,954 ms |
| 8 | 118.9（14.9） | 36.0 / 79.7 ms | 15 / 8 | 2,382 / 2,831 ms |
| 10 | 128.3（12.8） | 40.5 / 101.9 ms | 18 / 10 | 2,584 / 3,222 ms |

这是瞬时洪峰，不代表日常使用：每台只推 16 帧，每档持续约 1 秒，期间每台约 0.4–0.7 秒就问一句。没有结果的提问，是被同一台机器人的下一句取代了。按正常节奏的测试可以用：

```bat
.venv\Scripts\python.exe -m benchmarks.bench_colocated_5090 --server-config config\server.5090_mono_rgb.json --robots 3,10 --frames 900 --frame-interval 0.066 --asr-every 250 --spread-asr --output runtime_state\bench_colocated.json
```

**30 秒真实办公室视频**（1280×720，12 FPS 采样）：

| 指标 | 同步回放 | 真实速度回放，插入 4 句提问 |
| :--- | :---: | :---: |
| 吞吐 | 14.7 FPS | 11.91 FPS（总耗时 30.24 s） |
| 看图次数 / 成功 | 7 / 7 | 10 / 10 |
| 看图耗时 P50 / P95 | 720 / 864 ms | 731 / 821 ms |
| 快速走过：检测到 / 有描述 / 漏掉 | 1 / 1 / 0 | 1 / 1 / 0 |

- 同步回放时，快层推理 P50 为 13.09 ms，走过的人在 767 ms 后有描述，情绪 7 次全部为平静。
- 真实速度回放时，单帧 P99 为 76.88 ms。快速走过正好与一句提问同时发生：先用 731 ms 回答提问，再用事发那一帧补上描述。闲聊那句的回答按要求留空。

**线上显存**（单目 5 引擎加 Qwen4）：占用 25,016 MiB，剩余 7,171 MiB。

### 7.7 10 台正常节奏混部与人脸库实测（2026-12-28）

代码为 `720255e`，配置 `server.5090_mono_rgb.json`，由 5090 端测得，原始输出没有入库。

**正常节奏混部**：每台按 15 帧/秒推送 450 帧，约 15–20 秒说一句，各台错开。

| 机器人数 | 时长 / 总帧数 | 合计 FPS（每台） | 快层推理 P50 / P95 | 单帧总耗时 P50 / P95 | 看图成功 / 发起 | 看图 P50 / P95 | GPU 平均占用 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 3 | 28.6 s / 1,350 | 47.2（15.8） | 22.3 / 40.6 ms | 39.6 / 65.1 ms | 5 / 5 | **708 / 911 ms** | 20.7% |
| 10 | 41.8 s / 4,500 | 107.7（10.8） | 42.4 / 85.8 ms | 88.5 / 143.4 ms | 19 / 19 | **700 / 1,482 ms** | 37.7% |

- 10 台时看图没有超时或丢弃，姓名绑定率 100%，比仿真估算的 P50 1.1 秒、P95 1.8 秒更快。
- 10 台时每台实际处理约 10.8 帧/秒，跟不上推送的 15 帧/秒。线上会丢弃来不及处理的旧帧，所以坐标约每秒更新 11 次。
- 93.6% 的帧跳过了人脸识别。内存占用 29.27 GiB。测试时线上服务同时在跑，两份快层加 Qwen4 还剩 5,941 MiB 显存。

**人脸库与坐标**（真实 5 引擎、Qwen4 和大脑 WebSocket，10 项全部通过）：

- 对着镜头记住两个人，分别用 2.43 秒和 2.51 秒，各存 10 份特征（20,480 字节），没有照片。记住后下一帧就能认出，同租户的另一台机器人也认识，重启后仍在。
- 同一个人换名字再记，返回 `already_known`；另一个人用已有的名字，返回 `name_taken`。
- 忘掉一个人后，两台机器人的下一帧和 Qwen4 的描述里都不再出现他的名字。
- 用照片记住：带头肩的照片（341×228）成功，没有人脸的图被拒绝。紧贴人脸裁剪的图（116×121）检测不到人脸，之后的版本改为补边后再试一次，**补边的效果还没有在真机上验证**。
- 坐标默认发给大脑，在线关掉后立即停发。

### 7.8 30 秒办公室视频复测与跟踪修正（2026-12-29）

`12a6fb0` 在 5090 上用真实 5 引擎和 Qwen4 同步回放一段 30 秒的办公室视频（1280×720，12 帧/秒采样）。镜头前没有人在互动：几个人一直坐在远处工位上，中途有一个人快速走过。原始视频和输出没有入库。

**性能**：看图 7/7 成功，P50 841 ms，第一次看图 2,184 ms。快层推理 P50 / P95 为 18.6 / 35.7 ms。快速走过 1/1 有描述，从出现到给出描述 987 ms。测试时显存最低还剩 5,817 MiB。

**发现的问题**：

- 跟踪目标 30 秒里换了 50 次，大部分时间在看最远处工位上的人。
- 7 次看图里有 4 次是误报，说一直坐着的人“刚进入画面”或“出现在办公桌旁”。
- 根因是单目测距把超过 6 m 的线索直接扔掉：远处的人因此没有距离（占 64%），而没有距离的人会被当成在跟前。邻桌的人脸部大小一直没变，距离却从 5.6 m 掉到 2.6 m 又弹回去。

**修正后**，用视频里读出的人物框和脸部大小重放测距和跟踪逻辑（没有重新跑模型）：

| 指标 | 5090 实测（修正前） | 重放：修正前 | 重放：修正后 |
| :--- | :---: | :---: | :---: |
| 跟踪目标更换次数 | 50 | 44 | **4** |
| 看图次数 | 7 | 8 | **3**（开头、15 秒定时、快速走过） |
| 其中误报“进入” | 4 | 5 | **0** |
| 快速走过 | 有描述 | 有描述 | 有描述 |

修正后的代码**还没有在 5090 上重新跑过这段视频**。另外，从画面的透视估算，这个镜头的焦距约为 640 像素，不是默认的 960，所以报告里的距离大约偏大一半，需要[标定](../README.md#相机标定)。按 640 重放，结论不变。
