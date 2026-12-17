# RTX 5090 32GB — Qwen4-35B-A3B 部署、调优与多机器人并发压测报告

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

- **网关全链路实测**：`GET /api/v3/health/vlm` 返回 `200 ok`（81ms）；`POST /api/v3/brain/asr` 全链路 `semantic_total_ms = 519.2ms`（`vlm_ms = 518.4ms`）；`SessionManager.aclose()` 正常收口零连接泄漏。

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

1. **Set-of-Mark `【1】` 绑定率实测为 65%–75%**：在用户以第一人称提问（如“你看我手里杯子”）时，模型会自然回复“你手里的杯子…”而非“【1】手里的杯子…”，且偶发在 `scene_summary` 中输出无括号的裸 `P1`/`P2`（当前 `marks.py` 正则仅匹配 `【1】`/`[P1]`）。建议后续微调 `SYSTEM_PROMPT_V3` 要求紧凑单行 JSON（可再砍 20–25% 输出 token 与延迟）并评估是否放宽 `scene_summary` 的 `P1` 替换。
2. **输出长度控制**：当前格式化 JSON 含缩进换行约 95–115 tokens，若在 Prompt 要求「单行紧凑 JSON、answer≤30字」可将输出压至 55–70 tokens，端到端耗时可再降 ~30–35%。
3. **多项目复用安全**：当前已按需求监听 `0.0.0.0:8888`（公网地址 `http://117.50.160.124:8888/v1`，无鉴权）；建议在云厂商安全组中限制允许访问的来源 IP 白名单，或后续按需通过 `set API_KEY=...` 开启 Bearer Token 鉴权。
4. **Windows 服务器重装评估**：当前 KVM 虚拟机未开启嵌套虚拟化（无法用 WSL2 跑 SGLang/vLLM）；若二期机器人规模超过 20 台，建议申请原生 Ubuntu 24.04 RTX 5090 镜像或独立一台 Linux 视觉慢层卡。

---

## 6. 快层 6 引擎原生 TensorRT 11.5 编译与快慢双层单卡混部实测

### 6.1 快层 GPU 引擎构建清单（`C:\models\fast_layer\`，原生 TensorRT 11.5.0.63 + CUDA 13.1）

构建脚本：`scripts/build_trt_engines.py`；运行时：`vision_v3/inference/trt_runtime.py` + `vision_v3/inference/gpu_backends.py`；全 GPU 混部配置：`config/server.5090_full_gpu.json`。

| 分支 | 模型 | 引擎文件（Blackwell SM120） | 引擎体积 | Batch Profile | 单模块实测耗时 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Branch 1 (DetPose)** | RF-DETR Small (COCO-91) | `rf_detr_small_fp16.engine` | 117.54 MB | static `b=1` (`512×512`) | `13.72 ms` / 4 帧（`3.43 ms/f`） |
| **Branch 1 (DetPose)** | RTMW-L 133 WholeBody | `rtmw_l_133_fp16.engine` | 231.33 MB | dynamic `b=1..16` (`384×288`) | `11.01 ms` / 8 人（`1.38 ms/人`） |
| **Branch 3 (FaceReID)** | InsightFace SCRFD-10G | `scrfd_10g_fp16.engine` | 17.32 MB | static `b=1` (`640×640`) | ~`10 ms` / 4 帧（SIMD 后） |
| **Branch 3 (FaceReID)** | ArcFace W600K-R50 | `arcface_w600k_r50_fp16.engine` | 174.85 MB | dynamic `b=1..16` (`112×112`) | `3.48 ms` / 8 脸（`0.44 ms/脸`） |
| **Branch 3 (FaceReID)** | OSNet-AIN x1.0 | `osnet_ain_x1_0_fp16.engine` | 9.74 MB | dynamic `b=1..16` (`256×128`) | `1.97–3.42 ms` / 8 人 |
| **Branch 2 (Stereo)** | NVIDIA Fast-FoundationStereo | `fast_foundation_stereo_480x256_fp16.engine` | 79.22 MB | dynamic `b=1..4` (`256×480`) | `53.53 ms` / 4 对（`13.38 ms/对`） |

### 6.2 快慢双层单卡混部压测结果（`benchmarks/results/bench_colocated_5090.json`）

同卡同时运行：**6 个原生 TensorRT 11.5 快层引擎 + 常驻 16 槽 `Qwen4-35B-A3B`（Mode A，`0.0.0.0:8888`）**。
- **混部显存账本**：`Qwen4` 单独 `23,355 MiB` → 加载全部 6 个快层 TRT 引擎后 **`29,006 MiB`（快层净占 `+5,651 MiB`）** → 10 机满压峰值 **`29,063 / 32,607 MiB`（仍余 `3,544 MiB` 零 OOM）**；若慢层切 `mode_b`，单卡可留出 **> 5.0 GiB** 余量。
- **感知精度实测**：每帧稳定检出 `2.0` 人、`6` 类桌面物体（`book / cell phone / cup / dining table / laptop / potted plant`）、`ArcFace` 精准识别注册人名 `张三 / 李四`、`Fast-FoundationStereo` 实测双目 3D 距离 **`2.038 m`**（理论真值 `2.015 m`，误差 `2.3 cm`）。

| 并发机器人数 | 快层聚合 FPS（单机 FPS） | 快层 GPU 推理 P50 / P95 (ms) | 并发 Qwen4 成功率 / QPS | 并发 Qwen4 E2E P50 / P95 (ms) | Qwen4 姓名绑定率 | 混部 VRAM 峰值 / 剩余 (MiB) | GPU 利用率均值 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4 台** | **20.3**（5.1/台） | 89.2 / 149.7 | 4/4（0.84 QPS） | 1,427 / 1,632 | **100.0%** | 29,036 / **3,571** | 55.1% |
| **8 台** | **24.0**（3.0/台） | 157.8 / 262.4 | 8/8（1.00 QPS） | 2,057 / 2,325 | **100.0%** | 29,054 / **3,553** | 55.0% |
| **10 台** | **26.1**（2.6/台） | 186.7 / 362.7 | 10/10（1.09 QPS） | 1,647 / 2,356 | **100.0%** | 29,063 / **3,544** | 62.1% |

### 6.3 下一轮快层吞吐提升方向（从 26 FPS 冲刺 100–150+ FPS）
1. **已识别人物跳过逐帧 FaceReID**：当前每帧 100% 跑 `SCRFD+ArcFace+OSNet`，若对已锁定身份的 Track 改为每 5–10 帧复核（新入画/未知人即时跑），可削减 80% FaceReID 开销。
2. **强类型 FP16 ONNX 编译 TensorRT 11**：TensorRT 11 移除了旧版弱类型 `BuilderFlag.FP16`，当前 6 个引擎实际以 TF32/FP32 权重编译（总占 `+5.65 GiB`）；先将 ONNX 转为强类型 FP16 再编译，预计可将快层显存再降 ~45%（至 `~3.0 GiB`）、推理提速 1.6–2.0×。
3. **重导出动态 Batch `RF-DETR` 与 `SCRFD`**：将上游静态 `batch=1` 改为动态 `batch=1..16`，消除逐帧分块串行调用开销。

