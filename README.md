# Robot Vision V3 — 桌面固定式双目社交陪伴机器人云端视觉架构

从 0 构建的新一代机器人纯视觉服务端（部署于云端 RTX 4090 级 GPU 集群），专为 **桌面固定式社交陪伴机器人（0.3m–3.5m 近场交互）+ 全局快门双目相机 + 多机器人高并发 + 三端解耦（嵌入式 / 大脑 / 视觉）** 设计。

## 为什么推翻 v2 重构 V3？

| 维度 | v2 (`standalone_vision`) | V3 (`robot_vision_v3`) |
| :--- | :--- | :--- |
| **部署与并发** | 一台机器人独占一个进程、各占一份显存 | **无状态共享 GPU 动态微批池** + **轻量有状态多机器人 Session**，单卡 4090 支持多机并发 |
| **模型数量与收敛** | 7 个碎片模型横跨 5 套框架，CPU/GPU 割裂 | 收敛为 **3 个全 GPU 快核 + 1 个统一语义 VLM**（零 MediaPipe / 零 EmotiEff / 零 1+N 裁图） |
| **空间维度** | 纯 2D 像素框（靠面积猜距离、无活体、易 2D 误触） | **全局快门 Side-by-Side 双目 3D**：厘米级距离 $Z$、本体坐标系角度、3D 平面防伪活体、3D 手物真实接触 |
| **多人注意力** | 默认看最大 2D 脸，无视谁在说话 | **DOA 声源 + 舵机角 + 68 点视觉唇动 + 正脸朝向 + 3D 距离 + ASR** 联合仲裁的 **5 态防抖社交状态机** |
| **视觉语义分析** | 每秒无脑调 MiniCPM-V 1+N 次裁图轮询 | **ASR 驱动 + 3D 显著事件触发**，单图 Set-of-Mark + 有界 `Decider`，一次请求由统一 `Qwen3-VL (FP8)` 输出 |
| **三端协同与迁移** | 协议分散，三端互相牵制 | 极简 **“2 进 2 出” Pydantic 契约** + 内置 **v2 兼容适配器（`visualllm v2` / `vision.people`）**，视觉侧可独立先上线 |

## 架构总览

```mermaid
flowchart TB
    subgraph Edge["嵌入式端（多台桌面机器人）"]
        CAM["全局快门双目 SxS 并排流 + 舵机角 + DOA 声源"]
    end
    subgraph Brain["大脑后端（AnnieHarbor）"]
        ASR["ASR 文本流 / 声纹 / 定向指令"]
    end
    subgraph Cloud["Robot Vision V3 云端（RTX 4090 并发架构）"]
        GW["gateway/http_api.py<br/>FastAPI 网关 + 2 进 2 出契约"]
        MGR["session/manager.py<br/>有状态多机器人轻量 Session + FrameRing + 6段时钟"]
        subgraph FastPool["inference/pool.py（独立 Worker 线程 + TRT 静态分桶）"]
            B1["Branch 1: RF-DETR/YOLO26 + RTMW 133点"]
            B2["Branch 2: Fast-FoundationStereo（与 Branch 1 并行）"]
            B3["Branch 3: InsightFace (SCRFD+ArcFace) + OSNet ReID"]
        end
        ATT["attention/engine.py<br/>5 态多人社交注意力（DOA+唇动+3D+ASR）"]
        SEM["semantic/service.py<br/>有界 Decider + Set-of-Mark + 统一 Qwen3-VL (FP8)"]
        GAL["gallery/manager.py<br/>多租户增量人脸库（权重签名失效 + 墓碑 + WAL）"]
        COMPAT["compat/v2_adapter.py<br/>visualllm v2 / vision.people 过渡兼容"]
    end

    CAM --> GW
    ASR --> GW
    GW --> MGR
    MGR <--> FastPool
    MGR --> ATT
    MGR <--> GAL
    MGR --> SEM
    MGR --> COMPAT
    ATT -- "OUT 1: vision.gaze_target (yaw/pitch/z)" --> Edge
    SEM -- "OUT 2: vision.feedback (含 utterance_id)" --> Brain
```

## 快速验证（零 GPU、100% 离线可运行）

```bash
cd /Users/zhangyouzhi/Documents/zhijingweilai/jiqiren_room/robot_vision_v3

# 1. 运行全量离线单元测试与端到端回归
python3 -m pytest -q

# 2. 校验三份配置文件（严格模式，写错字段即报错）
python3 -m vision_v3 check-config

# 3. 导出三端 JSON Schema（供嵌入式与大脑后端做 CI 契约对齐）
python3 -m vision_v3 export-schema

# 4. 运行 16 台机器人并发 + 6 段单调时钟压测基准
python3 -m vision_v3 bench --robots 16 --frames 12
```

## 文档导航

- [架构设计详解与 4090 显存/并发账本](docs/ARCHITECTURE_V3.md)
- [三端 2 进 2 出通信协议与 v2 渐进迁移指南](docs/PROTOCOL_V3.md)
- [多项目优点融合与 v2 资产复用清单](docs/ASSET_REUSE_MATRIX.md)
