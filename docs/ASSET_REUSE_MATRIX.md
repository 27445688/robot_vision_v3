# 多项目优点融合与 v2 资产复用矩阵

V3 从零搭建，复用或借鉴了以下 3 个来源。项目约定不引入 AGPL-3.0 的代码或权重。

> ⚠️ 默认使用的 SCRFD 和 ArcFace 官方权重**仅限非商用**，商用前需要取得授权或更换权重，见[架构文档第 2 节](ARCHITECTURE_V3.md#2-模型与部署)。

| 来源项目 | 复用 / 借鉴的具体资产 | 在 V3 中的落盘位置 | 升级 / 改造点 |
| :--- | :--- | :--- | :--- |
| **本项目 v2 (`standalone_vision` `v2-rebuild`)** | 增量人脸特征缓存 + 识别权重签名自动失效 + 暂存区原子注册 + 墓碑删除 + WAL 状态库 | [vision_v3/gallery/library.py](../vision_v3/gallery/library.py)<br>[vision_v3/gallery/operation_store.py](../vision_v3/gallery/operation_store.py)<br>[vision_v3/gallery/manager.py](../vision_v3/gallery/manager.py) | 按 `tenant_id` 分目录存放和检索，内存矩阵点积比对，与单机主循环解耦。访问权限没有按租户隔离：持有全局令牌即可访问所有租户。 |
| **本项目 v2** | 1 对 1 歧义拒绝人脸/人体融合 + 背身身份保持 + 同帧姓名唯一性 | [vision_v3/perception/fusion.py](../vision_v3/perception/fusion.py) | 叠加 **OSNet 全身外观 ReID 向量库**，用于遮挡或离开重入后找回身份。人脸证据始终优先：看得清的脸否定某个姓名后，外观不能再把它加回来。 |
| **本项目 v2** | 编号框 Set-of-Mark (`[P1]`) + 本地姓名绑定（名字不出可信边界） | [vision_v3/semantic/marks.py](../vision_v3/semantic/marks.py) | 优先标注距离近的人（双目为深度，单目为估计值），一次全图请求同时带上 ASR 上下文。 |
| **本项目 v2** | `visualllm v2` 1100 字节 `facts` 校验与自动裁剪 + `vision.people` / `face` / `gesture` 报文 | [vision_v3/compat/v2_adapter.py](../vision_v3/compat/v2_adapter.py) | 放在最外层做薄适配，让现有大脑（AnnieHarbor）和嵌入式可以继续使用 v2 报文。 |
| **Freefall**（MIT，仅借鉴模式，净室重写） | 6 段单调时钟延迟观测 + JSONL 落盘与分位统计 | [vision_v3/core/clock.py](../vision_v3/core/clock.py) | 改为多机器人并发的 6 段耗时（含 `batch_queue_ms` 与 `fast_infer_ms`）。其中 `capture_age_ms` 是跨机器时钟差，不是单调时钟。 |
| **Freefall**（净室重写） | 采集时钟对齐的异步条件唤醒 `FrameRing`（`shows_after` / `wait_after`） | [vision_v3/core/frame_ring.py](../vision_v3/core/frame_ring.py) | 增加 `require_head_still`（只取舵机静止的画面）。语音链路会等待新画面，但目前没有启用静止门控。 |
| **Freefall**（净室重写） | 有界决策器 `Decider`（`predicate / choice / score`）与零重型 SDK 薄客户端 | [vision_v3/semantic/decider.py](../vision_v3/semantic/decider.py)<br>[vision_v3/semantic/vlm_client.py](../vision_v3/semantic/vlm_client.py) | 实现 `addressed_to_robot`（是否对机器人说话）、`visual_relevance`、`deictic_target`。目前是关键词加规则打分，输出的不是校准概率。OpenAI 兼容客户端可接 llama.cpp / SGLang / vLLM，云端兜底只在 `config/server.json` 中开启。 |
| **RelateAnything**（AGPL-3.0，**严禁复制代码**，仅吸收 3 条 GPU 工程原则） | 独立 Worker 线程并行提交 GPU 分支 + TensorRT 静态分桶 + Raw Scores 与 Host 阈值解耦 | [vision_v3/inference/batcher.py](../vision_v3/inference/batcher.py)<br>[vision_v3/inference/pool.py](../vision_v3/inference/pool.py)<br>[vision_v3/config.py](../vision_v3/config.py) | `DetPose` / `StereoDepth` / `FaceReID` 各有独立的合批线程；引擎改用动态批大小，分桶只决定最大合批数。业务阈值进入 `LiveCalibrationStore`，支持 API 热更新（重启后恢复为文件内容）。 |
