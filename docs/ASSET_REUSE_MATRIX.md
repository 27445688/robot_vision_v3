# 多项目优点融合与 v2 资产复用矩阵

本 V3 架构从零干净搭建，**严格遵守商业化协议合规边界（零引入 AGPL-3.0 代码或权重）**，系统性地融合了 3 个来源的核心优势：

| 来源项目 | 复用 / 借鉴的具体资产 | 在 V3 中的落盘位置 | 升级 / 改造点 |
| :--- | :--- | :--- | :--- |
| **本项目 v2 (`standalone_vision` `v2-rebuild`)** | 增量人脸特征缓存 + 识别权重签名自动失效 + 暂存区原子注册 + 墓碑删除 + WAL 状态库 | [vision_v3/gallery/library.py](../vision_v3/gallery/library.py)<br>[vision_v3/gallery/operation_store.py](../vision_v3/gallery/operation_store.py)<br>[vision_v3/gallery/manager.py](../vision_v3/gallery/manager.py) | 升级为云端 **多租户隔离（`tenant_id`）**，线程安全内存矩阵点积检索（<0.1ms），彻底剥离单机主循环耦合。 |
| **本项目 v2** | 1 对 1 歧义拒绝人脸/人体融合 + 背身身份保持 + 同帧姓名唯一性 | [vision_v3/perception/fusion.py](../vision_v3/perception/fusion.py) | 叠加 **OSNet 全身外观 ReID 向量库**，解决人群遮挡交叉或离画重入后的跨段身份找回。 |
| **本项目 v2** | 编号框 Set-of-Mark (`[P1]`) + 本地姓名绑定（名字不出可信边界） | [vision_v3/semantic/marks.py](../vision_v3/semantic/marks.py) | 优先按 **3D 真实距离 $Z$** 筛选近场人物，支持在单次全图请求中与 ASR 上下文协同。 |
| **本项目 v2** | `visualllm v2` 1100 字节 `facts` 校验与自动裁剪 + `vision.people` / `face` / `gesture` 报文 | [vision_v3/compat/v2_adapter.py](../vision_v3/compat/v2_adapter.py) | 下沉为最外层薄适配层，确保 V3 上线首日无缝兼容现有大脑（AnnieHarbor）和嵌入式。 |
| **Freefall**（MIT，仅借鉴模式，净室重写） | 6 段单调时钟延迟观测 + JSONL 落盘与分位统计 | [vision_v3/core/clock.py](../vision_v3/core/clock.py) | 适配云端多机器人并发的 6 段耗时（含 `batch_queue_ms` 与 `fast_infer_ms`）。 |
| **Freefall**（净室重写） | 采集时钟对齐的异步条件唤醒 `FrameRing`（`shows_after` / `wait_after`） | [vision_v3/core/frame_ring.py](../vision_v3/core/frame_ring.py) | 加入 `require_head_still`（舵机停止转动门控），杜绝网络旧帧或转头模糊帧污染语义判断。 |
| **Freefall**（净室重写） | 有界决策器 `Decider`（`predicate / choice / score`）与零重型 SDK 薄客户端 | [vision_v3/semantic/decider.py](../vision_v3/semantic/decider.py)<br>[vision_v3/semantic/vlm_client.py](../vision_v3/semantic/vlm_client.py) | 落地 `addressed_to_robot`（是否对机器人说话）、`visual_relevance`、`deictic_target` 毫秒级多模态判定，配合极简 OpenAI 兼容薄客户端直连 SGLang/vLLM 并自动降级 DashScope。 |
| **RelateAnything**（AGPL-3.0，**严禁复制代码**，仅吸收 3 条 GPU 工程原则） | 独立 Worker 线程并行提交 GPU 分支 + TensorRT 静态分桶 + Raw Scores 与 Host 阈值解耦 | [vision_v3/inference/batcher.py](../vision_v3/inference/batcher.py)<br>[vision_v3/inference/pool.py](../vision_v3/inference/pool.py)<br>[vision_v3/config.py](../vision_v3/config.py) | 为 `DetPose` / `StereoDepth` / `FaceReID` 分别配独立微批线程与静态分桶 `[1,4,8,16]`；业务阈值全部进 `LiveCalibrationStore` 支持 API 热更新。 |
