# V3 三端通信协议与渐进迁移说明（2 进 2 出极简契约）

所有协议模型的单一真相源位于 [vision_v3/contracts/messages.py](../vision_v3/contracts/messages.py)，可通过 `python3 -m vision_v3 export-schema` 或 `GET /api/v3/schemas` 导出标准 JSON Schema 供嵌入式与大脑后端做 CI 契约校验。

## 1. 统一物理坐标系约定（机器人本体坐标系）

- **偏航角 `yaw_deg` / `azimuth_deg`**：`0°` = 机器人正前方，**正值 = 机器人左侧**，**负值 = 机器人右侧**（范围 `[-180, 180]`）。
- **俯仰角 `pitch_deg` / `elevation_deg`**：`0°` = 水平，**正值 = 向上**，**负值 = 向下**（范围 `[-90, 90]`）。
- **距离 `distance_m`**：以相机光心为原点的真实米制深度 $Z$（单位：米）。
- **时间戳 `device_ts_ms`**：嵌入式采集侧 Unix 毫秒时钟，用于帧、DOA、舵机角与 ASR 的跨端时间对齐。

## 2. 两路输入（IN）

### IN 1：嵌入式 → 视觉云端
1. **双目并排帧**（`POST /api/v3/embedded/frame` 或后续 LiveKit/QUIC 通道）：携带 `StereoFrameMeta`（`robot_id`, `frame_id`, `device_ts_ms`, `layout="sxs"`, `neck_yaw_deg`, `neck_pitch_deg`, `head_moving`）与硬件同步的并排 JPEG/视频帧。
2. **高频传感器状态**（`POST /api/v3/embedded/telemetry`）：
```json
{
  "type": "embedded.telemetry",
  "robot_id": "robot_a",
  "device_ts_ms": 1792000000100,
  "neck_yaw_deg": 10.0,
  "neck_pitch_deg": -2.0,
  "head_moving": false,
  "doa_deg": 18.5,
  "doa_confidence": 0.91,
  "vad_active": true
}
```

### IN 2：大脑后端（AnnieHarbor）→ 视觉云端
1. **ASR 语音事件**（`POST /api/v3/brain/asr`）：
```json
{
  "type": "asr.event",
  "robot_id": "robot_a",
  "utterance_id": "utt_20261216_001",
  "text": "你觉得我手里这个新杯子好看吗？",
  "is_final": true,
  "ts_ms": 1792000000250,
  "speaker_name": "张三",
  "speaker_confidence": 0.88
}
```
2. **显式意图指令**（`POST /api/v3/brain/directive`）：支持 `look_at` / `release_gaze` / `ask_vision` / `cancel_directive`。

## 3. 两路输出（OUT）

### OUT 1：视觉云端 → 嵌入式（15–30Hz 极简控制态）
```json
{
  "type": "vision.gaze_target",
  "schema_version": 3,
  "robot_id": "robot_a",
  "frame_id": 1042,
  "ts_ms": 1792000000100,
  "expires_at_ms": 1792000000600,
  "mode": "speaker",
  "state": "tracking",
  "target_person_id": "person_1",
  "target_name": "张三",
  "target_yaw_deg": 16.4,
  "target_pitch_deg": 3.2,
  "distance_m": 0.95,
  "confidence": 0.89,
  "reason": "active_speaker_doa_lip_locked"
}
```

### OUT 2：视觉云端 → 大脑后端（事件驱动 + ASR 精准响应）
```json
{
  "type": "vision.feedback",
  "schema_version": 3,
  "robot_id": "robot_a",
  "frame_id": 1042,
  "device_ts_ms": 1792000000100,
  "generated_ts_ms": 1792000000380,
  "trigger": "asr",
  "utterance_id": "utt_20261216_001",
  "active_speaker": {
    "person_id": "person_1",
    "name": "张三",
    "identity_state": "identified",
    "distance_m": 0.95,
    "azimuth_deg": 16.4,
    "facing_robot": true,
    "lip_speaking": true,
    "liveness_ok": true,
    "held_objects": ["cup"],
    "is_gaze_target": true
  },
  "addressed_to_robot": {"name": "addressed_to_robot", "kind": "predicate", "probability": 0.96},
  "deictic_target": {"name": "deictic_target", "kind": "choice", "choice": "person_1:cup", "probability": 0.81},
  "semantic_answer": "（张三）正面向机器人微笑，手里拿着一个浅蓝色陶瓷杯。",
  "emotion": "happy",
  "person_emotions": {"person_1": "happy", "person_2": "neutral"},
  "events": ["speaker_changed:person_1"]
}
```

## 4. 渐进兼容策略（`compat/v2_adapter.py`）

开启 `config/server.json` 中 `compat_v2.enabled=true` 后，视觉端会同步投影出 v2 的 `vision.people`、`vision.perception (face/gesture)` 及严格满足 1100 字节预算校验的 `visualllm` v2 报文，使嵌入式和大脑后端可按各自排期平滑迁移，互不阻塞。
