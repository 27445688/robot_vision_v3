# V3 通信协议

报文模型以 [vision_v3/contracts/messages.py](../vision_v3/contracts/messages.py) 为准。`python3 -m vision_v3 export-schema` 或 `GET /api/v3/schemas` 可以导出画面元数据、遥测、ASR、指令、注视目标、视觉反馈六种业务报文的 JSON Schema，供联调方做契约校验；WebSocket 外层信封不在其中，以本文为准。

服务端会**忽略不认识的字段**，字段名写错不会报错，联调时请先用 Schema 校验。

## 1. 通道

| 通道 | 地址 | 用途 |
| :--- | :--- | :--- |
| 机器人 WebSocket | `/ws/v3/robot/{robot_id}` | 上传画面和遥测，接收注视目标 |
| 大脑 WebSocket | `/ws/v3/brain/{robot_id}` | 发送语音文本和指令，接收视觉反馈 |
| HTTP | `/api/v3/*` | 调试、管理，或不便使用长连接的场景 |

默认端口 8780。Python 端可直接使用 `edge_sender`（机器人）和 `brain_sdk`（大脑），两者都带断线重连和心跳。

**鉴权**：服务端设置环境变量 `VISION_V3_API_TOKEN` 后生效，未设置则全部放行。

- 携带方式：`Authorization: Bearer <token>` 或 `X-API-Key: <token>`；WebSocket 还可以用 `?token=<token>`。
- 失败表现：HTTP 返回 401；WebSocket 在握手阶段被拒绝，客户端看到的是 HTTP 403。
- `GET /health` 始终不需要令牌。

## 2. 公共约定

- **偏航 `yaw_deg` / `azimuth_deg`**：0° 为机器人正前方，**左正右负**，范围 ±180°。
- **俯仰 `pitch_deg` / `elevation_deg`**：0° 为水平，**上正下负**，范围 ±90°。
- **距离 `distance_m`**：沿相机光轴的深度，单位米。`depth_source` 说明来源：`stereo` 是双目深度，`mono_prior` 是单目按人体尺寸估计，`none` 表示没有距离。
- **时间戳**：Unix 毫秒。机器人的 `device_ts_ms` 与大脑的 `ts_ms` 会直接比较，**三端必须对时（如 NTP）**。
- **`liveness_ok`**：`false` 表示判定为照片或屏幕。`true` 不等于检测通过，单目模式下始终为 `true`。

## 3. 机器人通道

### 上行

**画面**使用二进制消息，整条不超过 16 MiB：

```
[4 字节大端无符号整数：header 长度][header：UTF-8 JSON，不超过 64 KiB][JPEG 字节]
```

```json
{
  "type": "frame",
  "meta": {
    "robot_id": "robot_a",
    "frame_id": 1042,
    "device_ts_ms": 1792000000737,
    "layout": "mono",
    "width": 1280,
    "height": 720,
    "neck_yaw_deg": 10.0,
    "neck_pitch_deg": -2.0,
    "head_moving": false
  },
  "telemetry": {
    "robot_id": "robot_a",
    "device_ts_ms": 1792000000737,
    "neck_yaw_deg": 10.0,
    "neck_pitch_deg": -2.0,
    "doa_deg": 18.5,
    "doa_confidence": 0.91,
    "vad_active": true
  }
}
```

- `layout` 为 `mono`（默认）或 `sxs`。双目时，`width` 是左右拼接后的总宽度，必须为偶数。
- `telemetry` 可选，也可以单独高频发送（见下表）。
- 服务端只保留最新一帧：上一帧还在处理时，新帧会替换等待中的旧帧。

其余消息使用 JSON 文本，内容放在 `payload` 里：

| `type` | 内容 | 回复 |
| :--- | :--- | :--- |
| `telemetry` | 舵机角、声源方向、语音活动；外层加 `"ack": true` 可要求确认 | `telemetry_ack`（仅在要求时） |
| `frame` | Base64 备用方式：`meta`、`image_jpeg_b64`、可选 `telemetry`，不使用 `payload` | `gaze_target` |
| `asr` / `directive` | 与大脑通道相同 | 与大脑通道相同 |
| `ping` | 可带 `ts_ms` | `pong`，带 `server_ts_ms` |

### 下行

| `type` | 时机 | 主要字段 |
| :--- | :--- | :--- |
| `gaze_target` | 每处理完一帧 | `gaze_target`、`compat_v2`、`clock`、`dropped_frames`（累计丢帧） |
| `gaze_target`，带 `"source": "directive"` | 大脑或 HTTP 下达注视指令后立即推送 | `gaze_target` |
| `vision_feedback` | 每次分析完成 | `source`、`feedback`、`compat_v2` |
| `error` | 单条消息处理失败，连接保持 | `code`、`detail` |

## 4. 大脑通道

连接后会先收到一条 `session_state`。地址参数 `gaze_summary_hz` 控制摘要频率：默认 2，最大 30，0 表示只在变化时推送。

### 上行

**语音文本**

```json
{
  "type": "asr",
  "payload": {
    "utterance_id": "utt_20261216_001",
    "text": "你觉得我手里这个新杯子好看吗？",
    "is_final": true,
    "ts_ms": 1792000000777,
    "speaker_name": "张三",
    "speaker_confidence": 0.88
  }
}
```

- **完整句（`is_final: true`）一定会处理**；重复发送同一 `utterance_id` 的完整句会被忽略。
- **中间结果（`is_final: false`）可选**：含“看、这个、手里”等视觉关键词时，每句话最多提前分析一次，用来缩短等待。
- 因此同一 `utterance_id` 最多收到两条 `vision_feedback`，**以后到的为准**。完整句被受理后，不会再发出中间结果的回答。
- 没有产生回答的消息会收到 `{"type": "asr_ack", "triggered": false}`。

**指令**

```json
{
  "type": "directive",
  "payload": {
    "request_id": "req_42",
    "action": "look_at",
    "target_name": "张三",
    "ttl_ms": 5000,
    "ts_ms": 1792000001000
  }
}
```

| `action` | 作用 |
| :--- | :--- |
| `look_at` | 看向 `target_person_id` 或 `target_name`，从 `ts_ms` 起 `ttl_ms` 后过期（默认 8000） |
| `ask_vision` | 就当前画面提问，问题放在 `question` |
| `release_gaze` / `cancel_directive` | 取消当前的注视指令 |

每条指令都会回复 `directive_result`，`ask_vision` 的分析结果就在其中的 `result.feedback`，不会再单独推送给发起方。

另外支持 `get_state`（回复 `session_state`）和 `ping`。

### 下行

| `type` | 时机 |
| :--- | :--- |
| `vision_feedback` | 每次分析完成，无论由画面、语音还是对方的指令触发 |
| `gaze_summary` | 注视目标、状态、人数或事件变化时立即推送，其余按 `gaze_summary_hz` 推送；内容是注视目标加每个人的简要状态 |
| `session_state` / `directive_result` / `asr_ack` / `pong` / `error` | 对应请求的回复 |

## 5. 输出报文

### 注视目标 `gaze_target`

```json
{
  "type": "vision.gaze_target",
  "schema_version": 3,
  "robot_id": "robot_a",
  "frame_id": 1042,
  "ts_ms": 1792000000737,
  "expires_at_ms": 1792000001237,
  "mode": "speaker",
  "state": "tracking",
  "target_person_id": "person_1",
  "target_name": "张三",
  "target_yaw_deg": 16.54,
  "target_pitch_deg": -5.26,
  "distance_m": 1.253,
  "confidence": 0.94,
  "reason": "active_speaker_doa_lip_locked",
  "request_id": null
}
```

- `mode`：`directive`、`speaker`、`wave`、`glance`、`ambient`、`idle`，含义见[架构文档第 5 节](ARCHITECTURE_V3.md#5-多人注意力attentionenginepy)。
- `state`：`tracking` 正常跟踪；`waiting` 指令的目标不在画面里；`idle` 没有目标，由机器人自行播放待机动作。
- 超过 `expires_at_ms` 还没收到新的 `gaze_target` 时，机器人应停止跟随。

### 视觉反馈 `vision_feedback`

WebSocket 外层信封为 `{"type": "vision_feedback", "robot_id", "source", "feedback", "compat_v2"}`，其中 `feedback` 是：

```json
{
  "type": "vision.feedback",
  "schema_version": 3,
  "robot_id": "robot_a",
  "frame_id": 1042,
  "device_ts_ms": 1792000000737,
  "generated_ts_ms": 1792000001420,
  "trigger": "asr",
  "utterance_id": "utt_20261216_001",
  "request_id": null,
  "active_speaker": {
    "person_id": "person_1",
    "name": "张三",
    "identity_state": "identified",
    "distance_m": 1.253,
    "depth_source": "mono_prior",
    "azimuth_deg": 16.54,
    "elevation_deg": -5.26,
    "facing_robot": true,
    "lip_speaking": true,
    "is_waving": false,
    "liveness_ok": true,
    "expression_hint": null,
    "gestures": [],
    "held_objects": ["cup"],
    "is_gaze_target": true
  },
  "addressed_to_robot": {"name": "addressed_to_robot", "kind": "predicate", "probability": 0.99},
  "deictic_target": {"name": "deictic_target", "kind": "choice", "choice": "person_1:cup", "probability": 0.5},
  "semantic_answer": "（张三）正面向机器人微笑，手里拿着一个浅蓝色陶瓷杯。",
  "scene_summary": "桌面近处有一位互动者，桌面上放着水杯。",
  "emotion": "happy",
  "person_emotions": {"person_1": "happy"},
  "people": [],
  "events": ["object_presented:person_1:cup"],
  "timings_ms": {"semantic_total_ms": 519.2, "vlm_ms": 518.4}
}
```

- `trigger`：`asr`、`directive`、`scene_change`、`heartbeat`。
- `people` 与 `active_speaker` 结构相同，列出画面中的所有人，示例中从略。
- `addressed_to_robot` 和 `deictic_target` 的 `probability` 是规则打分，不是校准过的概率。
- 语句与画面无关时不调用大模型：`semantic_answer` 为空，`scene_summary` 是“画面中有1人：张三约1.3米。”这类感知摘要。大模型不可用时，两个字段都是感知摘要。这两种情况下 `emotion` 都是 `null`。

### 事件 `events`

格式为 `类型:人物编号[:细节]`：

| 事件 | 含义 |
| :--- | :--- |
| `person_entered` / `person_left` | 进入 / 离开 |
| `speaker_changed` | 说话人变为此人 |
| `person_waving` / `hand_raised` | 正在挥手 / 正举着手 |
| `object_presented:…:cup` | 手里拿着某物 |
| `expression_changed:…:smile` | 表情变化：`smile`、`brow_shift`、`eyes_closed` |

`gaze_summary` 里的 `events` 描述**当前这一帧**，挥手、举手、拿着东西会在持续期间一直出现，不要当成重复发生。`vision_feedback` 里排在最前面的是引发这次分析的事件，可能发生在几帧之前。

## 6. 错误

| `code` | 原因 |
| :--- | :--- |
| `invalid_binary_frame`、`invalid_frame`、`invalid_telemetry`、`invalid_asr`、`invalid_directive`、`invalid_json` | 格式或字段不合法，包括 `robot_id` 与连接地址不一致 |
| `unknown_message_type`、`unsupported_binary` | 该通道不支持这种消息 |
| `too_many_inflight_requests` | 单个连接同时处理的语音和指令超过 16 条 |
| `frame_process_error`、`asr_error`、`directive_error` | 服务端处理失败 |

会话数达到 `max_concurrent_robots`（默认 32）且没有可回收的空闲会话时，新的 WebSocket 握手同样被拒绝（HTTP 403），HTTP 接口返回 500。

## 7. HTTP 接口

| 方法与路径 | 作用 |
| :--- | :--- |
| `GET /health` | 存活探测，不需要令牌 |
| `GET /api/v3/health/vlm` | 检查大模型服务 |
| `GET /api/v3/metrics` | 运行指标，`?format=prometheus` 输出 Prometheus 格式 |
| `GET /api/v3/schemas` | 导出 JSON Schema |
| `GET /api/v3/sessions`、`/api/v3/sessions/{robot_id}` | 会话状态 |
| `POST /api/v3/embedded/frame`、`/api/v3/embedded/telemetry` | 上传画面（Base64）、遥测 |
| `POST /api/v3/brain/asr`、`/api/v3/brain/directive` | 语音文本、指令，结果在响应中返回 |
| `GET` / `PATCH /api/v3/calibration` | 查看、热更新阈值 |
| `GET /api/v3/gallery/{tenant_id}/people` | 列出已注册的人 |
| `POST /api/v3/gallery/register`、`/api/v3/gallery/delete` | 注册、删除人脸 |

## 8. 从 v2 迁移

`compat_v2.enabled=true`（默认）时，V3 会同步输出 v2 报文，机器人和大脑可以各自安排迁移时间：

- 每帧的 `gaze_target` 消息在 `compat_v2` 中附带 `vision_people`（`vision.people`）、`legacy_face` 和 `legacy_gesture`（`vision.perception`）。
- 每条 `vision_feedback` 在 `compat_v2` 中附带 `visualllm_v2`，其中 `facts` 会裁剪到 1100 字节以内。
