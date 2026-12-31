# V3 通信协议

报文模型以 [vision_v3/contracts/messages.py](../vision_v3/contracts/messages.py) 为准。`python3 -m vision_v3 export-schema` 或 `GET /api/v3/schemas` 可以导出画面元数据、遥测、ASR、指令、注视目标、视觉反馈六种业务报文的 JSON Schema，供联调方做契约校验；WebSocket 外层信封不在其中，以本文为准。

服务端会**忽略不认识的字段**，字段名写错不会报错，联调时请先用 Schema 校验。

## 1. 通道

| 通道 | 地址 | 用途 |
| :--- | :--- | :--- |
| 机器人 WebSocket | `/ws/v3/robot/{robot_id}` | 接收人物和人脸坐标；画面不走 LiveKit 时，也在这里上传 |
| 大脑 WebSocket | `/ws/v3/brain/{robot_id}` | 发送语音文本和指令，接收画面描述、情绪、人物和人脸坐标 |
| HTTP | `/api/v3/*` | 调试、管理，或不便使用长连接的场景 |

默认端口 8780。V3 开启加密后，地址改用 `wss://` 和 `https://`，见 [README](../README.md#大脑在另一台机器走公网连-v3)。Python 端可直接使用 `edge_sender`（机器人）和 `brain_sdk`（大脑），两者都带断线重连和心跳。

**鉴权**：服务端设置环境变量 `VISION_V3_API_TOKEN` 后生效，未设置则全部放行。

- 携带方式：`Authorization: Bearer <token>` 或 `X-API-Key: <token>`；WebSocket 还可以用 `?token=<token>`。
- 失败表现：HTTP 返回 401；WebSocket 在握手阶段被拒绝，客户端看到的是 HTTP 403。
- `GET /health` 始终不需要令牌。

**消息发不出去**：对方 2 秒内收不走一条消息时，V3 断开这条 WebSocket。重新连接即可，状态以重连后的消息为准。

**名字没有登记**：机器人登记表里有机器人用 LiveKit 时，只接受表里的 `robot_id`。其他名字的 WebSocket 握手和 HTTP 请求都返回 404，通常是名字写错了。

## 2. 公共约定

- **坐标**：画面里的像素，左上角为原点，格式为 `{"x1", "y1", "x2", "y2"}`。对应的画面尺寸在同一条消息的 `frame_width` / `frame_height` 里，请按它换算，不要写死；双目时指左目画面。坐标只出现在 `gaze_target` 里，大脑和机器人收到的一样。V3 不输出转头角度。
- **上传的角度**：`neck_yaw_deg`、`doa_deg` 以机器人正前方为 0°，**左正右负**；`neck_pitch_deg` **上正下负**。
- **距离 `distance_m`**：沿相机光轴的深度，单位米。`depth_source` 说明来源：`stereo` 是双目深度，`mono_prior` 是单目按人体尺寸估计，`none` 表示没有距离。单目最大为 6，表示 6 米或更远。
- **时间**：语音、指令和遥测都按到达 V3 的时刻计时，**各端时钟不需要同步**。请求里的 `ts_ms` 可以省略。
- **`liveness_ok`**：`false` 表示判定为照片或屏幕。`true` 不等于检测通过，单目模式下始终为 `true`。

## 3. 机器人通道

画面走 LiveKit 时，机器人不必连接 V3，见[嵌入式接入](EMBEDDED_LIVEKIT.md)。需要直接从 V3 接收坐标时才连这个通道，不用上传任何东西。

坐标默认发送，关掉的方法见 [README](../README.md#坐标)。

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
| `gaze_target` | 每处理完一帧，无论画面从哪里来 | `gaze_target`、`compat_v2`；画面由本连接上传时另有 `clock`、`dropped_frames`（累计丢帧） |
| `gaze_target`，带 `"source": "directive"` | 大脑或 HTTP 指定跟踪对象后立即推送 | `gaze_target` |
| `vision_feedback` | 每次分析完成 | `source`、`feedback`、`compat_v2` |
| `error` | 单条消息处理失败，连接保持 | `code`、`detail` |

## 4. 大脑通道

连接后会先收到一条 `session_state`，之后主要是两种消息：

- **`gaze_target`**：每处理一帧一条，是这一帧的**状态**：谁在、在哪、正在跟踪谁。漏掉几条没有关系，下一条是完整的。用不着每帧都要时，在地址后面加 `?gaze_hz=4`，这条连接每秒最多收到 4 条，总是最新的。
- **`vision_feedback`**：每看一次图一条，说明**发生了什么**：回答、描述、情绪和事件。每条都要处理。

### 上行

**语音文本**

```json
{
  "type": "asr",
  "payload": {
    "utterance_id": "utt_20261216_001",
    "text": "你觉得我手里这个新杯子好看吗？",
    "is_final": true,
    "speech_started_ago_ms": 2900,
    "speech_ended_ago_ms": 210,
    "speaker_name": "张三",
    "speaker_confidence": 0.88
  }
}
```

- **每个完整句看一次图**，结果是一条带同样 `utterance_id` 的 `vision_feedback`。中间结果（`is_final: false`）可以不发，发了也不会触发看图。
- **想早一点拿到结果**，可以在用户刚停下、还不确定说没说完时就当成完整句发一次；等确定了，句子变长就换一个 `utterance_id` 再发。3 秒内、开头相同的两句按一句算，前面那半句不会当成“上一句”告诉模型。
- `speech_started_ago_ms` / `speech_ended_ago_ms`：发送这一刻，距离识别器报告“开始说话”“说完”过去了多少毫秒。V3 据此选用户说话时的画面。没有就不填，V3 会用最近 2 秒的画面。
- `speaker_name`：声纹认出的姓名，可选，用来判断画面里谁在说话。
- **不会有结果时**回复 `{"type": "asr_ack", "utterance_id": "…", "triggered": false}`：被更新的提问取代、重复发送、不足 2 个字（标点不算，例如“嗯。”），或者是中间结果。

**指令**

```json
{
  "type": "directive",
  "payload": {
    "request_id": "req_42",
    "action": "look_at",
    "target_name": "张三",
    "ttl_ms": 5000
  }
}
```

| `action` | 作用 |
| :--- | :--- |
| `look_at` | 改为跟踪 `target_person_id` 或 `target_name`，`ttl_ms` 后过期（默认 8000）。坐标关闭时，只影响 V3 把谁当作对话对象 |
| `ask_vision` | 就画面提问，问题放在 `question`。刚转过头时加 `"fresh_frame": true`，只用收到请求之后的新画面 |
| `remember_face` / `forget_face` / `list_faces` | 记住、忘掉、列出认识的人，见[下文](#记住和忘掉一个人) |
| `release_gaze` / `cancel_directive` | 取消指定的跟踪对象 |

每条指令都会回复 `directive_result`：

```json
{
  "type": "directive_result",
  "robot_id": "robot_a",
  "result": {"ok": true, "request_id": "req_42", "action": "ask_vision", "feedback": {}}
}
```

`ask_vision` 的结果在 `result.feedback`，格式与 `vision_feedback` 的 `feedback` 相同，不会再单独推送给发起方。`ok` 为 `false` 时，`result.error` 是 `superseded`（被更新的提问取代），或与 `feedback.error` 相同。

**每台机器人同一时刻只看一次图。** 新的完整句或 `ask_vision` 会取消还没看完的那次。

另外支持 `get_state`（回复 `session_state`）和 `ping`。

### 记住和忘掉一个人

```json
{
  "type": "directive",
  "payload": {"request_id": "req_43", "action": "remember_face", "target_name": "小明"}
}
```

- `remember_face`：从接下来的画面里学会这张脸，叫他 `target_name`。学的是 `target_person_id` 指定的人，不填就是当前的对话对象。对方正对镜头时约 2 秒回复，最多 10 秒。同一台机器人一次只能记一个人。
- `forget_face`：忘掉 `target_name`，同一租户的所有机器人立即不再叫这个名字。
- `list_faces`：列出认识的人。

记住和列出的结果分别是：

```json
{
  "type": "directive_result",
  "robot_id": "robot_a",
  "result": {"ok": true, "request_id": "req_43", "action": "remember_face", "name": "小明", "person_id": "person_1", "views": 10}
}
```

```json
{
  "type": "directive_result",
  "robot_id": "robot_a",
  "result": {
    "ok": true,
    "request_id": "req_44",
    "action": "list_faces",
    "people": [{"name": "小明", "views": 10, "remembered_at_ms": 1792000001420}]
  }
}
```

`ok` 为 `false` 时，`error` 说明原因：

| `error` | 含义 |
| :--- | :--- |
| `face_not_clear` | 10 秒内没有看到足够清楚的正脸。请对方靠近、正对镜头 |
| `no_person` / `no_frame` | 没有可以记的人 / 没有画面 |
| `already_known` | 已经认识这张脸，`name` 是他现在的名字。要改名，先忘掉再记 |
| `name_taken` | 这个名字已经属于另一张脸 |
| `invalid_name` | 名字为空、超过 40 个字，或者含有标点、换行等符号（`·`、`-`、空格可以用） |
| `busy` | 正在记另一个人 |
| `not_known` | 要忘掉的名字不在库里 |

### 下行

| `type` | 时机 |
| :--- | :--- |
| `vision_feedback` | 每次看图结束，无论由画面、语音还是对方的指令触发 |
| `gaze_target` | 每处理完一帧，以及跟踪对象被指令改变时；与机器人通道的相同。大脑来不及接收、或用 `gaze_hz` 限了速时，只保留最新一帧。关掉坐标后照常推送，但 `face_box`、`body_box` 都为空。没有画面时不推送 |
| `session_state` / `directive_result` / `asr_ack` / `pong` / `error` | 对应请求的回复 |

## 5. 输出报文

### 谁在画面里 `gaze_target`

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
  "frame_width": 1280,
  "frame_height": 720,
  "face_box": {"x1": 579, "y1": 146, "x2": 701, "y2": 280},
  "body_box": {"x1": 400, "y1": 100, "x2": 880, "y2": 700},
  "distance_m": 1.253,
  "people": [
    {
      "person_id": "person_1",
      "name": "张三",
      "label": "张三",
      "identity_state": "identified",
      "face_box": {"x1": 579, "y1": 146, "x2": 701, "y2": 280},
      "body_box": {"x1": 400, "y1": 100, "x2": 880, "y2": 700},
      "distance_m": 1.253,
      "facing_robot": true,
      "lip_speaking": true,
      "is_waving": false,
      "held_objects": ["cup"],
      "liveness_ok": true
    }
  ],
  "confidence": 0.94,
  "reason": "active_speaker_doa_lip_locked",
  "request_id": null
}
```

- 大脑和机器人都会收到。WebSocket 外层信封为 `{"type": "gaze_target", "robot_id", "frame_id", "gaze_target", "compat_v2"}`；因指令改变跟踪对象时，信封里是 `"source": "directive"`，没有 `compat_v2`。
- `target_person_id` 是正在跟踪的人，`face_box` 和 `body_box` 是他在这一帧里的坐标。
- `people` 列出画面里的所有人。`label` 是描述里对这个人的称呼：认识的写姓名，不认识的写位置，例如“左边的人”“左边第二个人”。`identity_state` 为 `identified`（认识）、`pending`（正在确认）、`unknown`（不认识）或 `no_face`（没看到脸）。`held_objects` 是英文物品名。
- `face_box` 为 `null` 表示这一帧看不到脸，例如背对镜头，此时可以改用 `body_box`。
- `mode`：`directive`、`speaker`、`wave`、`glance`、`ambient`、`idle`，说明为什么跟踪这个人，例如 `glance` 是跟着快速走过的人，或看一眼新来的人。见[架构文档第 5 节](ARCHITECTURE_V3.md#5-多人注意力attentionenginepy)。
- `state`：`tracking` 正常跟踪；`waiting` 指令的目标不在画面里（在画面里就会跟踪，多远都行）；`idle` 没有目标，由机器人自行播放待机动作。
- `ts_ms` 是这一帧的时间，`expires_at_ms` 比它晚 500 ms。500 ms 没收到新消息时，机器人应停止跟随。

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
  "status": "ok",
  "error": null,
  "utterance_id": "utt_20261216_001",
  "request_id": null,
  "active_speaker": {
    "person_id": "person_1",
    "name": "张三",
    "label": "张三",
    "identity_state": "identified",
    "distance_m": 1.253,
    "depth_source": "mono_prior",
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
  "semantic_answer": "杯子是浅蓝色的，杯身有白色条纹。",
  "scene_summary": "中间穿黑衣服的人（张三）坐在桌前，右手举着一个浅蓝色陶瓷杯，正对镜头微笑。桌上有一台笔记本电脑和一本书，背景是书架。",
  "emotion": "happy",
  "emotion_intensity": "moderate",
  "person_emotions": {"person_1": "happy"},
  "people": [],
  "events": ["object_presented:person_1:cup"],
  "timings_ms": {"semantic_total_ms": 519.2, "vlm_ms": 518.4}
}
```

- `status`：`ok` 或 `failed`。失败时 `error` 是 `no_frame`（3 秒内没有画面）、`timeout`、`model_error` 或 `bad_output`（输出不完整），`semantic_answer` 为空，`scene_summary` 只有“画面中有1人：张三约1.3米。”这类感知摘要，没有画面时为空。
- `trigger`：`asr`、`directive`、`scene_change`、`heartbeat`，含义见[架构文档第 6 节](ARCHITECTURE_V3.md#6-慢层什么时候看图semantictriggerpysessionlook_slotpy)。
- `semantic_answer`：30 字以内。有人提问时是直接回答，用户的话与画面无关、或者问的是机器人自己时为空；没人提问但画面有变化时，用一句话说明变化；定时刷新（`heartbeat`）时为空。因为表情或手里的东西去看图、但看不出明显表情或手里没东西时也为空，表示没有要说的。
- `scene_summary`：60–100 字的画面描述，写的是事实，由大脑用自己的口吻说出来。
- `emotion`：正在对话的那个人的情绪；`person_emotions` 是每个人的情绪。共 9 种：

  | 取值 | 含义 | 什么时候给出 |
  | :--- | :--- | :--- |
  | `happy`、`curious`、`surprised`、`sad`、`confused`、`tired` | 开心、好奇、惊讶、难过、困惑、疲惫 | 看得清脸，且表情明确 |
  | `focused` | 专注：盯着屏幕、书本或手机做事 | 看动作，侧脸、低头也会给出；头正对机器人时不会 |
  | `annoyed` | 烦躁：明显不耐烦或生气 | 看得清脸，且连续两次看图（相隔至少 2 秒）都这么认为；在那之前为 `neutral` |
  | `neutral` | 平静 | 其他情况，包括看不清脸 |

- `emotion_intensity`：`emotion` 有多明显，`subtle`（细微）、`moderate`（明显）或 `strong`（强烈）。`emotion` 为 `neutral` 或没有时为空。
- `people` 与 `active_speaker` 结构相同，列出画面中的所有人，示例中从略。
- `addressed_to_robot` 和 `deictic_target` 的 `probability` 是规则打分，不是校准过的概率。

### 事件 `events`

只出现在 `vision_feedback` 里，格式为 `类型:人物编号[:细节]`。排在最前面的是引发这次看图的事件，可能发生在几帧之前：

| 事件 | 含义 |
| :--- | :--- |
| `person_entered` / `person_left` | 来到跟前（新出现，或者从远处走近）/ 离开 |
| `person_passing:…:moving_left` | 快速走过，`moving_left` / `moving_right` 是画面里的方向 |
| `speaker_changed` | 说话人变为此人 |
| `person_waving` / `hand_raised` | 正在挥手 / 正举着手 |
| `object_presented:…:cup` | 手里可能拿了东西，物品名是检测模型猜的；到底拿着什么，以 `scene_summary` 为准 |
| `expression_changed:…:smile` | 表情可能变了：`smile`、`brow_shift`、`eyes_closed`；到底是什么情绪，以 `emotion` 为准 |

一直挥手或拿着同一样东西时，后面几次看图里还会出现同样的事件，不要当成重复发生。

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
| `GET /api/v3/faces/{tenant_id}` | 列出认识的人 |
| `POST /api/v3/faces/{tenant_id}` | 用照片记住一个人：`{"name", "photos_jpeg_b64": [...]}`，照片里只能有他一个人，最好带上头和肩膀；找不到人脸时返回 400。照片不保存；同名的会被替换 |
| `DELETE /api/v3/faces/{tenant_id}/{name}` | 忘掉一个人 |

## 8. 从 v2 迁移

`compat_v2.enabled=true`（默认）时，V3 会同步输出 v2 报文，机器人和大脑可以各自安排迁移时间：

- 每帧的 `gaze_target` 消息在 `compat_v2` 中附带 `vision_people`（`vision.people`，含每个人的 `bbox` 和 `face_bbox`）、`legacy_face` 和 `legacy_gesture`（`vision.perception`）。
- 每条 `vision_feedback` 在 `compat_v2` 中附带 `visualllm_v2`，其中 `facts` 会裁剪到 1100 字节以内。
