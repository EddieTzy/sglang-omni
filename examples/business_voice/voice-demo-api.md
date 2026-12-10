# 语音 Demo 级联链路和接口

记录日期 2026 年 11 月 30 日。本文以当前工作区代码、新版 Omni 适配器源码和已保存的 Drama3 部署参数为准。公网入口从各 Demo 页面获得，临时域名和邀请凭据不写入文档。

| 模式 | 级联链路 | 前端接口 | 交付方式 |
|---|---|---|---|
| 半双工 | Whisper Base（语音输入时）→ Grok 4.3 → Drama3 自部署 | HTTP `/api/companion/*` | 先完成整段识别与合成，再返回完整 WAV |
| 全双工 · 原版 Grok Voice | 浏览器预判 → CPU Silero VAD → Grok Voice → Drama3 | WebSocket `/v1/realtime` | 麦克风流式上传，逐句提交合成并流式回传 PCM |
| 全双工 · 新版 Omni | SGLang Omni Realtime → Grok Voice（VAD、理解及转写）→ Drama3 | WebSocket `/v1/realtime/omni` | 麦克风流式上传，逐句合成并流式回传 PCM |

两个全双工后端使用独立 WebSocket 会话，共用 Drama3 推理进程和 GPU。这里的「全双工」指播放期间仍能接收用户语音并处理插话。Grok 仍按轮次生成回复，新版 Omni 的能力声明为 `interaction="turn_based"`。

## 半双工

**调用顺序**。文字输入直接调用 `turn`。语音输入先将整段 WAV 交给 `asr`，拿到识别文本后再调 `turn`。默认合成使用自部署 Drama3。手动选择付费主模型或点击付费对照按钮才会调用该模型。

| 接口 | 请求 | 响应 |
|---|---|---|
| `POST /api/companion/asr` | 原始 WAV，单声道 PCM16、16 kHz。头 `X-Speech-Language: auto`，另可选 `zh`、`en`。实际接受 3,000–720,000 个采样点，约 0.19–45 秒 | `text`、`trace` |
| `POST /api/companion/turn` | JSON。必填 `text`，1–1,800 字符。其他常用字段见下方示例 | `raw` 角色原文、`spoken` 纯对白、`tts_input` 实际合成文本、`reference`、`duration`（秒）、`audio`（Base64 WAV）、`tts_model`、`reply_id`、`trace`。纯动作可返回 `silent`。自部署失败时保留台词和参考，并返回 `tts_error` |
| `POST /api/companion/compare` | JSON。传本轮 `reply_id`、`speaker`、`tts_input`、目标 `model`。Drama3 两种后端还需传对应的 `reference` 路径 | `audio`、`duration`、`trace` |
| `POST /api/companion/access` | 前端来源校验 | `{"valid":true}` |

请求示例：

```json
{
  "mode": "chat",
  "text": "给我讲个故事",
  "tts_model": "drama3-local",
  "speaker": "F00A",
  "style": "auto",
  "reference": "emotion",
  "character": "温和、自然的陪伴伙伴",
  "history": []
}
```

- `mode` 可用 `chat`（角色回复和导演标注）、`tavern`（从已有对白提取可朗读内容并标注）或 `direct`（直接合成带标注的输入）。
- `speaker` 可选 `F00A` 或 `M00A`。`style` 可设 `auto` 或指定参考库口吻 ID。`reference` 为 `emotion`（对应口吻）或 `ordinary`（日常平静参考）。可传 `last_reference` 记录上一轮参考变体，供系统轮换。
- `history` 以 `{role, content}` 表示，只累积成对的用户和助手消息，取最近 10 轮。第一轮可传 `opening` 作为已经说过的开场白。
- 来源不匹配返回 403，服务忙返回 429，非法参数返回 400。外部请求失败可能返回 502 或 503；自部署合成失败也可能以 200 附带 `tts_error` 的形式返回已生成的文字。

| 阶段 | 模型与参数 |
|---|---|
| ASR | 本地 `whisper-cli`，权重 `ggml-base.bin`，6 线程，关闭时间戳，执行超时 70 秒 |
| LLM | xAI `POST /v1/chat/completions`，`grok-4.3`，`temperature=0.35`，默认 `max_tokens=2048`，请求超时 100 秒。代码没有显式传 `reasoning_effort`，按供应商默认处理。当前使用整份响应 |
| 导演 | 聊天与标注在同一次 LLM 请求中完成，使用 JSON Schema。提示词清单版本 `3.0.2`。关键字段为 `scene`、`intent`、`style`、`direction`、`tagged_dialogue`。以 `scene` 中的对白为正文，位置标签校验失败时用原对白 |
| 默认 TTS | `drama3-local`，模型由 `DRAMA3_LOCAL_MODEL` 指定，默认 `fishaudio/drama-3`。调用 `DRAMA3_LOCAL_URL/v1/audio/speech`，`response_format="wav"`、`stream=false`，附参考 WAV 的 Base64 数据和转写，超时 180 秒 |
| 付费备选 | `drama3` 调 Fish Audio `POST /v1/tts`，模型 `drama-3`，MessagePack 请求，PCM 44.1 kHz，超时 150 秒。`elevenlabs` 调 `POST /v1/text-to-speech/{voice_id}`，`model_id="eleven_v4"`，`output_format=pcm_24000`，超时 45 秒。两路原始 PCM 都会封装成 WAV 返回 |

实现参见 [半双工页面](public/docs/half_duplex.html)、[HTTP 后端](companion_api.py)、[自部署合成调用](replay_api.py) 和 [导演提示词](public/docs/half_duplex_chat_prompt.md)。

## 全双工

### 公网接口与事件

| 接口 | 用法 |
|---|---|
| `GET /join/{invite}` | 打开体验页面并建立访问凭据 |
| `GET /api/realtime/status?backend=classic\|omni` | 检查所选后端健康。原版检查 Drama3，新版检查 Omni 网关并由其检查 Drama3。403 为未授权，503 为依赖未就绪 |
| `WS /v1/realtime` | 原版会话，应用网关直接处理浏览器事件 |
| `WS /v1/realtime/omni` | 新版会话，应用网关代理到 Omni 后端 `WS /v1/realtime` |
| 内部 `GET /v1/realtime/capabilities` | 新版 Omni 后端提供，声明输入输出音频格式、轮次控制和取消能力 |

状态接口接受体验 Cookie 或 `X-Trial-Invite`。WebSocket 支持 Cookie 或体验页使用的 `voice`、`trial.{invite}` 子协议，并校验 HTTPS 同源。浏览器消息为 JSON，客户端事件带 `event_id`。

| 方向 | 事件 | 用法 |
|---|---|---|
| 服务端 → 客户端 | `session.created`、`session.updated` | 连接建立后完成配置，前端收到更新确认后开始采集 |
| 客户端 → 服务端 | `session.update` | `session.instructions` 包含角色指令，`output_modalities=["text","audio"]`。现有页面把角色、音色、口吻和参考模式序列化为指令字符串。原版使用这些设置，新版提取 `role_description` 并使用固定参考 |
| 客户端 → 服务端 | `input_audio_buffer.append` | `audio` 为 Base64 的 16 kHz 单声道 PCM16LE，`sglang.seq` 为递增包号。页面约按 200 毫秒音频量合包 |
| 客户端 → 服务端 | `cloud.speech.start` | 原版专用。浏览器上报待确认的语音候选，可带 `trace_id` |
| 客户端 → 服务端 | `input_audio_buffer.commit` | 手动提交当前音频轮。原版的自动判停也由网页发这个事件，新版的自动模式由上游 VAD 提交 |
| 服务端 → 客户端 | `input_audio_buffer.speech_started` / `speech_stopped` | 已确认开口和判停 |
| 服务端 → 客户端 | `conversation.item.input_audio_transcription.completed` | 最终转写，新版还可转发上游中间转写 |
| 服务端 → 客户端 | `response.created`、`response.output_text.delta`、`response.output_audio.delta` | 新回复、分段文本和 24 kHz 单声道 PCM16LE。音频块放在 Base64 `delta` 中。原版文本事件另含 `sglang.performance`，并提供逐段计时 |
| 客户端 → 服务端 | `response.cancel` | 停止生成，网页清空待播音频。正常结束或打断通过 `response.done` 通知 |
| 客户端 → 服务端 | `session.close` | 用户主动结束通话。提交一句话与结束会话是两个事件 |

输入示例：

```json
{"type":"input_audio_buffer.append","event_id":"audio-1","audio":"<Base64 PCM16LE>","sglang":{"seq":0}}
```

### 模型和参数

| 阶段 | 原版 Grok Voice | 新版 Omni |
|---|---|---|
| 判停和打断 | 浏览器音量候选持续约 130 ms 后开始上报。云端用 CPU Silero ONNX 确认，32 ms 一帧，连续 3 帧概率 ≥ 0.65，最多保留 750 ms 候选音频。确认人声后才打断并向 Grok 转发。浏览器默认连续静音约 500 ms 后提交 | 上游 Grok `server_vad`，页面传 `silence_duration_ms=500`。使用 `speech_started` 触发取消，`speech_stopped` 用于显示判停。关闭自动判停时由客户端手动提交 |
| 语音理解与转写 | `grok-voice-latest`，使用上游返回的最终转写 | 同模型，显式启用输入转写 `grok-transcribe`，支持中间转写与最终转写 |
| 思考参数 | `wss://api.x.ai/v1/realtime?model=grok-voice-latest&reasoning.effort=none` | 同左。实际映射的 Voice 版本由上游决定 |
| 导演输出 | 要求调用 `deliver_performance`。参数为 `segments[]`，每段含 `scene`、`intent`、`style`、`direction`、`tagged_dialogue`，最多 12 段。按所选音色、口吻和参考模式选参考 | 同工具名，参数简化为 `segments:[{text,direction}]`。每段对白与语气分别传入。当前启动配置固定 `M00A_default_1.wav` 和对应中文转写 |
| TTS | 网关解析到完整句子后串行调用 `POST /v1/audio/speech`。发送 `model="fishaudio/drama-3"`、`input`、`stream=true`、`response_format="pcm"`、`references:[{audio_path,text}]`；HTTP 客户端 90 秒超时 | Omni 的 `GrokVoiceAdapter` 按句调用同一接口，输入为 `[direction] text`，模型由该 Drama3 服务决定。其余流式参数相同；HTTP 客户端 60 秒超时 |
| PCM 与播放 | 两版按 TTS 响应的 `X-Sample-Rate` 读取采样率，重采样至 24 kHz，收到首块 PCM 即可安排播放 | 同左，Omni 声明内部音频单元为 20 ms |
| 取消和容量 | 检测到开口或客户端取消后停止当前 TTS，正在生成时也向 Grok 发取消。网关最多 2 路原版会话 | Omni 适配器取消正在进行的 TTS 任务和上游回复，Omni 服务最多 2 路会话 |

浏览器请求打开回声消除、降噪、自动增益。桌面通常使用 WebRTC 播放参考。开启「外放防回录」时，播放期间暂停上传麦克风内容，需手动按「打断回复」再说。普通语音插话依赖人声检测，「嗯嗯」和旁人的说话声也可能触发。

两版都是**将完整句子分别提交给 Drama3，并增量返回 PCM**。`stream=true` 控制音频输出。第一句就绪后可以立即合成，因此语音播放可以与后续文本生成重叠。当前没有跨句复用 Drama3 的推理状态。

实现参见 [会话网关](realtime/cloud_voice.py)、[原版人声检测](realtime/speech_gate.py)、[原版导演](realtime/performance.py)、[实时页面](public/docs/realtime.html) 和 [云端页面部署](scripts/deploy_cloud_voice.py)。新版适配器源码位于本机开发快照 `/private/tmp/omni-grok-drama3-1127/sglang_omni/serve/realtime/grok_voice.py`，服务端独立监听 8779。

## 共用 Drama3 部署参数

以下取自已保存的容器配置清单，供复现部署时参考。服务名 `tts-drama3-realtime-rtx`，端口 8000。载入模型和 vocoder 路径均为 `/models/drama3`，允许访问 `/references` 中的参考音频。

| 参数 | 值 |
|---|---:|
| `preprocessing.total_reserve_bytes` | `3GiB` |
| `tts_engine.gpu_memory_fraction` | `0.70` |
| `tts_engine.factory.max_running_requests` | `4` |
| `tts_engine.factory.max_new_tokens` | `1000` |
| `vocoder.gpu_memory_fraction` | `0.18` |
| `vocoder.factory.stream_decode` | `overlap` |
| `vocoder.factory.stateful_decode` | `false` |
| `vocoder.factory.non_streaming_cuda_graph_max_frames` | `0` |
| `vocoder.process` | `vocoder` |

完整启动参数见 [Drama3 部署清单](.replay-cache/diagnostics/deployment/drama3-rtx.json)。

计时时可分别观察「判停 → 首块 PCM」「首句就绪 → 首块 PCM」「收包 → 浏览器计划播放」。拿到首包与设备实际出声之间还有播放缓冲，比较两个后端时应使用相同的计时边界。

## 业务直连接口

本地实现位于 [business_voice.py](realtime/business_voice.py)，通过 `realtime.business_voice:create_app` 启动。三个入口由同一个 FastAPI 应用提供。WS 与 WebRTC 分别在进程里创建 Omni Realtime 会话，都使用同一个 Grok Voice 适配器。应用直接复用原有 Drama3 合成服务。

| 业务接口 | 输入 | 输出 |
|---|---|---|
| `POST /v1/audio/chat` | JSON，`text` 和 `audio_wav` 二选一。后者为 Base64 WAV，单声道 PCM16、16 kHz、约 0.2–45 秒。可选 `language`、`speaker`、`character`、`history` | `transcript`（纯文本输入为 null）、`reply_text`、`reply_audio`（Base64 WAV）、`audio_format`。合成失败保留文字，`audio_error="speech_unavailable"` |
| `WS /v1/realtime` | 现有 Omni 会话事件，依次初始化、发送 PCM、按需提交和取消 | 现有转写、文本、PCM 和会话事件 |
| `POST /v1/realtime/call` | JSON `{"type":"offer","sdp":"…","instructions":"…"}`。客户端先加双向音频媒体，并建立名为 `events` 的 DataChannel，等 ICE 收集完成后提交 SDP | `{"type":"answer","sdp":"…","session_id":"…"}`。语音走 WebRTC 音轨，事件走 DataChannel |

业务客户端和浏览器 Demo 均可直接调用。WebRTC 从 HTTP 响应设置远端 SDP，等 DataChannel 收到 `session.updated` 后开始说话。当前 WebRTC 采用 500 ms 自动判停，DataChannel 接受 `{"type":"response.cancel"}` 和 `{"type":"session.close"}`。音轨播放与服务端的 `response.done` 可能有时间差。

启动环境使用含 `sglang_omni.serve.realtime.grok_voice` 的 Omni 快照，并安装 `aiortc`。设置 `XAI_API_KEY`、`DRAMA3_LOCAL_URL`、`DRAMA3_REFERENCE`。最后一项为 WebRTC 和 WS 使用的 `{"audio_path":"…","text":"…"}`，路径需能由 Drama3 读取。半双工语音输入需要 `whisper-cli` 和默认 ASR 权重。公网部署时按环境设置 `BUSINESS_ICE_SERVERS`（传给 `RTCIceServer` 的 JSON 数组），并验证 HTTPS 和 ICE/TURN 连通性。

```bash
PYTHONPATH=/path/to/omni-checkout:$PWD uvicorn realtime.business_voice:create_app --factory --host 127.0.0.1 --port 8090
```

本地集成脚本 [check_business_voice.py](tests/check_business_voice.py) 用模型替身，验证 HTTP、原生 WS 和 WebRTC 音轨及 DataChannel；可以在相同的 Python 环境里直接运行。两条新路由目前是本地代码。

### 新接口的 Demo 页面

启动上述 Omni 应用后，打开 `/docs/half_duplex.html` 或 `/docs/realtime.html`。半双工页面直接把原始文本或录音发给 `/v1/audio/chat`。全双工默认通过 `/v1/realtime/call` 交换 SDP，选择 **WebSocket** 时直接连 `/v1/realtime`。

这两个页面由同一应用提供。真实 Whisper、Grok 和 Drama3 联调以及公网媒体连通性留待部署环境验证。
