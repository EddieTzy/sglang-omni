# 语音业务接口接入手册

适用版本为 2026 年 12 月 1 日工作区实现。调用方直接对接 Omni 语音应用，由服务端完成识别、生成回复和合成。GPU 直连的 `BASE_URL` 为 `http://100.124.60.27:8080`，调用端需能访问该 Tailnet 地址。

Demo 接口无需鉴权。HTTP JSON 请求带 `Content-Type: application/json`。

公网体验页通过 HTTPS 隧道转发到同一个 8080 服务。全双工体验页默认使用 WebSocket，WebRTC 媒体仍需要客户端能连接服务端的 ICE 候选地址。

## 1 半双工

### 1.1 首选流式 HTTP 接口

`POST /v1/audio/chat/stream`。每轮提交整段录音或文本，服务端通过 `application/x-ndjson` 按句返回文字和 PCM 音频块，可边收边播。语音输入走 **Whisper Base → Grok 4.3 → Drama3**，文字输入从 Grok 开始。

| 请求字段 | 类型 | 说明 |
|---|---|---|
| `text` | string | 文本输入，1–1800 字符，与 `audio_wav` 二选一 |
| `audio_wav` | string | WAV 文件的 Base64 内容，不加 Data URL 前缀。单声道 PCM16、16 kHz，约 0.2–45 秒 |
| `language` | string | 录音识别语言，`auto`（默认）、`zh` 或 `en` |
| `speaker` | string | `F00A`（默认）或 `M00A` |
| `character` | string | 角色要求，最多 60 字符 |
| `history` | array | 可选，最多 20 条 `{role, content}`，通常把本轮用户文本和助手回复追加后随下轮发送 |
| `tts_backend` | string | 默认 `drama3-local` 使用自部署 Drama3。显式传 `drama3` 走付费 Fish Audio API |

文本示例：

```bash
curl -fsSN "$BASE_URL/v1/audio/chat/stream" \
  -H 'Content-Type: application/json' \
  -d '{"text":"讲一个有结局的短故事","speaker":"F00A"}'
```

录音示例：

```bash
python3 -c 'import base64,json,sys; print(json.dumps({"audio_wav":base64.b64encode(open(sys.argv[1],"rb").read()).decode(),"language":"auto"}))' input.wav |
  curl -fsSN "$BASE_URL/v1/audio/chat/stream" \
    -H 'Content-Type: application/json' --data-binary @-
```

| 事件 `type` | 字段和处理 |
|---|---|
| `transcript` | `text`，输入音频的转写 |
| `sentence` | `sentence_id`、`text`，以及 `direction`、`tagged_dialogue`、`tts_input` 等表演信息 |
| `pcm` | `sentence_id`、Base64 `data`，按到达顺序播放 24 kHz 单声道 PCM16LE |
| `done` | 本轮结束，有 `server_timing`、`audio_error` |
| `error` | 本轮失败，读取 `message` |

将响应按换行增量解析，保留未读完的最后一行。HTTP 200 表示流建立，仍须处理流内 `error`、`done.audio_error` 或提前断流。

### 1.2 完整 WAV 备选

`POST /v1/audio/chat`。请求字段同 1.1，服务端等整段语音合成完成后，一次返回 JSON 和 Base64 WAV。适合需要拿到完整文件的调用方。

| 响应字段 | 说明 |
|---|---|
| `transcript` | 输入音频的转写。文本输入时为 `null` |
| `reply_text` | 发给用户的回复文字 |
| `reply_audio`、`audio_format` | Base64 完整文件及其格式，成功时为 `wav` |
| `tts_backend` | 请求选择的 TTS 后端 |
| `audio_error` | 如 `speech_unavailable`。即使 HTTP 为 200，也应检查该字段和 `reply_audio`，可以先显示已返回的文字 |
| `server_timing` | 服务端耗时，单位毫秒。包括 `total_ms` 及本轮执行过的 `asr_ms`、`chat_ms`、`tts_ms` |

播放时把 `reply_audio` 解码成字节，交给 WAV 播放器。请求完成后再开始下一轮。

### 1.3 旧半双工 Demo 接口

旧版由页面先后调用 `POST /api/companion/asr` 和 `POST /api/companion/turn`。前者上传原始 WAV，返回 `text`；后者传文字，返回回复和 Base64 WAV。`POST /api/companion/compare` 用于同一句的模型对照。旧路径属于原 Demo 后端，详细字段见 [旧版接口表](voice-demo-api.md#半双工)。

## 2 全双工

### 2.1 首选 WebRTC

`POST /v1/realtime/call` 建连。持续通话使用 **Grok Voice → Drama3**。麦克风和 AI 回复分别走输入、输出音轨。转写、回复文本、打断和会话状态走名为 `events` 的 DataChannel。

1. 浏览器创建 `RTCPeerConnection`，把麦克风音轨加进去，并创建 `events` DataChannel。在 `ontrack` 里把远端音轨接给页面的 `<audio>`。
2. 生成 SDP Offer，设置本地描述，等 ICE 候选收集完成。把 `peer.localDescription.toJSON()` 发给 `/v1/realtime/call`，可附加 `instructions`。
3. 用响应的 `type` 和 `sdp` 设置远端描述。响应另带 `session_id`。DataChannel 收到 `session.updated` 后进入通话。

握手请求和响应：

```json
{"type":"offer","sdp":"<含 ICE 候选的 SDP>","instructions":"用中文简洁回答"}
```

```json
{"type":"answer","sdp":"<服务端 SDP>","session_id":"sess_..."}
```

客户端控制示例：

```js
events.send(JSON.stringify({type: 'response.cancel'}));
events.send(JSON.stringify({type: 'session.close'})); // 用户挂断
```

服务端默认用人声判停，静音窗口约 500 ms。常见事件如下：

| DataChannel 事件 | 用途 |
|---|---|
| `session.updated` | 会话已配置 |
| `input_audio_buffer.speech_started`、`input_audio_buffer.speech_stopped` | 记录开口和判停 |
| `conversation.item.input_audio_transcription.completed` | 最终转写，读 `transcript` |
| `response.output_text.delta` | 回复文本增量，读 `delta` |
| `response.done` | 本轮生成结束。打断时状态可为 `cancelled` |
| `demo.server_timing` | 可能返回的服务端时间差，例如 `stop_to_pcm_ms`。不含客户端媒体播放 |
| `error`、`session.closed` | 错误与关闭 |

HTTP 成功只表示 SDP 握手成功。端到端检查还应确认 ICE 连接和远端音轨能实际播放。公网部署要让媒体地址可达，直连失败的网络可配置 TURN。当前应用采用一次 Offer/Answer，示例等 ICE 收集完成再发送。完整浏览器代码见 [WebRTC 接入实现](public/docs/business_voice_demo.js)。

### 2.2 WebSocket 备选

`WS /v1/realtime`。与 WebRTC 使用同一模型链路，音频由客户端编码成 PCM，通过 JSON 与控制事件一起传。浏览器可从同源 Demo 页面直接建立 WebSocket。

- 收到 `session.created` 后发 `session.update`，收到 `session.updated` 再开始发音频。
- 用 `input_audio_buffer.append` 发送 Base64 16 kHz 单声道 PCM16LE，`sglang.seq` 从 0 递增。每条客户端消息带唯一 `event_id`。
- 自动判停可设 `server_vad`。手动模式传 `turn_detection: null`，说完发 `input_audio_buffer.commit`。
- 用 `response.output_audio.delta` 的 Base64 `delta` 播放 24 kHz 单声道 PCM16LE。转写和文本字段与 WebRTC 的事件相同。发送 `response.cancel` 时也应清掉本地尚未播放的音频。

```json
{"type":"session.update","event_id":"cfg-1","session":{"output_modalities":["text","audio"],"audio":{"input":{"turn_detection":{"type":"server_vad","silence_duration_ms":500}}}}}
{"type":"input_audio_buffer.append","event_id":"audio-1","audio":"<Base64 PCM>","sglang":{"seq":0}}
{"type":"response.cancel","event_id":"cancel-1"}
{"type":"session.close","event_id":"close-1"}
```

### 2.3 旧实时 Demo 路由

旧体验站的 `/v1/realtime` 是原版 Grok Voice 网关，`/v1/realtime/omni` 是它转发到独立 Omni 后端的兼容入口。业务接入新版时，使用前述 `/v1/realtime/call` 或 `/v1/realtime`。注意两个站点的同名 WS 路径由不同服务处理。

## 3 仅语音合成

`POST /v1/audio/speech` 是 SGLang Omni 的 Drama3 合成接口。仅在调用方已经有待朗读文本、明确只需要合成时直接调用。常用字段为 `input`、`references`、`response_format` 和 `stream`。半双工回复和全双工会话由上面的业务接口编排。

[业务路由源码](realtime/business_voice.py) · [半双工流式实现](realtime/half_stream.py) · [模型、参数与旧版接口明细](voice-demo-api.md)
