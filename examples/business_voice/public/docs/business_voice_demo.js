const $ = id => document.getElementById(id);
const halfDuplex = location.pathname.endsWith('/half_duplex.html');
$('title').textContent = halfDuplex ? '半双工语音聊天' : '全双工实时语音';
$(halfDuplex ? 'half' : 'full').hidden = false;
if (!halfDuplex && location.hostname.endsWith('.trycloudflare.com')) {
  $('transport').value = 'ws';
}

function status(text) {$('status').textContent = text;}
function message(who, text) {
  const bubble = document.createElement('li');
  bubble.textContent = who + '：' + text;
  $('messages').append(bubble);
  bubble.scrollIntoView({block: 'nearest'});
  return bubble;
}
async function request(path, body) {
  const response = await fetch(path, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw Error(typeof error.detail === 'string' ? error.detail : '请求失败（HTTP ' + response.status + '）');
  }
  return response.json();
}
function bytesOf(encoded) {
  return Uint8Array.from(atob(encoded), char => char.charCodeAt(0));
}
function encode(bytes) {
  let text = '';
  for (let i = 0; i < bytes.length; i += 8192) {
    text += String.fromCharCode(...bytes.subarray(i, i + 8192));
  }
  return btoa(text);
}
// Keep the interpolation position and one sample across capture callbacks.
function pcm16(rate) {
  const step = rate / 16000;
  let tail = new Float32Array(), position = 0;
  return samples => {
    const joined = new Float32Array(tail.length + samples.length);
    joined.set(tail);
    joined.set(samples, tail.length);
    const values = [];
    while (position + 1 < joined.length) {
      const i = Math.floor(position), part = position - i;
      const sample = Math.max(-1, Math.min(1, joined[i] * (1 - part) + joined[i + 1] * part));
      values.push(sample < 0 ? sample * 32768 : sample * 32767);
      position += step;
    }
    tail = joined.slice(-1);
    position -= joined.length - 1;
    const buffer = new ArrayBuffer(values.length * 2), view = new DataView(buffer);
    values.forEach((value, i) => view.setInt16(i * 2, value, true));
    return new Uint8Array(buffer);
  };
}
function wav(parts) {
  const size = parts.reduce((n, chunk) => n + chunk.length, 0);
  if (size < 6000) throw Error('请至少录音 0.2 秒。');
  const bytes = new Uint8Array(44 + size), view = new DataView(bytes.buffer);
  const tag = (offset, str) => bytes.set(new TextEncoder().encode(str), offset);
  tag(0, 'RIFF'); view.setUint32(4, size + 36, true);
  tag(8, 'WAVEfmt '); view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true); view.setUint32(28, 32000, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  tag(36, 'data'); view.setUint32(40, size, true);
  let offset = 44;
  for (const part of parts) {bytes.set(part, offset); offset += part.length;}
  return encode(bytes);
}
function microphone() {
  if (!navigator.mediaDevices) throw Error('请通过 HTTPS 或本机地址开启麦克风。');
  return navigator.mediaDevices.getUserMedia({audio: {
    channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true,
  }});
}
function capture(context, stream, output) {
  const source = context.createMediaStreamSource(stream);
  const node = context.createScriptProcessor(4096, 1, 1);
  const silent = context.createGain();
  silent.gain.value = 0;
  const convert = pcm16(context.sampleRate);
  node.onaudioprocess = event => output(convert(event.inputBuffer.getChannelData(0)));
  source.connect(node);
  node.connect(silent);
  silent.connect(context.destination);
}

const history = [];
let recording = null, busy = false;
async function submit(input) {
  if (busy) return;
  busy = true;
  status('正在生成回复…');
  try {
    const reply = await request('/v1/audio/chat', {...input, history: history.slice(-20)});
    const userText = reply.transcript ?? input.text;
    message('我', userText);
    const bubble = message('AI', reply.reply_text);
    history.push({role: 'user', content: userText}, {role: 'assistant', content: reply.reply_text});
    if (reply.reply_audio) {
      const player = document.createElement('audio');
      player.controls = true;
      const url = URL.createObjectURL(new Blob([bytesOf(reply.reply_audio)], {type: 'audio/wav'}));
      window.addEventListener('pagehide', () => URL.revokeObjectURL(url), {once: true});
      player.src = url;
      bubble.append(player);
      player.play().catch(() => {});
    }
    status(reply.audio_error ? '回复文字已生成，语音合成失败。' : '可以继续对话。');
  } catch (error) {status(error.message);}
  finally {busy = false;}
}
$('text-turn').onsubmit = event => {
  event.preventDefault();
  const text = $('text').value.trim();
  if (text && !recording) submit({text});
};
$('record').onclick = async () => {
  if (busy) return;
  $('record').disabled = true;
  try {
    if (recording) {
      const {context, stream, parts, deadline} = recording;
      recording = null;
      clearTimeout(deadline);
      stream.getTracks().forEach(track => track.stop());
      await context.close();
      $('record').textContent = '开始录音';
      await submit({audio_wav: wav(parts)});
    } else {
      const context = new AudioContext();
      try {
        await context.resume();
        const stream = await microphone();
        const parts = [];
        recording = {context, stream, parts, deadline: setTimeout(() => $('record').click(), 44000)};
        capture(context, stream, bytes => parts.push(bytes));
        $('record').textContent = '停止并发送';
        status('正在录音…');
      } catch (error) {await context.close(); throw error;}
    }
  } catch (error) {status(error.message);}
  finally {$('record').disabled = false;}
};

let call = null;
function stopPlayback(state) {
  for (const node of state.sources) node.stop();
  state.sources.clear();
  state.nextPlay = 0;
}
function endCall(text = '通话已结束。') {
  const state = call;
  call = null;
  if (state) {
    stopPlayback(state);
    if (state.channel?.readyState === 'open') send(state, 'session.close');
    if (state.socket?.readyState === WebSocket.OPEN) send(state, 'session.close');
    state.peer?.close();
    state.socket?.close();
    state.stream?.getTracks().forEach(track => track.stop());
    state.context?.close().catch(() => {});
    $('live').srcObject = null;
    $('live').hidden = true;
  }
  $('start').disabled = $('transport').disabled = false;
  $('interrupt').disabled = $('end').disabled = true;
  status(text);
}
function send(state, type, fields = {}) {
  const message = JSON.stringify({type, event_id: crypto.randomUUID(), ...fields});
  if (state.channel?.readyState === 'open') state.channel.send(message);
  if (state.socket?.readyState === WebSocket.OPEN) state.socket.send(message);
}
function onEvent(state, raw) {
  if (call !== state) return;
  const event = JSON.parse(raw);
  switch (event.type) {
    case 'session.updated':
      state.ready = true;
      $('interrupt').disabled = false;
      status('通话中，可以说话。');
      break;
    case 'conversation.item.input_audio_transcription.completed':
      if (event.transcript) message('我', event.transcript);
      break;
    case 'response.created': state.reply = null; break;
    case 'response.output_text.delta':
      state.reply ??= message('AI', '');
      state.reply.textContent += event.delta;
      break;
    case 'response.output_audio.delta': {
      if (!state.context) break;
      const pcm = bytesOf(event.delta), view = new DataView(pcm.buffer);
      const buffer = state.context.createBuffer(1, pcm.length / 2, 24000);
      const channel = buffer.getChannelData(0);
      for (let i = 0; i < channel.length; i++) channel[i] = view.getInt16(i * 2, true) / 32768;
      const node = state.context.createBufferSource();
      node.buffer = buffer;
      node.connect(state.context.destination);
      const start = Math.max(state.context.currentTime + 0.025, state.nextPlay);
      node.start(start);
      state.nextPlay = start + buffer.duration;
      state.sources.add(node);
      node.onended = () => state.sources.delete(node);
      break;
    }
    case 'input_audio_buffer.speech_started': stopPlayback(state); break;
    case 'response.done':
      if (event.response.status === 'cancelled') stopPlayback(state);
      break;
    case 'error': status(event.error?.message || '通话请求失败。'); break;
    case 'session.closed': endCall(); break;
  }
}
async function startRtc(state) {
  const peer = state.peer = new RTCPeerConnection();
  const channel = state.channel = peer.createDataChannel('events');
  channel.onmessage = event => onEvent(state, event.data);
  peer.ontrack = event => {
    const player = $('live');
    player.srcObject = new MediaStream([event.track]);
    player.hidden = false;
    player.play().catch(() => status('请点播放器开始播放。'));
  };
  peer.onconnectionstatechange = () => {
    if (peer.connectionState === 'failed' && call === state) endCall('WebRTC 连线失败。');
  };
  state.stream.getAudioTracks().forEach(track => peer.addTrack(track, state.stream));
  await peer.setLocalDescription(await peer.createOffer());
  if (peer.iceGatheringState !== 'complete') {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        peer.removeEventListener('icegatheringstatechange', check);
        reject(Error('等待 ICE 候选超时。'));
      }, 10000);
      function check() {
        if (peer.iceGatheringState !== 'complete') return;
        clearTimeout(timer);
        peer.removeEventListener('icegatheringstatechange', check);
        resolve();
      }
      peer.addEventListener('icegatheringstatechange', check);
      check();
    });
  }
  if (call !== state) return;
  const {type, sdp} = await request('/v1/realtime/call', peer.localDescription.toJSON());
  if (call === state) await peer.setRemoteDescription({type, sdp});
}
function startWs(state) {
  const socket = state.socket = new WebSocket((location.protocol === 'https:' ? 'wss:' : 'ws:') +
    '//' + location.host + '/v1/realtime');
  socket.onmessage = event => {
    if (call !== state) return;
    const message = JSON.parse(event.data);
    if (message.type === 'session.created') send(state, 'session.update', {
      session: {output_modalities: ['text', 'audio'], audio: {input: {
        turn_detection: {type: 'server_vad', silence_duration_ms: 500},
      }}},
    });
    onEvent(state, event.data);
  };
  socket.onclose = () => {
    if (call === state) endCall(state.ready ? '实时连接已关闭。' : '实时连接未建立，请重试。');
  };
  let sequence = 0;
  capture(state.context, state.stream, bytes => {
    if (call === state && state.ready && socket.bufferedAmount < 65536) {
      send(state, 'input_audio_buffer.append', {audio: encode(bytes), sglang: {seq: sequence++}});
    }
  });
}
$('start').onclick = async () => {
  const state = call = {sources: new Set(), nextPlay: 0, ready: false};
  $('start').disabled = $('transport').disabled = true;
  $('end').disabled = false;
  status('正在建立通话…');
  try {
    if ($('transport').value === 'ws') {
      state.context = new AudioContext();
      await state.context.resume();
    }
    state.stream = await microphone();
    if (call !== state) {state.stream.getTracks().forEach(track => track.stop()); return;}
    if (state.context) startWs(state);
    else await startRtc(state);
  } catch (error) {if (call === state) endCall(error.message);}
};
$('interrupt').onclick = () => {
  if (!call) return;
  stopPlayback(call);
  send(call, 'response.cancel');
};
$('end').onclick = () => endCall();
window.addEventListener('pagehide', () => {
  if (call) endCall();
  recording?.stream.getTracks().forEach(track => track.stop());
});
