// UI thread: microphone capture + worker client. Recognition runs in worker.js.

const statusEl = document.getElementById('status');
const lidEl = document.getElementById('lid');
const outEl = document.getElementById('out');
const micBtn = document.getElementById('micBtn');
const micFab = document.getElementById('micFab');
const clearBtn = document.getElementById('clearBtn');
const fileInput = document.getElementById('file');
const fileBtn = document.getElementById('fileBtn');
const workerHrefEl = document.getElementById('worker-src');
const langSel = document.getElementById('langSel');

let worker = null;
let ready = false;
let recording = false;
let media = null; // { stream, ctx, node }
let requestId = 0;
const pending = new Map();
let audioChain = Promise.resolve();

function setBusy(busy, msg) {
  if (msg) statusEl.textContent = msg;
  const disabled = busy || !ready;
  if (!recording) {
    micBtn.disabled = disabled;
    micFab.disabled = disabled;
  }
  clearBtn.disabled = disabled && !outEl.textContent;
  fileInput.disabled = disabled || recording;
  fileBtn.classList.toggle('disabled', fileInput.disabled);
  if (langSel) langSel.disabled = !ready || recording;
}

function uiProgress(fileName, received, total, stage, detail) {
  const dl = document.getElementById('dl');
  const text = document.getElementById('dlText');
  const bar = document.getElementById('dlBar');
  if (stage === 'start' || stage === 'progress') {
    dl.classList.add('show');
    if (total > 0) {
      bar.max = total;
      bar.value = received;
      text.textContent = `Downloading ${fileName}: ${(received / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB`;
    } else {
      bar.removeAttribute('value');
      text.textContent = `Downloading ${fileName}…`;
    }
  } else if (stage === 'done') {
    text.textContent = `Downloaded ${fileName}`;
    setTimeout(() => dl.classList.remove('show'), 800);
  } else if (stage === 'failed') {
    text.textContent = `Download failed: ${detail}`;
  }
}

function renderSnapshot(json) {
  const snap = typeof json === 'string' ? JSON.parse(json) : json;
  const display = snap.display || '';
  if (!display) {
    outEl.innerHTML = '<span class="empty">Start Speaking</span>';
  } else {
    const committed = snap.text || '';
    const partial = snap.partial || '';
    outEl.textContent = '';
    outEl.append(committed);
    if (partial) {
      const tail = document.createElement('span');
      tail.className = 'tail';
      tail.textContent = partial;
      outEl.append(tail);
    }
  }
  if (snap.language || snap.model) {
    lidEl.textContent = `language: ${snap.language || '?'} · model: ${snap.model || '?'}${snap.confidence != null ? ' · ' + Number(snap.confidence).toFixed(2) : ''}`;
  }
  for (const ev of snap.events || []) {
    if (ev.kind === 'Detected') statusEl.textContent = ev.text;
    if (ev.kind === 'DetectionFailed') statusEl.textContent = 'Detection failed: ' + ev.text;
  }
  return snap;
}

function callWorker(command, payload = {}, transfer = []) {
  const id = ++requestId;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage(Object.assign({ command, requestId: id }, payload), transfer);
  });
}

function resolveDotnetJsUrl() {
  const dotnetJsUrl = new URL('_framework/dotnet.js', document.baseURI).href;
  return import.meta.resolve?.(dotnetJsUrl) ?? dotnetJsUrl;
}

function resolveWorkerUrl() {
  if (workerHrefEl && workerHrefEl.href) return workerHrefEl.href;
  return new URL('worker.js', document.baseURI).href;
}

async function startWorker() {
  statusEl.textContent = 'Starting recognition worker…';
  const workerUrl = resolveWorkerUrl();
  worker = new Worker(workerUrl, { type: 'module' });

  const readyPromise = new Promise((resolve, reject) => {
    const onMessage = (e) => {
      const data = e.data || {};
      if (data.type === 'ready') {
        worker.removeEventListener('message', onMessage);
        data.error ? reject(new Error(data.error)) : resolve();
      }
    };
    worker.addEventListener('message', onMessage);
    worker.addEventListener('error', (e) => reject(new Error(e.message || 'Worker error')));
  });

  worker.addEventListener('message', (e) => {
    const data = e.data || {};
    if (data.type === 'download') {
      uiProgress(data.fileName, data.received, data.total, data.stage, data.detail);
      return;
    }
    if (data.type === 'result') {
      const p = pending.get(data.requestId);
      if (!p) return;
      pending.delete(data.requestId);
      if (data.error) p.reject(new Error(data.error));
      else p.resolve(data.result);
    }
  });

  worker.postMessage({
    type: 'init',
    dotnetJsUrl: resolveDotnetJsUrl(),
    pageOrigin: document.baseURI,
  });

  await readyPromise;
  ready = true;
  window.__tinyAsrWorker = worker;
  // Test / automation hook: same surface as the worker's TinyAsrApi exports.
  window.__tinyAsrApi = {
    SetLanguage: (language) => callWorker('language', { language }),
    TranscribeWav: async (bytes) => {
      const copy = bytes instanceof Uint8Array ? bytes.slice() : new Uint8Array(bytes);
      return callWorker('file', { wav: copy.buffer }, [copy.buffer]);
    },
  };
}

// Official-style AudioWorklet: capture at device rate, resample to 16 kHz, emit 40 ms (640 sample) chunks.
const WORKLET_SRC = `class P extends AudioWorkletProcessor {
  constructor() {
    super();
    this.r = sampleRate / 16000;
    this.t = 0;
    this.p = 0;
    this.q = 0;
    this.o = [];
  }
  process(i) {
    const c = i[0] && i[0][0];
    if (!c) return true;
    const r = this.r, n = c.length, x = new Float32Array(n);
    for (let j = 0; j < n; j++) {
      const a = j > 0 ? c[j - 1] : this.p, b = c[j], d = j + 1 < n ? c[j + 1] : c[j];
      x[j] = r >= 2 ? (a + b + d) / 3 : b;
    }
    let t = this.t;
    while (t < n - 1) {
      const k = Math.floor(t), f = t - k;
      const a = k < 0 ? this.q : x[k];
      this.o.push(a + (x[k + 1] - a) * f);
      t += r;
    }
    this.t = t - n;
    this.p = c[n - 1];
    this.q = x[n - 1];
    if (this.o.length >= 640) {
      const o = Float32Array.from(this.o);
      this.o = [];
      this.port.postMessage(o, [o.buffer]);
    }
    return true;
  }
}
registerProcessor('tinyasr-capture', P);`;

async function openMic() {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const ctx = new AudioContext();
  await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET_SRC], { type: 'text/javascript' })));
  const src = ctx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(ctx, 'tinyasr-capture');
  node.port.onmessage = (ev) => {
    if (!recording) return;
    const samples = ev.data;
    // Serialize audio pushes so the worker isn't flooded with overlapping calls.
    audioChain = audioChain.then(async () => {
      if (!recording) return;
      try {
        const snap = await callWorker('audio', { samples }, [samples.buffer]);
        renderSnapshot(snap);
      } catch (err) {
        statusEl.textContent = 'Audio push failed: ' + (err.message || err);
      }
    });
  };
  src.connect(node);
  // Do not connect to destination (avoids monitoring / echo).
  if (ctx.state === 'suspended') await ctx.resume();
  return { stream, ctx, node, src };
}

function closeMic(m) {
  try { m.node && m.node.disconnect(); } catch {}
  try { m.src && m.src.disconnect(); } catch {}
  try { m.stream && m.stream.getTracks().forEach(t => t.stop()); } catch {}
  try { m.ctx && m.ctx.close(); } catch {}
}

async function startRecording() {
  if (recording) return;
  await callWorker('prepare');
  media = await openMic();
  const snap = await callWorker('start');
  renderSnapshot(snap);
  recording = true;
  micBtn.classList.add('on');
  micFab.classList.add('on');
  micBtn.textContent = '■ Stop';
  statusEl.textContent = 'Listening…';
}

async function stopRecording() {
  if (!recording) return;
  recording = false;
  try {
    await audioChain;
    const snap = await callWorker('stop');
    renderSnapshot(snap);
    statusEl.textContent = 'Finished.';
  } catch (e) {
    statusEl.textContent = 'Finish failed: ' + (e.message || e);
  }
  micBtn.classList.remove('on');
  micFab.classList.remove('on');
  micBtn.textContent = '● Record';
  if (media) closeMic(media);
  media = null;
}

if (langSel) {
  langSel.addEventListener('change', async () => {
    try {
      const chosen = await callWorker('language', { language: langSel.value });
      langSel.value = chosen || 'auto';
      statusEl.textContent = langSel.value === 'auto'
        ? 'Language: Auto (detected automatically).'
        : `Language: ${langSel.options[langSel.selectedIndex].text} (language detection skipped).`;
    } catch (e) {
      statusEl.textContent = 'Language change failed: ' + (e.message || e);
    }
  });
}

micBtn.addEventListener('click', async () => {
  try {
    if (recording) await stopRecording();
    else await startRecording();
  } catch (e) {
    statusEl.textContent = String(e.message || e);
  }
});
micFab.addEventListener('click', () => micBtn.click());

clearBtn.addEventListener('click', async () => {
  try {
    await callWorker('clear');
    outEl.innerHTML = '<span class="empty">Start Speaking</span>';
    lidEl.textContent = '';
    statusEl.textContent = 'Cleared.';
  } catch (e) {
    statusEl.textContent = String(e.message || e);
  }
});

fileInput.addEventListener('change', async () => {
  const file = fileInput.files && fileInput.files[0];
  fileInput.value = '';
  if (!file) return;
  try {
    setBusy(true, 'Reading ' + file.name + '…');
    const buf = new Uint8Array(await file.arrayBuffer());
    let wavBytes = buf;
    if (!(buf[0] === 0x52 && buf[8] === 0x57)) {
      statusEl.textContent = 'Decoding audio to 16 kHz mono WAV…';
      wavBytes = await decodeToWav16k(buf);
    }
    setBusy(true, 'Transcribing…');
    // Copy because we transfer the buffer.
    const copy = wavBytes.slice();
    const snap = await callWorker('file', { wav: copy.buffer }, [copy.buffer]);
    renderSnapshot(snap);
    statusEl.textContent = 'Done.';
  } catch (e) {
    statusEl.textContent = 'File failed: ' + (e.message || e);
  } finally {
    setBusy(false, statusEl.textContent);
  }
});

function downsampleTo16k(input, inRate) {
  if (inRate === 16000) return Float32Array.from(input);
  const ratio = inRate / 16000;
  const outLen = Math.floor(input.length / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const start = Math.floor(i * ratio);
    out[i] = input[start] || 0;
  }
  return out;
}

async function decodeToWav16k(arrayBuffer) {
  const ctx = new AudioContext();
  const audioBuf = await ctx.decodeAudioData(arrayBuffer.slice(0));
  const ch0 = audioBuf.getChannelData(0);
  let mono = ch0;
  if (audioBuf.numberOfChannels > 1) {
    const ch1 = audioBuf.getChannelData(1);
    mono = new Float32Array(ch0.length);
    for (let i = 0; i < ch0.length; i++) mono[i] = 0.5 * (ch0[i] + ch1[i]);
  }
  const pcm = downsampleTo16k(mono, audioBuf.sampleRate);
  await ctx.close();
  return encodeWav16k(pcm);
}

function encodeWav16k(pcm) {
  const dataLen = pcm.length * 2;
  const buf = new ArrayBuffer(44 + dataLen);
  const view = new DataView(buf);
  const writeStr = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataLen, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true);
  view.setUint32(28, 16000 * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, dataLen, true);
  let off = 44;
  for (let i = 0; i < pcm.length; i++, off += 2) {
    let s = Math.max(-1, Math.min(1, pcm[i]));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Uint8Array(buf);
}

statusEl.textContent = 'Starting .NET worker…';
try {
  await startWorker();
  setBusy(false, 'Ready. Models are cached in this browser after the first download.');
} catch (e) {
  statusEl.textContent = 'Worker failed: ' + (e.message || e);
  setBusy(true, statusEl.textContent);
}
