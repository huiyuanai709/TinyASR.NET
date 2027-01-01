import { dotnet } from './_framework/dotnet.js'

const DB_NAME = 'tinyasr-net-models';
const DB_STORE = 'models';
const memCache = new Map();

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(DB_STORE)) db.createObjectStore(DB_STORE);
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function hydrateCache() {
  try {
    const db = await openDb();
    const tx = db.transaction(DB_STORE, 'readonly');
    const store = tx.objectStore(DB_STORE);
    const keys = await new Promise((resolve, reject) => {
      const r = store.getAllKeys();
      r.onsuccess = () => resolve(r.result);
      r.onerror = () => reject(r.error);
    });
    for (const key of keys) {
      const value = await new Promise((resolve, reject) => {
        const r = store.get(key);
        r.onsuccess = () => resolve(r.result);
        r.onerror = () => reject(r.error);
      });
      if (value instanceof ArrayBuffer) memCache.set(key, new Uint8Array(value));
      else if (value instanceof Uint8Array) memCache.set(key, value);
    }
    db.close();
  } catch (e) {
    console.warn('model cache hydrate failed', e);
  }
}

function persistCache(fileName, bytes) {
  openDb().then(db => {
    const tx = db.transaction(DB_STORE, 'readwrite');
    tx.objectStore(DB_STORE).put(bytes.slice().buffer, fileName);
    tx.oncomplete = () => db.close();
    tx.onerror = () => db.close();
  }).catch(() => {});
}

const { setModuleImports, getAssemblyExports, getConfig } = await dotnet
  .withDiagnosticTracing(false)
  .create();

setModuleImports('main.js', {
  tinyasr: {
    notifyDownload: (fileName, received, total, stage, detail) => {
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
    },
    cacheGet: (fileName) => {
      const v = memCache.get(fileName);
      return v ? v : new Uint8Array(0);
    },
    cacheSet: (fileName, data) => {
      const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
      memCache.set(fileName, bytes);
      persistCache(fileName, bytes);
    },
    fetch: (url) => {
      // Sync XHR from a document cannot use responseType=arraybuffer; decode as binary string.
      const xhr = new XMLHttpRequest();
      xhr.open('GET', url, false);
      xhr.overrideMimeType('text/plain; charset=x-user-defined');
      xhr.send(null);
      if (xhr.status < 200 || xhr.status >= 300) {
        throw new Error('HTTP ' + xhr.status);
      }
      const text = xhr.responseText;
      const bytes = new Uint8Array(text.length);
      for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i) & 0xff;
      return bytes;
    },
    sameOriginModelsBase: () => new URL('models/', window.location.href).href
  }
});

const statusEl = document.getElementById('status');
const lidEl = document.getElementById('lid');
const outEl = document.getElementById('out');
const micBtn = document.getElementById('micBtn');
const micFab = document.getElementById('micFab');
const clearBtn = document.getElementById('clearBtn');
const fileInput = document.getElementById('file');
const fileBtn = document.getElementById('fileBtn');

let api = null;
let recording = false;
let mediaStream = null;
let audioContext = null;
let processor = null;
let source = null;

function setBusy(busy, msg) {
  statusEl.textContent = msg || statusEl.textContent;
  const disabled = busy || !api;
  if (!recording) {
    micBtn.disabled = disabled;
    micFab.disabled = disabled;
  }
  clearBtn.disabled = disabled && !outEl.textContent;
  fileInput.disabled = disabled || recording;
  fileBtn.classList.toggle('disabled', fileInput.disabled);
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

const MODEL_BASES = [
  () => new URL('models/', window.location.href).href,
  'https://raw.githubusercontent.com/dkaraush/tinyasr/main/models/',
  'https://raw.githubusercontent.com/huiyuanai709/TinyASR.NET/main/models/',
  'https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/',
];

async function asyncFetchModel(fileName, onProgress) {
  if (memCache.has(fileName) && memCache.get(fileName).length > 0) return memCache.get(fileName);
  let lastErr = null;
  for (const base of MODEL_BASES) {
    const root = typeof base === 'function' ? base() : base;
    const url = root + fileName;
    try {
      onProgress && onProgress(fileName, 0, null, 'start', url);
      const res = await fetch(url);
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const total = Number(res.headers.get('content-length')) || null;
      if (!res.body || !res.body.getReader) {
        const buf = new Uint8Array(await res.arrayBuffer());
        onProgress && onProgress(fileName, buf.length, total, 'done', url);
        memCache.set(fileName, buf);
        persistCache(fileName, buf);
        return buf;
      }
      const reader = res.body.getReader();
      const chunks = [];
      let received = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.length;
        onProgress && onProgress(fileName, received, total, 'progress', url);
      }
      const buf = new Uint8Array(received);
      let off = 0;
      for (const c of chunks) { buf.set(c, off); off += c.length; }
      onProgress && onProgress(fileName, buf.length, total, 'done', url);
      memCache.set(fileName, buf);
      persistCache(fileName, buf);
      return buf;
    } catch (e) {
      lastErr = e;
      onProgress && onProgress(fileName, 0, null, 'failed', url + ': ' + (e.message || e));
    }
  }
  throw lastErr || new Error('download failed: ' + fileName);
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

async function ensurePrepared() {
  statusEl.textContent = 'Loading models (download on first use)…';
  // Prefetch the default models asynchronously so Prepare() hits the in-memory/IndexedDB cache.
  for (const file of ['tinylid.bin.gz', 'silero_vad.onnx.gz', 'zh.tzf.gz']) {
    await asyncFetchModel(file, uiProgress);
  }
  api.Prepare();
  statusEl.textContent = 'Ready. Models are cached in this browser after the first download.';
}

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

async function startRecording() {
  if (recording) return;
  await ensurePrepared();
  mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  audioContext = new AudioContext();
  source = audioContext.createMediaStreamSource(mediaStream);
  processor = audioContext.createScriptProcessor(4096, 1, 1);
  const inRate = audioContext.sampleRate;
  api.StartMicSession();
  processor.onaudioprocess = (e) => {
    if (!recording) return;
    const input = e.inputBuffer.getChannelData(0);
    const pcm16 = downsampleTo16k(input, inRate);
    // JS numbers are doubles; the .NET API takes double[].
    const doubles = Array.from(pcm16, x => x);
    const snap = api.PushAudio(doubles);
    renderSnapshot(snap);
  };
  source.connect(processor);
  processor.connect(audioContext.destination);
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
    const snap = api.Finish();
    renderSnapshot(snap);
    statusEl.textContent = 'Finished.';
  } catch (e) {
    statusEl.textContent = 'Finish failed: ' + e;
  }
  micBtn.classList.remove('on');
  micFab.classList.remove('on');
  micBtn.textContent = '● Record';
  try { processor && processor.disconnect(); } catch {}
  try { source && source.disconnect(); } catch {}
  try { audioContext && await audioContext.close(); } catch {}
  try { mediaStream && mediaStream.getTracks().forEach(t => t.stop()); } catch {}
  processor = null; source = null; audioContext = null; mediaStream = null;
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

clearBtn.addEventListener('click', () => {
  api.ClearText();
  outEl.innerHTML = '<span class="empty">Start Speaking</span>';
  lidEl.textContent = '';
  statusEl.textContent = 'Cleared.';
});

fileInput.addEventListener('change', async () => {
  const file = fileInput.files && fileInput.files[0];
  fileInput.value = '';
  if (!file) return;
  try {
    setBusy(true, 'Reading ' + file.name + '…');
    const buf = new Uint8Array(await file.arrayBuffer());
    // Browser decode non-wav via WebAudio, then send as synthetic wav? For now require 16k mono wav,
    // matching the managed WavReader, or decode any audio to 16k pcm and wrap.
    let wavBytes = buf;
    if (!(buf[0] === 0x52 && buf[8] === 0x57)) {
      statusEl.textContent = 'Decoding audio to 16 kHz mono WAV…';
      wavBytes = await decodeToWav16k(buf);
    }
    setBusy(true, 'Transcribing…');
    const snap = api.TranscribeWav(wavBytes);
    renderSnapshot(snap);
    statusEl.textContent = 'Done.';
  } catch (e) {
    statusEl.textContent = 'File failed: ' + (e.message || e);
  } finally {
    setBusy(false, statusEl.textContent);
  }
});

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

statusEl.textContent = 'Starting .NET…';
await hydrateCache();
const config = getConfig();
const exports = await getAssemblyExports(config.mainAssemblyName);
api = exports.TinyAsrApi;
window.__tinyAsrApi = api;
api.SetCacheImports();
await ensurePrepared();
setBusy(false, 'Ready. Models are cached in this browser after the first download.');
await dotnet.runMain();
