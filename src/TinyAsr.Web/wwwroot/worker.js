// TinyASR.NET recognition worker: hosts the .NET WebAssembly runtime off the UI thread.
// The page posts audio / WAV bytes here and receives transcript snapshots + download progress.

const DB_NAME = 'tinyasr-net-models';
const DB_STORE = 'models';
const memCache = new Map();

let api = null;
let startupError = null;
let requestSeq = 0;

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

function postDownload(fileName, received, total, stage, detail) {
  self.postMessage({
    type: 'download',
    fileName,
    received,
    total,
    stage,
    detail: detail || '',
  });
}

const MODEL_BASES = [
  (sameOrigin) => sameOrigin,
  'https://raw.githubusercontent.com/dkaraush/tinyasr/main/models/',
  'https://raw.githubusercontent.com/huiyuanai709/TinyASR.NET/main/models/',
  'https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/',
];

let sameOriginModelsBase = '';

async function asyncFetchModel(fileName) {
  if (memCache.has(fileName) && memCache.get(fileName).length > 0) return memCache.get(fileName);
  let lastErr = null;
  for (const base of MODEL_BASES) {
    const root = typeof base === 'function' ? base(sameOriginModelsBase) : base;
    if (!root) continue;
    const url = root + fileName;
    try {
      postDownload(fileName, 0, 0, 'start', url);
      const res = await fetch(url);
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const total = Number(res.headers.get('content-length')) || 0;
      if (!res.body || !res.body.getReader) {
        const buf = new Uint8Array(await res.arrayBuffer());
        postDownload(fileName, buf.length, total || buf.length, 'done', url);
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
        postDownload(fileName, received, total, 'progress', url);
      }
      const buf = new Uint8Array(received);
      let off = 0;
      for (const c of chunks) { buf.set(c, off); off += c.length; }
      postDownload(fileName, buf.length, total || buf.length, 'done', url);
      memCache.set(fileName, buf);
      persistCache(fileName, buf);
      return buf;
    } catch (e) {
      lastErr = e;
      postDownload(fileName, 0, 0, 'failed', url + ': ' + (e && e.message ? e.message : e));
    }
  }
  throw lastErr || new Error('download failed: ' + fileName);
}

async function ensurePrepared() {
  for (const file of ['tinylid.bin.gz', 'silero_vad.onnx.gz', 'zh.tzf.gz']) {
    await asyncFetchModel(file);
  }
  api.Prepare();
}

function toFloat32(samples) {
  if (samples instanceof Float32Array) return samples;
  if (ArrayBuffer.isView(samples)) return new Float32Array(samples.buffer, samples.byteOffset, samples.byteLength / 4);
  if (samples instanceof ArrayBuffer) return new Float32Array(samples);
  return Float32Array.from(samples);
}

async function initialize(dotnetJsUrl, pageOrigin) {
  try {
    sameOriginModelsBase = pageOrigin
      ? new URL('models/', pageOrigin.endsWith('/') ? pageOrigin : pageOrigin + '/').href
      : '';
    await hydrateCache();
    const { dotnet } = await import(dotnetJsUrl);
    const { setModuleImports, getAssemblyExports, getConfig } = await dotnet
      .withDiagnosticTracing(false)
      .create();

    setModuleImports('main.js', {
      tinyasr: {
        notifyDownload: (fileName, received, total, stage, detail) => {
          postDownload(fileName, received, total, stage, detail);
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
        sameOriginModelsBase: () => sameOriginModelsBase || '',
      }
    });

    const config = getConfig();
    const exports = await getAssemblyExports(config.mainAssemblyName);
    api = exports.TinyAsrApi;
    api.SetCacheImports();
    await ensurePrepared();
    self.postMessage({ type: 'ready' });
  } catch (err) {
    startupError = err && err.message ? err.message : String(err);
    console.error('[TinyASR worker] init failed', err);
    self.postMessage({ type: 'ready', error: startupError });
  }
}

function reply(requestId, payload, transfer) {
  const msg = Object.assign({ type: 'result', requestId }, payload);
  if (transfer && transfer.length) self.postMessage(msg, transfer);
  else self.postMessage(msg);
}

self.addEventListener('message', async (e) => {
  const data = e.data || {};
  if (data.type === 'init') {
    await initialize(data.dotnetJsUrl, data.pageOrigin);
    return;
  }

  const requestId = data.requestId;
  try {
    if (!api) throw new Error(startupError || 'worker exports not loaded');

    switch (data.command) {
      case 'ping':
        reply(requestId, { result: { t: Date.now() } });
        break;
      case 'prepare':
        await ensurePrepared();
        reply(requestId, { result: { ok: true } });
        break;
      case 'start':
        reply(requestId, { result: api.StartMicSession() });
        break;
      case 'audio': {
        const pcm = toFloat32(data.samples);
        // Copy into a plain array the JSExport marshaller accepts as float[].
        const arr = new Float32Array(pcm.length);
        arr.set(pcm);
        reply(requestId, { result: api.PushAudio(arr) });
        break;
      }
      case 'stop':
        reply(requestId, { result: api.Finish() });
        break;
      case 'file': {
        const bytes = data.wav instanceof Uint8Array
          ? data.wav
          : new Uint8Array(data.wav);
        reply(requestId, { result: api.TranscribeWav(bytes) });
        break;
      }
      case 'clear':
        api.ClearText();
        reply(requestId, { result: { ok: true } });
        break;
      case 'snapshot':
        reply(requestId, { result: api.GetSnapshot() });
        break;
      default:
        throw new Error('unknown command: ' + data.command);
    }
  } catch (err) {
    reply(requestId, { error: err && err.message ? err.message : String(err) });
  }
});
