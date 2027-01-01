// TinyASR.NET recognition worker: hosts the .NET WebAssembly runtime off the UI thread.
// The page posts audio / WAV bytes here and receives transcript snapshots + download progress.

// Decompressed model cache. Entries are keyed by "<fileName>:<sha256 of the .gz>", so a model
// update (new pinned hash) automatically misses and the stale entries are deleted on startup.
const DB_NAME = 'tinyasr-models-v2';
const DB_STORE = 'models';
const LEGACY_DB_NAMES = ['tinyasr-net-models'];
const memCache = new Map();
let currentLanguage = 'auto';
const inflight = new Map();

let api = null;
let startupError = null;
let requestSeq = 0;

// Same pinned SHA-256 values as TinyAsr.Model.ModelStore.Sha256 / packaging/models.sha256.
const MODEL_SHA256 = {
  'zh.tzf.gz': '5c381dab6ed388ac485c957835e3fe0d67edaebf00c98163b0666dabab478eea',
  'ja.tzf.gz': 'a45ae9ceefd835f445129186d305162ee40a2c7603b2c8bd762e4a51cbb303d7',
  'en-es-it-pt.tzf.gz': '7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20',
  'yue.tzf.gz': '8e7cce5aed5c546930259bb7f0eb5073b72194c2a403775b5b30e00c32fec29e',
  'silero_vad.onnx.gz': '4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13',
  'tinylid.bin.gz': '3c5a84e8ef21c8245f07a9fe1f3ea2c0bf1366b2a2db7ecc26668d491ecf8e79',
  'tinypar.tpar.gz': 'e8b35212b43fd673de7fd86ced813fe44a2b126132a52b1c394d227e04917f4c',
};

function cacheKey(fileName) {
  return fileName + ':' + (MODEL_SHA256[fileName] || 'unpinned');
}

function isGzip(bytes) {
  return bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
}

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(DB_STORE)) db.createObjectStore(DB_STORE);
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
    req.onblocked = () => reject(new Error('indexedDB blocked'));
  });
}

function idbRequest(req) {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function deleteDb(name) {
  return new Promise((resolve) => {
    try {
      const req = indexedDB.deleteDatabase(name);
      req.onsuccess = req.onerror = req.onblocked = () => resolve();
    } catch { resolve(); }
  });
}

// Loads cached decompressed models into memory (C# reads them synchronously through cacheGet)
// and removes stale entries / the legacy database that stored compressed .gz bytes.
async function hydrateCache() {
  for (const legacy of LEGACY_DB_NAMES) await deleteDb(legacy);
  try {
    const db = await openDb();
    try {
      const keys = await idbRequest(db.transaction(DB_STORE, 'readonly').objectStore(DB_STORE).getAllKeys());
      const valid = new Set(Object.keys(MODEL_SHA256).map(cacheKey));
      for (const key of keys) {
        if (!valid.has(key)) {
          try {
            const tx = db.transaction(DB_STORE, 'readwrite');
            tx.objectStore(DB_STORE).delete(key);
            await new Promise((resolve) => { tx.oncomplete = tx.onerror = tx.onabort = () => resolve(); });
          } catch {}
          continue;
        }
        const value = await idbRequest(db.transaction(DB_STORE, 'readonly').objectStore(DB_STORE).get(key));
        let bytes = value instanceof ArrayBuffer ? new Uint8Array(value)
          : value instanceof Uint8Array ? value : null;
        if (!bytes || bytes.length === 0) continue;
        const fileName = String(key).slice(0, String(key).lastIndexOf(':'));
        if (isGzip(bytes)) {
          // Compressed bytes stored by the .NET fallback path: inflate natively once and rewrite.
          try {
            const inflated = await gunzipNative(bytes);
            if (inflated && inflated.length > 0) {
              bytes = inflated;
              persistCache(fileName, inflated);
            }
          } catch (e) { console.warn('cached gzip inflate failed', e); }
        }
        // Large ASR weights stay on disk (IndexedDB) until a recognition actually needs them.
        if (/\.tzf(\.gz)?$/i.test(fileName)) continue;
        memCache.set(fileName, bytes);
      }
    } finally {
      db.close();
    }
  } catch (e) {
    console.warn('model cache hydrate failed', e);
  }
}

// Best-effort: private browsing / quota errors must never break recognition.
function persistCache(fileName, bytes) {
  openDb().then(db => {
    try {
      const tx = db.transaction(DB_STORE, 'readwrite');
      const buf = bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
        ? bytes.buffer
        : bytes.slice().buffer;
      tx.objectStore(DB_STORE).put(buf, cacheKey(fileName));
      tx.oncomplete = () => db.close();
      tx.onerror = () => db.close();
      tx.onabort = () => db.close();
    } catch { db.close(); }
  }).catch(() => {});
}

// Read one decompressed model from IndexedDB without requiring a full hydrate.
function idbGet(fileName) {
  return openDb().then(db => idbRequest(db.transaction(DB_STORE, 'readonly').objectStore(DB_STORE).get(cacheKey(fileName)))
    .then(value => {
      db.close();
      if (value instanceof ArrayBuffer) return new Uint8Array(value);
      if (value instanceof Uint8Array) return value;
      return null;
    })
    .catch(() => { try { db.close(); } catch {} return null; }));
}

function isAsrModelFile(fileName) {
  return /\.tzf(\.gz)?$/i.test(fileName);
}

// After .NET has built an AsrModel, the decompressed .tzf bytes in memCache are redundant.
// IndexedDB keeps them so a later visit / language switch can reload without redownloading.
function dropAsrMemCache(keepFileName) {
  for (const fileName of Array.from(memCache.keys())) {
    if (!isAsrModelFile(fileName)) continue;
    if (keepFileName && fileName === keepFileName) continue;
    memCache.delete(fileName);
  }
}

const LANG_MODEL_FILES = {
  zh: 'zh.tzf.gz',
  en: 'en-es-it-pt.tzf.gz',
  es: 'en-es-it-pt.tzf.gz',
  it: 'en-es-it-pt.tzf.gz',
  pt: 'en-es-it-pt.tzf.gz',
  yue: 'yue.tzf.gz',
  ja: 'ja.tzf.gz',
};

async function ensureModelInMemCache(fileName) {
  if (memCache.has(fileName) && memCache.get(fileName).length > 0 && !isGzip(memCache.get(fileName))) {
    return memCache.get(fileName);
  }
  return asyncFetchModel(fileName);
}


async function sha256Hex(bytes) {
  if (!self.crypto || !crypto.subtle) return null;
  const view = bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
    ? bytes : bytes.slice();
  const digest = await crypto.subtle.digest('SHA-256', view);
  return Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
}

// Native gzip decompression in the browser. Returns null when DecompressionStream is unavailable.
async function gunzipNative(bytes) {
  if (typeof DecompressionStream !== 'function') return null;
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// Turns downloaded .gz bytes into what gets handed to .NET: verified, then natively decompressed.
async function prepareModelBytes(fileName, gz, url) {
  const expected = MODEL_SHA256[fileName];
  if (expected && isGzip(gz)) {
    const actual = await sha256Hex(gz);
    if (actual && actual !== expected) throw new Error('SHA-256 mismatch (got ' + actual + ')');
  }
  if (!isGzip(gz)) {
    // Already decompressed (e.g. transparent content decoding); hand it over as-is.
    memCache.set(fileName, gz);
    persistCache(fileName, gz);
    return gz;
  }
  let out = gz;
  try {
    postDownload(fileName, gz.length, gz.length, 'decompress', url);
    const inflated = await gunzipNative(gz);
    if (inflated && inflated.length > 0) out = inflated;
  } catch (e) {
    console.warn('native gzip decompression failed, falling back to .NET', e);
    out = gz;
  }
  memCache.set(fileName, out);
  // Only cache decompressed bytes; compressed fallback bytes stay in memory for this session.
  if (out !== gz) persistCache(fileName, out);
  return out;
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

function asyncFetchModel(fileName) {
  if (memCache.has(fileName) && memCache.get(fileName).length > 0) return Promise.resolve(memCache.get(fileName));
  if (inflight.has(fileName)) return inflight.get(fileName);
  const p = (async () => {
    // Prefer IndexedDB over a network re-download when memCache was dropped after load.
    try {
      const cached = await idbGet(fileName);
      if (cached && cached.length > 0) {
        let bytes = cached;
        if (isGzip(bytes)) {
          const inflated = await gunzipNative(bytes);
          if (inflated && inflated.length > 0) {
            bytes = inflated;
            persistCache(fileName, inflated);
          }
        }
        memCache.set(fileName, bytes);
        return bytes;
      }
    } catch (e) { console.warn('idb get failed', e); }
    return downloadModel(fileName);
  })().finally(() => inflight.delete(fileName));
  inflight.set(fileName, p);
  return p;
}

async function downloadModel(fileName) {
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
      let buf;
      if (!res.body || !res.body.getReader) {
        buf = new Uint8Array(await res.arrayBuffer());
      } else {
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
        buf = new Uint8Array(received);
        let off = 0;
        for (const c of chunks) { buf.set(c, off); off += c.length; }
        chunks.length = 0;
      }
      const out = await prepareModelBytes(fileName, buf, url);
      postDownload(fileName, buf.length, total || buf.length, 'done', url);
      return out;
    } catch (e) {
      lastErr = e;
      postDownload(fileName, 0, 0, 'failed', url + ': ' + (e && e.message ? e.message : e));
    }
  }
  throw lastErr || new Error('download failed: ' + fileName);
}

async function ensurePrepared() {
  // Download the startup models in parallel; progress for each file is reported as it streams.
  await Promise.all(['tinylid.bin.gz', 'silero_vad.onnx.gz', 'zh.tzf.gz'].map(f => asyncFetchModel(f)));
  api.Prepare();
  // Keep the startup zh model bytes for the common first transcription; other .tzf stay on IDB only.
  dropAsrMemCache('zh.tzf.gz');
}

async function prefetchForLanguage(language) {
  const lang = (language || 'auto').toLowerCase();
  const files = ['silero_vad.onnx.gz'];
  if (lang === 'auto' || !lang) {
    files.push('tinylid.bin.gz', 'zh.tzf.gz');
  } else {
    const model = LANG_MODEL_FILES[lang];
    if (model) files.push(model);
    else files.push('tinylid.bin.gz', 'zh.tzf.gz');
  }
  await Promise.all(files.map(f => ensureModelInMemCache(f)));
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
          if (memCache.has(fileName) && memCache.get(fileName).length > 0 && !isGzip(memCache.get(fileName))) return;
          memCache.set(fileName, bytes);
          // .NET stores the bytes it loaded (models it downloaded itself are still .gz);
          // compressed entries are inflated natively and rewritten on the next startup.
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

// Models that .NET downloaded itself (e.g. the English model after language detection) arrive
// compressed through cacheSet. Inflate them natively and persist the decompressed bytes.
async function inflateCompressedCacheEntries() {
  for (const [fileName, bytes] of Array.from(memCache.entries())) {
    if (!isGzip(bytes)) continue;
    try {
      const inflated = await gunzipNative(bytes);
      if (inflated && inflated.length > 0) {
        memCache.set(fileName, inflated);
        persistCache(fileName, inflated);
      }
    } catch (e) { console.warn('cached gzip inflate failed', e); }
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
      case 'language': {
        const chosen = api.SetLanguage(data.language || 'auto');
        currentLanguage = chosen;
        await prefetchForLanguage(chosen);
        reply(requestId, { result: chosen });
        break;
      }
      case 'prepare':
        await ensurePrepared();
        reply(requestId, { result: { ok: true } });
        break;
      case 'start': {
        await prefetchForLanguage(currentLanguage);
        const result = api.StartMicSession();
        dropAsrMemCache(LANG_MODEL_FILES[currentLanguage] || 'zh.tzf.gz');
        reply(requestId, { result });
        break;
      }
      case 'audio': {
        const pcm = toFloat32(data.samples);
        // Copy into a plain array the JSExport marshaller accepts as float[].
        const arr = new Float32Array(pcm.length);
        arr.set(pcm);
        const result = api.PushAudio(arr);
        if (Array.from(memCache.values()).some(isGzip)) await inflateCompressedCacheEntries();
        reply(requestId, { result });
        break;
      }
      case 'stop': {
        const result = api.Finish();
        await inflateCompressedCacheEntries();
        dropAsrMemCache(LANG_MODEL_FILES[currentLanguage] || null);
        reply(requestId, { result });
        break;
      }
      case 'file': {
        const bytes = data.wav instanceof Uint8Array
          ? data.wav
          : new Uint8Array(data.wav);
        await prefetchForLanguage(currentLanguage);
        const result = api.TranscribeWav(bytes);
        await inflateCompressedCacheEntries();
        // Drop other languages' decompressed ASR bytes; keep the model just used so the
        // next transcription of the same language does not reload ~40 MB from IndexedDB.
        let keep = LANG_MODEL_FILES[currentLanguage] || null;
        try {
          const parsed = typeof result === 'string' ? JSON.parse(result) : result;
          if (parsed && parsed.model) keep = parsed.model;
        } catch {}
        dropAsrMemCache(keep);
        reply(requestId, { result });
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
