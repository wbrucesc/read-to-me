// Offline cache: everything the app needs is stored on the phone after the first visit.
// It also adds the two security headers that let the Paddle reader use several CPU cores.
const CACHE = 'read-to-me-v8';   // bump this when you change any file
const FILES = [
  './', './index.html', './manifest.json', './icon.png',
  './tesseract.min.js', './worker.min.js',
  './tesseract-core-lstm.wasm.js', './tesseract-core-simd-lstm.wasm.js', './eng.traineddata.gz',
  './ort.wasm.min.js', './ort-wasm-simd-threaded.mjs', './ort-wasm-simd-threaded.wasm',
  './paddle.js', './det.onnx', './rec.onnx', './ppocr_keys_v1.txt',
  './wordsplit.js', './words.txt.gz'
];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', e => {
  e.waitUntil(caches.keys()
    .then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});

function isolate(r) {                // cross-origin isolation -> SharedArrayBuffer -> multithreaded OCR
  if (!r || r.status === 0) return r;
  const h = new Headers(r.headers);
  h.set('Cross-Origin-Opener-Policy', 'same-origin');
  h.set('Cross-Origin-Embedder-Policy', 'require-corp');
  h.set('Cross-Origin-Resource-Policy', 'same-origin');
  return new Response(r.body, {status: r.status, statusText: r.statusText, headers: h});
}

// Cache only. Requests for other sites are refused, so nothing is fetched from the internet.
self.addEventListener('fetch', e => {
  const sameSite = new URL(e.request.url).origin === location.origin;
  e.respondWith(caches.match(e.request, {ignoreSearch: true})
    .then(r => r || (sameSite ? fetch(e.request) : new Response('', {status: 403})))
    .then(isolate));
});
