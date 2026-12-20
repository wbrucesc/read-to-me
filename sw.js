// Offline cache: everything the app needs is stored on the phone after the first visit.
const CACHE = 'read-to-me-v6';   // bump this when you change any file
const FILES = [
  './', './index.html', './manifest.json', './icon.png',
  './tesseract.min.js', './worker.min.js',
  './tesseract-core-lstm.wasm.js', './tesseract-core-simd-lstm.wasm.js',
  './eng.traineddata.gz'
];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', e => {
  e.waitUntil(caches.keys()
    .then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});

// Cache only. Requests for anything not in the list are refused, so nothing is fetched from the internet.
self.addEventListener('fetch', e => {
  e.respondWith(caches.match(e.request, {ignoreSearch: true})
    .then(r => r || (new URL(e.request.url).origin === location.origin
      ? fetch(e.request)
      : new Response('', {status: 403}))));
});
