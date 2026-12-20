// Minimal PaddleOCR (PP-OCR) for the browser: DB text detection + CTC text recognition, on-device via onnxruntime-web.
// Usage: const ocr = await PaddleOCR.create({base, rec: 'rec_en.onnx', dict: 'dict_en.txt'});
//        const lines = await ocr.read(canvas);   // [{text, conf, x, y, w, h}] in canvas pixels
(function () {
  const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

  async function create({base, det = 'det.onnx', rec = 'rec_en.onnx', dict = 'dict_en.txt', threads}) {
    ort.env.wasm.wasmPaths = base;
    ort.env.wasm.numThreads = threads || (self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1);
    const opts = {executionProviders: ['wasm'], graphOptimizationLevel: 'all'};
    const load = f => fetch(base + f).then(r => r.arrayBuffer()).then(b => ort.InferenceSession.create(new Uint8Array(b), opts));
    const [detS, recS, keys] = await Promise.all([load(det), load(rec), fetch(base + dict).then(r => r.text())]);
    const chars = keys.replace(/\r/g, '').split('\n'); if (chars[chars.length - 1] === '') chars.pop();
    let q = Promise.resolve();                       // one inference at a time (ORT sessions are not re-entrant)
    const serial = fn => { const p = q.then(fn); q = p.catch(() => {}); return p; };
    return {read: src => serial(() => readAll(src, detS, recS, chars)), threads: ort.env.wasm.numThreads};
  }

  // ---- helpers ----
  function pixels(src, w, h) {                       // draw src into w×h and return RGBA
    const c = new OffscreenCanvas(w, h), x = c.getContext('2d', {willReadFrequently: true});
    x.imageSmoothingQuality = 'high'; x.drawImage(src, 0, 0, w, h);
    return x.getImageData(0, 0, w, h).data;
  }

  async function readAll(src, detS, recS, chars) {
    const W = src.width, H = src.height;
    // 1) detection: resize so the long side <= 960, both sides multiples of 32
    // keep text big: only shrink to ~1.2 MP, pad 16px of grey so text at the edges is still found
    const k = Math.min(self.PADDLE_K || 1, Math.sqrt(1.2e6 / (W * H)));
    const P = 16, iw = Math.round(W * k), ih = Math.round(H * k);
    const dw = Math.ceil((iw + 2 * P) / 32) * 32, dh = Math.ceil((ih + 2 * P) / 32) * 32;
    const pc = new OffscreenCanvas(dw, dh), pcx = pc.getContext('2d', {willReadFrequently: true});
    pcx.fillStyle = '#7f7f7f'; pcx.fillRect(0, 0, dw, dh); pcx.imageSmoothingQuality = 'high';
    pcx.drawImage(src, P, P, iw, ih);
    const px = pcx.getImageData(0, 0, dw, dh).data, n = dw * dh, t = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {                    // BGR order, ImageNet norm (matches PaddleOCR)
      t[i]         = (px[i*4+2] / 255 - MEAN[0]) / STD[0];
      t[n + i]     = (px[i*4+1] / 255 - MEAN[1]) / STD[1];
      t[2*n + i]   = (px[i*4]   / 255 - MEAN[2]) / STD[2];
    }
    const _t0 = performance.now();
    const dout = await detS.run({[detS.inputNames[0]]: new ort.Tensor('float32', t, [1, 3, dh, dw])});
    const prob = dout[detS.outputNames[0]].data;
    const boxes = dbBoxes(prob, dw, dh).map(b => ({     // back to source pixels
      x0: Math.max(0, (b.x0 - P) / k), y0: Math.max(0, (b.y0 - P) / k),
      x1: Math.min(W, (b.x1 - P) / k), y1: Math.min(H, (b.y1 - P) / k)}));

    self.PADDLE_T = {det: performance.now() - _t0, boxes: boxes.length};
    const _t1 = performance.now();
    // 2) recognition per box
    const out = [];
    for (const b of boxes) {
      const bw = b.x1 - b.x0, bh = b.y1 - b.y0; if (bw < 4 || bh < 4) continue;
      const rh = 48, rw = Math.max(16, Math.min(2000, Math.round(rh * bw / bh)));
      const c = new OffscreenCanvas(rw, rh), x = c.getContext('2d', {willReadFrequently: true});
      x.imageSmoothingQuality = 'high'; x.drawImage(src, b.x0, b.y0, bw, bh, 0, 0, rw, rh);
      const p = x.getImageData(0, 0, rw, rh).data, m = rw * rh, r = new Float32Array(3 * m);
      for (let i = 0; i < m; i++) {                  // BGR, (x/255 - 0.5) / 0.5
        r[i] = p[i*4+2] / 127.5 - 1; r[m + i] = p[i*4+1] / 127.5 - 1; r[2*m + i] = p[i*4] / 127.5 - 1;
      }
      const ro = await recS.run({[recS.inputNames[0]]: new ort.Tensor('float32', r, [1, 3, rh, rw])});
      const o = ro[recS.outputNames[0]], [, T, C] = o.dims, d = o.data;
      const dict = C === chars.length + 2 ? ['', ...chars, ' '] : ['', ...chars];
      let text = '', sum = 0, cnt = 0, prev = -1;
      for (let s = 0; s < T; s++) {                  // greedy CTC decode
        let bi = 0, bv = -1;
        for (let j = 0; j < C; j++) { const v = d[s*C + j]; if (v > bv) { bv = v; bi = j; } }
        if (bi !== 0 && bi !== prev) { text += dict[bi] || ''; sum += bv; cnt++; }
        prev = bi;
      }
      text = text.trim();
      if (text) out.push({text, conf: cnt ? sum / cnt : 0, x: b.x0, y: b.y0, w: bw, h: bh});
    }
    self.PADDLE_T.rec = performance.now() - _t1;
    return mergeLines(out);
  }

  // DB post-process: threshold, connected components, score, unclip (axis-aligned)
  function dbBoxes(prob, w, h) {
    const mask = new Uint8Array(w * h), lab = new Int32Array(w * h), boxes = [];
    for (let i = 0; i < w * h; i++) mask[i] = prob[i] > (self.DB_T || 0.3) ? 1 : 0;
    const stack = new Int32Array(w * h);
    let id = 0;
    for (let s = 0; s < w * h; s++) {
      if (!mask[s] || lab[s]) continue;
      id++; let sp = 0; stack[sp++] = s; lab[s] = id;
      let x0 = w, y0 = h, x1 = 0, y1 = 0, sum = 0, cnt = 0;
      while (sp) {
        const i = stack[--sp], x = i % w, y = (i / w) | 0;
        sum += prob[i]; cnt++;
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        if (x > 0 && mask[i-1] && !lab[i-1]) { lab[i-1] = id; stack[sp++] = i - 1; }
        if (x < w-1 && mask[i+1] && !lab[i+1]) { lab[i+1] = id; stack[sp++] = i + 1; }
        if (y > 0 && mask[i-w] && !lab[i-w]) { lab[i-w] = id; stack[sp++] = i - w; }
        if (y < h-1 && mask[i+w] && !lab[i+w]) { lab[i+w] = id; stack[sp++] = i + w; }
      }
      const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
      if (Math.min(bw, bh) < 3 || sum / cnt < 0.6) continue;
      const d = (self.DB_U || 1.5) * bw * bh / (2 * (bw + bh));     // unclip ratio
      boxes.push({x0: x0 - d, y0: y0 - d, x1: x1 + 1 + d, y1: y1 + 1 + d});
    }
    return boxes;
  }

  // join word boxes that sit on the same line, top-to-bottom, left-to-right
  function mergeLines(items) {
    items.sort((a, b) => (a.y + a.h / 2) - (b.y + b.h / 2));
    const lines = [];
    for (const it of items) {
      const cy = it.y + it.h / 2, L = lines.find(l => Math.abs(l.cy - cy) < Math.max(l.h, it.h) * 0.5);
      if (L) L.items.push(it); else lines.push({cy, h: it.h, items: [it]});
    }
    return lines.map(l => {
      l.items.sort((a, b) => a.x - b.x);
      const x0 = Math.min(...l.items.map(i => i.x)), y0 = Math.min(...l.items.map(i => i.y));
      const x1 = Math.max(...l.items.map(i => i.x + i.w)), y1 = Math.max(...l.items.map(i => i.y + i.h));
      const conf = l.items.reduce((s, i) => s + i.conf, 0) / l.items.length;
      return {text: l.items.map(i => i.text).join(' '), conf, x: x0, y: y0, w: x1 - x0, h: y1 - y0};
    });
  }

  self.PaddleOCR = {create};
})();
