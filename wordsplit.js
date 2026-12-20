// Put missing spaces back into OCR text: "lookthatway!C'mooon" -> "look that way! C'mooon".
// Zipf-cost word segmentation (the wordninja method) over a 126k English word list ordered by frequency.
(function () {
  let cost = null, rank = null, maxLen = 0;
  async function load(url) {
    const r = await fetch(url);
    const txt = await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).text();
    const words = txt.split('\n').filter(Boolean), L = Math.log(words.length);
    cost = new Map(); rank = new Map(); words.forEach((w, i) => { cost.set(w, Math.log((i + 1) * L)); rank.set(w, i); if (w.length > maxLen) maxLen = w.length; });
  }
  const ok = w => cost.has(w) && (w.length === 1 ? (w === 'a' || w === 'i')
    : w.length === 2 ? (rank.get(w) < 1500 || /^(oh|hi|ok|uh|um|ah|ya|yo|aw)$/.test(w)) : rank.get(w) < 25000);   // only common words may be split out
  function segment(s) {                               // best split of a lowercase letter run
    const n = s.length, best = [0], from = [0];
    for (let i = 1; i <= n; i++) {
      let bc = Infinity, bk = 1;
      for (let k = 1; k <= Math.min(i, maxLen); k++) {
        const w = s.slice(i - k, i), c = best[i - k] + (ok(w) ? cost.get(w) : 9e9);
        if (c < bc) { bc = c; bk = k; }
      }
      best[i] = bc; from[i] = bk;
    }
    const out = []; for (let i = n; i > 0; i -= from[i]) out.unshift(s.slice(i - from[i], i));
    return {words: out, cost: best[n]};
  }
  function fixRun(run) {                              // only accept clean, believable splits
    const low = run.toLowerCase();
    if (run.length < 7 || cost.has(low)) return run;
    const {words, cost: c} = segment(low);
    if (c > 5e8) return run;                          // garbled chunk -> leave it alone, don't invent words

    let p = 0; return words.map(w => { const o = run.slice(p, p + w.length); p += w.length; return o; }).join(' ');
  }
  function fix(text) {
    if (!cost) return text;
    return text
      .replace(/([!?.,])(?=[A-Za-z])/g, '$1 ')         // "way!C'mon" -> "way! C'mon"
      .replace(/[A-Za-z]{7,}/g, fixRun)
      .replace(/\s+/g, ' ').trim();
  }
  self.WordSplit = {load, fix};
})();
