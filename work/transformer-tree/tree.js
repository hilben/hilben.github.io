// Transformer Tree, live INK view: the real tiny GPT (tinygpt.js) trains in the browser and is drawn as the 1-bit
// INK tree. Two passes, the same as the engine:
//   1. scene: every value as a coloured mark (cubes, bars, lines) on black, colour = what kind of value, brightness
//      = how big (look.luau / paint.luau rules), into an offscreen canvas;
//   2. post: an 11 px cell grid; each cell takes its brightest of 5 taps, finds the nearest palette colour (= the
//      kind) and its brightness step (0..4), and draws that kind's shape in black on white (shaders/led.slang, ink()).
// Text (labels, letters, the ticker) is a 4 px block-font layer on top. Positions come from layout.js, exported from
// the engine (tools/export_layout.py), so this view cannot drift from the game's.
(function () {
  "use strict";
  const L = unpack(window.TT_LAYOUT);
  const W = L.w, H = L.h, T = L.T, D = L.D, F = L.F;

  // layout.js is stored compact (tools/export_layout.py): integer half pixels, marks grouped by tensor, fan lines
  // left out. Unpack it into one record per mark, branch segment, thread, fan line and label.
  function unpack(C) {
    const q = 1 / C.Q, s = 1 / C.S, elems = [], at = {};
    for (const g of C.groups) {                  // groups come far to near; marks keep that order
      const n = g.xy.length / 2, one = g.hs.length === 2;
      for (let k = 0; k < n; k++) {
        const e = { kind: g.k, name: g.n, sp: g.s || "-",
          i: g.c ? Math.floor(k / g.c) : g.ij[2 * k], j: g.c ? k % g.c : g.ij[2 * k + 1],
          x: g.xy[2 * k] * q, y: g.xy[2 * k + 1] * q,
          hx: (one ? g.hs[0] : g.hs[2 * k]) * s, hy: (one ? g.hs[1] : g.hs[2 * k + 1]) * s };
        if (g.e) { e.ex = g.e[2 * k] * s; e.ey = g.e[2 * k + 1] * s; }
        elems.push(e);
        if (e.sp === "-") at[e.name + "," + e.i + "," + e.j] = e;
      }
    }
    const branches = [];                         // one polyline per lane: x0 y0, then span x y per segment
    C.branches.forEach((b, t) => {
      const p = b.p;
      let px = p[0] * q, py = p[1] * q;
      for (let k = 2; k + 2 < p.length; k += 3) {
        const x = p[k + 1] * q, y = p[k + 2] * q;
        branches.push([t, p[k], px, py, x, y, b.w * s]);
        px = x; py = y;
      }
    });
    const threads = C.threads.map(([h, t, u, w, pts]) => ({ h, t, u, w: w * s, pts: pts.map((v) => v * q) }));
    const fans = [];                             // MLP fan lines run mark to mark: n2 -> act (W1), act -> mo (W2)
    for (let t = 0; t < C.T; t++) {
      for (let a = 0; a < C.D; a++) for (let b = 0; b < C.F; b++) {
        const A = at["n2," + t + "," + a], B = at["act," + t + "," + b];
        fans.push([1, t, a, b, A.x, A.y, B.x, B.y]);
      }
      for (let a = 0; a < C.F; a++) for (let b = 0; b < C.D; b++) {
        const A = at["act," + t + "," + a], B = at["mo," + t + "," + b];
        fans.push([2, t, a, b, A.x, A.y, B.x, B.y]);
      }
    }
    const labels = C.labels.map(([x, y, ax, ay, str]) => ({ x, y, ax, ay, s: str }));   // exact pixels
    const lanes = C.lanes;
    return { w: C.w, h: C.h, T: C.T, D: C.D, F: C.F, V: C.V, font: C.font, elems, branches, threads, fans, labels, lanes };
  }

  // ---- style: INK (records/styles/ink.toml) ------------------------------------------------------------------
  const hex = (s) => [parseInt(s.slice(1, 3), 16) / 255, parseInt(s.slice(3, 5), 16) / 255, parseInt(s.slice(5, 7), 16) / 255];
  // palette in classification order, shape id (look.luau SHAPES), outline flag
  const PAL = [
    ["act_pos", "#f3e2c0", 0, false], ["act_neg", "#f19ab0", 0, true],
    ["w_pos", "#e9b72e", 1, false], ["w_neg", "#6e7a34", 1, true],
    ["g_pos", "#f0862a", 2, false], ["g_neg", "#86b39c", 9, false],
    ["head0", "#e2412f", 4, false], ["head1", "#c05a86", 8, false],
    ["highlight", "#4f87b5", 10, false], ["land_lo", "#3fb0a3", 7, false], ["land_hi", "#6a5aa8", 11, false],
  ].map(([name, c, shape, outline]) => ({ name, c: hex(c), shape, outline }));
  const COL = {}; for (const p of PAL) COL[p.name] = p.c;
  const GAIN = { act: 1.0, weight: 2.2, grad: 0.7, prob: 1.0, rms: 0.5 };
  const P = 11, LEVELS = 4, TP = 4;          // cell pitch, brightness steps, text pitch (px)
  const FAN = 0.9, FAN_PX = 0.8;

  // ---- model -------------------------------------------------------------------------------------------------
  const STEPS_PER_FRAME = 3, READ_RATE = 8, RUN_STEPS = 1800;
  let seed = 1;
  const m = new TinyGPT(TinyGPT.DEFAULT_CORPUS, seed);
  const lnV = Math.log(m.V);
  let avg = lnV, cursor = 0;
  const view = m.lanes[0];                   // the shown window lives in lane 0 after forwardAt
  let shown = -1;

  // ticker: the next character vs the model's best guess, one column per window it reads
  const ticker = [];
  function tick(start) {
    if (start === shown) return;
    shown = start;
    let best = 0;
    for (let c = 1; c < m.V; c++) if (view.p[7 * m.V + c] > view.p[7 * m.V + best]) best = c;
    const y = view.y[7];
    ticker.push({ actual: m.vocab[y], guess: m.vocab[best], hit: best === y });
    if (ticker.length > 400) ticker.shift();
  }

  function advance(dt) {
    if (m.step >= RUN_STEPS) {               // start over from noise, with a new seed so no two runs match
      seed += 1; m.reset(seed); avg = lnV; ticker.length = 0; shown = -1;
    }
    for (let s = 0; s < STEPS_PER_FRAME; s++) { m.trainStep(); avg = avg * 0.98 + m.loss * 0.02; }
    cursor += dt * READ_RATE;
    const start = Math.floor(cursor) % Math.max(1, m.ndata - 9);
    m.forwardAt(0, start);
    tick(start);
  }

  // ---- scene pass --------------------------------------------------------------------------------------------
  const scene = document.createElement("canvas");
  scene.width = W; scene.height = H;
  const sx = scene.getContext("2d", { willReadFrequently: true });
  const rgb = (c, k) => `rgb(${Math.round(c[0] * k * 255)},${Math.round(c[1] * k * 255)},${Math.round(c[2] * k * 255)})`;
  function valueColor(v, kind) {           // look.value: colour by kind and sign, brightness tanh(|v| * gain)
    const k = kind === "prob" ? Math.min(1, Math.max(0, v)) : Math.tanh(Math.abs(v) * GAIN[kind]);
    let c;
    if (kind === "weight") c = v >= 0 ? COL.w_pos : COL.w_neg;
    else if (kind === "grad") c = v >= 0 ? COL.g_pos : COL.g_neg;
    else c = v >= 0 ? COL.act_pos : COL.act_neg;
    return rgb(c, k);
  }
  const rowRms = (a, i) => { let s = 0; for (let d = 0; d < D; d++) s += a[i * D + d] * a[i * D + d]; return Math.sqrt(s / D); };
  const ELEMS = L.elems;                                       // already far to near (painter's order)
  const pIndex = {}; TinyGPT.NAMES.forEach((n, i) => { pIndex[n] = i; });
  const NAMES_WIDTH = { act: F, p: null };                    // cache widths; p is V wide, the rest D

  function drawScene() {
    sx.globalCompositeOperation = "source-over";
    sx.fillStyle = "#000"; sx.fillRect(0, 0, W, H);
    sx.globalCompositeOperation = "lighter";                  // lines add up, as in the engine
    sx.lineCap = "butt";
    // branches: the lane's RMS at that stage (rms1 before add1, rms2 before add2, then rmsf)
    for (const [t, span, ax, ay, bx, by, w] of L.branches) {
      const r = span < 6 ? view.rms1[t] : span < 10 ? view.rms2[t] : view.rmsf[t];
      sx.strokeStyle = rgb(COL.act_pos, Math.tanh(r * GAIN.rms) * 0.55);
      sx.lineWidth = Math.max(w, 1);
      sx.beginPath(); sx.moveTo(ax, ay); sx.lineTo(bx, by); sx.stroke();
    }
    // attention threads: brightness = attention weight a[h][t][u]
    for (const th of L.threads) {
      const a = view.a[(th.h * T + th.t) * T + th.u];
      if (a < 0.004) continue;
      sx.strokeStyle = rgb(th.h === 0 ? COL.head0 : COL.head1, a);
      sx.lineWidth = Math.max(th.w, 1);
      const p = th.pts;
      sx.beginPath(); sx.moveTo(p[0], p[1]);
      for (let i = 2; i < p.length; i += 2) sx.lineTo(p[i], p[i + 1]);
      sx.stroke();
    }
    // MLP fan: each line is one product term (n2 * W1 in, act * W2 out), scaled by the lane's largest term, squared
    const W1 = m.param("W1"), W2 = m.param("W2");
    const term = (dir, t, a, b) => dir === 1 ? view.n2[t * D + a] * W1[a * F + b] : view.act[t * F + a] * W2[a * D + b];
    const mx = new Float64Array(T * 2);
    for (const [dir, t, a, b] of L.fans) { const v = Math.abs(term(dir, t, a, b)); if (v > mx[t * 2 + dir - 1]) mx[t * 2 + dir - 1] = v; }
    sx.lineWidth = FAN_PX < 1 ? 1 : FAN_PX;
    for (const [dir, t, a, b, ax, ay, bx, by] of L.fans) {
      const v = term(dir, t, a, b), n = mx[t * 2 + dir - 1];
      const k = n > 0 ? (Math.abs(v) / n) ** 2 * FAN : 0;
      if (k < 0.02) continue;
      sx.strokeStyle = rgb(v >= 0 ? COL.act_pos : COL.act_neg, k * FAN_PX);
      sx.beginPath(); sx.moveTo(ax, ay); sx.lineTo(bx, by); sx.stroke();
    }
    // cubes, bars, the loss pillar: opaque, far to near
    sx.globalCompositeOperation = "source-over";
    for (const e of ELEMS) {
      if (e.sp === "bar") {                                   // next-character probability, the true one highlighted
        const p = view.p[e.i * m.V + e.j];
        const len = Math.max(0.004, p * 1.6) * e.ex;
        sx.fillStyle = e.j === view.y[e.i] ? rgb(COL.highlight, 0.3 + 0.7 * p) : valueColor(p, "prob");
        sx.fillRect(e.x, e.y - e.hy, Math.max(1, len), 2 * e.hy);
      } else if (e.sp === "pillar") {                         // running-average loss, as a share of ln V
        const f = Math.min(1.5, Math.max(0, avg / lnV));
        const h = Math.max(0.02, 4 * f) * e.ey;
        sx.fillStyle = valueColor(f, "prob");
        sx.fillRect(e.x - e.hx, Math.min(e.y, e.y + h), 2 * e.hx, Math.abs(h));
      } else if (e.sp === "loss") {                           // per-lane loss cube: size grows with the loss
        const f = Math.min(1.5, Math.max(0, view.loss[e.i] / lnV));
        const s = (0.12 + 0.3 * f) / 0.3 * e.hx;
        sx.fillStyle = valueColor(f, "prob");
        sx.fillRect(e.x - s, e.y - s, 2 * s, 2 * s);
      } else {
        let v, kind = e.kind;
        if (e.sp === "rms_row") v = rowRms(view[e.name], e.i);
        else if (kind === "weight") { const pi = pIndex[e.name]; v = m.w[m.off[pi] + e.i * m.cols[pi] + e.j]; }
        else v = view[e.name][e.i * (NAMES_WIDTH[e.name] || D) + e.j];
        sx.fillStyle = valueColor(v, kind);
        sx.fillRect(e.x - e.hx, e.y - e.hy, 2 * e.hx, 2 * e.hy);
      }
    }
  }

  // ---- text layer: 3x5 block font on a 4 px grid (0 none, 1 ink, 2 paper) -----------------------------------
  const TW = Math.ceil(W / TP), TH = Math.ceil(H / TP);
  const tgrid = new Uint8Array(TW * TH);
  const glyph = (ch) => L.font[ch.toUpperCase()] || L.font["?unknown"];
  function text(s, px, py, ink, ax, ay) {
    const x0 = Math.floor(px / TP - (s.length * 4 - 1) * ax + 0.5);
    const y0 = Math.floor(py / TP - 5 * ay + 0.5);
    for (let i = 0; i < s.length; i++) {
      const g = glyph(s[i]);
      for (let r = 0; r < 5; r++) for (let c = 0; c < 3; c++) {
        if (!(g[r] & (1 << (2 - c)))) continue;
        const x = x0 + i * 4 + c, y = y0 + r;
        if (x >= 0 && y >= 0 && x < TW && y < TH) tgrid[y * TW + x] = ink;
      }
    }
  }
  function char(ch, px, py, ink) {         // one model character, centred; space has its own glyph
    if (ch === " ") { const g = L.font[" "]; L.font[" "] = L.font.SP; text(" ", px, py, ink, 0.5, 0.5); L.font[" "] = g; }
    else text(ch, px, py, ink, 0.5, 0.5);
  }
  function block(px, py, w, h, ink) {
    const x0 = Math.floor(px / TP - w / 2 + 0.5), y0 = Math.floor(py / TP - h / 2 + 0.5);
    for (let y = y0; y < y0 + h; y++) for (let x = x0; x < x0 + w; x++)
      if (x >= 0 && y >= 0 && x < TW && y < TH) tgrid[y * TW + x] = ink;
  }
  function drawText() {
    tgrid.fill(0);
    for (const l of L.labels) text(l.s, l.x, l.y, 1, l.ax, l.ay);
    for (let t = 0; t < T; t++) {
      const [ix, iy, px, py] = L.lanes[t];
      char(m.vocab[view.x[t]], ix, iy, 1);
      let best = 0;
      for (let c = 1; c < m.V; c++) if (view.p[t * m.V + c] > view.p[t * m.V + best]) best = c;
      if (best === view.y[t]) { block(px, py, 4, 7, 1); char(m.vocab[best], px, py, 2); }   // right: inverted
      else char(m.vocab[best], px, py, 1);
    }
    // ticker (ticker.luau): NEXT over GUESS, right guesses as inverted blocks
    const adv = 16, rowH = 32, margin = 36, labelW = 7 * adv, yBottom = H - 14 * 1.5;
    const fit = Math.max(1, Math.floor((W - 2 * margin - labelW) / adv));
    const first = Math.max(0, ticker.length - fit);
    const yGuess = yBottom - rowH * 0.5, yActual = yGuess - rowH;
    if (ticker.length) { text("NEXT", margin, yActual, 1, 0, 0.5); text("GUESS", margin, yGuess, 1, 0, 0.5); }
    for (let i = first; i < ticker.length; i++) {
      const c = ticker[i], x = margin + labelW + (i - first) * adv + adv / 2;
      char(c.actual, x, yActual, 1);
      if (c.hit) { block(x, yGuess, 4, 7, 1); char(c.guess, x, yGuess, 2); }
      else char(c.guess, x, yGuess, 1);
    }
  }

  // ---- post pass: 1-bit cells (led.slang ink()) -------------------------------------------------------------
  const out = document.getElementById("tt");
  out.width = W; out.height = H;
  const ox = out.getContext("2d");
  const img = ox.createImageData(W, H);
  const px32 = new Uint32Array(img.data.buffer);
  const INK = 0xff000000, PAPER = 0xffffffff;
  const CW = Math.ceil(W / P), CH = Math.ceil(H / P);
  const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
  const bayer = (x, y) => (BAYER[(y & 3) * 4 + (x & 3)] + 0.5) / 16;
  const frac = (v) => v - Math.floor(v);
  function cover(sh, qx, qy, x, y, a, k) {
    const ax = Math.abs(qx), ay = Math.abs(qy), r = Math.hypot(qx, qy), mx = Math.max(ax, ay);
    switch (sh) {
      case 0: return r <= 0.44 * a;                                                   // circle
      case 1: return mx <= 0.47 * a;                                                  // square
      case 2: return (ax <= 0.12 && ay <= 0.47 * a) || (ay <= 0.12 && ax <= 0.47 * a); // cross
      case 3: return r <= 0.44 && r >= 0.44 - 0.2 * a;                                // ring
      case 4: return mx <= 0.47 && frac(qx * 4 + 0.5) <= 0.15 + 0.5 * a;              // stripes
      case 7: return bayer(x, y) <= k;                                                // dither
      case 8: return mx <= 0.47 && frac(qy * 4 + 0.5) <= 0.15 + 0.5 * a;              // hstripes
      case 9: return mx <= 0.47 * a && (Math.abs(qx - qy) <= 0.11 || Math.abs(qx + qy) <= 0.11); // xcross
      case 10: return r > 0.16;                                                       // invert
      case 11: return bayer(x, y) <= k * 0.9 && frac(y * 0.25) <= 0.5;                // dither_lines
    }
    return false;
  }
  function post() {
    const src = sx.getImageData(0, 0, W, H).data;
    px32.fill(PAPER);
    const TAP = [[0, 0], [-0.3, -0.3], [0.3, -0.3], [-0.3, 0.3], [0.3, 0.3]];
    for (let cy = 0; cy < CH; cy++) for (let cx = 0; cx < CW; cx++) {
      // brightest of 5 taps (lum = max channel)
      let br = 0, bg = 0, bb = 0, bl = -1;
      for (const [ox_, oy_] of TAP) {
        const x = Math.min(W - 1, Math.floor((cx + 0.5 + ox_) * P)), y = Math.min(H - 1, Math.floor((cy + 0.5 + oy_) * P));
        const o = (y * W + x) * 4, r = src[o] / 255, g = src[o + 1] / 255, b = src[o + 2] / 255;
        const l = Math.max(r, g, b);
        if (l > bl) { bl = l; br = r; bg = g; bb = b; }
      }
      if (bl < 0.01) continue;
      // nearest palette colour c ~ k * p
      let best = -1, be = 1e9, s = 0;
      for (let i = 0; i < PAL.length; i++) {
        const p = PAL[i].c, pp = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        const k = Math.min(1, Math.max(0, (br * p[0] + bg * p[1] + bb * p[2]) / pp));
        const e = Math.hypot(br - p[0] * k, bg - p[1] * k, bb - p[2] * k);
        if (e < be) { be = e; best = i; s = k; }
      }
      const k = Math.floor(s * LEVELS + 0.5) / LEVELS;
      if (best < 0 || k <= 0.01) continue;
      const { shape, outline } = PAL[best];
      let a = Math.sqrt(k);
      if (outline) a = Math.max(a, 0.55);
      const x0 = cx * P, y0 = cy * P;
      for (let y = y0; y < Math.min(H, y0 + P); y++) for (let x = x0; x < Math.min(W, x0 + P); x++) {
        const qx = (x + 0.5 - (cx + 0.5) * P) / P, qy = (y + 0.5 - (cy + 0.5) * P) / P;
        let c = cover(shape, qx, qy, x + 0.5, y + 0.5, a, k);
        if (c && outline) c = !cover(shape, qx, qy, x + 0.5, y + 0.5, Math.max(0, a - 0.3), k);
        if (c) px32[y * W + x] = INK;
      }
    }
    // text over the cells: solid 4x4 blocks
    for (let ty = 0; ty < TH; ty++) for (let tx = 0; tx < TW; tx++) {
      const t = tgrid[ty * TW + tx];
      if (!t) continue;
      const col = t === 1 ? INK : PAPER;
      for (let y = ty * TP; y < Math.min(H, ty * TP + TP); y++) for (let x = tx * TP; x < Math.min(W, tx * TP + TP); x++) px32[y * W + x] = col;
    }
    ox.putImageData(img, 0, 0);
  }

  // ---- loop --------------------------------------------------------------------------------------------------
  const still = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let last = performance.now();
  const prof = { model: 0, scene: 0, text: 0, post: 0 };   // ms per pass, last frame
  function frame(now) {
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    const t0 = performance.now(); advance(dt);
    const t1 = performance.now(); drawScene();
    const t2 = performance.now(); drawText();
    const t3 = performance.now(); post();
    const t4 = performance.now();
    prof.model = t1 - t0; prof.scene = t2 - t1; prof.text = t3 - t2; prof.post = t4 - t3;
    if (!still) requestAnimationFrame(frame);
  }
  // ?warm=N pre-trains N steps before the first frame (the ticker fills as if it had been watched at 30 fps)
  const warm = Number(new URLSearchParams(location.search).get("warm")) || (still ? 1200 : 0);
  for (let i = 0; i < Math.ceil(warm / STEPS_PER_FRAME); i++) advance(1 / 30);
  const render = () => { drawScene(); drawText(); post(); };
  render();
  requestAnimationFrame(frame);
  window.TT_LIVE = { model: m, ticker, avg: () => avg, prof, render };
})();
