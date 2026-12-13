// tinygpt.js — the Transformer Tree's model in plain JavaScript: a line-by-line port of the engine's C++
// module (aether modules/tinygpt/src/ae_tinygpt.cpp), in doubles, with the same RNG, init, forward, exact
// backward, global-norm clipping and Adam. Same seed and corpus -> the same weights as the engine.
// Character-level GPT: T=8 positions, D=8 dims, 2 heads of 4, MLP 16 (ReLU), RMSNorm (pre-attention,
// pre-MLP, final), learned positions, LM head with bias, mean cross-entropy; batch of 4 random windows.
// test_tinygpt.cjs checks the gradients against finite differences and that training lowers the loss.
(function (root) {
  "use strict";
  const T = 8, D = 8, H = 2, HD = 4, F = 16, B = 4;
  const EPS = 1e-5;
  const NAMES = ["E", "P", "g1", "Wq", "Wk", "Wv", "Wo", "g2", "W1", "b1", "W2", "b2", "gf", "Wout", "bout"];
  const DEFAULT_CORPUS = "the cat sat on the mat. the dog sat on the log. a cat and a dog sat. ";
  const M64 = (1n << 64n) - 1n;

  // splitmix64 (BigInt, exact) and Box-Muller, as in the C++ module
  function Rng(seed) { this.s = (BigInt(seed) * 0x2545F4914F6CDD1Dn + 1n) & M64; }
  Rng.prototype.next = function () {
    this.s = (this.s + 0x9E3779B97F4A7C15n) & M64;
    let z = this.s;
    z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & M64;
    z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & M64;
    return z ^ (z >> 31n);
  };
  Rng.prototype.uniform = function () { return Number(this.next() >> 11n) * (1.0 / 9007199254740992.0); };
  Rng.prototype.normal = function () {
    let u1 = this.uniform();
    const u2 = this.uniform();
    if (u1 < 1e-300) u1 = 1e-300;
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(6.283185307179586 * u2);
  };

  // one forward cache (every intermediate kept) plus its backward tensors
  function Cache(V) {
    const f = (n) => new Float64Array(n);
    this.n = 0; this.x = new Int32Array(T); this.y = new Int32Array(T);
    this.h0 = f(T * D); this.n1 = f(T * D); this.rms1 = f(T); this.q = f(T * D); this.k = f(T * D); this.v = f(T * D);
    this.s = f(H * T * T); this.a = f(H * T * T); this.z = f(T * D); this.ao = f(T * D); this.h1 = f(T * D);
    this.n2 = f(T * D); this.rms2 = f(T); this.pre = f(T * F); this.act = f(T * F); this.mo = f(T * D); this.h2 = f(T * D);
    this.nf = f(T * D); this.rmsf = f(T); this.logits = f(T * V); this.p = f(T * V); this.loss = f(T); this.mean_loss = 0;
    this.dlogits = f(T * V); this.dnf = f(T * D); this.dh2 = f(T * D); this.dh1 = f(T * D); this.dmo = f(T * D);
    this.dact = f(T * F); this.dpre = f(T * F); this.dn2 = f(T * D); this.dh0 = f(T * D); this.dao = f(T * D);
    this.dz = f(T * D); this.da = f(H * T * T); this.ds = f(H * T * T); this.dq = f(T * D); this.dk = f(T * D);
    this.dv = f(T * D); this.dn1 = f(T * D);
    this.wver = -1;
  }
  const DKEYS = ["dlogits", "dnf", "dh2", "dh1", "dmo", "dact", "dpre", "dn2", "dh0", "dao", "dz", "da", "ds", "dq", "dk", "dv", "dn1"];

  function rmsForward(x, xo, g, out, rms, t) {
    let ms = 0;
    for (let i = 0; i < D; i++) ms += x[xo + i] * x[xo + i];
    const r = Math.sqrt(ms / D + EPS);
    rms[t] = r;
    for (let i = 0; i < D; i++) out[xo + i] = x[xo + i] / r * g[i];
  }
  const xh = new Float64Array(D), dxh = new Float64Array(D);
  function rmsBackward(x, xo, r, g, go, dy, dx, dg, dgo) {
    let dot = 0;
    for (let i = 0; i < D; i++) {
      xh[i] = x[xo + i] / r;
      dxh[i] = dy[xo + i] * g[go + i];
      dg[dgo + i] += dy[xo + i] * xh[i];
      dot += dxh[i] * xh[i];
    }
    dot /= D;
    for (let i = 0; i < D; i++) dx[xo + i] += (dxh[i] - xh[i] * dot) / r;
  }

  function TinyGPT(corpus, seed) {
    this.init(corpus === undefined ? DEFAULT_CORPUS : corpus, seed === undefined ? 1 : seed);
  }

  TinyGPT.prototype.init = function (corpus, seed) {
    const seen = new Set();
    for (let i = 0; i < corpus.length; i++) seen.add(corpus.charCodeAt(i) & 255);
    if (corpus.length < T + 1) throw new Error("corpus needs at least " + (T + 1) + " characters");
    this.vocab = [...seen].sort((a, b) => a - b).map((c) => String.fromCharCode(c));
    const V = this.V = this.vocab.length;
    this.idOf = new Map(this.vocab.map((c, i) => [c, i]));
    this.data = Int32Array.from(corpus, (ch) => this.idOf.get(ch));
    this.ndata = corpus.length;
    this.corpus = corpus;
    const shape = [[V, D], [T, D], [1, D], [D, D], [D, D], [D, D], [D, D], [1, D], [D, F], [1, F], [F, D], [1, D], [1, D], [D, V], [1, V]];
    this.off = []; this.rows = []; this.cols = [];
    let o = 0;
    for (const [r, c] of shape) { this.off.push(o); this.rows.push(r); this.cols.push(c); o += r * c; }
    this.nparams = o;
    this.w = new Float64Array(o); this.g = new Float64Array(o); this.m = new Float64Array(o); this.v = new Float64Array(o);
    this.lanes = []; for (let b = 0; b < B; b++) this.lanes.push(new Cache(V));
    this.scratch = new Cache(V);
    this.lr = Math.pow(10, -2.8); this.beta1 = 0.9; this.beta2 = 0.999; this.adam_eps = 1e-8; this.clip = 1.0;
    this.wver = 0;
    this.reset(seed);
  };

  // a tensor view by name: the parameter's values (or .grad) as a subarray
  TinyGPT.prototype.param = function (name) { const p = NAMES.indexOf(name); return this.w.subarray(this.off[p], this.off[p] + this.rows[p] * this.cols[p]); };
  TinyGPT.prototype.grad = function (name) { const p = NAMES.indexOf(name); return this.g.subarray(this.off[p], this.off[p] + this.rows[p] * this.cols[p]); };

  TinyGPT.prototype.reset = function (seed) {
    this.seed = seed;
    this.rng = new Rng(seed);
    const sd = 1 / Math.sqrt(D), sf = 1 / Math.sqrt(F);
    const scale = [0.25, 0.15, -1, sd, sd, sd, sd * 0.7, -1, sd, 0, sf * 0.7, 0, -1, sd, 0];
    for (let p = 0; p < NAMES.length; p++) {
      const n = this.rows[p] * this.cols[p];
      for (let i = 0; i < n; i++) this.w[this.off[p] + i] = scale[p] < 0 ? 1 : scale[p] === 0 ? 0 : this.rng.normal() * scale[p];
    }
    this.g.fill(0); this.m.fill(0); this.v.fill(0);
    this.nlanes = 0;
    this.starts = [-1, -1, -1, -1];
    this.step = 0;
    this.loss = Math.log(this.V);
    this.grad_norm = 0; this.clip_scale = 1; this.grads_applied = true;
    this.wver++;
  };

  // forward over ids x (n <= T) with targets y (or null); fills cache c; returns the mean loss
  TinyGPT.prototype.forward = function (c, x, y, n) {
    const V = this.V, w = this.w, o = this.off;
    const E = o[0], Pp = o[1], g1 = o[2], Wq = o[3], Wk = o[4], Wv = o[5], Wo = o[6], g2 = o[7], W1 = o[8], b1 = o[9], W2 = o[10], b2 = o[11], gf = o[12], Wout = o[13], bout = o[14];
    c.n = n; c.wver = this.wver;
    for (let t = 0; t < T; t++) { c.x[t] = t < n ? x[t] : 0; c.y[t] = t < n && y ? y[t] : -1; }
    const G1 = w.subarray(g1, g1 + D), G2 = w.subarray(g2, g2 + D), GF = w.subarray(gf, gf + D);
    for (let t = 0; t < n; t++) {
      for (let d = 0; d < D; d++) c.h0[t * D + d] = w[E + c.x[t] * D + d] + w[Pp + t * D + d];
      rmsForward(c.h0, t * D, G1, c.n1, c.rms1, t);
      for (let j = 0; j < D; j++) {
        let sq = 0, sk = 0, sv = 0;
        for (let i = 0; i < D; i++) {
          const ni = c.n1[t * D + i];
          sq += ni * w[Wq + i * D + j]; sk += ni * w[Wk + i * D + j]; sv += ni * w[Wv + i * D + j];
        }
        c.q[t * D + j] = sq; c.k[t * D + j] = sk; c.v[t * D + j] = sv;
      }
    }
    const inv = 1 / Math.sqrt(HD);
    for (let h = 0; h < H; h++)
      for (let t = 0; t < n; t++) {
        const row = (h * T + t) * T;
        let mx = -1e300;
        for (let u = 0; u < T; u++) { c.s[row + u] = 0; c.a[row + u] = 0; }
        for (let u = 0; u <= t; u++) {
          let s = 0;
          for (let e = 0; e < HD; e++) s += c.q[t * D + h * HD + e] * c.k[u * D + h * HD + e];
          c.s[row + u] = s * inv;
          if (c.s[row + u] > mx) mx = c.s[row + u];
        }
        let sum = 0;
        for (let u = 0; u <= t; u++) sum += c.a[row + u] = Math.exp(c.s[row + u] - mx);
        for (let u = 0; u <= t; u++) c.a[row + u] /= sum;
        for (let e = 0; e < HD; e++) {
          let z = 0;
          for (let u = 0; u <= t; u++) z += c.a[row + u] * c.v[u * D + h * HD + e];
          c.z[t * D + h * HD + e] = z;
        }
      }
    let total = 0, counted = 0;
    for (let t = 0; t < n; t++) {
      for (let j = 0; j < D; j++) {
        let s = 0;
        for (let i = 0; i < D; i++) s += c.z[t * D + i] * w[Wo + i * D + j];
        c.ao[t * D + j] = s;
        c.h1[t * D + j] = c.h0[t * D + j] + s;
      }
      rmsForward(c.h1, t * D, G2, c.n2, c.rms2, t);
      for (let f = 0; f < F; f++) {
        let s = w[b1 + f];
        for (let i = 0; i < D; i++) s += c.n2[t * D + i] * w[W1 + i * F + f];
        c.pre[t * F + f] = s;
        c.act[t * F + f] = s > 0 ? s : 0;
      }
      for (let j = 0; j < D; j++) {
        let s = w[b2 + j];
        for (let f = 0; f < F; f++) s += c.act[t * F + f] * w[W2 + f * D + j];
        c.mo[t * D + j] = s;
        c.h2[t * D + j] = c.h1[t * D + j] + s;
      }
      rmsForward(c.h2, t * D, GF, c.nf, c.rmsf, t);
      let mx = -1e300;
      for (let k = 0; k < V; k++) {
        let s = w[bout + k];
        for (let i = 0; i < D; i++) s += c.nf[t * D + i] * w[Wout + i * V + k];
        c.logits[t * V + k] = s;
        if (s > mx) mx = s;
      }
      let sum = 0;
      for (let k = 0; k < V; k++) sum += c.p[t * V + k] = Math.exp(c.logits[t * V + k] - mx);
      for (let k = 0; k < V; k++) c.p[t * V + k] /= sum;
      c.loss[t] = 0;
      if (c.y[t] >= 0) {
        c.loss[t] = -(c.logits[t * V + c.y[t]] - mx - Math.log(sum));
        total += c.loss[t]; counted++;
      }
    }
    for (let t = n; t < T; t++) c.loss[t] = 0;
    c.mean_loss = counted ? total / counted : 0;
    return c.mean_loss;
  };

  // forward lane `lane` on the corpus window at `start` (targets = the next characters)
  TinyGPT.prototype.forwardAt = function (lane, start) {
    if (start < 0) start = 0;
    if (start > this.ndata - T - 1) start = this.ndata - T - 1;
    this.starts[lane] = start;
    return this.forward(this.lanes[lane], this.data.subarray(start, start + T), this.data.subarray(start + 1, start + 1 + T), T);
  };

  TinyGPT.prototype.randomStart = function () { return Math.floor(this.rng.uniform() * (this.ndata - T)); };

  TinyGPT.prototype.backwardLane = function (c, scale) {
    const V = this.V, n = c.n, w = this.w, g = this.g, o = this.off;
    const g1 = o[2], Wq = o[3], Wk = o[4], Wv = o[5], Wo = o[6], g2 = o[7], W1 = o[8], b1 = o[9], W2 = o[10], b2 = o[11], gf = o[12], Wout = o[13], bout = o[14];
    for (const k of DKEYS) c[k].fill(0);
    for (let t = 0; t < n; t++) {
      if (c.y[t] < 0) continue;
      for (let k = 0; k < V; k++) c.dlogits[t * V + k] = (c.p[t * V + k] - (k === c.y[t] ? 1 : 0)) * scale;
      for (let i = 0; i < D; i++) {
        let s = 0;
        for (let k = 0; k < V; k++) {
          g[Wout + i * V + k] += c.nf[t * D + i] * c.dlogits[t * V + k];
          s += w[Wout + i * V + k] * c.dlogits[t * V + k];
        }
        c.dnf[t * D + i] = s;
      }
      for (let k = 0; k < V; k++) g[bout + k] += c.dlogits[t * V + k];
    }
    for (let t = 0; t < n; t++) {
      rmsBackward(c.h2, t * D, c.rmsf[t], w, gf, c.dnf, c.dh2, g, gf);
      for (let j = 0; j < D; j++) {
        c.dh1[t * D + j] = c.dh2[t * D + j];
        c.dmo[t * D + j] = c.dh2[t * D + j];
        g[b2 + j] += c.dmo[t * D + j];
      }
      for (let f = 0; f < F; f++) {
        let s = 0;
        for (let j = 0; j < D; j++) {
          g[W2 + f * D + j] += c.act[t * F + f] * c.dmo[t * D + j];
          s += w[W2 + f * D + j] * c.dmo[t * D + j];
        }
        c.dact[t * F + f] = s;
        c.dpre[t * F + f] = c.pre[t * F + f] > 0 ? s : 0;
        g[b1 + f] += c.dpre[t * F + f];
      }
      for (let i = 0; i < D; i++) {
        let s = 0;
        for (let f = 0; f < F; f++) {
          g[W1 + i * F + f] += c.n2[t * D + i] * c.dpre[t * F + f];
          s += w[W1 + i * F + f] * c.dpre[t * F + f];
        }
        c.dn2[t * D + i] = s;
      }
      rmsBackward(c.h1, t * D, c.rms2[t], w, g2, c.dn2, c.dh1, g, g2);
      for (let j = 0; j < D; j++) { c.dh0[t * D + j] = c.dh1[t * D + j]; c.dao[t * D + j] = c.dh1[t * D + j]; }
      for (let i = 0; i < D; i++) {
        let s = 0;
        for (let j = 0; j < D; j++) {
          g[Wo + i * D + j] += c.z[t * D + i] * c.dao[t * D + j];
          s += w[Wo + i * D + j] * c.dao[t * D + j];
        }
        c.dz[t * D + i] = s;
      }
    }
    const inv = 1 / Math.sqrt(HD);
    for (let h = 0; h < H; h++)
      for (let t = 0; t < n; t++) {
        const row = (h * T + t) * T;
        let dot = 0;
        for (let u = 0; u <= t; u++) {
          let da = 0;
          for (let e = 0; e < HD; e++) {
            da += c.dz[t * D + h * HD + e] * c.v[u * D + h * HD + e];
            c.dv[u * D + h * HD + e] += c.a[row + u] * c.dz[t * D + h * HD + e];
          }
          c.da[row + u] = da;
          dot += c.a[row + u] * da;
        }
        for (let u = 0; u <= t; u++) {
          const ds = c.a[row + u] * (c.da[row + u] - dot);
          c.ds[row + u] = ds;
          for (let e = 0; e < HD; e++) {
            c.dq[t * D + h * HD + e] += ds * c.k[u * D + h * HD + e] * inv;
            c.dk[u * D + h * HD + e] += ds * c.q[t * D + h * HD + e] * inv;
          }
        }
      }
    const E = o[0], Pp = o[1];
    for (let t = 0; t < n; t++) {
      for (let i = 0; i < D; i++) {
        let s = 0;
        const ni = c.n1[t * D + i];
        for (let j = 0; j < D; j++) {
          g[Wq + i * D + j] += ni * c.dq[t * D + j];
          g[Wk + i * D + j] += ni * c.dk[t * D + j];
          g[Wv + i * D + j] += ni * c.dv[t * D + j];
          s += w[Wq + i * D + j] * c.dq[t * D + j] + w[Wk + i * D + j] * c.dk[t * D + j] + w[Wv + i * D + j] * c.dv[t * D + j];
        }
        c.dn1[t * D + i] = s;
      }
      rmsBackward(c.h0, t * D, c.rms1[t], w, g1, c.dn1, c.dh0, g, g1);
      for (let d = 0; d < D; d++) {
        g[E + c.x[t] * D + d] += c.dh0[t * D + d];
        g[Pp + t * D + d] += c.dh0[t * D + d];
      }
    }
  };

  TinyGPT.prototype.backward = function () {
    if (this.grads_applied) this.g.fill(0);
    this.grads_applied = false;
    for (let b = 0; b < this.nlanes; b++) {
      const c = this.lanes[b];
      if (c.wver !== this.wver) this.forward(c, Int32Array.from(c.x), Int32Array.from(c.y), c.n);
    }
    for (let b = 0; b < this.nlanes; b++) {
      const c = this.lanes[b];
      let k = 0;
      for (let t = 0; t < c.n; t++) k += c.y[t] >= 0 ? 1 : 0;
      if (k) this.backwardLane(c, 1 / (k * this.nlanes));
    }
  };

  TinyGPT.prototype.applyUpdate = function () {
    let ss = 0;
    for (let i = 0; i < this.nparams; i++) ss += this.g[i] * this.g[i];
    this.grad_norm = Math.sqrt(ss);
    this.clip_scale = this.grad_norm > this.clip ? this.clip / this.grad_norm : 1;
    this.step++;
    const bc1 = 1 - Math.pow(this.beta1, this.step), bc2 = 1 - Math.pow(this.beta2, this.step);
    for (let i = 0; i < this.nparams; i++) {
      const g = this.g[i] * this.clip_scale;
      this.g[i] = g;
      this.m[i] = this.beta1 * this.m[i] + (1 - this.beta1) * g;
      this.v[i] = this.beta2 * this.v[i] + (1 - this.beta2) * g * g;
      this.w[i] -= this.lr * (this.m[i] / bc1) / (Math.sqrt(this.v[i] / bc2) + this.adam_eps);
    }
    this.grads_applied = true;
    this.wver++;
  };

  TinyGPT.prototype.trainStep = function () {
    let sum = 0;
    this.nlanes = B;
    for (let b = 0; b < B; b++) sum += this.forwardAt(b, this.randomStart());
    this.loss = sum / B;
    this.grads_applied = true;
    this.backward();
    this.applyUpdate();
    return this.loss;
  };

  // next id after ids (last T used); temperature <= 0: argmax
  TinyGPT.prototype.sampleNext = function (ids, temperature) {
    let n = ids.length;
    if (n <= 0) { ids = [0]; n = 1; }
    if (n > T) { ids = ids.slice(n - T); n = T; }
    const c = this.scratch, V = this.V;
    this.forward(c, ids, null, n);
    let mx = -1e300, best = 0;
    for (let k = 0; k < V; k++) {
      if (c.logits[(n - 1) * V + k] > c.logits[(n - 1) * V + best]) best = k;
      if (c.logits[(n - 1) * V + k] > mx) mx = c.logits[(n - 1) * V + k];
    }
    if (temperature <= 0) return best;
    const pr = new Float64Array(V);
    let sum = 0;
    for (let k = 0; k < V; k++) sum += pr[k] = Math.exp((c.logits[(n - 1) * V + k] - mx) / Math.max(temperature, 1e-6));
    const r = this.rng.uniform() * sum;
    let acc = 0;
    for (let k = 0; k < V; k++) { acc += pr[k]; if (r < acc) return k; }
    return V - 1;
  };

  TinyGPT.prototype.batchLoss = function () {
    let sum = 0;
    for (let b = 0; b < this.nlanes; b++) { const l = this.lanes[b]; sum += this.forward(this.scratch, l.x, l.y, l.n); }
    return this.nlanes ? sum / this.nlanes : 0;
  };

  // finite-difference check of every parameter's gradient on the current batch
  TinyGPT.prototype.checkGradients = function (h) {
    const r = { max_abs: 0, max_rel: 0, checked: 0 };
    this.grads_applied = true;
    this.backward();
    for (let i = 0; i < this.nparams; i++) {
      const keep = this.w[i];
      this.w[i] = keep + h; const lp = this.batchLoss();
      this.w[i] = keep - h; const lm = this.batchLoss();
      this.w[i] = keep;
      const num = (lp - lm) / (2 * h), ana = this.g[i];
      const abs = Math.abs(num - ana), den = Math.abs(num) + Math.abs(ana);
      if (abs > r.max_abs) r.max_abs = abs;
      if (den > 1e-7 && abs / den > r.max_rel) r.max_rel = abs / den;
      r.checked++;
    }
    return r;
  };

  TinyGPT.T = T; TinyGPT.D = D; TinyGPT.H = H; TinyGPT.F = F; TinyGPT.B = B;
  TinyGPT.NAMES = NAMES; TinyGPT.DEFAULT_CORPUS = DEFAULT_CORPUS;
  if (typeof module !== "undefined" && module.exports) module.exports = TinyGPT;
  else root.TinyGPT = TinyGPT;
})(this);
