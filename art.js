/*
  Generative art for the site. No libraries.

  Any <canvas data-art="..."> on a page gets drawn automatically:
    data-art="tree" | "dither" | "loss"
    data-seed="7"      same seed = same picture (leave out for a new one every visit)
    data-ratio="0.7"   height = width x ratio (otherwise the CSS height is used)
  Clicking a tree or dither canvas draws a new one.

  Index rows with data-art / data-seed show a preview that follows the cursor.
*/

function rng(seed) {                     // mulberry32: tiny seeded random
  let a = seed >>> 0;
  return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

function sizeCanvas(c, w, h) {
  const d = window.devicePixelRatio || 1;
  c.width = Math.round(w * d); c.height = Math.round(h * d);
  c.style.height = h + "px";
}

function drawTree(c, seed) {
  const g = c.getContext("2d"), W = c.width, H = c.height, r = rng(seed);
  g.fillStyle = "#fff"; g.fillRect(0, 0, W, H);
  g.strokeStyle = "#111"; g.lineCap = "round";
  const branch = (x, y, len, ang, depth, w) => {
    const x2 = x + Math.cos(ang) * len, y2 = y + Math.sin(ang) * len;
    g.lineWidth = w; g.beginPath(); g.moveTo(x, y); g.lineTo(x2, y2); g.stroke();
    if (depth <= 0 || len < 2) return;
    const kids = r() < 0.35 ? 3 : 2;
    for (let i = 0; i < kids; i++)
      branch(x2, y2, len * (0.62 + r() * 0.18), ang + (r() - 0.5) * 1.3, depth - 1, w * 0.7);
  };
  branch(W / 2, H, Math.min(W, H) * 0.27, -Math.PI / 2, 8, Math.max(1, Math.min(W, H) / 70));
}

const BAYER = (() => {                   // 8x8 ordered-dither threshold matrix
  let m = [[0]];
  while (m.length < 8) {
    const s = m.length, o = [];
    for (let y = 0; y < 2 * s; y++) { o[y] = [];
      for (let x = 0; x < 2 * s; x++)
        o[y][x] = 4 * m[y % s][x % s] + [[0, 2], [3, 1]][(y / s) | 0][(x / s) | 0]; }
    m = o;
  }
  return m;
})();

function drawDither(c, seed) {
  const r = rng(seed), px = 3;
  const w = Math.ceil(c.width / px), h = Math.ceil(c.height / px);
  const blobs = Array.from({ length: 5 }, () => ({ x: r(), y: r(), s: 0.08 + r() * 0.25, a: r() * 1.4 - 0.4 }));
  const tilt = r() * 2 - 1;
  const img = new ImageData(w, h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const u = x / w, v = y / h;
    let f = 0.55 + 0.25 * tilt * (u - 0.5) - 0.2 * (v - 0.5);
    for (const b of blobs) f -= b.a * Math.exp(-((u - b.x) ** 2 + (v - b.y) ** 2) / (2 * b.s * b.s));
    const on = f > (BAYER[y % 8][x % 8] + 0.5) / 64 ? 255 : 17;
    const i = (y * w + x) * 4; img.data[i] = img.data[i + 1] = img.data[i + 2] = on; img.data[i + 3] = 255;
  }
  const tmp = document.createElement("canvas"); tmp.width = w; tmp.height = h;
  tmp.getContext("2d").putImageData(img, 0, 0);
  const g = c.getContext("2d"); g.imageSmoothingEnabled = false;
  g.drawImage(tmp, 0, 0, w * px, h * px);
}

function drawLoss(c) {                   // placeholder figure: swap for your real loss curves
  const g = c.getContext("2d"), W = c.width, H = c.height, d = window.devicePixelRatio || 1;
  g.fillStyle = "#fff"; g.fillRect(0, 0, W, H);
  g.strokeStyle = "#ececec"; g.lineWidth = d; g.beginPath(); g.moveTo(0, H - d); g.lineTo(W, H - d); g.stroke();
  const curve = (k, spike, dash) => {
    g.setLineDash(dash.map(v => v * d)); g.strokeStyle = "#111"; g.lineWidth = 1.5 * d; g.beginPath();
    for (let i = 0; i <= 200; i++) {
      const t = i / 200, s = spike && Math.abs(t - 0.32) < 0.02 ? 0.25 : 0;
      const y = 0.12 + 0.78 * Math.exp(-k * t) + s + 0.012 * Math.sin(i * 1.7);
      g[i ? "lineTo" : "moveTo"](t * W, (1 - y) * (H - 4 * d) + 2 * d);   // high loss at the top
    }
    g.stroke(); g.setLineDash([]);
  };
  curve(5, true, [4, 4]); curve(6, false, []);
}

const DRAW = { tree: drawTree, dither: drawDither, loss: drawLoss };

function draw(c, art, seed) { (DRAW[art] || drawDither)(c, seed); }

/* every <canvas data-art> on the page */
document.querySelectorAll("canvas[data-art]").forEach(c => {
  const art = c.dataset.art;
  let seed = c.dataset.seed ? +c.dataset.seed : (Math.random() * 1e9) | 0;
  const w = c.clientWidth, h = c.dataset.ratio ? Math.round(w * +c.dataset.ratio) : c.clientHeight;
  sizeCanvas(c, w, h); draw(c, art, seed);
  if (art !== "loss") { c.style.cursor = "pointer"; c.addEventListener("click", () => draw(c, art, ++seed)); }
});

/* hover previews on index rows that have data-art */
const rows = document.querySelectorAll(".row[data-art]");
if (rows.length) {
  const peek = document.createElement("canvas"); peek.id = "peek"; document.body.appendChild(peek);
  sizeCanvas(peek, 160, 160);
  rows.forEach(row => {
    row.addEventListener("mouseenter", () => { draw(peek, row.dataset.art, +row.dataset.seed || 1); peek.classList.add("on"); });
    row.addEventListener("mouseleave", () => peek.classList.remove("on"));
    row.addEventListener("mousemove", ev => {
      // sit above the cursor so the hovered row stays readable; drop below if there's no room
      const x = Math.min(ev.clientX + 24, innerWidth - 172);
      const y = ev.clientY - 184 >= 12 ? ev.clientY - 184 : ev.clientY + 24;
      peek.style.transform = `translate(${x}px, ${y}px)`;
    });
  });
}
