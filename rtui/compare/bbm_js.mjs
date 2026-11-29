// 체결 버블(bubble_map.js) 정답지: 원본 파일을 가짜 전역·가짜 캔버스에서 그대로 돌려 drawInto(큰 화면) 가 낸 캔버스 명령(칠·테·선·원·둥근 상자·글·바탕 테 + 그때의 색·불투명·굵기·점선·자르기)과
// 상태 글(#bubbleMapStatus)을 fixture/bbm_js.json 으로 · 같은 입력은 fixture/bbm_in.json. rtui/src/bbm.rs 시험 js_parity 가 맞댄다. 숫자는 전부 지어낸 값(바깥 접속 없음).
// 색 = css 토큰 이름(--good 등) · --bbm-* 만 styles.css 값(원본이 rgb() 로 풀어 쓴다) · 글 폭 = 지어낸 폭(글자 수 × 크기 × .55 + 굵기/1000 -- fpd 와 같은 꼴) · 시각 = TZ=Asia/Seoul.
// 실행: TZ=Asia/Seoul node rtui/compare/bbm_js.mjs   · BBM_JS=<bubble_map.js 사본> · IN·OUT=<경로> 로 변이 시험
import fs from "node:fs";
const here = new URL(".", import.meta.url).pathname;
const src0 = fs.readFileSync(process.env.BBM_JS || here + "../../dashboard/live/bubble_map.js", "utf8");
const hook = "  window.fpBubbleActive = function () { return S.on; };";
if (!src0.includes(hook)) throw "hook";
const src = src0.replace(hook, hook + " window.__S = S; window.__VM = VM; window.__drawInto = drawInto; window.__setView = setView; window.__zoomAt = zoomAt; window.__panPx = panPx; window.__resetView = resetView; window.__timeAt = timeAt;");
const BBM = { "--bbm-bg": "14 30 44", "--bbm-price": "255 255 255", "--bbm-h0": "18 40 58", "--bbm-h1": "24 92 138", "--bbm-h2": "60 140 190", "--bbm-h3": "150 175 190", "--bbm-h4": "226 196 64", "--bbm-h5": "232 128 48", "--bbm-h6": "214 58 44" };

// ── 지어낸 입력 ──
let seed = 7;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
const END = 1795000000;
function tape(o) {   // [초, 가격 칸, 매수 수량, 매도 수량] -- 가격 = 칸 × bucket
  const rows = [], bk = o.bucket;
  let p = o.p0;
  for (let t = END - 1800; t <= END; t++) {
    p *= 1 + (rnd() - 0.5) * o.vol;
    if (rnd() < o.dens) {
      const n = 1 + Math.floor(rnd() * 3);
      for (let j = 0; j < n; j++) {
        const big = rnd() < o.big, q = (big ? 20 + rnd() * 150 : rnd() * 6) / o.p0 * 3000;
        const buy = rnd() < 0.5;
        rows.push([t, Math.round(p * (1 + (rnd() - 0.5) * 0.0004) / bk), Math.round((buy ? q : q * rnd() * 0.3) * 1e4) / 1e4, Math.round((buy ? q * rnd() * 0.3 : q) * 1e4) / 1e4]);
      }
    }
  }
  (o.steps || []).forEach((st, i) => { for (let j = 0; j < 4; j++) rows.push([END - 12 - i * 8 + j, Math.round((o.p0 + j * st) / bk), 60 / o.p0 * 3000, 1]); });   // 금액 글 겹침 문턱(세로 14px) 근처 간격들
  for (const c of o.cluster || []) for (let j = 0; j < 6; j++) rows.push([END - c + j, Math.round(o.p0 / bk) + j, 60 / o.p0 * 3000, 1]);   // 겹치는 큰 체결(금액 글 생략)
  rows.sort((a, b) => a[0] - b[0]);
  return { rows, p };
}
function ras(o, cols, dt, t0) {
  const bs = o.bs, mid = [], nb = 32, blo = Math.floor(o.p0 * 0.998 / bs), q = [];
  let p = o.p0;
  for (let c = 0; c < cols; c++) {
    p *= 1 + (rnd() - 0.5) * o.vol * Math.sqrt(dt);
    mid.push(c === cols - 1 && o.midZero ? 0 : Math.fround(p));
    for (let j = 0; j < nb; j++) q.push(rnd() < 0.3 ? 0 : Math.floor(rnd() * 256) - 128);
  }
  return { t0, dt, cols, bs, blo, nb, q, mid };
}
const SR = { res: [{ price: 3006, weight_pct: 0.4 }, { price: 3012, weight_pct: 0.05 }, { price: 3100 }], sup: [{ price: 2950, weight_pct: 0.9 }, { price: 2995, weight_pct: 0.2 }, { price: 0 }] };
const base = { asset: "eth", W: 1400, H: 760, span: 180, back: 0, p0: 3000, bucket: 0.05, bs: 0.5, vol: 0.0004, dens: 0.6, big: 0.05, sc: 1, fine: true, coarse: true, fineLag: 0, none: false, full: true, sr: SR };
const CASES = [
  {},
  { span: 600, back: 300, big: 0.1 },
  { fine: false, coarse: false, sr: null },
  { span: 20, dens: 0.9 },
  { none: true, fine: false, coarse: false, dens: 0 },
  { full: false, dens: 0 },
  { W: 500, H: 560, span: 90 },
  { asset: "xrp", p0: 0.62, bucket: 0.00001, bs: 0.0001, sc: 0.07, span: 1800, dens: 0.15, sr: null },
  { back: 1400, span: 120, dens: 0.004, coarse: true, fine: false },
  { cluster: [40, 41, 10, 2], span: 120 },
  { fineLag: 30, coarse: false, midZero: true, span: 240 },
  { span: 180, W: 1700, H: 900, vol: 0.002, sr: { res: [{ price: 2990, weight_pct: 1.5 }], sup: [{ price: 3300 }] } },
  { span: 45, back: 0.5, big: 0.3 },
  { fine: false, coarse: false, vol: 0, dens: 0.3, big: 0, sr: null },
  { span: 120, vol: 0, big: 0, dens: 0.2, bucket: 0.01, steps: [0.05, 0.06, 0.07, 0.08, 0.1, 0.2], fine: false, coarse: false },
].map((c) => ({ ...base, ...c }));

// ── 가짜 캔버스 ──
const fw = (s, z, wt) => s.length * z * 0.55 + wt / 1000;
function fakeCtx(ops) {
  const st = { fillStyle: "#000", strokeStyle: "#000", globalAlpha: 1, lineWidth: 1, font: "10px sans-serif", textAlign: "start", textBaseline: "alphabetic", lineJoin: "miter", dash: [], clip: null };
  const stack = []; let path = [], pclip = null, sh = null;
  const font = () => { const m = /^(\d+) ([\d.]+)px/.exec(st.font); return [+m[2], +m[1]]; };
  const q = (v) => Math.round(v * 1e9) / 1e9;
  const g = {
    save() { stack.push({ ...st, dash: st.dash.slice() }); }, restore() { Object.assign(st, stack.pop()); },
    setTransform() {}, clearRect() {}, beginPath() { path = []; pclip = null; sh = null; },
    moveTo(x, y) { path.push([[x, y]]); }, lineTo(x, y) { if (!path.length) path.push([]); path[path.length - 1].push([x, y]); },
    rect(x, y, w, h) { pclip = [x, y, w, h]; },
    arc(x, y, r) { sh = ["a", x, y, r]; }, roundRect(x, y, w, h, r) { sh = ["r", [x, y, w, h], r]; },
    clip() { const c = pclip, o = st.clip; st.clip = !o ? c : (() => { const x0 = Math.max(o[0], c[0]), y0 = Math.max(o[1], c[1]), x1 = Math.min(o[0] + o[2], c[0] + c[2]), y1 = Math.min(o[1] + o[3], c[1] + c[3]); return [x0, y0, x1 - x0, y1 - y0]; })(); },
    setLineDash(d) { st.dash = d.slice(); },
    stroke() {
      if (sh && sh[0] === "a") return ops.push(["cs", q(sh[1]), q(sh[2]), q(sh[3]), st.strokeStyle, q(st.globalAlpha), st.lineWidth, st.clip]);
      ops.push(["ln", path.map((s) => s.map((p) => p.map(q))), st.strokeStyle, q(st.globalAlpha), st.lineWidth, st.dash.slice(), st.clip]);
    },
    fill() {
      if (sh && sh[0] === "a") ops.push(["cf", q(sh[1]), q(sh[2]), q(sh[3]), st.fillStyle, q(st.globalAlpha), null, st.clip]);
      else if (sh) ops.push(["rr", sh[1].map(q), sh[2], st.fillStyle, q(st.globalAlpha), st.clip]);
    },
    fillRect(x, y, w, h) { ops.push(["fr", [x, y, w, h].map(q), st.fillStyle, q(st.globalAlpha), st.clip]); },
    fillText(s, x, y) { const [z, wt] = font(); ops.push(["tx", s, q(x), q(y), z, wt, st.textAlign, st.textBaseline, st.fillStyle, q(st.globalAlpha), 0, st.clip]); },
    strokeText(s, x, y) { const [z, wt] = font(); ops.push(["st", s, q(x), q(y), z, wt, st.textAlign, st.textBaseline, st.strokeStyle, q(st.globalAlpha), st.lineWidth, st.clip]); },
    measureText(s) { const [z, wt] = font(); return { width: fw(s, z, wt) }; },
  };
  for (const k of ["fillStyle", "strokeStyle", "globalAlpha", "lineWidth", "font", "textAlign", "textBaseline", "lineJoin"]) Object.defineProperty(g, k, { get: () => st[k], set: (v) => { st[k] = v; } });
  return g;
}

function run(c) {
  const ops = [];
  const cv = { clientWidth: c.W, clientHeight: c.H, width: 0, height: 0, getContext: () => fakeCtx(ops), getBoundingClientRect: () => ({ left: 0, top: 0, width: c.W, height: c.H }) };
  const st = { textContent: "" };
  const env = {
    document: { readyState: "complete", getElementById: () => null, querySelector: () => null, querySelectorAll: () => [], documentElement: {}, addEventListener() {}, hidden: false },
    getComputedStyle: () => ({ getPropertyValue: (n) => BBM[n] || n }),
    setTimeout: () => 0, setInterval: () => 0, requestAnimationFrame: () => 0, devicePixelRatio: 1, addEventListener() {},
    fetch: () => new Promise(() => {}), activeSnapshotAsset: c.asset,
  };
  if (c.sr) env.srLevelsLive = () => JSON.parse(JSON.stringify(c.sr));
  env.window = env;
  const px = new Proxy(env, { has: (t, k) => k !== Symbol.unscopables, get: (t, k) => (k in t ? t[k] : globalThis[k]), set: (t, k, v) => { t[k] = v; return true; } });
  new Function("px", `with (px) { ${src} }`)(px);
  const S = env.__S, V = env.__VM;
  const T = c.dens ? tape(c) : { rows: [], p: c.p0 };
  const fine = c.fine ? ras(c, 300, 1, END - 299 - c.fineLag) : null, coarse = c.coarse ? ras(c, 900, 2, END - 1798) : null;
  Object.assign(S, { on: true, asset: c.asset, rows: T.rows, bucket: c.bucket, end: END, sc: c.sc, none: c.none, full: c.full, fine, coarse });
  env.__setView(V, c.span, c.back);
  env.__drawInto(cv, st, false);
  const nav = [];
  for (const a of [["z", c.W * 0.3, 0.7], ["z", c.W * 0.9, 1.6], ["p", 200], ["p", -5000], ["p", 120, 400], ["v", 60, 100], ["z", c.W * 0.5, 100], ["r"], ["z", 20, 0.001], ["v", 500, 0.4]]) {
    if (a[0] === "z") env.__zoomAt(V, env.__timeAt(V, a[1]), a[2]); else if (a[0] === "p") env.__panPx(V, a[1], a[2]); else if (a[0] === "v") env.__setView(V, a[1], a[2]); else env.__resetView(V);
    nav.push([a, V.span, V.back]);
  }
  return { inp: { ...c, rows: T.rows, fine, coarse, end: END, nav }, out: { ops, status: st.textContent } };
}

const res = CASES.map(run);
fs.writeFileSync(process.env.IN || here + "fixture/bbm_in.json", JSON.stringify(res.map((r) => r.inp)) + "\n");
fs.writeFileSync(process.env.OUT || here + "fixture/bbm_js.json", JSON.stringify(res.map((r) => r.out)) + "\n");
res.forEach((r, k) => { const n = {}; r.out.ops.forEach((o) => { n[o[0]] = (n[o[0]] || 0) + 1; }); console.log(k, r.inp.asset, "span", r.inp.span, "back", r.inp.back, "rows", r.inp.rows.length, JSON.stringify(r.out.status), JSON.stringify(n)); });
