// 틱 보기(tick_charts.js) 정답지: 원본 파일을 가짜 전역·가짜 캔버스에서 그대로 돌려 drawPanel(칸 다섯)이 낸 캔버스 명령(칠·선·원·글 + 그때의 색·불투명·굵기·점선·자르기)과
// 칸 제목 덧말(.tkc-sub) · 가격선(priceLines -- app.js 계좌 함수 그대로) · 커서 자리 → 시각(bind 의 pointermove)을 fixture/tick_js.json 으로 · 같은 입력은 fixture/tick_in.json.
// rtui/src/tick.rs 시험 js_parity 가 맞댄다. 숫자는 전부 지어낸 값(바깥 접속 없음). 색 = css 토큰 이름 · densityColor = 원본 app.js 함수 · 글 폭 = 지어낸 폭(fpd·bbm 과 같은 꼴) · 시각 = TZ=Asia/Seoul.
// 실행: TZ=Asia/Seoul node rtui/compare/tick_js.mjs   · TICK_SRC=<tick_charts.js 사본> · APP_JS · IN·OUT=<경로> 로 변이 시험
import fs from "node:fs";
const here = new URL(".", import.meta.url).pathname;
const src0 = fs.readFileSync(process.env.TICK_SRC || here + "../../dashboard/live/tick_charts.js", "utf8");
const app = fs.readFileSync(process.env.APP_JS || here + "../../dashboard/live/app.js", "utf8");
const hook = "  window.fpTickActive = function () { return S.on; };";
if (!src0.includes(hook)) throw "hook";
const src = src0.replace(hook, hook + " window.__S = S; window.__drawPanel = drawPanel; window.__bind = bind;");
const cut = (a, b) => app.slice(app.indexOf(a), app.indexOf(b, app.indexOf(a)));
const fn = (name) => { const m = new RegExp("\\n(async )?function " + name + "\\(").exec(app); if (!m) throw name; return app.slice(m.index, app.indexOf("\n}\n", m.index) + 3); };
const APP = [cut("const ASSET_CONFIG = {", "\n// 풋프린트·1초"), "const pxDp = " + cut("const pxDp = ", "\n").slice("const pxDp = ".length),
  fn("execSymbolFor"), fn("snapshotAccountPosition"), fn("entryUsdt"), fn("armedBasis"), fn("armedLinesNow"),
  cut("const DENSITY_STOPS_DARK", "\n// 가격 꼬리표"), cut("function clamp01(v) {", "\nfunction clampNum"),
  cut("const LINE_DEF = {", "\nlet lineCfg"), fn("mcBollinger"), fn("mcEma"), fn("mcSmma")].join("\n");

// ── 지어낸 입력 ──
let seed = 23;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
const r2 = (v, d = 2) => Math.round(v * 10 ** d) / 10 ** d;
const T0 = 1795156000000;
const SIZES = [100, 500, 1000, 2000, 5000];
function bars(n, o) {   // [번호, 첫 ms, 끝 ms, 시, 고, 저, 종, 거래량, 델타, 체결 수, [[가격, 수량]…]]
  const rows = []; let p = o.p0, t = T0 - n * o.k * 60;
  for (let i = 0; i < o.k; i++) {
    const op = p, cl = o.flat ? p : r2(p * (1 + (rnd() - 0.5) * o.vol), o.dp), hi = o.flat ? p : r2(Math.max(op, cl) * (1 + rnd() * o.vol * 0.4), o.dp), lo = o.flat ? p : r2(Math.min(op, cl) * (1 - rnd() * o.vol * 0.4), o.dp);
    const dt = Math.round(200 + rnd() * n * 40), vol = o.zeroVol ? 0 : r2(n * (0.2 + rnd()), 3), lv = [];
    if (o.tie) lv.push([lo, 1], [hi, 1]);   // 체결량 동률(POC = 먼저 넘은 가격)
    else for (let j = 0; j < 3; j++) lv.push([r2(lo + (hi - lo) * rnd(), o.dp > 2 ? 3 : 1), r2(rnd() * 20, 3)]);
    rows.push([o.id0 + i, t, t + dt, op, hi, lo, cl, vol, r2((rnd() - 0.48) * vol, 3), n, lv]);
    t += dt + Math.round(rnd() * 50); p = cl;
  }
  return rows;
}
function bigs(d, o) {   // [번호, ms, 가격, 수량, 매도]
  const out = []; let id = 9000;
  const all = d[o.on] ? d[o.on].rows : [];
  for (let i = 0; i < o.n && all.length; i++) {
    const r = all[Math.floor(rnd() * all.length)], ms = r[1] + Math.floor(rnd() * (r[2] - r[1] + 1));
    const px = rnd() < 0.15 ? r2(r[4] * 1.003, 2) : r2(r[5] + (r[4] - r[5]) * rnd(), 2);   // 가끔 고저 밖(앞 봉으로 옮기는 갈래)
    out.push([id++, ms, px, r2(o.q * (0.2 + rnd()), 3), rnd() < 0.5 ? 1 : 0]);
    if (rnd() < 0.3) out.push([id++, ms, px, r2(o.q * rnd(), 3), out[out.length - 1][4]]);   // 같은 봉·가격·방향 = 합침
  }
  out.push([id++, T0 + 9e9, 3000, 1, 0], [id++, 1, 3000, 1, 1]);   // 보이는 시각 밖
  return out.sort((a, b) => a[0] - b[0]);
}
const POS = (p, side) => ({ symbol: "ETHUSDC", side, qty: 0.5, entry_price: r2(p * 1.0005), mark_price: r2(p * 1.0005), leverage: 10 });
const ACCT = (p, b, side = "LONG") => ({ ok: true, exec_symbol: "ETHUSDC", exec_symbols: { eth: "ETHUSDC", xrp: "XRPUSDC" }, positions: [{ ...POS(p, side), symbol: b.sym || "ETHUSDC" }],
  bracket_armed: { [`${b.sym || "ETHUSDC"}:${side}`]: { lines: true, sl_price: r2(b.sl * 1.0005, 6), ...b } } });
const DENS = (p) => ({ binWidth: p * 0.001, bins: Array.from({ length: 40 }, (_, i) => ({ price: r2(p * (0.98 + i * 0.001), 4), weightPct: rnd() < 0.2 ? 0 : r2(rnd() * 0.9, 3) })) });
const base = { asset: "eth", p0: 3000, vol: 0.0012, dp: 2, k: 80, ord: 2000, W: [600, 600, 600, 910, 910], H: [330, 330, 330, 330, 330], err: "", big: { on: 500, n: 30, q: 40 }, hover: null, acct: null, dens: true, cur: true };
const CASES = [
  { hover: { n: 500, i: 40, y: 100 }, acct: { tp_level: 3020, sl_level: 2985 } },
  { W: [400, 400, 400, 600, 600], H: [240, 240, 240, 240, 240], hover: { n: 1000, i: 10, y: 5 }, dens: false, acct: { tp_level: 3080, sl_level: 2950, tp_off: { at: 1 } } },
  { only: [500, 2000], err: "HTTP 503", hover: null },
  { only: [100, 2000], hover: null },
  { asset: "xrp", p0: 0.62, dp: 4, vol: 0.002, big: { on: 100, n: 10, q: 20000 }, cur: false, acct: { sym: "XRPUSDC", tp_level: 0.63, sl_level: 0.61, tp_legs: [{ level: 0.63 }, { level: 0.635 }], sl_off: { at: 1 } }, hover: { n: 100, i: 3, y: 60 } },
  { k: 1, hover: { n: 2000, i: 0, y: 50, before: true } },
  { big: { on: 2000, n: 70, q: 900 }, ord: 100, hover: { n: 2000, i: 55, y: 120, onBig: true }, acct: { tp_level: 3200, sl_level: 2700 } },
  { flat: true, zeroVol: true, hover: { n: 5000, i: 20, y: 200 }, acct: { tp_level: 3000.5, sl_level: 2999.5 } },
  { k: 260, hover: { n: 100, i: 250, y: 30 }, W: [700, 700, 700, 1060, 1060], H: [420, 420, 420, 420, 420] },
  { tie: true, hover: null, dens: false },
  // 12-01 지표 선(EMA·SMMA·볼린저 -- mcLine 켬) -- 앞 열 입력은 그대로(새 경우는 끝에만 · 난수 차례 안 바뀜) · 칸 안 호가벽은 rtui 에서 뺐다(사용자 «칸별 호가 프로파일 제거»)
  { ind: true, k: 120, hover: { n: 500, i: 60, y: 90 }, acct: { tp_level: 3020, sl_level: 2985 } },
  { ind: true, k: 30, dens: false, hover: null, W: [400, 400, 400, 600, 600], H: [240, 240, 240, 240, 240] },
  { asset: "xrp", p0: 0.62, dp: 4, vol: 0.002, ind: true, k: 60, hover: null, big: null },
  // 12-01 지지/저항 점선(srLevelsLive(3) 모양 {res, sup} -- 지금가 기준 지어낸 값 · 셋째 = 보이는 범위 밖 · 0 = 건너뜀) -- 앞 열 입력은 그대로(끝에만 · 난수 안 씀)
  { sr: true, hover: { n: 500, i: 40, y: 100 }, acct: { tp_level: 3020, sl_level: 2985 } },
  { sr: true, ind: true, dens: false, hover: null, W: [400, 400, 400, 600, 600], H: [240, 240, 240, 240, 240] },
  { sr: true, asset: "xrp", p0: 0.62, dp: 4, vol: 0.002, k: 60, hover: null, big: null },
].map((c) => ({ ...base, ...c }));

// ── 가짜 캔버스(bbm_js.mjs 와 같은 꼴 · 글꼴 굵기 없음 = 400) ──
const fw = (s, z, wt) => s.length * z * 0.55 + wt / 1000;
function fakeCtx(ops) {
  const st = { fillStyle: "#000", strokeStyle: "#000", globalAlpha: 1, lineWidth: 1, font: "10px sans-serif", textAlign: "start", textBaseline: "alphabetic", dash: [], clip: null };
  const stack = []; let path = [], pclip = null, sh = null;
  const font = () => { const m = /^(?:(\d+) )?([\d.]+)px/.exec(st.font); return [+m[2], +(m[1] || 400)]; };
  const q = (v) => Math.round(v * 1e9) / 1e9;
  const g = {
    save() { stack.push({ ...st, dash: st.dash.slice() }); }, restore() { Object.assign(st, stack.pop()); },
    setTransform() {}, clearRect() {}, beginPath() { path = []; pclip = null; sh = null; },
    moveTo(x, y) { path.push([[x, y]]); }, lineTo(x, y) { if (!path.length) path.push([]); path[path.length - 1].push([x, y]); },
    rect(x, y, w, h) { pclip = [x, y, w, h]; }, arc(x, y, r) { sh = ["a", x, y, r]; },
    clip() { const c = pclip, o = st.clip; st.clip = !o ? c : (() => { const x0 = Math.max(o[0], c[0]), y0 = Math.max(o[1], c[1]), x1 = Math.min(o[0] + o[2], c[0] + c[2]), y1 = Math.min(o[1] + o[3], c[1] + c[3]); return [x0, y0, x1 - x0, y1 - y0]; })(); },
    setLineDash(d) { st.dash = d.slice(); },
    stroke() {
      if (sh && sh[0] === "a") return ops.push(["cs", q(sh[1]), q(sh[2]), q(sh[3]), st.strokeStyle, q(st.globalAlpha), st.lineWidth, st.clip]);
      ops.push(["ln", path.map((s) => s.map((p) => p.map(q))), st.strokeStyle, q(st.globalAlpha), st.lineWidth, st.dash.slice(), st.clip]);
    },
    fill() { if (sh && sh[0] === "a") ops.push(["cf", q(sh[1]), q(sh[2]), q(sh[3]), st.fillStyle, q(st.globalAlpha), null, st.clip]); },
    fillRect(x, y, w, h) { ops.push(["fr", [x, y, w, h].map(q), st.fillStyle, q(st.globalAlpha), st.clip]); },
    fillText(s, x, y) { const [z, wt] = font(); ops.push(["tx", s, q(x), q(y), z, wt, st.textAlign, st.textBaseline, st.fillStyle, q(st.globalAlpha), 0, st.clip]); },
    measureText(s) { const [z, wt] = font(); return { width: fw(s, z, wt) }; },
  };
  for (const k of ["fillStyle", "strokeStyle", "globalAlpha", "lineWidth", "font", "textAlign", "textBaseline"]) Object.defineProperty(g, k, { get: () => st[k], set: (v) => { st[k] = v; } });
  return g;
}

function run(c) {
  const env = {
    document: { readyState: "complete", getElementById: () => null, querySelector: () => null, querySelectorAll: () => [], documentElement: { getAttribute: () => null }, addEventListener() {}, hidden: false },
    getComputedStyle: () => ({ getPropertyValue: (n) => n, fontFamily: "F" }), localStorage: { getItem: () => null, setItem() {} },
    setTimeout: () => 0, setInterval: () => 0, requestAnimationFrame: () => 0, devicePixelRatio: 1, addEventListener() {},
    fetch: () => new Promise(() => {}), activeSnapshotAsset: c.asset, latestLivePriceByAsset: {}, latestBinanceAccount: null,
  };
  env.window = env;
  const px = new Proxy(env, { has: (t, k) => k !== Symbol.unscopables, get: (t, k) => (k in t ? t[k] : globalThis[k]), set: (t, k, v) => { t[k] = v; return true; } });
  new Function("px", `with (px) { ${APP}\n window.lineSt = lineSt; window.mcEma = mcEma; window.mcSmma = mcSmma; window.mcBollinger = mcBollinger; window.densityColor = densityColor; window.snapshotAccountPosition = snapshotAccountPosition; window.entryUsdt = entryUsdt; window.armedLinesNow = armedLinesNow; window.pxDp = pxDp; }`)(px);
  new Function("px", `with (px) { ${src} }`)(px);
  const S = env.__S, d = {};
  let id0 = 100;
  for (const n of SIZES) {
    if (c.only && !c.only.includes(n)) continue;
    const rows = bars(n, { ...c, id0 }); id0 += 1000;
    d[n] = { rows: c.cur && rows.length > 1 ? rows.slice(0, -1) : rows, cur: c.cur && rows.length > 1 ? rows[rows.length - 1] : null };
  }
  const all = (n) => (d[n] ? (d[n].cur ? d[n].rows.concat([d[n].cur]) : d[n].rows) : []);
  const price = all(2000).length ? all(2000)[all(2000).length - 1][6] : c.p0;
  const big = c.big ? bigs({ [c.big.on]: { rows: all(c.big.on) } }, c.big) : [];
  let hover = null;
  if (c.hover) { const rs = all(c.hover.n), r = rs[Math.min(c.hover.i, rs.length - 1)]; hover = { t: c.hover.before ? r[1] - 1 : r[1], n: c.hover.n, y: c.hover.y }; }
  if (c.hover && c.hover.onBig && big.length) hover.t = big.find((b) => b[1] >= all(c.hover.n)[0][1])[1];
  const acct = c.acct ? ACCT(price, c.acct) : null, dens = c.dens ? DENS(price) : null;
  const bs = c.dp > 2 ? 0.0005 : 0.5, b0 = Math.floor(price * 0.994 / bs);   // 호가 빈: 지금가 아래 + 매수 · 위 − 매도 · 가끔 0 · 큰 벽 몇
  if (c.ind) env.mcLine = { st: {}, ema5: true, ema20: true, smma21: true, smma50: true, bb: true };
  const sr = c.sr ? { res: [1.0008, 1.0025, 1.05].map((k) => r2(price * k, c.dp)), sup: [0.9992, 0.998].map((k) => r2(price * k, c.dp)).concat([0]) } : null;
  if (sr) env.srLevelsLive = (n) => (n === 3 ? { cur: price, res: sr.res.map((p) => ({ price: p, weight_pct: 0.1 })), sup: sr.sup.map((p) => ({ price: p, weight_pct: 0.1 })) } : null);
  env.latestFlowHeatmap = null;   // 칸 안 호가벽은 rtui 에서 뺐다(12-01)
  env.latestLivePriceByAsset[c.asset] = price; env.latestBinanceAccount = acct;
  env.liquidationDensityHistory = () => (dens ? [{ tsMs: 0, ...dens }] : []);
  Object.assign(S, { on: true, asset: c.asset, d: JSON.parse(JSON.stringify(d)), big: JSON.parse(JSON.stringify(big)), hover, err: c.err, ord: c.ord });
  const out = { cells: {}, lines: env.fpTickPriceLines(), at: [] }, cells = {};
  SIZES.forEach((n, k) => {
    const ops = [], head = { textContent: "" }, L = {};
    const cv = { clientWidth: c.W[k], clientHeight: c.H[k], width: 0, height: 0, getContext: () => fakeCtx(ops), getBoundingClientRect: () => ({ left: 0, top: 0, width: c.W[k], height: c.H[k] }), addEventListener: (t, f) => { L[t] = f; } };
    const cell = { dataset: { n: String(n) }, querySelector: (s) => (s === "canvas" ? cv : s === ".tkc-sub" ? head : null) };
    env.__drawPanel(n, cell);
    out.cells[n] = { ops, head: head.textContent };
    cells[n] = { cell, L };
  });
  const at = [];
  for (const n of SIZES) { const g = cells[n].cell._geo; if (!g) continue; for (const x of [3, 40, g.g.W / 2, g.g.W - 90, g.g.W - 2]) at.push([n, x, 50]); }
  for (const [n, x, y] of at) {
    const { cell, L } = cells[n];
    env.__bind(cell);
    L.pointermove({ clientX: x, clientY: y });
    out.at.push([n, x, S.hover ? S.hover.t : null]);
  }
  return { inp: { asset: c.asset, ord: c.ord, err: c.err, d, big, hover, acct, price, dens, W: c.W, H: c.H, at, ...(c.ind ? { ind: true } : {}), ...(sr ? { sr } : {}) }, out };
}

const res = CASES.map(run);
fs.writeFileSync(process.env.IN || here + "fixture/tick_in.json", JSON.stringify(res.map((r) => r.inp)) + "\n");
fs.writeFileSync(process.env.OUT || here + "fixture/tick_js.json", JSON.stringify(res.map((r) => r.out)) + "\n");
res.forEach((r, k) => { const n = {}; Object.values(r.out.cells).forEach((c) => c.ops.forEach((o) => { n[o[0]] = (n[o[0]] || 0) + 1; })); console.log(k, r.inp.asset, JSON.stringify(Object.fromEntries(Object.entries(r.out.cells).map(([a, b]) => [a, b.head]))), JSON.stringify(n), "선", r.out.lines.length); });
