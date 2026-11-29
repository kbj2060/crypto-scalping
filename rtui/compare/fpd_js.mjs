// 일봉·4시간봉 풋프린트(fp_daily.js) 정답지: 원본 파일을 가짜 전역·가짜 캔버스에서 그대로 돌려 draw() 가 낸 캔버스 명령(칠·테·선·글 + 그때의 색·불투명·굵기·점선·자르기)을
// fixture/fpd_js.json 으로 · 같은 입력(상태 S · 캔버스 크기)은 fixture/fpd_in.json. rtui/src/fpd.rs 시험 js_parity 가 맞댄다. 숫자는 전부 지어낸 값(바깥 접속 없음).
// 색 = css 토큰 이름(--good 등 · getComputedStyle 가짜) · densityColor = 원본 app.js 함수 · 글 폭 = 지어낸 폭(글자 수 × 크기 × .55 + 굵기/1000 -- ovl 과 같은 꼴).
// 실행: node rtui/compare/fpd_js.mjs   · FPD_JS=<fp_daily.js 사본> · APP_JS=<app.js 사본> · OUT=<정답지> 로 변이 시험
import fs from "node:fs";
const here = new URL(".", import.meta.url).pathname;
const src0 = fs.readFileSync(process.env.FPD_JS || here + "../../dashboard/live/fp_daily.js", "utf8");
const app = fs.readFileSync(process.env.APP_JS || here + "../../dashboard/live/app.js", "utf8");
const hook = "  window.fpDailyActive = function () { return S.on; };";
if (!src0.includes(hook)) throw "hook";
const src = src0.replace(hook, hook + " window.__S = S; window.__draw = draw; window.__setView = setView; window.__zoomAt = zoomAt; window.__panBy = panBy;");   // 닫힌 함수 밖으로 상태·그리기만(나머지는 원본 그대로)
const cut = (a, b) => app.slice(app.indexOf(a), app.indexOf(b, app.indexOf(a)));
const dens = cut("const DENSITY_STOPS_DARK", "\n// 가격 꼬리표") + "\n" + cut("function clamp01(v) {", "\nfunction clampNum");

// ── 지어낸 입력 ──
let seed = 11;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
const r2 = (v) => Math.round(v * 100) / 100;
const day = (i) => new Date(Date.UTC(2024, 0, 1) + i * 86400e3).toISOString().slice(0, 10);
const h4 = (i) => new Date(Date.UTC(2026, 9, 10) + i * 4 * 3600e3).toISOString().slice(0, 13);
function cols(n, keyOf, p0, vol, o) {
  const D = { d: [], o: [], h: [], l: [], c: [], bv: [], sv: [], bq: [], sq: [], oi: [], ll: [], ls: [], part: [], src: [] };
  let p = p0, oi = 4e6 * (o.oiScale || 1);
  for (let i = 0; i < n; i++) {
    const op = p, cl = r2(p * (1 + (rnd() - 0.5) * vol)), hi = r2(Math.max(op, cl) * (1 + rnd() * vol * 0.5)), lo = r2(Math.min(op, cl) * (1 - rnd() * vol * 0.5));
    const bq = r2(1e5 + rnd() * 2e5), sq = r2(1e5 + rnd() * 2e5), vw = (hi + lo) / 2;
    oi = r2(oi * (1 + (rnd() - 0.5) * 0.06));
    D.d.push(keyOf(i)); D.o.push(op); D.h.push(hi); D.l.push(lo); D.c.push(cl); D.bq.push(bq); D.sq.push(sq); D.bv.push(r2(bq * vw)); D.sv.push(r2(sq * vw));
    D.oi.push(o.oiGap && i >= o.oiGap[0] && i < o.oiGap[1] ? null : oi);
    D.ll.push(o.noLiq && i < n / 2 ? null : r2(rnd() * 3e7)); D.ls.push(o.noLiq && i < n / 2 ? null : r2(rnd() * 3e7));
    D.part.push(i === n - 1 ? 1 : i === 3 ? 2 : 0); D.src.push(i < n / 2 ? "a" : "t");
    p = cl;
  }
  return D;
}
function xcvd(D, fund) {
  const X = { okx_fut: {}, bn_spot: {}, okx_spot: {}, okx_oi: {}, bybit_oi: {}, px: {} };
  if (fund) Object.assign(X, { bn_fund: {}, okx_fund: {}, bybit_fund: {} });
  D.d.forEach((k, i) => {
    if (i > 2) X.okx_fut[k] = r2((rnd() - 0.5) * 4e8);
    X.bn_spot[k] = r2((rnd() - 0.5) * 3e8);
    if (i % 7) X.okx_spot[k] = r2((rnd() - 0.5) * 1e8);
    X.okx_oi[k] = r2(D.c[i] * 2e6 * (1 + rnd() * 0.1)); X.bybit_oi[k] = r2(D.c[i] * 1.5e6 * (1 + rnd() * 0.1)); X.px[k] = D.c[i];
    if (fund) { X.bn_fund[k] = (rnd() - 0.3) * 2e-4; X.okx_fund[k] = (rnd() - 0.3) * 2e-4; if (i % 5) X.bybit_fund[k] = i === 9 ? 0 : (rnd() - 0.3) * 2e-4; }
  });
  return X;
}
// 칸: 그 날 고저 사이 행마다 매수·매도(가끔 0) · 히트맵: 고저 ±15% 밖까지 밀도·몫
function cellOf(D, i, row, c) {
  const k0 = Math.floor(D.l[i] / row), k1 = Math.floor(D.h[i] / row), buy = [], sell = [];
  for (let k = k0; k <= k1; k++) { const z = rnd() < 0.1; buy.push(z ? 0 : c.intCells ? Math.floor(rnd() * 4) : r2(rnd() * 5e4)); sell.push(z ? 0 : c.intCells ? Math.floor(rnd() * 4) : r2(rnd() * 5e4)); }
  if (c.intCells && i % 4 === 0) { buy[0] = 9920; sell[0] = 9960; }   // cqty 경계(9950) 양쪽 · 나머지는 0~3 정수(같은 합 = 최다·가치 영역 동점)
  return [k0 * row, buy, sell];
}
function heatOf(D, i, row) {
  const k0 = Math.floor(D.l[i] * 0.85 / row), k1 = Math.floor(D.h[i] * 1.15 / row), den = [], sh = [];
  for (let k = k0; k <= k1; k++) { den.push(rnd() < 0.2 ? 0 : r2(rnd() * 100)); sh.push(rnd() < 0.3 ? 0 : Math.round(rnd() * 1e4) / 1e6); }
  return [k0 * row, den, sh];
}
// 갈래: period · asset · n · i0/span(null = setView 기본 끝) · W·H · heatOn · lanesBig · X(undefined | 펀딩 없음 | 있음) · hover · yOff · 칸 빠짐
const base = { period: "1d", asset: "eth", n: 60, p0: 3000, vol: 0.06, W: 1400, H: 760, heatOn: true, lanesBig: false, X: "fund", hover: null, yOff: 0, miss: 0, pp: true };
const CASES = [
  { span: 30 },
  { n: 260, span: 180, X: "nofund", oiGap: [100, 140], noLiq: true, pp: false },
  { n: 420, span: "all", X: "none", pp: "out" },
  { period: "4h", n: 50, span: 12, X: "none" },
  { W: 500, H: 560, span: 7 },
  { span: 30, lanesBig: true },
  { span: 30, heatOn: false, hover: { i: 50, y: 200 }, yOff: 40 },
  { period: "4h", n: 50, span: 42, X: "none", hover: { i: 45, y: 700 } },
  { span: 30, miss: 3 },
  { asset: "xrp", p0: 0.62, span: 20, vol: 0.08 },
  { span: 30, hover: { i: 55, y: 690 } },
  { n: 40, span: 50, H: 330, W: 900, X: "nofund", pp: "noprice" },
  { span: 20, oiScale: 0.01 },
  { span: 15, intCells: true, pp: "short" },
  { period: "4h", n: 50, span: 15, X: "none" },
  { span: 30, H: 900, p0: 2500 },
  { span: 25, W: 1600, p0: 3400, vol: 0.04 },
  { n: 35, span: 20, hover: { i: 1, y: 300 } },   // 펀딩 이력 35일(30~90 사이 분위) · 범례 = 둘째 날(아카이브 원천 · 등락 있음)
].map((c) => ({ ...base, ...c }));

// ── 가짜 캔버스 ──
const fw = (s, z, wt) => s.length * z * 0.55 + wt / 1000;
function fakeCtx(ops) {
  const st = { fillStyle: "#000", strokeStyle: "#000", globalAlpha: 1, lineWidth: 1, font: "10px sans-serif", textAlign: "start", textBaseline: "alphabetic", lineJoin: "miter", dash: [], clip: null };
  const stack = []; let path = [], pclip = null;
  const font = () => { const m = /^(\d+) ([\d.]+)px/.exec(st.font); return [+m[2], +m[1]]; };
  const q = (v) => Math.round(v * 1e9) / 1e9;
  const g = {
    save() { stack.push({ ...st, dash: st.dash.slice() }); }, restore() { Object.assign(st, stack.pop()); },
    setTransform() {}, clearRect() {}, beginPath() { path = []; pclip = null; },
    moveTo(x, y) { path.push([[x, y]]); }, lineTo(x, y) { if (!path.length) path.push([]); path[path.length - 1].push([x, y]); },
    rect(x, y, w, h) { pclip = [x, y, w, h]; },
    clip() { const c = pclip, o = st.clip; st.clip = !o ? c : (() => { const x0 = Math.max(o[0], c[0]), y0 = Math.max(o[1], c[1]), x1 = Math.min(o[0] + o[2], c[0] + c[2]), y1 = Math.min(o[1] + o[3], c[1] + c[3]); return [x0, y0, x1 - x0, y1 - y0]; })(); },
    setLineDash(d) { st.dash = d.slice(); },
    stroke() { ops.push(["ln", path.map((s) => s.map((p) => p.map(q))), st.strokeStyle, q(st.globalAlpha), st.lineWidth, st.dash.slice(), st.clip]); },
    fillRect(x, y, w, h) { ops.push(["fr", [x, y, w, h].map(q), st.fillStyle, q(st.globalAlpha), st.clip]); },
    strokeRect(x, y, w, h) { ops.push(["sr", [x, y, w, h].map(q), st.strokeStyle, q(st.globalAlpha), st.lineWidth, st.dash.slice(), st.clip]); },
    fillText(s, x, y) { const [z, wt] = font(); ops.push(["tx", s, q(x), q(y), z, wt, st.textAlign, st.textBaseline, st.fillStyle, q(st.globalAlpha), 0, st.clip]); },
    strokeText(s, x, y) { const [z, wt] = font(); ops.push(["st", s, q(x), q(y), z, wt, st.textAlign, st.textBaseline, st.strokeStyle, st.lineWidth, st.clip]); },
    measureText(s) { const [z, wt] = font(); return { width: fw(s, z, wt) }; },
  };
  for (const k of ["fillStyle", "strokeStyle", "globalAlpha", "lineWidth", "font", "textAlign", "textBaseline", "lineJoin"]) Object.defineProperty(g, k, { get: () => st[k], set: (v) => { st[k] = v; } });
  return g;
}
// halo(바탕 3px 테 + 글) = 한 명령 · 바탕 테가 없는 글은 halo 0
function merge(ops) {
  const out = [];
  for (let i = 0; i < ops.length; i++) {
    const o = ops[i], n = ops[i + 1];
    if (o[0] === "st") {
      if (!(n && n[0] === "tx" && n[1] === o[1] && n[2] === o[2] && n[3] === o[3] && o[8] === "--chart-bg" && o[9] === 3)) throw "halo " + JSON.stringify([o, n]);
      out.push([...n.slice(0, 10), 1, n[11]]); i++;
    } else out.push(o);
  }
  return out;
}

// 포지션 프로파일(/api/position-profile 응답 모양 · 오른쪽 벽 «청산 대기» · 리본 «남은 계약») -- 지어낸 롱·숏 진입 칸
function ppOf(c, D, url) {
  const u = new URL("http://x" + url), f = +u.searchParams.get("from_s"), t = +u.searchParams.get("to_s"), last = D.c[D.c.length - 1], bw = c.asset === "xrp" ? 0.002 : 5;
  const side = () => { const lo = Math.floor(last * 0.8 / bw), vals = []; for (let i = 0; i < Math.round(last * 0.4 / bw); i++) vals.push(rnd() < 0.25 ? 0 : Math.round(rnd() * 5e3) / 10); return { lo, vals, avg: r2(last * (0.95 + rnd() * 0.1)), tot: vals.reduce((a, b) => a + b, 0) }; };
  const L = side(), Sh = side();
  if (c.pp === "short") Sh.tot = L.tot * 3;   // 롱 몫 < 45%
  return { price: c.pp === "noprice" ? null : last, bw, oi: 2e6 * (c.oiScale || 1), win: { range: { long: L, short: Sh, tot: L.tot + Sh.tot, first_s: c.pp === "out" ? t - 30 * 86400 : f } } };
}
async function run(c) {
  const ops = [];
  const rib = { innerHTML: "" }, leg = { innerHTML: "" };
  const cv = { clientWidth: c.W, clientHeight: c.H, width: 0, height: 0, getContext: () => fakeCtx(ops), getBoundingClientRect: () => ({ left: 0, top: 0, width: c.W, height: c.H }), setAttribute() {}, addEventListener() {} };
  const env = {
    document: { readyState: "complete", getElementById: (id) => (id === "fpDailyCanvas" ? cv : id === "fpdRibbon" ? rib : id === "fpDailyLegend" ? leg : null), querySelector: () => null, querySelectorAll: () => [], documentElement: { getAttribute: () => null },
      addEventListener() {} },
    getComputedStyle: () => ({ getPropertyValue: (n) => n }), localStorage: { getItem: () => null, setItem() {} },
    setTimeout: () => 0, clearTimeout() {}, setInterval: () => 0, clearInterval() {}, requestAnimationFrame: () => 0, devicePixelRatio: 1,
    fetch: (url) => !url.startsWith("/api/position-profile") ? new Promise(() => {}) : Promise.resolve(c.pp ? { ok: true, json: () => Promise.resolve(ppOf(c, S.D, url)) } : { ok: false }),
    activeSnapshotAsset: c.asset,
  };
  env.window = env;
  const px = new Proxy(env, { has: (t, k) => k !== Symbol.unscopables, get: (t, k) => (k in t ? t[k] : globalThis[k]), set: (t, k, v) => { t[k] = v; return true; } });
  new Function("px", `with (px) { ${dens}\nwindow.densityColor = densityColor;\n${src} }`)(px);
  const S = env.__S;
  const D = cols(c.n, c.period === "4h" ? h4 : day, c.p0, c.vol, c);
  Object.assign(S, { on: true, period: c.period, asset: c.asset, D, n: c.n, heatOn: c.heatOn, lanesBig: c.lanesBig, yOff: 0 });
  if (c.X !== "none") S.X = xcvd(D, c.X === "fund");
  if (c.X !== "none") S.XT = 1.795e12;
  // 기본 범위 = setView(span) 그대로(원본 식) -- 넣는 값은 rtui 가 같은 식으로 다시 낸다
  env.__setView(c.span);   // 원본 setView(최신 날 · 오른쪽 빈 자리 · clampView)
  S.yOff = c.yOff;
  env.__draw();   // 첫 판 = 행 크기·보이는 범위를 안다(받기는 가짜 타이머라 안 나간다 · 포지션 프로파일만 바로 답한다)
  await new Promise((r) => setImmediate(r));
  const v = S.view, box = { eth: 25, xrp: 0.0125 }[c.asset];
  const cells = {}, heat = {};
  for (let i = v.a; i <= v.b; i++) {
    if (!(c.miss && i % c.miss === 0)) { const x = i === v.a + 1 ? null : cellOf(D, i, v.row, c); S.cells.set(v.row + "|" + D.d[i], x); cells[v.row + "|" + D.d[i]] = x; }
    for (const r of new Set([v.row, box])) { const h = i === v.a + 2 ? null : heatOf(D, i, r); S.heat.set(r + "|" + D.d[i], h); heat[r + "|" + D.d[i]] = h; }
  }
  if (c.hover) S.hover = c.hover;
  ops.length = 0;
  env.__draw();
  const i0 = S.i0, span = S.span, nav = [];
  // 조작(원본 zoomAt·panBy·setView): 휠 확대·축소(커서 자리) · 가로 이동 · 범위 단추 -- 차례대로 [i0, span]
  for (const a of [["z", c.W * 0.3, 0.7], ["z", c.W * 0.9, 1.45], ["p", 240], ["p", -9000], ["z", 20, 50], ["v", 7], ["v", "all"], ["z", c.W * 0.5, 0.01]]) {
    if (a[0] === "z") env.__zoomAt(a[1], a[2]); else if (a[0] === "p") env.__panBy(a[1]); else env.__setView(a[1]);
    nav.push([a, S.i0, S.span]);
  }
  return { inp: { ...c, D, X: S.X, i0, span, cells, heat, nav, PP: S.PP }, rib: rib.innerHTML, leg: leg.innerHTML, ops: merge(ops), view: { a: v.a, b: v.b, row: v.row, lo: S.view.lo, hi: S.view.hi } };
}

const res = [];
for (const c of CASES) res.push(await run(c));
fs.writeFileSync(process.env.RIB || here + "fixture/fpd_rib.json", JSON.stringify(res.map((r) => ({ rib: r.rib, leg: r.leg }))) + "\n");
fs.writeFileSync(process.env.IN || here + "fixture/fpd_in.json", JSON.stringify(res.map((r) => r.inp)) + "\n");
fs.writeFileSync(process.env.OUT || here + "fixture/fpd_js.json", JSON.stringify(res.map((r) => ({ ops: r.ops, view: r.view }))) + "\n");
res.forEach((r, k) => { const n = {}; r.ops.forEach((o) => { n[o[0]] = (n[o[0]] || 0) + 1; }); console.log(k, r.inp.period, r.inp.asset, "span", r.inp.span, "row", r.view.row, r.view.a, r.view.b, JSON.stringify(n)); });
