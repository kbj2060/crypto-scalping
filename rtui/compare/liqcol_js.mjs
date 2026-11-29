// 풋프린트 청산 기둥 정답지 -- **원본과 자리만 다름**: 지금 화면의 실제 코드(app.js renderCandleSvg «청산 기둥» 조각 9427-9479 · 호버 11061-11069 ·
// liq_profile.js fpLiqColTp·liveTp·sweep · liq_tab.js fpLiqCurve·mapOf·price)를 가짜 전역·가짜 DOM 에서 그대로 돌리되 colX0·colW 만 옛 TPO 칸(c_tpo·DT_W)으로 넣는다.
// → fixture/liqcol_in.json(입력) · fixture/liqcol_js.json(그리기 목록 · 호버 글). rtui/src/liqcol.rs 시험 js_parity 가 맞댄다. 숫자는 전부 지어낸 값.
// 실행: node rtui/compare/liqcol_js.mjs   (바깥 접속 없음) · APP_JS=<app.js 사본> LIQ_JS=<liq_tab.js 사본> OUT=<출력> 으로 변이 시험
import fs from "node:fs";
const here = new URL(".", import.meta.url).pathname;
const app = fs.readFileSync(process.env.APP_JS || here + "../../dashboard/live/app.js", "utf8");
const tabSrc0 = fs.readFileSync(process.env.LIQ_JS || here + "../../dashboard/live/liq_tab.js", "utf8");
const profSrc = fs.readFileSync(here + "../../dashboard/live/liq_profile.js", "utf8");
const cut = (s, a, b) => { const i = s.indexOf(a), j = s.indexOf(b, i); if (i < 0 || j < 0) throw a; return s.slice(i, j); };
const colSnip = cut(app, "    if (liqOn) {\n      const tp = ", "    if ((!liqOn || TRADE_W) && !(TRADE_W && !PROF)) {");
const tipSnip = cut(app, "      const k = Math.floor((priceAtY + liqInfo.off) / liqInfo.rowSize), a = liqInfo.rows", "      if (rowHtml || curveHtml) showTooltip");
const fmtUsd = cut(app, "\nfunction fmtUsdCompact(", "\n}\n") + "\n}\n";
const hook = "  // ── 조립";
const tabSrc = tabSrc0.replace(hook, "  window.__S = S;\n" + hook);

// ── 지어낸 입력 ──
let seed = 11;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
const T0 = 1795000000;
const iso = (s) => new Date(s * 1000).toISOString().replace(".000Z", "+00:00");
const tp = (cp, bw, n, unit) => {
  const lo = Math.round(cp * 0.7 / bw);
  const tiers = ["10", "20~25", "50", "75~100"].map((name, ti) => ({ name, values: Array.from({ length: n }, (_, i) => {
    const d = Math.abs((lo + i) * bw / cp - 1), v = rnd() < 0.3 ? 0 : rnd() * 2e7 * Math.exp(-d * (5 + 4 * ti));
    return unit === "share" ? Math.round(v / 3e9 * 1e8) / 1e8 : Math.round(v * 100) / 100;
  }) }));
  return { bin_width: bw, lo, current_price: cp, tiers, unit, oi_usd: 6e9 };
};
const map1 = (t, ku) => ({ warmed_up: true, tier_profile: { ...t, known_until: ku }, generated_at: iso(T0 - 20) });
const ext = (d, t) => ({ days: d, tier_profile: t, decay: true, generated_at: iso(T0 - 30) });
const mc = (mid) => ({ asset: "eth", mid, book: { sweep: { bid: [12e3, 21e3, 39e3], ask: [14e3, 22e3, 39.5e3] }, bps: [25, 50, 100] },
  hl_liq: { below: [{ px: mid * 0.991, usd: 2.4e6 }, { px: mid * 0.95, usd: 2.7e6 }], above: [{ px: mid * 1.006, usd: 2.7e6 }, { px: mid * 1.07, usd: 1.6e6 }] } });
const candles = (from, n, lo, hi) => Array.from({ length: n }, (_, i) => ({ time: from + i * 300, open: lo, high: hi, low: lo, close: lo }));
// 기하(옛 TPO 칸): mt·ch·yMin·yMax·row·off · c_tpo·dt_w(데스크톱 1920 = 48 · 넓은 칸 66 은 «작은 눈금 글» 갈래)
const G = (o) => ({ mt: 58, ch: 590, ymin: 1980, ymax: 2030, row: 1, off: 0.25, ctpo: 1438, dtw: 48, ...o });
// 갈래: 셋 다 + 실측 탄력 + 호가·HL · 가격 표본 셋(지나간 칸 지움 · 1일 지도 뒤 봉 고저) · 몫 단위 · 1일 없음(막대 없음 · 곡선 7일로) · 아무것도 없음(불러오는 중) ·
//   현재가 0(막대 없음) · 시장 맥락 다른 코인(mid·호가 안 씀) · 넓은 칸 · 화면이 현재가 아래로만(위 끝 0) · 행 0.5·off 0.25 + 넓은 창
const inputs = [
  { g: G(), cur: 2003.4, prices: [2003.4], m1: map1(tp(2001, 1.6, 400, "oi_usd"), iso(T0 - 600)), m7: ext(7, tp(2002, 1.6, 400, "oi_usd")), m30: ext(30, tp(2000, 1.6, 420, "oi_usd")), tab: { ok: true, price: 2001, beta: { dn: 3.1e6, up: 1.4e6 } }, mc: mc(2003.1) },
  { g: G(), cur: 2005, prices: [2003, 2011.6, 1995.2, 2005], m1: map1(tp(2001, 1.6, 400, "oi_usd"), iso(T0 - 600)), m7: ext(7, tp(2002, 1.6, 400, "oi_usd")), m30: null, tab: { ok: true, price: 2001, beta: { dn: 3.1e6, up: 0 } }, mc: null,
    candles: [...candles(T0 - 1200, 2, 1500, 2600), ...candles(T0 - 300, 2, 1999, 2008)] },
  { g: G({ ymin: 1990, ymax: 2016 }), cur: 2003, prices: [2003], m1: map1(tp(2001, 2, 300, "share"), iso(T0 - 600)), m7: null, m30: ext(30, tp(2000, 2, 300, "share")), tab: null, mc: null },
  { g: G(), cur: 2003, prices: [2003], m1: { warmed_up: false, error: "fetch_failed" }, m7: ext(7, tp(2002, 1.6, 400, "oi_usd")), m30: ext(30, tp(2000, 1.6, 420, "oi_usd")), tab: { ok: true, price: 2001, beta: { dn: 1e6, up: 2e6 } }, mc: mc(2003) },
  { g: G(), cur: 2003, prices: [0], m1: null, m7: null, m30: null, tab: null, mc: null },
  { g: G(), cur: 0, prices: [2003], m1: map1(tp(2001, 1.6, 400, "oi_usd"), iso(T0 - 600)), m7: null, m30: null, tab: null, mc: { ...mc(2003), asset: "btc" } },
  { g: G({ dtw: 66, ctpo: 1420 }), cur: 2003, prices: [0], m1: map1(tp(2001, 1.6, 400, "oi_usd"), iso(T0 - 600)), m7: ext(7, tp(2002, 1.6, 400, "oi_usd")), m30: null, tab: { ok: true, price: 2004.5 }, mc: mc(2003.7) },
  { g: G({ ymin: 1900, ymax: 1998 }), cur: 2003, prices: [2003], m1: map1(tp(2001, 1.6, 400, "oi_usd"), iso(T0 - 600)), m7: ext(7, tp(2002, 1.6, 400, "oi_usd")), m30: ext(30, tp(2000, 1.6, 420, "oi_usd")), tab: { ok: true, price: 2001, beta: { dn: 3e6, up: 1e6 } }, mc: mc(2003) },
  { g: G({ ymin: 1940, ymax: 2070, row: 0.5, off: 0.25 }), cur: 2003, prices: [2003, 2021], m1: map1(tp(2001, 1.6, 400, "oi_usd"), iso(T0 - 600)), m7: ext(7, tp(2002, 1.6, 400, "oi_usd")), m30: ext(30, tp(2000, 1.6, 420, "oi_usd")), tab: { ok: true, price: 2001, beta: { dn: 3e6, up: 1e6 } }, mc: mc(2003) },
];
fs.writeFileSync(here + "fixture/liqcol_in.json", JSON.stringify(inputs) + "\n");

// ── 가짜 DOM ──
const mkEl = (tag) => ({ tag, attrs: {}, kids: [], textContent: "", innerHTML: "", setAttribute(k, v) { this.attrs[k] = String(v); }, appendChild(c) { this.kids.push(c); return c; } });
const col = (v) => { const m = /^var\(--([\w-]+)\)$/.exec(v || ""); if (!m) throw "색 " + v; return m[1]; };
const pts = (d) => [...d.matchAll(/[ML]([-\d.]+) ([-\d.]+)/g)].map((m) => [+m[1], +m[2]]);
const curve = (svg) => {   // fpLiqCurve 의 svg 글자 → 목록
  const o = [];
  for (const m of svg.matchAll(/<(line|text|rect|path|circle)\b([^>]*?)(?:\/>|>([^<]*)<\/text>)/g)) {
    const a = {}; for (const q of m[2].matchAll(/([\w-]+)="([^"]*)"/g)) a[q[1]] = q[2];
    const cl = (a.class || "").split(" ");
    if (m[1] === "line") { if (!cl.includes("lq-gl")) throw "선"; o.push(["L", +a.x1, +a.y1, +a.x2, +a.y2, "soft-line"]); }
    else if (m[1] === "text") { const t = cl.includes("t"); o.push(["T", +a.x, +a.y, m[3], t ? 700 : 500, t ? "text" : "muted", a["text-anchor"] || "start"]); }
    else if (m[1] === "path") o.push(cl.includes("lq-ln") ? ["P", pts(a.d), "accent", 1.8, ""] : ["P", pts(a.d), col(a.stroke), +a["stroke-width"], a["stroke-dasharray"]]);
    else if (m[1] === "rect") o.push(["D", +a.x + 2.5, +a.y + 2.5]);
    else o.push(["C", +a.cx, +a.cy, +a.r]);
  }
  return o;
};
const flat = (e, o = []) => {
  const a = e.attrs;
  if (e.tag === "rect") o.push(a.fill === "none" ? ["S", +a.x, +a.y, +a.width, +a.height, col(a.stroke), +a["stroke-width"]] : ["R", +a.x, +a.y, +a.width, +a.height, col(a.fill), +a["fill-opacity"]]);
  else if (e.tag === "line") o.push(["L", +a.x1, +a.y1, +a.x2, +a.y2, col(a.stroke)]);
  else if (e.tag === "text") o.push(["T", +a.x, +a.y, e.textContent, +a["font-weight"], col(a.fill), a["text-anchor"]]);
  else if (e.tag === "g" && e.innerHTML) o.push(...curve(e.innerHTML));
  for (const k of e.kids) flat(k, o);
  return o;
};
const lines = (html) => html.replace(/<span style="opacity:\.7">/g, "").split("<br>").map((s) => s.replace(/<[^>]+>/g, "")).filter((s) => s.length);   // 툴팁 줄(글자만)

const realTimeout = setTimeout;
const res = [];
for (const c of inputs) {
  const g = c.g, ySpan = g.ymax - g.ymin, plotBottom = g.mt + g.ch;
  const fetchFake = (url) => Promise.resolve({ ok: true, json: () => Promise.resolve(url.includes("days=7") ? c.m7 : url.includes("days=30") ? c.m30 : null) });
  const env = {
    activeSnapshotAsset: "eth", latestLivePriceByAsset: { eth: 0 }, latestMarketCtx: c.mc, candleHistoryByAsset: { eth: c.candles || [] }, latestLiquidationMap: c.m1,
    fetch: fetchFake, localStorage: { getItem: () => null, setItem: () => {} },
    document: { readyState: "complete", getElementById: () => null, querySelectorAll: () => [], documentElement: { dataset: {} }, addEventListener: () => {}, createElementNS: (ns, t) => mkEl(t) },
    setInterval: () => 0, setTimeout: () => 0, CustomEvent: function () {}, dispatchEvent: () => {}, addEventListener: () => {}, matchMedia: () => ({ matches: false }),
  };
  env.window = env;
  const px = new Proxy(env, { has: (t, k) => k !== Symbol.unscopables, get: (t, k) => (k in t ? t[k] : globalThis[k]), set: (t, k, v) => { t[k] = v; return true; } });
  new Function("px", `with (px) { ${profSrc}\n${tabSrc}\n${fmtUsd}\n window.fmtUsdCompact = fmtUsdCompact; }`)(px);
  env.__S.data = c.tab;
  env.fpLiqColTp(7); env.fpLiqColTp(30); await new Promise((r) => realTimeout(r, 0));   // 7·30일 = 첫 부름이 /tiers 를 묻는다
  // 자리만 다름: colX0 = c_tpo · colW = DT_W(원본 = tradeX0 + 4 · LIQ_C)
  const run = new Function("px", `with (px) { const colX0 = ${g.ctpo}, colW = ${g.dtw}, liqOn = true, NS = "x", fpLiqWin = 1, pTop = ${g.mt}, pBot = ${plotBottom};
    const yMin = ${g.ymin}, yMax = ${g.ymax}, rowSize = ${g.row}, off = ${g.off}, currentPrice = ${c.cur};
    const pyAt = (v) => ${g.mt} + (yMax - v) * ${g.ch} / ${ySpan}, rowOf = (p) => Math.floor((p + off) / rowSize), rowLo = (k) => k * rowSize - off;
    const svg = document.createElementNS(NS, "svg"); let liqInfo = null;
    ${colSnip}
    const pxDp = () => 2, hit = (priceAtY) => { ${tipSnip} return [rowHtml, curveHtml]; };
    return { svg, liqInfo, hit }; }`);
  let out = null;
  for (const p of c.prices) { env.latestLivePriceByAsset = { eth: p }; out = run(px); }
  const tips = [];
  if (out.liqInfo) for (const q of [c.cur - 7.3, c.cur - 0.6, c.cur + 2.2, c.cur + 18, g.ymax - 0.1, g.ymin + 0.1, c.cur + 0.01]) { const [r, h] = out.hit(q); tips.push([q, [...lines(r), ...lines(h)]]); }
  res.push({ prims: flat(out.svg).slice(0), info: !!out.liqInfo, tips });
}
fs.writeFileSync(process.env.OUT || here + "fixture/liqcol_js.json", JSON.stringify(res) + "\n");
for (const [i, r] of res.entries()) console.log(i, `${r.prims.length}개 · 막대 ${r.prims.filter((q) => q[0] === "R").length} · 곡선 ${r.prims.filter((q) => q[0] === "P").length} · 표식 ${r.prims.filter((q) => q[0] === "D" || q[0] === "C").length} · 툴팁 ${r.tips.filter((t) => t[1].length).length}`);
