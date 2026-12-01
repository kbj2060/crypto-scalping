// 5분 호가 요약 덧그림 정답지: 지금 화면의 실제 코드(app.js refreshOb5m 받기 · ob5mByTf · renderCandleSvg «5분 호가 요약 덧그림» 블록 · cvStroke)를
// 가짜 전역·가짜 fetch·가짜 캔버스 ctx 에서 돌려 그리기 명령(["line", 점, 색, 두께, 불투명, 점선] · ["fill", 꼭짓점, 색, 불투명])을 fixture/ob5m_js.json 으로.
// rtui/src/ob5m.rs 시험 js_parity 가 같은 입력(fixture/ob5m_in.json)으로 맞댄다. 숫자는 전부 지어낸 값(바깥 접속 없음).
// 실행: node rtui/compare/ob5m_js.mjs · APP_JS=<app.js 사본> OUT=<출력 json> 로 변이 시험
import fs from "node:fs";
const here = new URL(".", import.meta.url).pathname;
const src = fs.readFileSync(process.env.APP_JS || here + "../../dashboard/live/app.js", "utf8");
const fn = (name) => { const i = src.indexOf(`\nfunction ${name}(`); if (i < 0) throw name; return src.slice(i, src.indexOf("\n}\n", i) + 3); };
const line = (head) => { const i = src.indexOf("\n" + head); if (i < 0) throw head; return src.slice(i, src.indexOf("\n", i + 1)); };
const cut = (a, b) => { const i = src.indexOf(a), j = src.indexOf(b, i); if (i < 0 || j < 0) throw a; return src.slice(i, j); };
const recv = cut("let ob5m = null, ob5mAt = 0", "\n// 지금 tf 봉 시각");   // refreshOb5m · ob5mFor
const block = cut("  // ── 5분 호가 요약 덧그림", "  // ── 2026-11-10 사용자 «맨 POC");

let seed = 7;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
const r2 = (v) => Math.round(v * 100) / 100;
const T0 = 1795000200 - (1795000200 % 3600);   // 정시(초)
// 봉 n 개(tf = 300·tfK 초 · hole(i) 참 = 빠진 봉) · 칸 = 고저 밖으로 ±k 칸 나가는 것 섞음
const mk = (n, tfK, hole = () => false) => {
  const cs = [], fp = []; let p = 3000;
  for (let i = 0; i < n; i++) {
    const t = T0 + i * 300 * tfK, o = p; p = r2(p + (rnd() - 0.5) * 8);
    const h = r2(Math.max(o, p) + rnd() * 3), l = r2(Math.min(o, p) - rnd() * 3);
    if (hole(i)) continue;
    cs.push({ time: t, open: o, high: h, low: l, close: p });
    if (i % 5 !== 3) fp.push({ time: t, levels: Array.from({ length: 4 }, (_, k) => [r2(l - (i % 3) + k * (h - l + 2 * (i % 3)) / 3), 1, 2]) });
  }
  return { cs, fp };
};
// 벽(쪽 · 가격 · 시작 봉 · 끝 봉(배타) -- 5분 단위 상대 · 봉 끝 = t + 300초) · 표식(봉 · 쪽 · 종류 · 임시)
const W = (side, px, a, b) => ({ side, px, t_start: (T0 + a * 300) * 1000, t_end: (T0 + b * 300) * 1000, usd_max: 1 });
const M = (bar, side, kind, live) => ({ t: (T0 + bar * 300 + 30) * 1000, bar_t: (T0 + bar * 300) * 1000, side, kind, px: 1, usd: 1, dist_bp: 1, ...(live ? { live: true } : {}) });
const geo = (n, cw, x0b, lo, hi) => { const slot = cw / n; return { ml: 1, mt: 40, ch: 500, slot, x0b, bw: slot * 0.86, ymin: lo, ymax: hi }; };
const mid = (cs) => { const a = Math.min(...cs.map((c) => c.low)), b = Math.max(...cs.map((c) => c.high)); return [a - 6, b + 6]; };
const cases = [];
{ // 5분 · 넓은 봉(박스) · 벽 창 밖 걸침·통째 밖·구멍 위 시작 · 표식 넷 확정/임시/섞임 · 같은 봉 ▲+◆ · ▼+◆ · 청산 원 위로 비킴
  const { cs, fp } = mk(36, 1, (i) => i === 20);
  const [lo, hi] = mid(cs);
  cases.push({ tfK: 1, G: geo(36, 900, 0, lo, hi), candles: cs, fpBars: fp, liqTop: [[cs[4].time, 45], [cs[9].time, 300]], boxesOff: false,
    ob: { bars: [], walls: [W("bid", cs[3].low - 1, -5, 4), W("ask", cs[3].high + 2, 2, 9), W("bid", 2999.5, 10, 11), W("ask", 3010, 18, 22), W("bid", 3001, 20, 26), W("ask", 3020, 30, 40), W("bid", 2990, -20, -10), W("ask", 3005, 40, 50), W("bid", 2995, 35, 36)],
      marks: [M(4, "ask", "eat"), M(4, "ask", "fake"), M(6, "bid", "eat", true), M(6, "bid", "fake"), M(6, "bid", "eat"), M(9, "ask", "eat", true), M(9, "ask", "fake", true), M(12, "bid", "fake", true), M(13, "ask", "fake"), M(20, "ask", "eat"), M(35, "bid", "eat"), M(35, "ask", "eat", true), M(-3, "ask", "eat")] } });
}
{ // 같은 자료 · 박스 끔(얇은 봉 -- fpBoxesOff) · 지나간 창(x0b 음수 = 오른쪽 여백)
  const { cs, fp } = mk(36, 1);
  const [lo, hi] = mid(cs);
  cases.push({ tfK: 1, G: geo(40, 900, 4, lo, hi), candles: cs, fpBars: fp, liqTop: [], boxesOff: true,
    ob: { bars: [], walls: [W("ask", cs[10].high + 1, 8, 15), W("bid", cs[30].low - 1, 30, 37)], marks: [M(10, "ask", "eat"), M(11, "bid", "eat"), M(12, "ask", "fake", true), M(30, "bid", "fake")] } });
}
{ // 1시간(tfK 12) · 1주일 창(DENSE -- s 4) · 5분 표식·벽이 시간 봉으로 모임 · 칸 없음(박스 없음)
  const { cs } = mk(160, 12);
  const [lo, hi] = mid(cs);
  const walls = [], marks = [];
  for (let k = 0; k < 40; k++) { const a = Math.floor(rnd() * 1900) - 20; walls.push(W(k % 2 ? "ask" : "bid", r2(lo + rnd() * (hi - lo)), a, a + 1 + Math.floor(rnd() * 30))); }
  for (let k = 0; k < 60; k++) marks.push(M(Math.floor(rnd() * 1920), rnd() < 0.5 ? "ask" : "bid", rnd() < 0.6 ? "eat" : "fake", rnd() < 0.3));
  cases.push({ tfK: 12, G: geo(160, 1200, 0, lo, hi), candles: cs, fpBars: [], liqTop: [[cs[50].time, 60]], boxesOff: false, ob: { bars: [], walls, marks } });
}
{ // 30분(tfK 6) · 72봉 · 칸 있음 · 벽 시작이 tf 봉 중간(5분 단위)
  const { cs, fp } = mk(72, 6);
  const [lo, hi] = mid(cs);
  const walls = [W("bid", cs[5].low, 31, 47), W("ask", cs[5].high, 33, 34), W("ask", cs[60].high, 400, 500)], marks = [M(31, "ask", "eat"), M(32, "ask", "eat", true), M(35, "bid", "fake"), M(361, "bid", "eat")];
  cases.push({ tfK: 6, G: geo(72, 1000, 0, lo, hi), candles: cs, fpBars: fp, liqTop: [], boxesOff: false, ob: { bars: [], walls, marks } });
}
{ // 빈 응답
  const { cs, fp } = mk(12, 1);
  const [lo, hi] = mid(cs);
  cases.push({ tfK: 1, G: geo(12, 900, 0, lo, hi), candles: cs, fpBars: fp, liqTop: [], boxesOff: false, ob: { bars: [], walls: [], marks: [] } });
}
fs.writeFileSync(here + "fixture/ob5m_in.json", JSON.stringify(cases) + "\n");

const run = async (c) => {
  const G = c.G, out = [];
  const env = {
    flowOn: () => true, activeSnapshotAsset: "eth", Date: { now: () => 1e13 }, scheduleSnapshotChartRender() {},
    fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve(JSON.parse(JSON.stringify(c.ob))) }),
    isSnapshotChart: true, chart1m: false, chartTfK: c.tfK, candles: c.candles, fpBars: c.fpBars, bw: G.bw, DENSE: G.slot < 8, fpBoxesOff: c.boxesOff,
    xAt: (i) => G.ml + (i + G.x0b) * G.slot, yAt: (v) => G.mt + (G.ymax - v) * G.ch / (G.ymax - G.ymin),
    fgI: [], CV_ALL: {}, plotC: [0, 0, 1, 1], liqTopAt: new Map(c.liqTop), cvc: (v) => v,
  };
  const px = new Proxy(env, { has: (t, k) => k !== Symbol.unscopables, get: (t, k) => (k in t ? t[k] : globalThis[k]), set: (t, k, v) => { t[k] = v; return true; } });
  const F = new Function("px", `with (px) { ${line("const tfT = ")}\n${fn("cvStroke")}\n${recv}\n${fn("ob5mByTf")}\nreturn { refreshOb5m, draw: () => {\n${block}\n} }; }`)(px);
  await F.refreshOb5m();
  F.draw();
  let path = [], dash = [];
  const ctx = { globalAlpha: 1, fillStyle: "", strokeStyle: "", lineWidth: 1, lineJoin: "",
    setLineDash(d) { dash = d; }, beginPath() { path = []; }, moveTo(x, y) { path.push([x, y]); }, lineTo(x, y) { path.push([x, y]); }, closePath() {},
    stroke() { out.push(["line", path, this.strokeStyle, this.lineWidth, this.globalAlpha, dash.join(" ")]); }, fill() { out.push(["fill", path, this.fillStyle, this.globalAlpha]); } };
  env.fgI.forEach((it) => it.p(ctx));
  return out;
};
const res = [];
for (const c of cases) res.push(await run(c));
fs.writeFileSync(process.env.OUT || here + "fixture/ob5m_js.json", JSON.stringify(res) + "\n");
res.forEach((r, k) => console.log(k, "선", r.filter((x) => x[0] === "line").length, "칠", r.filter((x) => x[0] === "fill").length));
