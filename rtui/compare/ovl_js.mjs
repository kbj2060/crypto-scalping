// 풋프린트 차트 겹침 정답지: 지금 화면의 실제 코드(app.js DIRCALC 묶음 · renderCandleSvg 안 «③ 일봉 SMA50 ~ 1h·30m 스윙» 조각 · renderDirMarks · dirPill · dirTri · measIdx · measDur ·
// fpBoardBox · dirReadNow · lineSt)를 가짜 전역·가짜 DOM 에서 그대로 돌린다 → fixture/ovl_in.json(입력) · fixture/ovl_js.json(사건 목록 · 판 줄 · svg 요소).
// 글 폭 = 지어낸 식(글자 수 × 크기 × .55 + 굵기/1000) -- rtui 시험이 같은 식을 쓴다. 캔들·응답은 전부 지어낸 값.
// 실행: node rtui/compare/ovl_js.mjs   (바깥 접속 없음) · APP_JS=<app.js 사본> OUT=<출력 json> 로 변이 시험
import fs from "node:fs";
const here = new URL(".", import.meta.url).pathname;
const src = fs.readFileSync(process.env.APP_JS || here + "../../dashboard/live/app.js", "utf8");
const fn = (name) => { const i = src.indexOf(`\nfunction ${name}(`); if (i < 0) throw name; return src.slice(i, src.indexOf("\n}\n", i) + 3); };
const line = (head) => { const i = src.indexOf("\n" + head); if (i < 0) throw head; return src.slice(i, src.indexOf("\n", i + 1)); };
const cut = (a, b) => { const i = src.indexOf(a), j = src.indexOf(b, i); if (i < 0 || j < 0) throw a; return src.slice(i, j); };
const lib = [cut("// DIRCALC-BEGIN", "// DIRCALC-END"), fn("measIdx"), fn("measDur"), fn("dirTri"), fn("dirPill"), fn("dirReadNow"), line("const dirReadH = "), line("const fpBoardBox = "),
  line("const FPB_W = "), line("const OB_ASSETS = "), line("const DIRMK_ASSETS = "), line("const dirOn = "), line("const dirWant = "), line("let dirMemo = "), line("const mcLine = "),
  cut("\nconst LINE_DEF = ", "\nconst LS_DASH"), line("const LS_DASH = "), line("const LS_COL = "), fn("lineSt"), fn("renderDirMarks")].join("\n");
const snip = cut("      const mk = (parent, tag, attrs, text) => {", "      // ③ VWAP ±σ") + cut("      // ③ 일봉 SMA50", "      // ④ HL 고래");

// ── 지어낸 5분봉 1주일+(2026-10-28 ~ 11-04 UTC -- 뉴욕 서머타임 끝(11-01)을 걸친다) · 구멍 2곳(묶음 버림 갈래) ──
let seed = 12345;
const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
const T0 = 1793145600;
const gen = (sd, amp, hole) => {   // 지어낸 5분봉 2300개(구멍 = hole(i) 참) -- 두 벌: 잔잔한 것 · 크게 흔들리고 구멍 많은 것
  seed = sd; const out = []; let p = 3000;
  for (let i = 0; i < 2300; i++) {
    const o = p, drift = Math.sin(i / 90) * 2.2 * amp / 9;
    p = Math.round((p + drift + (rnd() - 0.5) * amp) * 100) / 100;
    const h = Math.round((Math.max(o, p) + rnd() * 4) * 100) / 100, l = Math.round((Math.min(o, p) - rnd() * 4) * 100) / 100;
    if (hole(i)) continue;
    out.push({ time: T0 + i * 300, open: o, high: h, low: l, close: p });
  }
  return out;
};
const c5 = gen(12345, 9, (i) => i === 700 || i === 1501), c5b = gen(777, 16, (i) => i % 61 === 7 && i < 2290);
const agg = (bars, M) => { const B = []; for (const c of bars) { const T = c.time - (c.time % M), b = B[B.length - 1]; if (!b || b.time !== T) B.push({ ...c, time: T }); else { b.high = Math.max(b.high, c.high); b.low = Math.min(b.low, c.low); b.close = c.close; } } return B; };
const DAY = 86400e3, tEnd = c5[c5.length - 1].time * 1000;
const sma = (k, cc) => Array.from({ length: 9 }, (_, i) => ({ t: Math.floor(tEnd / DAY) * DAY - (8 - i) * DAY, v: 2990 + i * 6 + k, ...(cc ? { c: cc + i } : {}) }));
const swing = (o) => ({ ok: true, "1h": { hi: { price: 3061.5, known_t: tEnd - 30 * 3600e3 }, lo: { price: 2931.25, known_t: tEnd - 20 * 3600e3 }, last_break: { t: tEnd - 70 * 60e3, dir: 1, level: 3012.4 } },
  "30m": { hi: { price: 3008.75, known_t: tEnd - 2 * 3600e3 }, lo: { price: 2988.1, known_t: tEnd - 26 * 3600e3 }, last_break: { t: tEnd - 9 * 3600e3, dir: -1, level: 2997.3 } }, ...o });
const sit = { computed_at: c5[c5.length - 1].time - 5, read: { lines: [{ topic: "큰 손", grade: "근거", dir: 1, text: "a — b: c" }, { topic: "청산", grade: "설명", dir: 0, text: "x" }] } };
// 갈래: 5분(SMA50 날 바뀜 · 스윙 위·아래·안 · 돌파 알약) · 1시간 1주일 창(뉴욕 상자 여럿 · 표식 여럿) · 30분 지나간 창(panned · 마감 대기 없음) · 추세 ok 아님·스윙 없음(표식만) ·
//   좁은 플롯(작은 알약 · 짧은 이름) · 지금 읽기 있음(판 자리 커짐 → 알약 비킴) · 마감 대기(지금가가 스윙 위) + 전날 종가 없음(c 없음) · SOXL(CCI 만)
const cases = [
  { tfK: 1, n: 36, endAt: 0, trend: { ok: true, sma50: sma(0, 3000) }, swing: swing(), price: 3001.2 },
  { tfK: 12, n: 160, endAt: 0, trend: { ok: true, sma50: sma(-15, 2985) }, swing: swing(), price: 3001.2 },
  { tfK: 6, n: 72, endAt: 400, pan: true, trend: { ok: true, sma50: sma(4, 3020) }, swing: swing(), price: 3100 },
  { tfK: 12, n: 120, endAt: 0, trend: { ok: false }, swing: null, price: 0 },
  { tfK: 1, n: 144, endAt: 0, cw: 480, trend: { ok: true, sma50: sma(0, 3000) }, swing: swing(), price: 3001.2 },
  { tfK: 6, n: 200, endAt: 0, sit, trend: { ok: true, sma50: sma(9) }, swing: swing(), price: 3062 },
  { tfK: 1, n: 288, endAt: 0, trend: { ok: true, sma50: sma(0) }, swing: null, price: 2930, asset: "soxl" },
  // 둘째 벌(c5b): 구멍 많음 · 큰 흔들림 · 돌파 시각이 분 눈금 밖(measDur 반올림) · 판 자리와 겹치는 알약(위로 몰린 가격 축)
  { src: c5b, tfK: 1, n: 120, endAt: 0, trend: { ok: true, sma50: sma(40, 3100) }, swing: swing({ "1h": { hi: { price: 3061.5, known_t: tEnd - 30 * 3600e3 }, lo: { price: 2931.25, known_t: tEnd - 20 * 3600e3 }, last_break: { t: tEnd - 70 * 60e3 - 50e3, dir: -1, level: 3012.4 } } }), price: 3001.2 },
  { src: c5b, tfK: 12, n: 168, endAt: 0, sit, trend: { ok: true, sma50: sma(-60, 2900) }, swing: swing(), price: 2990, ypad: [-400, 40] },
  { src: c5b, tfK: 6, n: 96, endAt: 150, sit, trend: { ok: true, sma50: sma(0) }, swing: swing(), price: 3001.2, ypad: [-150, 20] },
  { src: c5b, tfK: 1, n: 288, endAt: 37, trend: { ok: false }, swing: null, price: 0, ypad: [-80, 10] },
  // 창 = 뉴욕 개장(10-29 13:30 UTC = 450번째 봉)부터 14봉 → 꼬리표·알약이 판 자리(왼쪽 위)와 겹쳐 비킨다
  { tfK: 1, n: 14, endAt: 1834, trend: { ok: false }, swing: null, price: 0, ypad: [-20, 3] },
  { tfK: 1, n: 12, endAt: 1827, trend: { ok: false }, swing: null, price: 0, ypad: [-140, 0] },
  { tfK: 1, n: 20, endAt: 1828, trend: { ok: false }, swing: null, price: 0, ypad: [-60, 2] },
  { src: c5b, tfK: 12, n: 100, endAt: 600, trend: { ok: true, sma50: sma(9) }, swing: null, price: 0, cw: 500 },
];
const mkEl = (tag) => ({ tag, attrs: {}, kids: [], textContent: "", style: {}, classList: { add() {} },
  setAttribute(k, v) { this.attrs[k] = String(v); }, getAttribute(k) { return this.attrs[k] ?? null; },
  appendChild(c) { this.kids.push(c); return c; }, insertBefore(c, r) { const i = this.kids.indexOf(r); this.kids.splice(i < 0 ? this.kids.length : i, 0, c); return c; },
  addEventListener() {}, querySelector() { return null; }, querySelectorAll() { return []; }, remove() {}, focus() {} });
const fw = (s, font) => { const [wt, z] = font.split(" "); return s.length * parseFloat(z) * 0.55 + Number(wt) / 1000; };
// 요소 → [종류, 수, 글] (색 = var 이름 · 없는 투명도·굵기 = 1)
const nums = (s) => (s.match(/-?[\d.]+(e-?\d+)?/g) || []).map(Number);
const v = (s) => (s == null ? "" : s.replace(/^var\(--(.*)\)$/, "$1"));
const dash = (s) => (s && s !== "none" ? nums(s) : []);
const flat = (e, out = []) => {
  const a = e.attrs, op = (k) => (a[k] == null ? 1 : Number(a[k]));
  if (["defs", "clipPath", "pattern", "title"].includes(e.tag)) return out;
  if (e.tag === "polyline") out.push(["poly", [...nums(a.points), op("stroke-opacity"), op("stroke-width"), ...dash(a["stroke-dasharray"])], v(a.stroke)]);
  else if (e.tag === "line") out.push(["poly", [+a.x1, +a.y1, +a.x2, +a.y2, op("stroke-opacity"), op("stroke-width"), ...dash(a["stroke-dasharray"])], v(a.stroke)]);
  else if (e.tag === "rect") out.push(["rect", [+a.x, +a.y, +a.width, +a.height, +(a.rx || 0), op("fill-opacity"), a.stroke ? op("stroke-opacity") : 0, ...dash(a["stroke-dasharray"])], `${v(a.fill)}|${v(a.stroke)}`]);
  else if (e.tag === "path" && a.d.includes("h")) { const q = nums(a.d); out.push(["chip", [q[0] - 5, q[1], q[2] + 5, q[3]], `${v(a.fill)}|${v(a.stroke)}`]); }
  else if (e.tag === "path") out.push(["path", [...nums(a.d), op("stroke-width")], `${v(a.fill)}|${v(a.stroke)}`]);
  else if (e.tag === "text") out.push(["text", [+a.x, +a.y, +a["font-size"], +a["font-weight"]], `${e.textContent}|${a["text-anchor"] || "start"}|${a["dominant-baseline"] || ""}|${v(a.fill)}`]);
  for (const k of e.kids) flat(k, out);
  return out;
};
const inputs = [], outs = [];
for (const k of cases) {
  const src = k.src || c5, full = src.slice(0, src.length - k.endAt), tfb = k.tfK === 1 ? full : agg(full, k.tfK * 300), bars = tfb.slice(-k.n);
  const ml = 1, cw = k.cw || 1100, mt = 58, ch = 700, x0b = 0.3, lo = Math.min(...bars.map((b) => b.low)) - 12 + (k.ypad || [0, 0])[0], hi = Math.max(...bars.map((b) => b.high)) + 9 + (k.ypad || [0, 0])[1];
  const slot = cw / k.n, ySpan = Math.max(hi - lo, 1e-5), nowMs = full[full.length - 1].time * 1000 + 40e3, asset = k.asset || "eth";
  const svg = mkEl("svg"); svg.id = "candleSvgSnapshot";
  const fpBoard = { rows: [], cond: [], top: 6 };
  const env = { el: () => svg, chartGeo: { ml, cw, n: k.n, mt, pb: mt + ch, ymin: lo, ymax: hi, off: x0b, bars }, chartFull: () => full, fpAltOn: () => false, chartTfK: k.tfK,
    activeSnapshotAsset: asset, fpBoard, dirFold: false, latestSituation: k.sit || null, measureTextW: fw, document: { createElementNS: (ns, t) => mkEl(t) }, fpTipOn() {}, showTooltip() {}, hideTooltip() {},
    Date: { now: () => nowMs }, latestTrend: k.trend, latestSwing: k.swing ? { ...k.swing, asset } : null, latestLivePriceByAsset: { [asset]: k.price }, ASSET_CONFIG: { [asset]: { dp: 1 } },
    chartPanEnd: k.pan ? 5 : null, candles: bars, xAt: (i) => ml + (i + x0b) * slot, yAt: (q) => mt + ((hi - q) * ch) / ySpan, bw: slot * 0.86, mt, plotBottom: mt + ch, ml, cw,
    LANE_IN: 132, mobileChart: false, gutOn: true, fpNotes: [], svg, NS: "x", FPW: false, plotClip: "url(#c)", isSnapshotChart: true };
  const px = new Proxy(env, { has: (t, q) => q !== Symbol.unscopables, get: (t, q) => (q in t ? t[q] : globalThis[q]), set: (t, q, val) => { t[q] = val; return true; } });
  const ev = new Function("px", `with (px) { ${lib}\n{\n${snip}\n svg.__lines = lines; }\nrenderDirMarks(); return dirMemo ? dirMemo.ev : dirCalc(chartFull(), chartFull()[chartFull().length - 1].time); }`)(px);
  const dm = svg.kids.find((e) => e.attrs.id === "dirmk");
  outs.push({ ev,
    rows: fpBoard.rows.map(({ d, name, sub }) => ({ d, name, sub })), cond: fpBoard.cond, lines: flat(svg.__lines),
    pills: svg.kids.filter((e) => e !== dm).flatMap((e) => flat(e)), dirmk: dm ? flat(dm) : [] });
  inputs.push({ c5: full, bars, tfK: k.tfK, asset, G: { ml, cw, n: k.n, mt, ch, ymin: lo, ymax: hi, x0b }, panned: !!k.pan, price: k.price, dp: 1, trend: k.trend, swing: k.swing || null, sit: k.sit || null, now: nowMs });
}
if (!process.env.OUT) fs.writeFileSync(here + "fixture/ovl_in.json", JSON.stringify(inputs) + "\n");
fs.writeFileSync(process.env.OUT || here + "fixture/ovl_js.json", JSON.stringify(outs) + "\n");
console.log(outs.map((o) => `사건 ${o.ev.length} 줄 ${o.rows.length} 조건 ${o.cond.length} 선 ${o.lines.length} 알약 ${o.pills.length} 표식 ${o.dirmk.length}`).join("\n"));
