// 풋프린트 차트 겹침 정답지: 지금 화면의 실제 코드(app.js DIRCALC 묶음 · renderCandleSvg 안 «③ 일봉 SMA50 ~ 1h·30m 스윙» 조각 · renderDirMarks · dirPill · dirTri · measIdx · measDur ·
// fpBoardBox · dirReadNow · lineSt)를 가짜 전역·가짜 DOM 에서 그대로 돌린다 → fixture/ovl_in.json(입력) · fixture/ovl_js.json(사건 목록 · 판 줄 · svg 요소).
// 글 폭 = 지어낸 식(글자 수 × 크기 × .55 + 굵기/1000 · bold = 700) -- rtui 시험이 같은 식을 쓴다. 캔들·응답은 전부 지어낸 값.
// 11-29 열둘째: 가격 꼬리표 칸 통째(riskLevels = nearestLiquidationLevel·srLevelsLive · painFarLevels·liq_tab.js liqPainFar · trendFlipLevels · reach24 →
//   priceLabels 화면 밖 빼기·겹침 회피·그리기 전부) · 가짜 DOM 이 .edge-l·현재가 숫자([data-live=label][data-with-price=num]) 고르기와 textContent(<title> 글 포함)를 흉내 낸다.
// 실행: node rtui/compare/ovl_js.mjs   (바깥 접속 없음) · APP_JS=<app.js 사본> OUT=<출력 json> 로 변이 시험
import fs from "node:fs";
const here = new URL(".", import.meta.url).pathname;
const src = fs.readFileSync(process.env.APP_JS || here + "../../dashboard/live/app.js", "utf8");
const lts = fs.readFileSync(process.env.LIQ_TAB_JS || here + "../../dashboard/live/liq_tab.js", "utf8");
const ltSnip = lts.slice(lts.indexOf("  var PERS = ["), lts.indexOf("  var pullTxt"));   // liqReach · liqPainFar(painOf · sweptRange) -- S.all · asset() 는 가짜
const fn = (name) => { const i = src.indexOf(`\nfunction ${name}(`); if (i < 0) throw name; return src.slice(i, src.indexOf("\n}\n", i) + 3); };
const line = (head) => { const i = src.indexOf("\n" + head); if (i < 0) throw head; return src.slice(i, src.indexOf("\n", i + 1)); };
const cut = (a, b) => { const i = src.indexOf(a), j = src.indexOf(b, i); if (i < 0 || j < 0) throw a; return src.slice(i, j); };
const lib = [cut("// DIRCALC-BEGIN", "// DIRCALC-END"), fn("measIdx"), fn("measDur"), fn("dirTri"), fn("dirPill"), fn("dirReadNow"), line("const dirReadH = "), line("const fpBoardBox = "),
  line("const FPB_W = "), line("const OB_ASSETS = "), line("const DIRMK_ASSETS = "), line("const dirOn = "), line("const dirWant = "), line("let dirMemo = "), line("const mcLine = "),
  cut("\nconst LINE_DEF = ", "\nconst LS_DASH"), line("const LS_DASH = "), line("const LS_COL = "), fn("lineSt"), fn("renderDirMarks"),
  fn("formingVwap"), line("const tfT = "), line("const barSecs = "), line("const chartTfFull = "), fn("mcBollinger"), fn("mcEma"), fn("mcSmma"), fn("mcVwma"), line("const tfCMemo = "), fn("tfCandles"), fn("mcVwapOf"), line("const obWant = "), line("const OB_N = "), line("const obMemo = "), line("const OB_STAT = "),
  fn("obFvgCalc"), fn("renderObFvg"), line("const SR_LEAN_POLL_MS = "), line("let latestSrLean = "), line("const srLeanNowS = "), fn("srLeanRead"), fn("renderSrLean"),
  fn("reach24"), line("const pctTxt = "), line("const lineDig = "), line("const lineFmt = "), fn("srLevelsLive"), fn("liqSweepIdx"), fn("liqMapKnownUntilSec"), fn("painFarLevels"),
  fn("nearestLiquidationLevel"), fn("trendFlipLevels"), line("const MARKER_W = "), fn("markerPoints")].join("\n");
const snip = cut("      const mk = (parent, tag, attrs, text) => {", "      // ④ HL 고래");   // VWAP ±σ · 볼린저 · 이동평균 다섯 · 주간·앵커 VWAP 포함(12-01)
const vetoSnip = cut("  // ── 추세 veto", "\n  // ── 청산맵 신호 마커");
// 선 이름 꼬리표 칸(fpNotes): 현재가 꼬리표 자리 미리 셈(+ 첫 겹침 회피) · 꼬리표 칸 합류·다시 겹침 회피 · 범례/색 눈금 정의 · 색 눈금 갈래(legOn) · 위 범례 두 줄
// 11-29 열둘째: riskLevels 넣기(최대 고통 띠 = bgI) · 화면 밖 지지·저항·고통 빼기 · 레벨 꼬리표 그리기(지지·저항 띠 · 고통 점선 · 추세 전환 삼각형 · 판 옆 왼쪽 상자)까지 루프 통째
const noteSnip = [fn("declutterTagY"), fn("fmtNum"), line("const pxDp = "), "{ " + cut("  (riskLevels || []).forEach((level) => {", "  // Precompute clamped"),
  cut("  priceLabels.forEach(p => {\n    const rawY = yAt(p.val);", "  // 🔴2026-09-26 비평"),
  line("  declutterTagY(priceLabels, mt + 9, plotBottom - 9, 2"), cut("  if (gutOn && fpNotes.length) {", "  const tagX = ml + cw + 4"), cut("  const tagX = ml + cw + 4", "  priceLabels.forEach(p => {\n    const labelYRaw"),
  cut("  priceLabels.forEach(p => {\n    const labelYRaw", "  if (legItems.length && mt >= 44) {"),
  cut("  if (legItems.length && mt >= 44) {", "  // 2026-09-22 사용자 지시: 모바일은 배지 대신"), " }"].join("\n");

// ── 지어낸 5분봉 1주일+(2026-10-28 ~ 11-04 UTC -- 뉴욕 서머타임 끝(11-01)을 걸친다) · 구멍 2곳(묶음 버림 갈래) ──
let seed = 12345;
const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
const T0 = 1793145600;
let VK = 1;
const gen = (sd, amp, hole) => {   // 지어낸 5분봉 2300개(구멍 = hole(i) 참) -- 두 벌: 잔잔한 것 · 크게 흔들리고 구멍 많은 것
  seed = sd; const out = []; let p = 3000;
  for (let i = 0; i < 2300; i++) {
    const o = p, drift = Math.sin(i / 90) * 2.2 * amp / 9;
    p = Math.round((p + drift + (rnd() - 0.5) * amp) * 100) / 100;
    const h = Math.round((Math.max(o, p) + rnd() * 4) * 100) / 100, l = Math.round((Math.min(o, p) - rnd() * 4) * 100) / 100;
    if (hole(i)) continue;
    out.push({ time: T0 + i * 300, open: o, high: h, low: l, close: p, volume: Math.round(rnd() * 90 + 1) });
  }
  let m = 0, s2 = 0, C = 0, atr = null, cur = 0;
  out.forEach((c, i) => {
    const tp = (c.high + c.low + c.close) / 3, v = c.volume;
    if (i && Math.floor(c.time / 86400) !== Math.floor(out[i - 1].time / 86400)) m = s2 = C = 0;
    const n = C + v, m1 = (m * C + tp * v) / n; s2 = Math.sqrt(Math.max(0, (C * (s2 * s2 + m * m) + tp * tp * v) / n - m1 * m1)); m = m1; C = n;
    Object.assign(c, { vwap: m, vsd: s2, vcum: C });
    const tr = i ? Math.max(c.high - c.low, Math.abs(c.high - out[i - 1].close), Math.abs(c.low - out[i - 1].close)) : c.high - c.low;
    atr = atr == null ? tr : atr + (tr - atr) / 144;
    if (i >= 143) {
      let s = 0; for (let j = i - 143; j <= i; j++) s += out[j].close / 144;
      const dev = (c.close - s) / s, eps = VK * atr / c.close; cur = dev > eps ? 1 : dev < -eps ? -1 : cur;
      Object.assign(c, { sma: s, atr, veto: cur, drop: out[i - 143].close, vn: 144, vk: VK });
    }
  });
  return out;
};
const c5 = gen(12345, 9, (i) => i === 700 || i === 1501), c5b = gen(777, 16, (i) => i % 61 === 7 && i < 2290);
VK = 2; const c5k = gen(4242, 7, (i) => i === 1000), c5r = gen(88, 12, (i) => i === 900);   // 밴드 배수 2(참조선 ±1) · c5r = 오더블록 «버팀» 판정이 창 끝 2시간 안에 나는 벌
const DAY = 86400e3, tEnd = c5[c5.length - 1].time * 1000;
const sma = (k, cc) => Array.from({ length: 9 }, (_, i) => ({ t: Math.floor(tEnd / DAY) * DAY - (8 - i) * DAY, v: 2990 + i * 6 + k, ...(cc ? { c: cc + i } : {}) }));
const swing = (o) => ({ ok: true, "1h": { hi: { price: 3061.5, known_t: tEnd - 30 * 3600e3 }, lo: { price: 2931.25, known_t: tEnd - 20 * 3600e3 }, last_break: { t: tEnd - 70 * 60e3, dir: 1, level: 3012.4 } },
  "30m": { hi: { price: 3008.75, known_t: tEnd - 2 * 3600e3 }, lo: { price: 2988.1, known_t: tEnd - 26 * 3600e3 }, last_break: { t: tEnd - 9 * 3600e3, dir: -1, level: 2997.3 } }, ...o });
const srl = (o = {}) => ({ ok: true, stale: false, pct: { top: 56, bot: 55 }, now: 0, ev: [
  { a: -20, L: 0.0, d: 5, y: null, grp: "top", side: 1, look: 60 }, { a: -10, L: 0.4, d: 5, y: null, grp: "bot", side: 1, look: 240 }, { a: -25, L: -3, d: 5, y: null, grp: "bot", side: -1, look: 1440 },
  { a: -3600, L: -2, d: 5, y: 1, grp: "top", side: -1, look: 60 }, { a: -5400, L: 1.5, d: 5, y: 0, grp: "top", side: 1, look: 240 }, { a: -7000, L: -1, d: 5, y: 1, grp: "bot", side: 1, look: 60 },
  { a: -2000, L: 0.5, d: 5, y: null, grp: "bot", side: -1, look: 60 }, { a: -2000, L: 0.6, d: 5, y: 0, grp: "bot", side: -1, look: 60 },
  { a: -9e5, L: 0, d: 5, y: 1, grp: "top", side: 1, look: 60 }, { a: -100, L: 9e3, d: 5, y: null, grp: "top", side: 1, look: 60 }], ...o });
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
  // VWAP·veto·OB·레벨 5분: 형성 봉 VWAP 없음(formingVwap 이 직전 봉에서 잇는다) · 날 바뀐 형성 봉 · 밴드 배수 2 · veto 없음 · 레벨 5분 멈춤 · 서버 시계 차
  { tfK: 1, n: 72, endAt: 0, sit, formVwap: true, srl: srl(), skew: 3, trend: { ok: true, sma50: sma(0, 3000) }, swing: swing(), price: 3001.2 },
  { tfK: 1, n: 48, endAt: "day", formVwap: true, srl: srl(), trend: { ok: false }, swing: null, price: 0 },
  { tfK: 6, n: 30, endAt: "day", formVwap: true, zeroVol: true, trend: { ok: false }, swing: null, price: 0 },   // 날 바뀐 형성 봉 거래량 0 = VWAP 못 이음(그 봉만 비움)
  { src: c5k, tfK: 6, n: 80, endAt: 0, formVwap: true, srl: srl(), skew: -2, trend: { ok: false }, swing: swing(), price: 3001.2 },
  { src: c5k, tfK: 1, n: 100, endAt: 0, srl: srl({ stale: true }), trend: { ok: false }, swing: null, price: 0, ypad: [-30, 30] },
  { src: c5b, tfK: 12, n: 120, endAt: 0, noVeto: true, srl: srl(), trend: { ok: false }, swing: null, price: 0 },
  { src: c5k, tfK: 1, n: 200, endAt: 0, sit, srl: srl(), trend: { ok: true, sma50: sma(0) }, swing: swing(), price: 3001.2, cw: 500 },
  // 오더블록 판정 알약: 버팀(채운 알약) · 깨짐(빈 알약) + veto 워밍업(측면 0)
  { src: c5r, tfK: 1, n: 288, endAt: 621, srl: srl(), trend: { ok: false }, swing: null, price: 0 },
  { tfK: 1, n: 144, endAt: 55, vetoZero: true, trend: { ok: false }, swing: null, price: 0 },
  // 꼬리표 칸: 좁은 플롯(범례 9px) · 현재가가 이름들 사이(겹침 회피로 밀림)
  { src: c5b, tfK: 12, n: 168, endAt: 0, sit, trend: { ok: true, sma50: sma(-60, 2900) }, swing: swing(), price: 2990, ypad: [-400, 40], cw: 150 },
  { tfK: 1, n: 36, endAt: 0, trend: { ok: true, sma50: sma(0, 3000) }, swing: swing(), price: 2933, yhi: 3070, ylo: 2929 },   // 현재가 바로 밑 이름이 바닥 근처 → 뒤로 되밀기(declutterTagY 둘째 돌기)
  { src: c5r, tfK: 1, n: 40, endAt: 621, yhi: 3080, ypad: [-100, 0], cw: 300, srl: srl(), trend: { ok: false }, swing: null, price: 0 },   // 버팀 알약이 판 자리 밑 → 비킨다
  // 11-29 열한째 지표 팝업 스위치(mcLine · inp.rs): FVG 켬(빗금 몸·빈 알약·판 줄) · 기본 켠 것 끔 · RSI 다이버전스 켬(선 + 삼각형)
  { tfK: 1, n: 144, endAt: 0, ml: { fvg: true }, trend: { ok: true, sma50: sma(0, 3000) }, swing: swing(), price: 3001.2 },
  { src: c5b, tfK: 12, n: 168, endAt: 0, ml: { fvg: true }, sit, trend: { ok: true, sma50: sma(-60, 2900) }, swing: swing(), price: 2990, ypad: [-400, 40] },
  { src: c5k, tfK: 6, n: 120, endAt: 0, ml: { fvg: true, ob: false }, srl: srl(), trend: { ok: false }, swing: swing(), price: 3001.2, ypad: [-200, 200] },
  { src: c5r, tfK: 1, n: 288, endAt: 0, ml: { fvg: true }, cw: 480, trend: { ok: false }, swing: null, price: 0, ypad: [-300, 300] },
  { src: c5b, tfK: 1, n: 288, endAt: 0, ml: { fvg: true }, trend: { ok: false }, swing: null, price: 0, ypad: [-500, 500] },
  { tfK: 1, n: 72, endAt: 0, sit, formVwap: true, srl: srl(), ml: { vwap: false, veto: false, sma50: false, sw1h: false, ob: false, orb: false, srl: false, rdiv: true }, trend: { ok: true, sma50: sma(0, 3000) }, swing: swing(), price: 3001.2 },
  { src: c5b, tfK: 12, n: 168, endAt: 0, ml: { cci: false, rsi2: false, sw30m: false, rdiv: true, fvg: true }, trend: { ok: true, sma50: sma(-60, 2900) }, swing: swing(), price: 2990, ypad: [-400, 40] },
  // 11-29 열둘째 가격 꼬리표: 선 이름 없음(겹침 간격 22) · 위가 잘린 축(추세 전환 화면 밖 ↑ · 흐린 삼각형) · 판 옆으로 비키는 꼬리표 · 지금가 없음(닿을 확률·고통 없음)
  { tfK: 1, n: 60, endAt: 0, ml: { vwap: false }, trend: { ok: false }, swing: null, price: 3001.2 },
  { tfK: 1, n: 60, endAt: 0, ml: { vwap: false }, trend: { ok: true, sma50: sma(0, 3000) }, swing: null, price: 3001.2, ypad: [0, -45] },
  { src: c5k, tfK: 6, n: 40, endAt: 0, trend: { ok: true, sma50: sma(0) }, swing: swing(), price: 3001.2, ypad: [-30, -20] },
  { src: c5r, tfK: 1, n: 90, endAt: 300, ml: { vwap: false }, trend: { ok: true, sma50: sma(0, 3000) }, swing: null, price: 0 },
  // 12-01 기본 끔 지표 여덟: 5분(볼린저 · 이동평균 다섯 · 주간·앵커 VWAP 셋 중 화면 안 둘) · 1시간 1주일(volPre 이어 붙인 VWMA · 시장 세션 VWAP + 형성 봉 세션 잇기 · 앵커 하나 화면 밖)
  { tfK: 1, n: 120, endAt: 0, ml: { bb: true, ema5: true, ema20: true, vwma: true, smma21: true, smma50: true, wvwap: true }, pre: true, mctx: { available: true, vwap_week: 3010.5, avwap_hi: 3030.25, avwap_lo: 2500 },
    trend: { ok: true, sma50: sma(0, 3000) }, swing: swing(), price: 3001.2 },
  { tfK: 12, n: 168, endAt: 0, formVwap: true, sess: true, ml: { vsess: true, vwma: true, ema20: true, smma50: true, bb: true, wvwap: true }, pre: true, mctx: { available: true, vwap_week: 3000, avwap_hi: 0, avwap_lo: 2980.5 },
    trend: { ok: false }, swing: null, price: 0 },
];
// 시장 세션 VWAP 칸(지어낸 것 -- 8시간 묶음 = 아시아·유럽·미국 · 묶음마다 다시 센다)
const addSess = (cs) => { let m = 0, s2 = 0, C = 0, st = null;
  for (const c of cs) {
    const s0 = c.time - (c.time % 28800), tp = (c.high + c.low + c.close) / 3, v = c.volume;
    if (s0 !== st) { m = s2 = C = 0; st = s0; }
    const n = C + v, m1 = (m * C + tp * v) / n; s2 = Math.sqrt(Math.max(0, (C * (s2 * s2 + m * m) + tp * tp * v) / n - m1 * m1)); m = m1; C = n;
    Object.assign(c, { svwap: m, svsd: s2, svcum: C, sstart: s0, sname: ["아시아", "유럽", "미국"][(s0 % 86400) / 28800] });
  } };
// volPre 흉내: 첫 봉 앞 100시간 5분봉 [시각, 종가, 거래량]
const mkPre = (t0) => Array.from({ length: 1200 }, (_, j) => [t0 - 300 * (1200 - j), 2990 + Math.sin(j / 37) * 12, 20 + (j * 7) % 50]);
// 가짜 요소: _t = 제 글 · textContent = 제 글 + 아이들 글(<title> 포함 -- 진짜 DOM) · 쓰면 아이들을 지운다 · firstChild = 글 마디
const mkEl = (tag) => { const e = { tag, attrs: {}, kids: [], _t: "", style: {}, dataset: {}, cls: new Set(),
  get textContent() { return this._t + this.kids.map((k) => k.textContent).join(""); }, set textContent(v) { this._t = String(v); this.kids = []; },
  get firstChild() { return this._t !== "" ? { nodeValue: this._t } : this.kids[0] || null; },
  getComputedTextLength() { return fw(this._t, `${this.attrs["font-weight"] || 400} ${this.attrs["font-size"] || 16}px x`); },
  setAttribute(k, v) { this.attrs[k] = String(v); }, getAttribute(k) { return this.attrs[k] ?? null; },
  appendChild(c) { this.kids.push(c); return c; }, insertBefore(c, r) { const i = this.kids.indexOf(r); this.kids.splice(i < 0 ? this.kids.length : i, 0, c); return c; },
  get childNodes() { return this.kids; },
  addEventListener() {}, querySelector() { return null; }, querySelectorAll(sel) {
    const out = [];
    if (sel.includes(".edge-l")) {   // '.edge-l, [data-live="label"][data-with-price="num"]' -- 문서 차례
      const walk = (q) => { for (const k of q.kids) { if (k.cls.has("edge-l") || /(^| )edge-l( |$)/.test(k.attrs.class || "") || (k.dataset.live === "label" && k.dataset.withPrice === "num")) out.push(k); walk(k); } };
      walk(this); return out;
    }
    const ids = [...sel.matchAll(/#(\w+) rect\[rx\]/g)].map((m) => m[1]);
    const walk = (q, on) => { for (const k of q.kids) { const o = on || ids.includes(k.attrs.id); if (o && k.tag === "rect" && k.attrs.rx != null) out.push(k); walk(k, o); } };
    walk(this, false); return out;
  }, remove() {}, focus() {} };
  e.classList = { add: (c) => e.cls.add(c) };
  return e; };
const fw = (s, font) => { const [wt, z] = font.split(" "); return s.length * parseFloat(z) * 0.55 + (wt === "bold" ? 700 : Number(wt)) / 1000; };
// 요소 → [종류, 수, 글] (색 = var 이름 · 없는 투명도·굵기 = 1)
const nums = (s) => (s.match(/-?[\d.]+(e-?\d+)?/g) || []).map(Number);
const v = (s) => (s == null ? "" : s.replace(/^var\(--(.*)\)$/, "$1").replace(/^liq-support$/, "good").replace(/^liq-resistance$/, "bad"));   // styles.css 44: --liq-support = --good · --liq-resistance = --bad
const dash = (s) => (s && s !== "none" ? nums(s) : []);
const mix = (s) => { const m = /^color-mix\(in srgb, var\(--(.*?)\) (\d+)%, transparent\)$/.exec(s || ""); return m ? [m[1], m[2] / 100] : [v(s), 1]; };
const flat = (e, out = []) => {
  const a = e.attrs, op = (k) => (a[k] == null ? 1 : Number(a[k]));
  if (["defs", "clipPath", "pattern", "title"].includes(e.tag)) return out;
  if (e.tag === "polyline") out.push(["poly", [...nums(a.points), op("stroke-opacity") * mix(a.stroke)[1], op("stroke-width"), ...dash(a["stroke-dasharray"])], mix(a.stroke)[0]]);
  else if (e.tag === "polygon") out.push(["band", [...nums(a.points), mix(a.fill)[1]], mix(a.fill)[0]]);
  else if (e.tag === "line") out.push(["poly", [+a.x1, +a.y1, +a.x2, +a.y2, op("stroke-opacity"), op("stroke-width"), ...dash(a["stroke-dasharray"])], v(a.stroke)]);
  else if (e.tag === "rect") out.push(["rect", [+a.x, +a.y, +a.width, +a.height, +(a.rx || 0), op("fill-opacity") * op("opacity"), a.stroke ? op("stroke-opacity") : 0, ...dash(a["stroke-dasharray"])], `${v(a.fill)}|${v(a.stroke)}`]);
  else if (e.tag === "path" && a.d.includes("h")) { const q = nums(a.d); out.push(["chip", [q[0] - 5, q[1], q[2] + 5, q[3]], `${v(a.fill)}|${v(a.stroke)}`]); }
  else if (e.tag === "path" && a.fill === "none") out.push(["spath", [...nums(a.d), op("stroke-width"), op("opacity"), ...dash(a["stroke-dasharray"])], v(a.stroke)]);
  else if (e.tag === "path") out.push(["path", [...nums(a.d), op("stroke-width")], `${v(a.fill)}|${v(a.stroke)}`]);
  else if (e.tag === "text") out.push(["text", [+a.x, +a.y, +a["font-size"], +(a["font-weight"] || 400)], `${e._t}|${a["text-anchor"] || "start"}|${a["dominant-baseline"] || ""}|${v(a.fill)}${a.stroke ? "|halo" : ""}`]);
  for (const k of e.kids) flat(k, out);
  return out;
};
// 꼬리표 칸: 선 이름 묶음(g)은 그 아이들 · 레벨 요소는 바로(현재가 알약 = data-live 는 fp.rs 몫이라 뺀다)
const op1 = (a, k) => (a[k] == null ? 1 : Number(a[k]));
const noteFlat = (gs) => gs.flatMap((g) => (g.tag === "g" ? g.kids : g.dataset.live ? [] : [g])).flatMap((e) => {
  const a = e.attrs, o = op1(a, "opacity");
  if (e.tag === "path" && / h10$/.test(a.d)) { const [x, y] = nums(a.d); return [["rect", [x - 1.5, y - 1.5, 13, 3, 1.5, 1, 0], `${v(a.stroke)}|`]]; }
  if (e.tag === "path") return [["poly", [...nums(a.d), +a["stroke-opacity"], 1, ...dash(a["stroke-dasharray"])], v(a.stroke)]];
  if (e.tag === "text") return [["text", [+a.x, +a.y, +a["font-size"], a["font-weight"] === "bold" ? 700 : +a["font-weight"]], `${e._t}|${a["text-anchor"] || "start"}||${v(a.fill)}`]];
  if (e.tag === "rect") return [["rect", [+a.x, +a.y, +a.width, +a.height, +(a.rx || 0), op1(a, "fill-opacity") * o, op1(a, "stroke-opacity") * o, +a["stroke-width"]], `${v(a.fill)}|${v(a.stroke)}`]];
  if (e.tag === "line") return [["poly", [+a.x1, +a.y1, +a.x2, +a.y2, op1(a, "stroke-opacity") * o, op1(a, "stroke-width"), ...dash(a["stroke-dasharray"])], v(a.stroke)]];
  if (e.tag === "polygon") { const q = nums(a.points); return [["band", [...q, q[0], q[1], o], v(a.fill)]]; }   // 닫힌 세 점(rtui = 첫 점을 끝에 한 번 더)
  throw e.tag;
});
// 꼬리표 자료(지어낸 것 · 입력 차례 ix 로 갈래): 1일 지도(지지·저항 6개씩 · 지도 끝 시각 · 칸 40개) · S.all(하루 σ · 주기 다섯 봉우리) · 추세 뒤집힘 가격 다섯
const lvIn = (k, ix, full, bars, asset) => {
  const P = k.price > 0 ? k.price : full[full.length - 1].close, tEnd = full[full.length - 1].time;
  const lo = Math.min(...bars.map((b) => b.low)), hi = Math.max(...bars.map((b) => b.high)), sp = Math.max(hi - lo, 1), m = 1 + (ix % 3) * 0.35;
  const W = [0.31, 0.9, 0.5, 0.05, 0.7, 0.2], lvl = (sg, fr) => fr.map((f, j) => ({ price: P + sg * sp * f * m, weight_pct: W[(j + ix) % 6], distance_pct: 0 }));
  const iso = (t) => new Date(t * 1000).toISOString().replace(".000Z", "+00:00");
  const map = { warmed_up: ix % 9 !== 8, current_price: P + 0.7, bin_width: 1,
    levels_known_until: ix % 4 === 0 ? undefined : iso(tEnd - 300 * (3 + (ix * 7) % 40)), heatmap_history: ix % 8 === 4 ? [{ ts_utc: iso(tEnd - 3 * 3600 - 120) }] : [],
    support_levels: lvl(-1, [0.04, 0.09, 0.15, 0.3, 0.55, 1.4]), resistance_levels: lvl(1, [0.05, 0.11, 0.2, 0.33, 0.7, 1.6]),
    heatmap_bins: Array.from({ length: 40 }, (_, j) => ({ price: P * (1 + (j - 20) * 0.0021 * m), weight_pct: ((j * 37 + ix * 11) % 100) / 100 })) };
  const pk = (f, a) => [P + sp * f, a];
  const all = ix % 7 === 5 ? null : { ok: true, coins: { [asset]: { sigma_d: 0.012 + (ix % 5) * 0.004, generated_ms: (tEnd - 7200) * 1000, k3: ix % 2 ? [[tEnd - 3 * 3600, 0, 0, 0, 0]] : [],
    per: { "12H": { dn: [pk(-0.2 * m, 5e8), pk(-0.9, 4.8e8)], up: [pk(0.3 * m, 3e8)] }, "24H": { dn: [pk(-0.2 * m - P * 0.002 * (ix % 2) / sp, 6e8)], up: [pk(2.5, 1e8)] },
      "48H": { dn: [pk(-0.1, 9e9)] }, "1W": ix % 3 ? { dn: [pk(-0.45, 2e8), pk(-0.46, 1.9e8)], up: [pk(0.3 * m + P * 0.001 / sp, 2e8)] } : { up: [pk(0.6, 1e8)] }, "1M": { dn: [pk(-3, 1e8)] } } } } };
  if (k.trend && k.trend.ok) k.trend.votes = [{ L: 7, flip_price: lo + sp * 0.5 }, { L: 14, flip_price: lo + sp * 0.3 }, { L: 28, flip_price: hi + 5 }, { L: 56, flip_price: lo + sp * (0.05 + (ix % 5) * 0.2) }, { L: 90, flip_price: lo }];
  return { map, all };
};
const inputs = [], outs = [];
for (const k of cases) {
  const src = k.src || c5, endAt = k.endAt === "day" ? src.length - 1 - src.findLastIndex((c, i) => c.time % 86400 === 0 && i < src.length - 30) : k.endAt;
  const full = src.slice(0, src.length - endAt).map((c) => ({ ...c })), z = full[full.length - 1];
  if (k.sess) addSess(full);
  for (const q of ["sma", "atr", "veto", "drop", "vn", "vk"]) delete z[q];   // 형성 봉 = 서버가 veto 를 안 붙인다
  if (k.formVwap) for (const q of ["vwap", "vsd", "vcum", "svwap", "svsd", "svcum", "sstart", "sname"]) delete z[q];      // 화면이 직접 민 형성 봉(formingVwap 이 잇는다)
  if (k.zeroVol) z.volume = 0;
  if (k.vetoZero) for (const c of full) if (c.veto != null) { c.veto = 0; delete c.drop; }   // 워밍업 측면 · 형성 봉 한 칸 전진 없음
  if (k.noVeto) for (const c of full) for (const q of ["sma", "atr", "veto", "drop", "vn", "vk"]) delete c[q];
  const c5in = JSON.parse(JSON.stringify(full)), preIn = k.pre ? mkPre(full[0].time) : null, mctx = k.mctx ? { asset: k.asset || "eth", profile: k.mctx } : null;
  const pre = new Proxy({ chartTfK: k.tfK, F: full }, { has: (t, q) => q !== Symbol.unscopables, get: (t, q) => (q in t ? t[q] : globalThis[q]), set: (t, q, val) => { t[q] = val; return true; } });
  const bars = new Function("px", `with (px) { ${lib}\n formingVwap(F); return tfCandles(F); }`)(pre).slice(-k.n);
  const nowS0 = full[full.length - 1].time + 40 + (k.skew || 0), T5 = z.time, P5 = z.close;
  const srlIn = k.srl ? { ...k.srl, now: nowS0, ev: k.srl.ev.map((e) => ({ ...e, a: T5 + e.a, d: T5 + e.a + e.d, L: P5 + e.L })) } : null;
  const ml = 1, cw = k.cw || 1100, mt = 58, ch = 700, x0b = 0.3, lo = k.ylo ?? Math.min(...bars.map((b) => b.low)) - 12 + (k.ypad || [0, 0])[0], hi = k.yhi ?? Math.max(...bars.map((b) => b.high)) + 9 + (k.ypad || [0, 0])[1];
  const slot = cw / k.n, ySpan = Math.max(hi - lo, 1e-5), nowMs = full[full.length - 1].time * 1000 + 40e3, asset = k.asset || "eth";
  const svg = mkEl("svg"); svg.id = "candleSvgSnapshot"; svg.getBoundingClientRect = () => ({ left: 0 });
  const { map: lvMap, all: lvAll } = lvIn(k, inputs.length, full, bars, k.asset || "eth"), bgI = [];
  const xrr = ml + cw + 190, cur = k.price > 0 ? [{ val: k.price, color: "var(--accent)", label: "현재", dashed: true, width: 1, marker: false, behindCells: true }] : [], cur0 = cur[0];   // cur 는 declutterTagY 가 제자리 정렬한다 -- 현재가 꼬리표는 cur0
  const fpBoard = { rows: [], cond: [], top: 6 };
  const env = { el: (id) => (id === "fpLineBtn" ? null : svg), priceLabels: cur, w: xrr + 10, mr: 8, LBL: "C", TRADE_W: 66, BOOK_W: 0, __k2: 0, __k3: 0, chartGeo: { ml, cw, n: k.n, mt, pb: mt + ch, ymin: lo, ymax: hi, off: x0b, bars }, chartFull: () => full, fpAltOn: () => false, chartTfK: k.tfK, chart1m: false, fpWeekFor: () => (preIn ? { pre: preIn } : null), latestMarketCtx: mctx,
    activeSnapshotAsset: asset, fpBoard, dirFold: false, latestSituation: k.sit || null, measureTextW: fw, document: { createElementNS: (ns, t) => mkEl(t) }, fpTipOn() {}, showTooltip() {}, hideTooltip() {},
    Date: { now: () => nowMs, parse: Date.parse }, latestTrend: k.trend, latestSwing: k.swing ? { ...k.swing, asset } : null, latestLivePriceByAsset: { [asset]: k.price }, ASSET_CONFIG: { [asset]: { dp: 1 } },
    chartPanEnd: k.pan ? 5 : null, candles: bars, xAt: (i) => ml + (i + x0b) * slot, yAt: (q) => mt + ((hi - q) * ch) / ySpan, bw: slot * 0.86, mt, plotBottom: mt + ch, ml, cw,
    LANE_IN: 132, mobileChart: false, gutOn: true, fpNotes: [], svg, NS: "x", FPW: false, plotClip: "url(#c)", isSnapshotChart: true, ch, __srl: srlIn, __ml: k.ml || null, __skew: k.skew || 0, __k0: 0, __k1: 0,
    // 꼬리표 칸 루프 통째: 1일 지도 · S.all · 5분봉 · 그리기 붓(bg = 기록만)
    latestLiquidationMap: lvMap, S: { all: lvAll }, asset: () => asset, window: {}, candleHistoryByAsset: { [asset]: full }, riskLevels: [], __lv: [], footprint: true, bgI, bgBehind: 0, CV_ALL: {},
    cvRect: (q, x, y, w, h, c, a) => q.push(["rect", [x, y, w, h, 0, a, 0], `${v(c)}|`]), cvStroke() {}, cvLiveLine: null, post: [], quadY: mt + ch - 132 + 4, tradeX0: ml + cw, TRADE_L: 0,
    inkOnFill: () => "var(--on-fill)", pillW: (tw) => tw + 18, PROF: false, textW: (t) => fw(t.firstChild ? t.firstChild.nodeValue || "" : "", `${t.getAttribute("font-weight") || 400} ${t.getAttribute("font-size") || 16}px x`) };
  const px = new Proxy(env, { has: (t, q) => q !== Symbol.unscopables, get: (t, q) => (q in t ? t[q] : globalThis[q]), set: (t, q, val) => { t[q] = val; return true; } });
  const ev = new Function("px", `with (px) { ${lib}\n${ltSnip}\n if (__ml) Object.assign(mcLine, __ml);\n latestSrLean = __srl; srLeanSkew = __skew;\n{\n${snip}\n svg.__lines = lines; }\n __k0 = svg.kids.length;\n${vetoSnip}\n __k1 = svg.kids.length;\n`
    + `riskLevels = [...nearestLiquidationLevel(), ...painFarLevels(), ...trendFlipLevels(true, candles)]; __lv = riskLevels.map((l) => ({ ...l }));\n`
    + `__k2 = svg.kids.length;\n${noteSnip}\n __k3 = svg.kids.length;\n`
    + `renderObFvg(); renderDirMarks(); renderSrLean(); return dirMemo ? dirMemo.ev : dirCalc(chartFull(), chartFull()[chartFull().length - 1].time); }`)(px);
  const byId = (id) => { const e = svg.kids.find((q) => q.attrs.id === id); return e ? flat(e) : []; };
  outs.push({ ev, bars,
    rows: fpBoard.rows.map(({ d, name, sub }) => ({ d, name, sub })), cond: fpBoard.cond, lines: flat(svg.__lines),
    pills: svg.kids.slice(0, env.__k0).flatMap((e) => flat(e)), veto: svg.kids.slice(env.__k0, env.__k1).flatMap((e) => flat(e)),
    notes: noteFlat(svg.kids.slice(env.__k2, env.__k3)), curY: cur0 ? cur0.adjustedY : null,
    lv: env.__lv.map((l) => ({ val: l.val, c: v(l.color), label: l.label, width: l.width, marker: !!l.marker, band: l.band || null })), band: bgI.filter((q) => !("y0" in q)).flatMap((q) => { const o = []; q.p(o); return o; }), obfvg: byId("obfvg"), dirmk: byId("dirmk"), srlean: byId("srlean") });
  inputs.push({ map: lvMap, all: lvAll, c5: c5in, srl: srlIn, skew: k.skew || 0, tfK: k.tfK, asset, G: { ml, cw, n: k.n, mt, ch, ymin: lo, ymax: hi, x0b, xrr, quadY: mt + ch - 132 + 4 }, panned: !!k.pan, price: k.price, dp: 1, trend: k.trend, swing: k.swing || null, sit: k.sit || null, now: nowMs, ml: k.ml || null, ...(preIn ? { pre: preIn } : {}), ...(mctx ? { mctx } : {}) });
}
if (!process.env.OUT) fs.writeFileSync(here + "fixture/ovl_in.json", JSON.stringify(inputs) + "\n");
fs.writeFileSync(process.env.OUT || here + "fixture/ovl_js.json", JSON.stringify(outs) + "\n");
console.log(outs.map((o) => `사건 ${o.ev.length} 줄 ${o.rows.length} 조건 ${o.cond.length} 선 ${o.lines.length} 알약 ${o.pills.length} 표식 ${o.dirmk.length} veto ${o.veto.length} 꼬리표 ${o.notes.length} OB ${o.obfvg.length} 레벨 ${o.srlean.length} 가격줄 ${o.lv.length} 고통띠 ${o.band.length}`).join("\n"));
