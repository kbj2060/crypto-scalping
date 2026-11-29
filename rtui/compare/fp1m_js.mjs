// 1분봉 풋프린트 받기(app.js refreshFootprint1m · fp1mBuild) 정답지: 원본 구역을 잘라 가짜 fetch·시계·전역에서 걸음마다 돌리고 묻는 주소·받은 뒤 캔들·봉을 fixture/fp1m_js.json 으로.
// rtui/src/fp1m.rs 시험 js_parity 가 같은 걸음을 밟아 맞댄다. 숫자는 전부 지어낸 값(바깥 접속 없음). 실행: node rtui/compare/fp1m_js.mjs · APP_JS=<사본> OUT=<경로> 로 변이 시험
import fs from "node:fs";
const here = new URL(".", import.meta.url).pathname;
const app = fs.readFileSync(process.env.APP_JS || here + "../../dashboard/live/app.js", "utf8");
const a0 = app.indexOf("const fp1m = {"), a1 = app.indexOf("\n", app.indexOf("const fp1mBars = "));
if (a0 < 0 || a1 < a0) throw "cut";
const SRC = app.slice(a0, a1);

let seed = 5;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
const r2 = (v) => Math.round(v * 100) / 100;
function bar(t, p, o = {}) {
  const lv = [];
  for (let k = 0; k < 3 + Math.floor(rnd() * 5); k++) lv.push([r2(p + k * 0.5), r2(rnd() * 40), r2(rnd() * 40), 0, 0, r2(rnd() * 3), r2(rnd() * 3)]);
  const b = { time: t, levels: lv, dhl: [-1, 2, 0.5] };
  if (!o.noOhlc) b.ohlc = [p, r2(p + 2 + rnd()), r2(p - 2 - rnd()), r2(p + (rnd() - 0.5) * 3)];
  return b;
}
const T0 = 1795000020;   // 초 · 분 경계
const run = (n, t1, p, extra = {}) => Array.from({ length: n }, (_, i) => bar(t1 + i * 60, p + i * 0.3, { noOhlc: extra.hole === i }));
// 걸음: now(ms) · asset(그때 activeSnapshotAsset) · resp(묻게 되면 줄 응답 · null = 실패) · active(응답 때 activeSnapshotAsset)
const CASES = [
  [
    { now: T0 * 1000 + 30e3, asset: "eth", resp: { full: true, bucket: 0.5, bars: run(130, T0 - 129 * 60, 3000, { hole: 100 }) } },
    { now: T0 * 1000 + 30.1e3, asset: "eth" },                                              // 400ms 안 = 안 묻는다
    { now: T0 * 1000 + 30.5e3, asset: "eth", resp: { full: false, bucket: 0.5, bars: [bar(T0, 3044), bar(T0 + 60, 3045)] } },
    { now: T0 * 1000 + 31e3, asset: "eth", fail: true },                                    // 실패 = 그대로
    { now: T0 * 1000 + 300e3, asset: "eth", resp: { full: false, bucket: 0.5, bars: run(3, T0 + 240, 3050) } },   // 묵음(2봉 넘게) = 전량 · 갈아 끼움
    { now: T0 * 1000 + 301e3, asset: "btc", resp: { full: true, bucket: 30, bars: run(5, T0, 90000) } },          // 코인 바뀜 = 비움
    { now: T0 * 1000 + 302e3, asset: "btc", active: "xrp", resp: { full: true, bucket: 30, bars: run(2, T0 + 300, 91000) } },   // 받는 사이 바뀜 = 버림
    { now: T0 * 1000 + 303e3, asset: "xrp", resp: { full: false, bucket: 0, bars: run(4, T0 + 120, 0.6) } },
  ],
  [
    { now: T0 * 1000, asset: "eth", resp: { full: false, bucket: 0.5, bars: [] } },
    { now: T0 * 1000 + 500, asset: "eth", resp: { full: false, bucket: 0.5, bars: run(60, T0 - 59 * 60, 2500) } },
    { now: T0 * 1000 + 1000, asset: "eth", resp: { full: false, bucket: 0.5, bars: run(70, T0 - 59 * 60 + 600, 2510) } },   // 120 넘으면 오래된 쪽부터
    { now: T0 * 1000 + 1500, asset: "eth", resp: { full: true, bucket: 0.5, bars: run(5, T0 + 300, 2600) } },   // 묵지 않아도 full = 갈아 끼움
  ],
];

const out = [];
for (const steps of CASES) {
  let now = 0, active = "eth", pending = null;
  const env = {
    chart1m: true, flowOn: () => true, FOOTPRINT_POLL_MS: 400, FOOTPRINT_STALE_BARS: 2, API_FOOTPRINT_URL: "/api/footprint", scheduleSnapshotChartRender() {},
    console: { error() {} }, Date: { now: () => now },
    fetch: (url) => { pending.urls.push(url); const st = pending.st; if (st.active) active = st.active; return Promise.resolve(st.fail || !st.resp ? { ok: false, status: 500 } : { ok: true, json: () => Promise.resolve(JSON.parse(JSON.stringify(st.resp))) }); },
  };
  Object.defineProperty(env, "activeSnapshotAsset", { get: () => active });
  const px = new Proxy(env, { has: (t, k) => k !== Symbol.unscopables, get: (t, k) => (k in t ? t[k] : globalThis[k]), set: (t, k, v) => { t[k] = v; return true; } });
  const F = new Function("px", `with (px) { ${SRC}\nreturn { refreshFootprint1m, fp1mCandles, fp1mBars }; }`)(px);
  const rec = [];
  for (const st of steps) {
    now = st.now; active = st.asset; pending = { urls: [], st };
    await F.refreshFootprint1m();
    const cs = F.fp1mCandles().map((c) => [c.time, c.open, c.high, c.low, c.close, c.volume]), bs = F.fp1mBars().map((b) => [b.time, b.levels.length]);
    rec.push({ now: st.now, asset: st.asset, active, urls: pending.urls, resp: st.resp && !st.fail ? JSON.stringify(st.resp) : null, fail: !!st.fail, candles: cs, bars: bs });
  }
  out.push({ steps: rec });
}
fs.writeFileSync(process.env.OUT || here + "fixture/fp1m_js.json", JSON.stringify(out) + "\n");
out.forEach((c, k) => console.log(k, c.steps.map((s) => s.urls.join(",") + " → " + s.candles.length + "/" + s.bars.length).join(" | ")));
