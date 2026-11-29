// 알림 센터 «전진 검증 중» 아이스버그 칩 정답지 1/2(?card=ice): 지금 화면의 실제 함수(app.js renderIceChip · escapeHtml)를 가짜 전역에서 돌린 HTML → fixture/ice_html.json · 입력 fixture/ice_in.json.
// 자리 재기는 compare/ice_layout.py(진짜 index.html 의 알림 센터 <dialog> 를 열고 원본 styles.css 로). 숫자는 전부 지어낸 값. 실행: node rtui/compare/ice_js.mjs · APP_JS=<사본> OUT=<html json> 로 변이 시험
import fs from "node:fs";
const here = new URL(".", import.meta.url).pathname;
const src = fs.readFileSync(process.env.APP_JS || here + "../../dashboard/live/app.js", "utf8");
const fn = (name) => { const i = src.indexOf(`\nfunction ${name}(`); if (i < 0) throw name; return src.slice(i, src.indexOf("\n}\n", i) + 3); };
const body = [fn("escapeHtml"), fn("renderIceChip")].join("\n");

const NOW = 1795000000000;
const ev = (n) => Array.from({ length: n }, (_, i) => ({ t_end: NOW / 1000 - 600 * i, px: 2.4512, side: i % 2 ? 1 : -1, vol: 1200, max: 400 }));
// 갈래: 아직 없음 · ETH 검증 중(37/150 · 25%) · ETH 멈춤(나이 = age_s + 받은 뒤 흐른 초 > 120) · 받기 실패(멈춤 · 0/150 · 이유) · XRP 표시 전용(목표 없음 · 24h 건수) · XRP 멈춤 · ETH 목표 넘음(막대 100% 하한 · 212/150)
const inputs = [
  { g: null },
  { g: { ok: true, n: 37, target: 150, age_s: 12, events: ev(3), _at: NOW - 4000, _asset: "eth" } },
  { g: { ok: true, n: 41, target: 150, age_s: 100, events: [], _at: NOW - 25000, _asset: "eth" } },
  { g: { ok: false, reason: "fetch_failed", _at: NOW - 1000, _asset: "eth" } },
  { g: { ok: true, n: 0, target: null, age_s: 3, events: ev(5), _at: NOW - 2000, _asset: "xrp" } },
  { g: { ok: true, n: 0, target: null, age_s: 300, events: ev(12), _at: NOW, _asset: "xrp" } },
  { g: { ok: true, n: 212, target: 150, age_s: 0, events: ev(1), _at: NOW, _asset: "eth" } },
];
for (const s of inputs) s.now = NOW;
fs.writeFileSync(here + "fixture/ice_in.json", JSON.stringify(inputs) + "\n");
const run = (s) => {
  class D extends Date { constructor(...a) { super(...(a.length ? a : [s.now])); } static now() { return s.now; } }
  const c = { innerHTML: "", stale: false, classList: { toggle(k, on) { c.stale = !!on; } } };
  const env = { Date: D, el: (id) => (id === "ncIce" ? c : null), latestIceberg: s.g };
  const px = new Proxy(env, { has: (t, k) => k !== Symbol.unscopables, get: (t, k) => (k in t ? t[k] : globalThis[k]), set: (t, k, v) => { t[k] = v; return true; } });
  new Function("px", `with (px) { ${body}\nrenderIceChip(); }`)(px);
  return { html: c.innerHTML, stale: c.stale };
};
const res = inputs.map(run);
fs.writeFileSync(process.env.OUT || here + "fixture/ice_html.json", JSON.stringify(res) + "\n");
for (const r of res) console.log(r.stale ? "멈춤" : "    ", r.html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim().slice(0, 90));
