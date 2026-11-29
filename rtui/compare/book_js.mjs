// 지난 5분 호가 띠(rtui/src/book.rs) 정답지 -- 원본 화면엔 이 칸이 없어서 같은 규칙을 JS 로 따로 쓴 재구성이다(Rust 코드를 옮기지 않고 아래 명세에서 다시 씀):
//   칸 = (1px 열 = floor(열·폭/열 수), 풋프린트 행 = floor((칸 가격 + 칸/2 + off + 1e-9)/행)) · 값 = int8 합/칸 수 · 농도 = [.10 .22 .36 .54][min(3, floor(|평균|/127·4))] ·
//   매수(+) 초록 / 매도(−) 빨강 · 화면 밖 행·0 은 안 그림 · 중간가 = 1px 열 평균 선 · 바닥 «N분 전 … 지금» · 오른쪽 세로선 ·
//   툴팁 = 쪽 색 «매수|매도 호가 ≈ q 단위» + 가격 범위 / 그 열의 시각 범위(KST) / ±127 눈금 주석.
// → fixture/book_in.json(지어낸 래스터·기하) · fixture/book_js.json(그리기 목록 · 툴팁 글). 실행: node rtui/compare/book_js.mjs · MUT=shade|row|mid OUT=<출력> 으로 변이 시험
import fs from "node:fs";
const here = new URL(".", import.meta.url).pathname;
const MUT = process.env.MUT || "";
let seed = 5;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
const SH = MUT === "shade" ? [0.1, 0.22, 0.36, 0.6] : [0.1, 0.22, 0.36, 0.54];
const toFixed = (x, d) => x.toFixed(d);
const fq = (q) => (q >= 1000 ? toFixed(q / 1000, 1) + "k" : q >= 10 ? toFixed(q, 0) : toFixed(q, 1));
const hms = (t, tz) => { const d = (((Math.floor(t) - tz * 60) % 86400) + 86400) % 86400, p = (n) => String(n).padStart(2, "0"); return `${p(Math.floor(d / 3600))}:${p(Math.floor(d / 60) % 60)}:${p(d % 60)}`; };

// ── 지어낸 래스터: 매수 아래·매도 위 · 벽 몇 개(일부는 중간에 사라짐 = 깜빡임) · 중간가 걸음 · NaN 구멍 ──
const mk = (cols, nb, bs, blo, dt, holes) => {
  const q = new Array(cols * nb).fill(0), mid = [];
  let m = (blo + nb / 2) * bs;
  const walls = Array.from({ length: 4 }, () => [Math.floor(rnd() * nb), Math.floor(rnd() * cols), Math.floor(rnd() * cols)]);
  for (let c = 0; c < cols; c++) {
    m += (rnd() - 0.5) * bs * 0.8;
    mid.push(holes && c % 17 === 5 ? null : Math.round(m * 1e4) / 1e4);
    for (let i = 0; i < nb; i++) {
      const p = (blo + i) * bs, side = p < m ? 1 : -1;
      if (rnd() < 0.25) continue;
      let v = side * Math.floor(rnd() * 60 * Math.exp(-Math.abs(p - m) / (bs * nb / 6)));
      for (const [wi, a, b] of walls) if (wi === i && c >= Math.min(a, b) && c <= Math.max(a, b)) v = side * 127;
      q[c * nb + i] = Math.max(-127, Math.min(127, v));
    }
  }
  return { t0: 1795920276 - cols * dt, dt, cols, bs, blo, nb, q, mid };
};
const G = (o) => ({ mt: 56, ch: 768, ymin: 1632.5, ymax: 1649, row: 0.5, off: 0.25, tx0: 1655, tanc: 1797, ...o });
const cases = [
  { g: G(), scale: 3607.3, r: mk(300, 60, 0.5, 3258, 1, false) },
  { g: G({ row: 1 }), scale: 120.5, r: mk(300, 60, 0.5, 3258, 1, true) },
  { g: G({ row: 2, off: 0.25, ymin: 1600, ymax: 1690 }), scale: 900, r: mk(300, 243, 0.5, 3166, 1, false) },
  { g: G({ off: 0, row: 0.1, ymin: 164.2, ymax: 165.3 }), scale: 7.5, r: mk(120, 40, 0.05, 3270, 1, false) },
  { g: G({ ymin: 1640, ymax: 1700 }), scale: 50, r: mk(300, 60, 0.5, 3258, 1, false) },
  { g: G(), scale: 2500, r: mk(37, 60, 0.5, 3258, 2, true) },
  { g: G({ tanc: 1760 }), scale: 2500, r: mk(300, 60, 0.5, 3258, 1, false) },
  { g: G({ ymin: 1000, ymax: 1010 }), scale: 10, r: mk(300, 60, 0.5, 3258, 1, false) },   // 화면 밖 = 칸 없음(선·글만)
  { g: G({ row: 0.5, off: 0.25, ymin: 1620, ymax: 1660 }), scale: 333.3, r: mk(600, 80, 0.5, 3250, 0.5, true) },
];

function draw(c) {
  const g = c.g, r = c.r, top = g.mt, bot = g.mt + g.ch, ySpan = g.ymax - g.ymin, yAt = (v) => g.mt + (g.ymax - v) * g.ch / ySpan;
  const x0 = g.tx0 + 4, x1 = g.tanc - 66 - 6, w = Math.max(1, Math.floor(x1 - x0)), bs = Math.max(r.bs, g.row);
  const kOf = (i) => Math.floor(((r.blo + i) * r.bs + r.bs / 2 + g.off + (MUT === "row" ? 0 : 1e-9) + (MUT === "row" ? r.bs / 2 : 0)) / bs);
  const pxOf = (col) => Math.min(Math.floor(col * w / r.cols), w - 1);
  const cell = new Map();   // "px|k" → [합, 수]
  for (let col = 0; col < r.cols; col++) for (let i = 0; i < r.nb; i++) {
    const key = pxOf(col) + "|" + kOf(i), e = cell.get(key) || [0, 0];
    e[0] += r.q[col * r.nb + i]; e[1] += 1; cell.set(key, e);
  }
  const out = [];
  for (let px = 0; px < w; px++) for (let k = kOf(0); k <= kOf(r.nb - 1); k++) {
    const p = (k + 0.5) * bs - g.off;
    if (p + bs / 2 < g.ymin || p - bs / 2 > g.ymax) continue;
    const e = cell.get(px + "|" + k);
    if (!e || !e[1] || !e[0]) continue;
    const a = SH[Math.min(3, Math.floor(Math.abs(e[0] / e[1]) / 127 * 4))];
    const yT = Math.max(top, yAt(p + bs / 2)), yB = Math.min(bot, yAt(p - bs / 2));
    if (yB - yT < 0.5) continue;
    out.push(["R", x0 + px, yT, 1, yB - yT, e[0] > 0 ? "good" : "bad", a]);
  }
  const ms = Array.from({ length: w }, () => [0, 0]);
  r.mid.forEach((m, col) => { if (m > 0) { const px = pxOf(col); if (MUT === "mid") ms[px] = [m, 1]; else { ms[px][0] += m; ms[px][1] += 1; } } });
  const pts = []; ms.forEach((s, px) => { if (s[1]) pts.push([x0 + px + 0.5, Math.max(top, Math.min(bot, yAt(s[0] / s[1])))]); });
  if (pts.length > 1) out.push(["L", pts, "ink", 0.9, 1.2]);
  out.push(["T", x0, bot - 5, `${Math.round(r.cols * r.dt / 60)}분 전`, "muted", "start"], ["T", x1, bot - 5, "지금", "muted", "end"], ["L", [[x1 + 0.5, top], [x1 + 0.5, bot]], "soft-line", 1, 1]);
  // 툴팁: 커서 (mx, 가격) -- 칸 위 몇 곳 + 빈 곳·칸 밖
  const tip = (mx, price) => {
    if (!(mx >= x0 && mx < x0 + w)) return [];
    const px = Math.min(Math.floor(mx - x0), w - 1), k = Math.floor((price + g.off) / bs), e = cell.get(px + "|" + k);
    if (k < kOf(0) || k > kOf(r.nb - 1) || !e || !e[1] || !e[0]) return [];
    const cs = []; for (let col = 0; col < r.cols; col++) if (pxOf(col) === px) cs.push(col);
    const lo = k * bs - g.off, d = Math.max(2, (String(g.off).split(".")[1] || "").length), bid = e[0] > 0, q = Math.abs(e[0] / e[1]) / 127 * c.scale;
    return [`${bid ? "매수" : "매도"} 호가 ≈ ${fq(q)} ETH · ${toFixed(lo, d)}–${toFixed(lo + bs, d)}`,
      `${hms(r.t0 + cs[0] * r.dt, -540)}–${hms(r.t0 + (cs[cs.length - 1] + 1) * r.dt, -540)} (${Math.round((cs[cs.length - 1] + 1 - cs[0]) * r.dt)}초 평균 · 오른쪽 끝 = 지금)`,
      `1초 호가를 ±127 눈금(${fq(c.scale)} ETH = 창 안 상위 3%)으로 받은 값 -- 그보다 큰 벽은 잘림 · 지도로만, 신호 아님`];
  };
  const probes = [];
  for (let j = 0; j < 14; j++) probes.push([x0 + Math.floor(rnd() * (w + 6)) - 2 + rnd() * 0.9, g.ymin + rnd() * (g.ymax - g.ymin)]);
  probes.push([x0 + w - 0.5, (g.ymin + g.ymax) / 2], [x0 - 3, (g.ymin + g.ymax) / 2]);
  return { prims: out, tips: probes.map(([mx, p]) => [mx, p, tip(mx, p)]) };
}
const res = cases.map(draw);
if (!process.env.OUT) fs.writeFileSync(here + "fixture/book_in.json", JSON.stringify(cases) + "\n");
fs.writeFileSync(process.env.OUT || here + "fixture/book_js.json", JSON.stringify(res) + "\n");
res.forEach((r, i) => console.log(i, `칸 ${r.prims.filter((q) => q[0] === "R").length} · 툴팁 ${r.tips.filter((t) => t[2].length).length}/${r.tips.length}`));
