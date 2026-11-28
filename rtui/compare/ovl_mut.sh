#!/usr/bin/env bash
# 양성 대조: 원본 app.js 를 한 군데씩 바꿔 정답지(ovl_js.mjs)를 다시 지으면 rtui ovl::t::js_parity 가 실패해야 한다(계산·그림 갈래마다 하나 이상).
# 실행: unshare -rn bash -c 'ip link set lo up; bash rtui/compare/ovl_mut.sh'   (작업 폴더 = 워크트리 · 변이 파일은 tmp/mut_ovl 에)
set -u
export PATH=$HOME/.cargo/bin:$PATH
W=$PWD; T=$W/tmp/mut_ovl; mkdir -p "$T"
A=$W/dashboard/live/app.js
run() {   # $1 이름 · $2 sed 식
  local n=$1 ex=$2 aj=$T/app.js
  sed "$ex" "$A" > "$aj"; cmp -s "$A" "$aj" && { echo "✗ $n: 바뀐 곳 없음"; return; }
  APP_JS=$aj OUT=$T/js.json node rtui/compare/ovl_js.mjs > /dev/null || { echo "? $n: 정답지 실패"; return; }
  if (cd rtui && ulimit -v 14000000 && OVL_JS=$T/js.json cargo test --release -j 4 --offline --lib ovl::t::js_parity > "$T/$n.log" 2>&1); then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 -A1 'panicked' "$T/$n.log" | tail -1 | cut -c1-100)"; fi
}
# 계산(dirCalc)
run bars_hole 's/return B.slice(0, -1).filter((b) => b.n === M \/ 300);/return B.slice(0, -1);/'
run orb_race 's/j < Math.min(i0 + m + 72, B5.length)/j < Math.min(i0 + m + 4, B5.length)/'
run ny_dst 's/for (const h of \[13, 14\])/for (const h of [14])/'
run cci_lv 's/dirCross(cci, i, 100) === 1/dirCross(cci, i, 150) === 1/'
run cci_mad 's/a += Math.abs(tp\[j\] - m) \/ 20;/a += Math.abs(tp[j] - m) \/ 19;/'
run rsi_wilder 's/up += (u - up) \/ n; dn += (w - dn) \/ n;/up += (u - up) \/ (n + 1); dn += (w - dn) \/ (n + 1);/'
run rsi2_lv 's/dirCross(r2, i, 10) === -1/dirCross(r2, i, 15) === -1/'
run rdiv_gap 's/p - q <= 60 \&\& isFinite/p - q <= 10 \&\& isFinite/'
# 판 줄·조건
run sma_side 's/const up = (dc ?? lastClose50) > v50/const up = lastClose50 > v50/'
run sma_join 's/if (i > 0 \&\& vals\[i - 1\] > 0 \&\& vals\[i - 1\] !== v) pts.push/if (false) pts.push/'
run swing_wait 's/(d > 0 ? px > lv.price : px < lv.price);/(d > 0 ? px >= lv.price + 1 : px < lv.price);/'
run swing_known 's/const i = candles.findIndex((c) => c.time \* 1000 >= ms)/const i = candles.findIndex((c) => c.time * 1000 > ms + 300e3)/'
run break_sub 's/(candles\[candles.length - 1\].time \* 1000 - lb.t) \/ 1000/(candles[candles.length - 1].time * 1000 - lb.t) \/ 1000 + 60/'
run dur_round 's/const m = Math.round(s \/ 60), d = Math.floor/const m = Math.floor(s \/ 60), d = Math.floor/'
run orb_last 's/lab = e.s0 === orbLast;/lab = true;/'
run born_edge 's/e.tk <= tv1 \&\& e.tk > tv0;/e.tk <= tv1 \&\& e.tk > tv0 + 6 * 3600;/'
# 그림
run pill_bump 's/for (const o of \[h + 2, -(h + 2), 2 \* (h + 2)/for (const o of [h + 3, -(h + 2), 2 * (h + 2)/'
run pill_w 's/const w = (d ? hw : 4) + nW + sW + 12, xr/const w = (d ? hw : 4) + nW + sW + 14, xr/'
run board_box 's/dirFold ? 48 : 210 + dirReadH/dirFold ? 48 : 60 + dirReadH/'
run orb_tgt 's/for (const \[v, op\] of \[\[tgt, 0.75\], \[opp, 0.35\]\])/for (const [v, op] of [[tgt, 0.7], [opp, 0.35]])/'
run tri_off 's/y = e.d > 0 ? yP(e.bl) + 5 : yP(e.bh) - 5, c = col(e.d);/y = e.d > 0 ? yP(e.bl) + 6 : yP(e.bh) - 5, c = col(e.d);/'
run xc_mid 's/(Math.floor(measIdx(G.bars, tEnd - 1)) + G.off + 0.5) \* slot/(Math.floor(measIdx(G.bars, tEnd)) + G.off + 0.5) * slot/'
run sw_dash 's/sw1h: \["1h 스윙", 1.5, "12 4"/sw1h: ["1h 스윙", 1.5, "10 4"/'
run orb_box 's/"fill-opacity": big ? 0.05 : 0.04, stroke: "var(--muted)"/"fill-opacity": big ? 0.06 : 0.04, stroke: "var(--muted)"/'
