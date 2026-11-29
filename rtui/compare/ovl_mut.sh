#!/usr/bin/env bash
# 양성 대조: 원본 app.js 를 한 군데씩 바꿔 정답지(ovl_js.mjs)를 다시 지으면 rtui ovl::t::js_parity 가 실패해야 한다(계산·그림 갈래마다 하나 이상).
# 실행: unshare -rn bash -c 'ip link set lo up; bash rtui/compare/ovl_mut.sh'   (작업 폴더 = 워크트리 · 변이 파일은 tmp/mut_ovl 에)
set -u
export PATH=$HOME/.cargo/bin:$PATH
W=$PWD; T=$W/tmp/mut_ovl; mkdir -p "$T"
A=$W/dashboard/live/app.js
run() {   # $1 이름 · $2 sed 식 · ONLY=<정규식> 이면 이름이 맞는 것만
  local n=$1 ex=$2 aj=$T/app.js
  [[ -n "${ONLY:-}" && ! $n =~ $ONLY ]] && return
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
# ── 11-29 여덟째: VWAP · 추세 veto · 오더블록 · 레벨 5분 ──
# 계산
run vwap_sigma 's/yAt(v.vwap + k \* v.vsd)/yAt(v.vwap + k * v.vsd * 1.01)/'
run vwap_seg 's/if (v.seg !== seg) { flush(); seg = v.seg; }/if (false) { flush(); seg = v.seg; }/'
run fv_newday 's/if (newDay) m = sd = C = 0;/if (false) m = sd = C = 0;/'
run fv_vol 's/const v = Math.max(+c.volume || 0, c.lvol || 0)/const v = Math.max(+c.volume || 0, c.lvol || 0) + 1/'
run tf_assign 's/if (a \&\& a.time === t) Object.assign(a, c, {/if (a \&\& a.time === t) Object.assign(a, { sma: undefined, atr: undefined, veto: undefined }, c, {/'
run veto_atr 's/const atr = prevP.atr + (tr - prevP.atr) \/ n;/const atr = prevP.atr + (tr - prevP.atr) \/ (n \/ 9);/'
run veto_hyst 's/v: dev > eps ? 1 : dev < -eps ? -1 : prevP.v/v: dev > eps ? 1 : dev < -eps ? -1 : 0/'
run veto_vk 's/\.vk) || 1;/.vk) * 0 || 1;/'
run ob_piv 's/for (let j = p - OB_N; j <= p + OB_N; j++)/for (let j = p - OB_N; j <= p + 5; j++)/'
run ob_kpick 's/let k = t - 1; if (t - topI > 1)/let k = t - 1; if (t - topI > 1e9)/'
run ob_touch 's/if (z.d > 0 ? b.l <= z.hi : b.h >= z.lo) { z.ti = j; break; }/if (z.d > 0 ? b.l <= z.hi - 1 : b.h >= z.lo + 1) { z.ti = j; break; }/'
# ob_atr(ATR14 창 길이): 못 잰다 -- 지어낸 봉의 TR 이 고르게 퍼져 창 1·14·300 봉 평균이 같은 봉에서 판정 남 · ATR 크기는 ob_hold 가 잰다
run ob_hold 's/b.h >= z.hi + a/b.h >= z.hi + 2 * a/'
# ob_near(가장 가까운 존 고르기): 못 닿는다 -- 살아 있는 존은 한쪽에 많아야 하나(닿지 않은 지지 존은 늘 지금가 아래 · 저항은 위 · 지어낸 벌 144개 × 30 창 = 둘 이상 0) · 살아 있음 거르기는 ob_life 가 잰다
run ob_life 's/z.ti == null \&\& z.age < OB_LIFE/z.ti == null \&\& z.age < 50/'
run srl_hz 's/SR_LEAN_HZ = 305/SR_LEAN_HZ = 200/'
run srl_stale 's/live = q.st === "live" \&\& !r.stale/live = q.st === "live"/'
# 판 줄·글
run ob_left 's/`${Math.round(h)}시간 남음`/`${Math.floor(h)}시간 남음`/'
run veto_grade 's/zAbs >= 2 ? " · 강"/zAbs >= 9 ? " · 강"/'
# 그림
run veto_refk 's/const refK = bandK < 1.8 ? 2 : 1;/const refK = bandK < 1.8 ? 2 : 1.5;/'
run veto_tag 's/Math.max(yAt(last.sma) - 5, mt + 10)/Math.max(yAt(last.sma) - 6, mt + 10)/'
run ob_res2h 's/z.rt + M >= tEnd - 2 \* 3600/z.rt + M >= tEnd - 1 * 3600/'
run ob_bump 's/T = cl(T0 + o); }   \/\/ 15m/T = cl(T0 + o + 1); }   \/\/ 15m/'
run ob_dm_place 's/.concat(\[...svg.querySelectorAll("#obfvg rect\[rx\]")\]/.concat([...svg.querySelectorAll("#obfvgX rect[rx]")]/'
run ob_hollow 's/fill: hollow ? "none" : c/fill: c/'
run srl_shift 's/x += 14;   \/\//x += 15;   \/\//'
run srl_cont 's/const y0 = q.cont ? y - d \* 7/const y0 = q.cont ? y - d * 8/'
run srl_left 's/Math.min(1, q.left \/ 300)/Math.min(1, q.left \/ 305)/'
run srl_boxes 's/#obfvg rect\[rx\], #dirmk rect\[rx\]/#obfvg rect[rx]/'
run srl_bump 's/for (const o of \[21, -21, 42, -42, 63, -63\])/for (const o of [22, -21, 42, -42, 63, -63])/'
run srl_miss 's/"stroke-dasharray", "2.5 3"/"stroke-dasharray", "2 3"/'
# ── 11-29 아홉째: 선 이름 꼬리표 칸(fpNotes · 색 눈금 · 위 범례) -- 입력 8·24 = 현재가가 이름들 사이(밀림) · 24 = 좁은 플롯(범례 9px) · 25 = 바닥 근처 되밀기 ──
# (rawY 대신 realY 로 정렬하는 변이는 같은 결과 -- 이름은 늘 화면 안 · 화면 밖 현재가는 가장자리 2px 라 이름(8px 안쪽)과 차례가 안 바뀐다)
run nt_vwap 's/if (gutOn) fpNotes.push({ val: lv.vwap, label: lab,/if (gutOn) fpNotes.push({ val: lv.vwap, label: "VW",/'
run nt_sma 's/label: `SMA50·${up ? "롱" : "숏"}`/label: `SMA50·${up ? "숏" : "롱"}`/'
run nt_wait 's/const lab = `${tf} 스윙 ${nm}${wait ? "·마감 대기" : ""}`/const lab = `${tf} 스윙 ${nm}${wait ? "·대기" : ""}`/'
run nt_gap 's/declutterTagY(priceLabels, mt + 9, plotBottom - 9, 19);/declutterTagY(priceLabels, mt + 9, plotBottom - 9, 21);/'
run nt_tick 's/d: `M${xRR - 12} ${y} h10`/d: `M${xRR - 11} ${y} h10`/'
run nt_lead 's/L${xRR - 14} ${y}`, stroke: p.color, "stroke-opacity": 0.3,/L${xRR - 14} ${y}`, stroke: p.color, "stroke-opacity": 0.35,/'
run nt_fs 's/> xEnd - x0 ? 9 : 10;/> xEnd - x0 ? 8 : 10;/'
run nt_row 's/const y = mt - 38 + ri \* 14;/const y = mt - 38 + ri * 15;/'
run nt_half 's/half = Math.ceil(legItems.length \/ 2)/half = Math.floor(legItems.length \/ 2)/'
# ── 11-29 열둘째: 가격 꼬리표(지지·저항 · 최대 고통 · 추세 전환) -- 자료 · 화면 밖 빼기 · 겹침 회피 · 그림 · 남이 피하는 글(.edge-l) ──
run lv_sweep 's/\&\& liqSweepIdx(candles, since, Number(lv.price)) < 0;/;/'
run lv_fillsort 's/.sort((a, b) => b.weight_pct - a.weight_pct || Math.abs(a.price - cur)/.sort((a, b) => a.weight_pct - b.weight_pct || Math.abs(a.price - cur)/'
run lv_fill5 's/\&\& Math.abs(b.price - cur) \/ cur <= 0.05 \&\& live(b, below))/\&\& Math.abs(b.price - cur) \/ cur <= 0.02 \&\& live(b, below))/'
run lv_width 's/Math.round(1 + (c.lv.weight_pct || 0) \* 3)/Math.round(1 + (c.lv.weight_pct || 0) * 2)/'
run lv_reach 's/return r ? Math.round(r.p \* 100) : null;/return r ? Math.floor(r.p * 100) : null;/'
run lv_merge 's/Math.abs(o.val \/ z.px - 1) <= 0.0035/Math.abs(o.val \/ z.px - 1) <= 0.001/'
run lv_flip7 's/Number(v.L) !== 7/Number(v.L) !== 14/'
run lv_splice 's/if (p.outOfView \&\& (p.band || \/^(지지|저항)\//if (p.outOfView \&\& (\/^(지지|저항)\//'
run lv_band35 's/if (yb - ya > 0.5 \&\& yb - ya < (plotBottom - mt) \* 0.35)/if (yb - ya > 0.5 \&\& yb - ya < (plotBottom - mt) * 0.2)/'
run lv_gap22 's/declutterTagY(priceLabels, mt + 9, plotBottom - 9, 22);/declutterTagY(priceLabels, mt + 9, plotBottom - 9, 20);/'
run lv_board 's/bdBox\[0\] + bdBox\[2\] + 8 : ml + 8/bdBox[0] + bdBox[2] + 10 : ml + 8/'
run lv_srh 's/const hh = 3 + 2 \* (p.width || 1);/const hh = 3 + 3 * (p.width || 1);/'
run lv_tri 's/const MARKER_W = 8,/const MARKER_W = 9,/'
run lv_curlead 's/if (gutTag \&\& (!inR || Math.abs(labelY - p.realY) > 2))/if (gutTag \&\& (!inR || Math.abs(labelY - p.realY) > 3))/'
run lv_edge 's/\.edge-l, \[data-live="label"\]\[data-with-price="num"\]/.none-l/g'
rmut() {   # Rust 쪽 변이: ovl.rs 를 바꿔 지금 정답지로
  local n=$1 ex=$2 f=rtui/src/ovl.rs
  [[ -n "${ONLY:-}" && ! $n =~ $ONLY ]] && return
  cp $f "$T/ovl.rs.bak"; sed -i "$ex" $f
  cmp -s $f "$T/ovl.rs.bak" && { echo "✗ $n: 바뀐 곳 없음"; return; }
  if (cd rtui && ulimit -v 14000000 && cargo test --release -j 4 --offline --lib ovl::t::js_parity > "$T/$n.log" 2>&1); then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 -A1 'panicked' "$T/$n.log" | tail -1 | cut -c1-100)"; fi
  cp "$T/ovl.rs.bak" $f
}
rmut r_nt_sort 's/    l.sort_by(|a, b| a.0.total_cmp(&b.0));/    l.sort_by(|a, b| b.0.total_cmp(\&a.0));/'
rmut r_nt_back 's/adj\[k\] = adj\[k\].min(prev - gap).min(pb - 9.0);/adj[k] = adj[k].min(pb - 9.0);/'
rmut r_nt_tick 's/E::Rect { x: g.x_rr - 13.5, y: y - 1.5,/E::Rect { x: g.x_rr - 13.0, y: y - 1.5,/'
rmut r_nt_fs 's/> x_end - x0 { 9.0 } else { 10.0 };/> x_end - x0 { 9.5 } else { 10.0 };/'
rmut r_nt_sma 's/format!("SMA50·{}", if up { "롱" } else { "숏" })/format!("SMA50·{}", if up { "숏" } else { "롱" })/'
