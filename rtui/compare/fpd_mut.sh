#!/usr/bin/env bash
# 양성 대조: 원본 fp_daily.js 를 한 군데씩 바꿔 정답지를 다시 지으면(fpd_js.mjs) rtui fpd::t::js_parity 가 실패해야 한다 · Rust 쪽은 fpd.rs 를 바꿔 지금 정답지로.
# 계산마다 하나 이상: 배치 · 행 크기 · 격자 · 히트맵(밀도·테두리·금액) · 칸(불균형·POC·숫자 문턱·cqty) · 캔들 · 형성 중 · 프로파일(합·가치 영역·POC) · 레인(CVD 합·OI 영점·펀딩·이름표·델타) · 날짜(1d·4h) · 가격 눈금 · 호버
# 실행: unshare -rn bash -c 'ip link set lo up; bash rtui/compare/fpd_mut.sh'   (작업 폴더 = 워크트리 · 변이 파일은 tmp/mut_fpd 에) · ONLY_R=1 = Rust 변이만
set -u
export PATH=$HOME/.cargo/bin:$PATH
W=$PWD; T=$W/tmp/mut_fpd; mkdir -p "$T"
F=$W/dashboard/live/fp_daily.js
test_() { (cd rtui && ulimit -v 14000000 && if [ -n "$1" ]; then export FPD_JS=$1; fi && cargo test --release -j 4 --offline --lib fpd::t::js_parity > "$T/$2.log" 2>&1); }
run() {   # $1 이름 · $2 sed 식
  local n=$1 ex=$2 f=$T/fp_daily.js
  sed "$ex" "$F" > "$f"; cmp -s "$F" "$f" && { echo "✗ $n: 바뀐 곳 없음"; return; }
  TZ=Asia/Seoul FPD_JS=$f IN=$T/in.json OUT=$T/js.json node rtui/compare/fpd_js.mjs > /dev/null 2>&1 || { echo "✓ $n: 잡음 -- 원본이 깨짐(정답지 짓기 실패)"; return; }
  if test_ "$T/js.json" "$n"; then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 -A1 'panicked' "$T/$n.log" | tail -1 | cut -c1-110)"; fi
}
if [ -z "${ONLY_R:-}" ]; then
# 레인 높이 0.055(0.07) 는 닿지 않는다 -- 가격 칸 55% 하한(min)이 늘 먼저 묶는다(레인 9~11칸) · 그 하한을 바꾼다
run lay_lane   's/Math.floor((H - fixed - 0.55 \* (H - axisH)) \/ units)/Math.floor((H - fixed - 0.5 * (H - axisH)) \/ units)/'
run lay_pw     's/var PW = narrow ? 56 : 160;/var PW = narrow ? 56 : 150;/'
run lay_big    's/l\[0\] === "xoi" ? 5 : l\[0\] === "xcvd" ? 4 : 2\]/l[0] === "xoi" ? 4 : l[0] === "xcvd" ? 4 : 2]/'
run row_px     's/var DEFAULT_SPAN = 30, ROW_PX = 11;/var DEFAULT_SPAN = 30, ROW_PX = 12;/'
run grid_step  's/(hi - lo) \/ Math.max(3, G.priceH \/ 60)/(hi - lo) \/ Math.max(3, G.priceH \/ 50)/'
run heat_clip  's/var HEAT_CLIP_PCT = 0.98;/var HEAT_CLIP_PCT = 0.95;/'
run heat_alpha 's/g.globalAlpha = 0.85 \* Math.pow(t, 2.5);/g.globalAlpha = 0.85 * Math.pow(t, 2);/'
run heat_top2  's/ks.slice(0, 2).forEach/ks.slice(0, 3).forEach/'
run heat_money 's/: v >= 1e6 ? Math.round(v \/ 1e6) + "M"/: v >= 2e6 ? Math.round(v \/ 1e6) + "M"/'
run cell_imb   's/g.globalAlpha = 0.42 + 0.5 \* Math.pow(Math.abs(imb), 0.7);/g.globalAlpha = 0.4 + 0.5 * Math.pow(Math.abs(imb), 0.7);/'
# 못 잡음(원본에서도 거의 안 닿음): rowFor 가 행을 ≥ 11px 로 고르니 «행 9px» 문턱은 마지막 단계(ETH 500)에서만 -- 지어낸 입력에 없음
run cell_txt   's/var txt = hRow >= 9 \&\& /var txt = hRow >= 10 \&\& /'
run cell_poc   's/if (t > top) { top = t; poc = k; }/if (t >= top) { top = t; poc = k; }/'
run cqty       's/v >= 9950 ? Math.round(v \/ 1e3) + "k"/v >= 9900 ? Math.round(v \/ 1e3) + "k"/'
run candle_w   's/var w = Math.max(1, Math.min(bw \* 0.62, 26))/var w = Math.max(1, Math.min(bw * 0.6, 26))/'
run part_dash  's/g.setLineDash(\[3, 3\]); g.strokeStyle = C.muted;/g.setLineDash([3, 2]); g.strokeStyle = C.muted;/'
run prof_va    's/while (pocK != null \&\& acc < 0.7 \* sum/while (pocK != null \&\& acc < 0.68 * sum/'
run prof_poc   's/g.globalAlpha = k === P.pocK ? 0.7 : 0.5;/g.globalAlpha = k === P.pocK ? 0.75 : 0.5;/'
run prof_400   's/if (b - a >= 399) { halo/if (b - a >= 449) { halo/'
run x_sum      's/if (mem.length < 2) return;/if (mem.length < 3) return;/'
run x_oi0      's/if (base == null) base = v; out.push(v - base);/if (base == null) base = v; out.push(v - base + 1);/'
run x_fund     's/if (k === "xfund") hi = Math.max(hi, F_BASE \* 1.2);/if (k === "xfund") hi = Math.max(hi, F_BASE * 1.5);/'
run x_tag      's/var th = 14, x0 = G.L + G.plotW + 6/var th = 15, x0 = G.L + G.plotW + 6/'
run x_ink      's/0.299 \* r + 0.587 \* g_ + 0.114 \* b > 128/0.299 * r + 0.587 * g_ + 0.114 * b > 200/'
run delta_w    's/w = Math.max(1, Math.min(bw \* 0.62, 44))/w = Math.max(1, Math.min(bw * 0.62, 40))/'
run date_every 's/every = bw >= 42 ? "d" : bw >= 7 ? "w"/every = bw >= 42 ? "d" : bw >= 5 ? "w"/'
run date_gap   '0,/if (x - lastX < 52/s//if (x - lastX < 60/'
run date4h     's/: bw >= 64 ? String(d.getHours())/: bw >= 90 ? String(d.getHours())/'
run px_gap     's/if (Math.abs(yOf(p) - lastY) > 14)/if (Math.abs(yOf(p) - lastY) > 20)/'
run hover_dash 's/g.strokeStyle = C.muted; g.globalAlpha = 0.55; g.lineWidth = 1; g.setLineDash(\[2, 3\]);/g.strokeStyle = C.muted; g.globalAlpha = 0.5; g.lineWidth = 1; g.setLineDash([2, 3]);/'
run usd_k      's/: a >= 1e3 ? s + "$" + (a \/ 1e3).toFixed(0) + "k"/: a >= 1e3 ? s + "$" + (a \/ 1e3).toFixed(1) + "k"/'
# 오른쪽 벽 «청산 대기»(drawLiqWall · ppCalc · loadPP 범위) -- 11-29: JS 7/9 · Rust 2/2
run wall_ww    's/ww = Math.min(G.narrow ? 120 : 240, G.plotW \* 0.22)/ww = Math.min(G.narrow ? 120 : 230, G.plotW * 0.22)/'
run wall_a     's/g.fillStyle = z\[1\]; g.globalAlpha = 0.42;/g.fillStyle = z[1]; g.globalAlpha = 0.4;/'
run wall_lev   's/var PP_LEVS = \[10, 20, 25, 50, 75, 100\]/var PP_LEVS = [10, 20, 25, 50, 100]/'
run wall_mmr   's/PP_MMR = 0.005;/PP_MMR = 0.004;/'
run wall_dn    's/if (isL \&\& lp < P) { add(out.liqL, lp, w)/if (isL \&\& lp < P * 0.99) { add(out.liqL, lp, w)/'
run wall_tag   's/if (y < top + 8 || y > bot - 8) return;/if (y < top + 30 || y > bot - 30) return;/'
# 못 잡음: 청산 대기 칸 수량이 실수라 최대 동점이 없다
run wall_top   's/if (!b || q > b\[1\]) b = \[k, q\];/if (!b || q >= b[1]) b = [k, q];/'
run wall_1px   's/if (yB - yT < 1) return;/if (yB - yT < 3) return;/'
# 못 잡음: 보이는 봉 범위는 받는 주소(to_s)와 리본(nVis)만 바꾼다 -- 벽 그림은 응답이 같으면 같다(주소는 fetch_flow 가 본다)
run wall_vis   's/vb = Math.min(S.n - 1, Math.floor(S.i0 + S.span - 0.5));/vb = Math.min(S.n - 1, Math.floor(S.i0 + S.span));/'
fi
rmut() {   # Rust 쪽 변이: fpd.rs 를 바꿔 지금 정답지로
  local n=$1 ex=$2 f=rtui/src/fpd.rs
  cp $f "$T/fpd.rs.bak"; sed -i "$ex" $f
  cmp -s $f "$T/fpd.rs.bak" && { echo "✗ $n: 바뀐 곳 없음"; cp "$T/fpd.rs.bak" $f; return; }
  if test_ "" "$n"; then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 -A1 'panicked' "$T/$n.log" | tail -1 | cut -c1-110)"; fi
  cp "$T/fpd.rs.bak" $f
}
rmut r_clamp   's/self.i0 = (-self.span \* 0.6).max(/self.i0 = (-self.span * 0.5).max(/'
# 못 잡음: 가치 영역 넓히기에서 위·아래 칸 합이 같은 동점이 지어낸 입력(정수 칸 포함)에 안 나옴
rmut r_va      's/if u >= dd { up += 1;/if u > dd { up += 1;/'
rmut r_stable  's/ks.sort_by(|x, y| h.2\[\*y\].total_cmp(\&h.2\[\*x\]));/ks.sort_by(|x, y| h.2[*x].total_cmp(\&h.2[*y]));/'
rmut r_week    's/((ms \/ 86_400_000.0).floor() as i64 + 4).rem_euclid(7)) == Some(1)/((ms \/ 86_400_000.0).floor() as i64 + 3).rem_euclid(7)) == Some(1)/'
rmut r_tz      's/iso_of((ms \/ 1000.0) as i64 - tz \* 60)/iso_of((ms \/ 1000.0) as i64 + tz * 60)/'
rmut r_pad     's/let pad = { let p = (hi - lo) \* 0.05;/let pad = { let p = (hi - lo) * 0.04;/'
rmut r_wall_ord 's/match m.iter_mut().find(|e| e.0 == k) { Some(e) => e.1 += q, None => m.push((k, q)) }/match m.iter_mut().find(|e| e.0 == k) { Some(e) => e.1 += q, None => m.insert(0, (k, q)) }/'
rmut r_wall_key 's/let k = (price \/ row + 1e-9).floor() as i64;/let k = (price \/ row).round() as i64;/'
