#!/usr/bin/env bash
# 양성 대조: 원본 bubble_map.js 를 한 군데씩 바꿔 정답지를 다시 지으면(bbm_js.mjs) rtui bbm::t 가 실패해야 한다 · Rust 쪽은 bbm.rs 를 바꿔 지금 정답지로.
# 계산마다 하나 이상: 세로 범위(여백·최소 폭) · 래스터 고르기·색표·칸 · 현재가 선 · 버블(점 문턱·반지름·고리) · 금액 글(상위 수·겹침·뒤집기) · 지지·저항(굵기·화면 밖) ·
#   거래 막대(묶음·폭) · 가격 축·현재가 상자 · 시간 축 · 상태 글 · 좁은 화면 문턱 · 보기 조작(실시간 되돌림·최소 폭)
# 실행: unshare -rn bash -c 'ip link set lo up; bash rtui/compare/bbm_mut.sh'   (작업 폴더 = 워크트리 · 변이 파일은 tmp/mut_bbm 에) · ONLY_R=1 = Rust 변이만
# 결과(11-29): 원본 JS 26/26 · Rust 6/6 잡음 (minw·lab_hit 은 입력 13·14 -- 최소 폭이 묶는 좁은 범위 · 0.01 칸 가격의 세로 12~14px 간격 -- 를 더해 잡음)
set -u
export PATH=$HOME/.cargo/bin:$PATH
W=$PWD; T=$W/tmp/mut_bbm; mkdir -p "$T"
F=$W/dashboard/live/bubble_map.js
test_() { (cd rtui && ulimit -v 14000000 && if [ -n "$1" ]; then export BBM_JS=$1; fi && cargo test --release -j 4 --offline --lib bbm::t > "$T/$2.log" 2>&1); }
run() {   # $1 이름 · $2 sed 식
  local n=$1 ex=$2 f=$T/bubble_map.js
  sed "$ex" "$F" > "$f"; cmp -s "$F" "$f" && { echo "✗ $n: 바뀐 곳 없음"; return; }
  TZ=Asia/Seoul BBM_JS=$f IN=$T/in.json OUT=$T/js.json node rtui/compare/bbm_js.mjs > /dev/null 2>&1 || { echo "✓ $n: 잡음 -- 원본이 깨짐(정답지 짓기 실패)"; return; }
  if test_ "$T/js.json" "$n"; then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 -A1 'panicked' "$T/$n.log" | tail -1 | cut -c1-110)"; fi
}
if [ -z "${ONLY_R:-}" ]; then
run pad        's/var pad = Math.max((hi - lo) \* 0.35/var pad = Math.max((hi - lo) * 0.3/'
run minw       's/last \* 0.0018);/last * 0.002);/'
run ras_pick   's/var M = fineOk ? F : Cc || F;/var M = fineOk ? F : F || Cc;/'
run lut        's/Math.pow(k \/ 127, 1.35)/Math.pow(k \/ 127, 1.3)/'
run ras_cell   's/colW + 0.6, rowH + 0.6)/colW + 0.5, rowH + 0.6)/'
run mid_lw     's/g.strokeStyle = price; g.lineWidth = 2; g.beginPath();/g.strokeStyle = price; g.lineWidth = 2.5; g.beginPath();/'
run dot        's/if (x.u < 25000 \* S.sc)/if (x.u < 20000 * S.sc)/'
run r_cap      's/(narrow ? 13 : 28) \* zs/(narrow ? 13 : 26) * zs/'
run ring       's/(narrow ? 2e5 : 1e5) \* S.sc \* WIN \/ 180/(narrow ? 2e5 : 1.2e5) * S.sc * WIN \/ 180/'
run lab_top    's/.slice(0, WIN > 180 ? 10 : 40)/.slice(0, WIN > 180 ? 12 : 40)/'
run lab_hit    's/Math.abs(p.y - Lb.y) < 14 \&\&/Math.abs(p.y - Lb.y) < 12 \&\&/'
run lab_flip   's/if (tx + w > L0 + PW - 4)/if (tx + w > L0 + PW - 40)/'
run halo_lw    's/var halo = function (txt, x, y, col) { g.lineWidth = 3;/var halo = function (txt, x, y, col) { g.lineWidth = 2.5;/'
run sr_w       's/(lv.weight_pct || 0) \* 3)/(lv.weight_pct || 0) * 2)/'
run sr_dash    's/g.setLineDash(\[6, 4\])/g.setLineDash([6, 3])/'
run sr_edge    's/e.side === "res" ? top + 13 : top + PH - 13/e.side === "res" ? top + 14 : top + PH - 13/'
run bk         's/Math.round(WIN \/ (narrow ? 30 : 60))/Math.round(WIN \/ (narrow ? 30 : 50))/'
run bar_hw     's/hw = Math.max(1, bw2 \* 0.39)/hw = Math.max(1, bw2 * 0.4)/'
run grid_a     's/g.strokeStyle = C.line; g.globalAlpha = 0.82;/g.strokeStyle = C.line; g.globalAlpha = 0.8;/'
run px_skip    's/Math.abs(y - ly) < 14) continue;/Math.abs(y - ly) < 20) continue;/'
run px_box     's/g.measureText(lab).width + 12)/g.measureText(lab).width + 14)/'
run ev         's/var ev = \[30, 60, 120, 300, 600\]/var ev = [30, 90, 120, 300, 600]/'
run status     's/"이 구간에 체결이 없습니다"/"이 구간 체결 없음"/'
run narrow     's/narrow = mini || W < 560;/narrow = mini || W < 450;/'
run live_back  's/if (V.back < 1) V.back = 0;/if (V.back < 0.4) V.back = 0;/'
run min_span   's/var MAX = 1800, MIN_SPAN = 20,/var MAX = 1800, MIN_SPAN = 25,/'
fi
rmut() {   # Rust 쪽 변이: bbm.rs 를 바꿔 지금 정답지로
  local n=$1 ex=$2 f=rtui/src/bbm.rs
  cp $f "$T/bbm.rs.bak"; sed -i "$ex" $f
  cmp -s $f "$T/bbm.rs.bak" && { echo "✗ $n: 바뀐 곳 없음"; cp "$T/bbm.rs.bak" $f; return; }
  if test_ "" "$n"; then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 -A1 'panicked' "$T/$n.log" | tail -1 | cut -c1-110)"; fi
  cp "$T/bbm.rs.bak" $f
}
rmut r_lut    's/.powf(1.35)/.powf(1.36)/'
rmut r_sort   's/labels.sort_by(|p, q| q.u.total_cmp(\&p.u));/labels.sort_by(|p, q| p.u.total_cmp(\&q.u));/'
rmut r_tz     's/((s as i64) - tz \* 60)/((s as i64) + tz * 60)/'
rmut r_b64    "s/b'+' => 62/b'+' => 61/"
rmut r_since  's/Some(last - 15.0)/Some(last - 10.0)/'
rmut r_back   's/if self.back < 1.0 { self.back = 0.0; }/if self.back <= 0.0 { self.back = 0.0; }/'
