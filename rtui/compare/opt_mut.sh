#!/usr/bin/env bash
# 양성 대조(주식 CBOE 판): 원본 app.js·styles.css 를 한 군데씩 바꿔 정답지를 다시 재면 rtui opt::t::js_parity 가 실패해야 한다 · Rust opt.rs 를 바꿔도 실패해야 한다.
# 변이마다 지어낸 입력(opt_in.json 7 SOXL · 8 장외 · 9 SNDK)이 그 분기에 닿는다(평소 배수 · 콜 100% 막대 하한 · 플립 % · 레벨 순서 · 큰 체결 6건 중 5 · 내년 만기 · EDT 자정 넘은 점 …).
# 실행: unshare -rn bash -c 'ip link set lo up; bash rtui/compare/opt_mut.sh'   (작업 폴더 = 워크트리 · 변이 파일은 tmp/mut_opt 에)
set -u
export PATH=$HOME/.cargo/bin:$PATH

W=$PWD; T=$W/tmp/mut_opt; mkdir -p "$T"
A=$W/dashboard/live/app.js; C=$W/dashboard/live/styles.css
cp rtui/compare/fixture/opt_in.json "$T/in.bak"
run() {   # $1 이름 · $2 js|css · $3 sed 식
  local n=$1 kind=$2 ex=$3 aj=$A cs=$C
  if [ "$kind" = js ]; then aj=$T/app.js; sed "$ex" "$A" > "$aj"; cmp -s "$A" "$aj" && { echo "✗ $n: 바뀐 곳 없음"; return; }; fi
  if [ "$kind" = css ]; then cs=$T/s.css; sed "$ex" "$C" > "$cs"; cmp -s "$C" "$cs" && { echo "✗ $n: 바뀐 곳 없음"; return; }; fi
  APP_JS=$aj SRC_OUT=$T/src.json node rtui/compare/opt_js.mjs > /dev/null || { echo "? $n: 자르기 실패"; return; }
  OPT_SRC=$T/src.json STYLES_CSS=$cs OPT_OUT=$T/js.json python3 -I rtui/compare/opt_layout.py "$W" > /dev/null || { echo "? $n: 재기 실패"; return; }
  if (cd rtui && ulimit -v 14000000 && OPT_JS=$T/js.json cargo test --release -j 4 --offline --lib opt::t::js_parity > "$T/$n.log" 2>&1); then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 -A3 'panicked' "$T/$n.log" | tail -n +2 | head -3 | tr '\n' ' ' | cut -c1-110)"; fi
}
run vn_ratio js 's/vn.ratio.toFixed(2)/vn.ratio.toFixed(1)/'
run bar_floor js 's/style="flex:${Math.max(100 - cp, 12)}"/style="flex:${Math.max(100 - cp, 15)}"/'
run flip_pct js 's/Math.abs(gm.flip_pct).toFixed(1)/Math.abs(gm.flip_pct).toFixed(2)/'
run lv_order js 's/${lv(gx.pos, "opt-good")}${lv(gx.neg, "opt-bad")}/${lv(gx.neg, "opt-bad")}${lv(gx.pos, "opt-good")}/'
run top5 js '/^function optFlowTodayHtml/,/^}/s/top.slice(0, 5)/top.slice(0, 4)/'
run exp16 js 's/new Date(r\[2\] - 16 \* 3600e3)/new Date(r[2] - 22 * 3600e3)/'
run et_zone js '/^function optEqFlowSvg/,/^}/s#America/New_York#America/Chicago#'
run flow_x0 js '/^function optEqFlowSvg/,/^}/s/x0 = 56/x0 = 50/'
run move_vrp js 's/+ (eq ? "" : kv("IV(30일) − 실현(7일)"/+ ("" + kv("IV(30일) − 실현(7일)"/'
run kpi_gap css 's/grid-template-columns: repeat(3, minmax(0, 1fr)) minmax(0, 1.6fr); gap: 10px;/grid-template-columns: repeat(3, minmax(0, 1fr)) minmax(0, 1.6fr); gap: 12px;/'
run kpi_rows css 's/.opt-kpi .oq-k { padding: 12px 14px; gap: 7px; }/.opt-kpi .oq-k { padding: 12px 14px; gap: 8px; }/'
run gx_gap css 's/.opt-kpi .oq-gx { font-size: 14px; gap: 4px 14px; }/.opt-kpi .oq-gx { font-size: 14px; gap: 4px 16px; }/'
run bar_h css 's/.oq-bar { display: flex; height: 20px;/.oq-bar { display: flex; height: 22px;/'
run eq_areas css 's/"move ladder ladder blk" "mood ladder ladder flow"; }/"move ladder ladder flow" "mood ladder ladder blk"; }/'
# 사다리 «내 선»(optMyLevels · optTouchFront) -- 입력 0 ETH 내 선 다섯(넷만 칩) · 5 XRP 전부 아래 · 10 계좌 ok 아님
run my_usdc js '/^function optMyLevels/,/^}/s/ || sym === `${cur}USDC`//'
run my_ok js '/^function optMyLevels/,/^}/s/if (!a || !a.ok) return \[\];/if (!a) return [];/'
run tf_four js '/^function optTouchFront/,/^}/s/.slice(0, 4)/.slice(0, 3)/'
run tf_below js '/^function optTouchFront/,/^}/s/below ? hiY - ch - 6 : loY + 6/below ? hiY - ch - 8 : loY + 6/'
run tf_dash js '/^function optTouchFront/,/^}/s/stroke-dasharray="5 3"/stroke-dasharray="4 3"/'
run px1_loc js 's/v.toLocaleString("en-US", { maximumFractionDigits: 1 })/v.toLocaleString("en-US", { maximumFractionDigits: 0 })/'
cp "$T/in.bak" rtui/compare/fixture/opt_in.json
rmut() {   # Rust 쪽 변이: opt.rs 를 바꿔 지금 정답지로
  local n=$1 ex=$2 f=rtui/src/opt.rs
  cp $f "$T/opt.rs.bak"; sed -i "$ex" $f
  cmp -s $f "$T/opt.rs.bak" && { echo "✗ $n: 바뀐 곳 없음"; return; }
  if (cd rtui && ulimit -v 14000000 && cargo test --release -j 4 --offline --lib opt::t::js_parity > "$T/$n.log" 2>&1); then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 -A3 'panicked' "$T/$n.log" | tail -n +2 | head -3 | tr '\n' ' ' | cut -c1-110)"; fi
  cp "$T/opt.rs.bak" $f
}
rmut r_kgap 's/q.iter().map(lh).sum::<f64>() + 7.0 \*/q.iter().map(lh).sum::<f64>() + 8.0 */'
rmut r_bar 's/let cw = lu(6.0 + (iw - 12.0)/let cw = lu(6.0 + (iw - 10.0)/'
rmut r_etday 's/.rem_euclid(1440) - 1440; \/\/ −300/.rem_euclid(1440) - 1500; \/\/ −300/'
rmut r_fr 's/let fr = (w - 30.0) \/ 4.6;/let fr = (w - 30.0) \/ 4.5;/'
rmut r_flowmin 's/2.0 + lu(150.0 \* c4 \/ fw)/2.0 + 150.0/'
rmut r_top 's/.flatten().take(5).map(|r| {/.flatten().take(4).map(|r| {/'
rmut r_tf_four 's/    rows.truncate(4);/    rows.truncate(3);/'
rmut r_tf_below 's/if below { hi_y - ch - 6.0 } else { lo_y + 6.0 }/if below { hi_y - ch - 6.0 } else { lo_y + 7.0 }/'
rmut r_my_side 's/if o\["side"\] == "BUY" { (x, 1, "매수") }/if o["side"] == "SELL" { (x, 1, "매수") }/'
rmut r_tf_liqw 's/if r.1 == 0 { 1.6 } else { 1.4 }/if r.1 == 0 { 1.5 } else { 1.4 }/'
