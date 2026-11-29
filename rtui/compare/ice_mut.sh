#!/usr/bin/env bash
# 양성 대조: 원본 app.js·styles.css 를 한 군데씩 바꿔 정답지를 다시 재면 rtui ice::t::js_parity 가 실패해야 한다 · Rust ice.rs 를 바꿔도 실패해야 한다.
# 변이마다 지어낸 입력(ice_in.json)이 그 분기에 닿는다(나이 125초 멈춤 · 37/150 = 24.7% 반올림 · 받기 실패 목표 150 · XRP 표시 전용 · 3줄 문단 꺾기 …).
# 실행: unshare -rn bash -c 'ip link set lo up; bash rtui/compare/ice_mut.sh'   (작업 폴더 = 워크트리 · 변이 파일은 tmp/mut_ice 에)
set -u
export PATH=$HOME/.cargo/bin:$PATH

W=$PWD; T=$W/tmp/mut_ice; mkdir -p "$T"
A=$W/dashboard/live/app.js; C=$W/dashboard/live/styles.css
cp rtui/compare/fixture/ice_in.json "$T/in.bak"
run() {   # $1 이름 · $2 js|css · $3 sed 식
  local n=$1 kind=$2 ex=$3 aj=$A cs=$C
  if [ "$kind" = js ]; then aj=$T/app.js; sed "$ex" "$A" > "$aj"; cmp -s "$A" "$aj" && { echo "✗ $n: 바뀐 곳 없음"; return; }; fi
  if [ "$kind" = css ]; then cs=$T/s.css; sed "$ex" "$C" > "$cs"; cmp -s "$C" "$cs" && { echo "✗ $n: 바뀐 곳 없음"; return; }; fi
  APP_JS=$aj OUT=$T/html.json node rtui/compare/ice_js.mjs > /dev/null || { echo "? $n: 돌리기 실패"; return; }
  ICE_HTML=$T/html.json STYLES_CSS=$cs ICE_OUT=$T/js.json python3 -I rtui/compare/ice_layout.py "$W" > /dev/null || { echo "? $n: 재기 실패"; return; }
  if (cd rtui && ulimit -v 14000000 && ICE_JS=$T/js.json cargo test --release -j 4 --offline --lib ice::t::js_parity > "$T/$n.log" 2>&1); then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 -A3 'panicked' "$T/$n.log" | tail -n +2 | head -3 | tr '\n' ' ' | cut -c1-110)"; fi
}
run stale120 js '/^function renderIceChip/,/^}/s/age > 120/age > 130/'
run pct_round js '/^function renderIceChip/,/^}/s/Math.round(n \/ target \* 100)/Math.floor(n \/ target * 100)/'
run target150 js '/^function renderIceChip/,/^}/s/g.ok ? g.target : 150/g.ok ? g.target : 100/'
run xrp_count js '/^function renderIceChip/,/^}/s/24h ${g.events.length}건/24h ${g.events.length + 1}건/'
run ice_gap css 's/.nc-ice { display: grid; gap: 6px; }/.nc-ice { display: grid; gap: 7px; }/'
run sec_gap css 's/.nc-sec { display: grid; gap: 8px; min-width: 0; }/.nc-sec { display: grid; gap: 9px; min-width: 0; }/'
run hint_lh css 's/.nc-hint { margin: 0; font-size: 12px; line-height: 1.5;/.nc-hint { margin: 0; font-size: 12px; line-height: 1.6;/'
run row_gap css 's/.nc-ice-row { display: flex; align-items: baseline; gap: 8px; }/.nc-ice-row { display: flex; align-items: baseline; gap: 10px; }/'
run bar_h css 's/display: block; height: 4px; border-radius: 2px;/display: block; height: 5px; border-radius: 2px;/'
cp "$T/in.bak" rtui/compare/fixture/ice_in.json
rmut() {   # Rust 쪽 변이: ice.rs 를 바꿔 지금 정답지로
  local n=$1 ex=$2 f=rtui/src/ice.rs
  cp $f "$T/ice.rs.bak"; sed -i "$ex" $f
  cmp -s $f "$T/ice.rs.bak" && { echo "✗ $n: 바뀐 곳 없음"; return; }
  if (cd rtui && ulimit -v 14000000 && cargo test --release -j 4 --offline --lib ice::t::js_parity > "$T/$n.log" 2>&1); then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 -A3 'panicked' "$T/$n.log" | tail -n +2 | head -3 | tr '\n' ' ' | cut -c1-110)"; fi
  cp "$T/ice.rs.bak" $f
}
rmut r_stale 's/let stale = !ok || age > 120.0;/let stale = !ok || age > 130.0;/'
rmut r_gap8 's/m(strong, 13.0, 700, false) + 8.0/m(strong, 13.0, 700, false) + 9.0/'
rmut r_wrap 's/let ls = wrap(s, W, m);/let ls = wrap(s, W - 10.0, m);/'
rmut r_pct 's/let pct = 100f64.min(jr(f(&n) \/ f(&target) \* 100.0));/let pct = 100f64.min((f(\&n) \/ f(\&target) * 100.0).floor());/'
rmut r_empty 's/return (v, y0 + 20.0 + cont(12.0, false) + 20.0);/return (v, y0 + 20.0 + cont(12.0, false) + 12.0);/'
