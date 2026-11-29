#!/usr/bin/env bash
# 양성 대조: 원본 liq_tab.js·styles.css 를 한 군데씩 바꿔 정답지를 다시 재면(liqv_layout.py) rtui liqv::t 가 실패해야 한다 · Rust 쪽은 liqv.rs 를 바꿔 지금 정답지로.
# 바꾸기 = 글자 그대로 첫 자리 하나(python · sed 이스케이프 없음). 경우 넷 중 하나 이상이 그 분기에 닿는다(아래 줄 최소 330 = 낮은 창 · 머리 오른쪽 글 = 자료 있음).
# 11-29 결과: 원본 CSS 15/15 · JS 5/5 · Rust 6/6 잡음(j_tag 는 처음 못 잡아 -- 덤프가 테 꼴을 안 적음 -- 정답지에 꼬리표 border-style 을 더해 잡음).
# 실행: unshare -rn bash -c 'ip link set lo up; bash rtui/compare/liqv_mut.sh'   (작업 폴더 = 워크트리 · 변이 파일은 tmp/mut_liqv 에) · ONLY_R=1 = Rust 변이만 · ONLY_JS=1 = 원본만
set -u
export PATH=$HOME/.cargo/bin:$PATH
W=$PWD; T=$W/tmp/mut_liqv; mkdir -p "$T"
J=$W/dashboard/live/liq_tab.js; C=$W/dashboard/live/styles.css
sub() { python3 -I -c 'import sys; s = open(sys.argv[1]).read(); a, b = sys.argv[3], sys.argv[4]; open(sys.argv[2], "w").write(s.replace(a, b, 1))' "$@"; }
test_() { (cd rtui && ulimit -v 14000000 && if [ -n "$1" ]; then export LIQV_JS=$1; fi && cargo test --release -j 4 --offline --lib liqv::t > "$T/$2.log" 2>&1); }
run() {   # $1 이름 · $2 js|css · $3 옛 글 · $4 새 글
  local n=$1 kind=$2 lj=$J cs=$C
  if [ "$kind" = js ]; then lj=$T/liq_tab.js; sub "$J" "$lj" "$3" "$4"; cmp -s "$J" "$lj" && { echo "✗ $n: 바뀐 곳 없음"; return; }; fi
  if [ "$kind" = css ]; then cs=$T/s.css; sub "$C" "$cs" "$3" "$4"; cmp -s "$C" "$cs" && { echo "✗ $n: 바뀐 곳 없음"; return; }; fi
  LIQ_JS=$lj STYLES_CSS=$cs LIQV_OUT=$T/js.json python3 -I rtui/compare/liqv_layout.py "$W" > /dev/null 2>&1 || { echo "✓ $n: 잡음 -- 원본이 깨짐(재기 실패)"; return; }
  if test_ "$T/js.json" "$n"; then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 -A1 'panicked' "$T/$n.log" | tail -1 | cut -c1-110)"; fi
}
if [ -z "${ONLY_R:-}" ]; then
run c_top    css '.lq-top { flex: 1.25 1 0; }' '.lq-top { flex: 1.3 1 0; }'
run c_botmin css 'min-height: 330px; }' 'min-height: 320px; }'
run c_rem    css '.lq-f-rem { flex: 1.4 1 0; }' '.lq-f-rem { flex: 1.5 1 0; }'
run c_tod    css '.lq-f-tod { flex: 0.9 1 0; }' '.lq-f-tod { flex: 1 1 0; }'
run c_pad    css 'padding: 9px 11px 8px;' 'padding: 9px 12px 8px;'
run c_hmb    css 'margin-bottom: 5px; flex: 0 0 auto;' 'margin-bottom: 6px; flex: 0 0 auto;'
run c_hgap   css 'gap: 4px 7px;' 'gap: 4px 8px;'
run c_tagpad css 'padding: 3px 5px; border-radius: 4px;' 'padding: 3px 6px; border-radius: 4px;'
run c_segpad css 'margin-left: auto; padding: 2px;' 'margin-left: auto; padding: 3px;'
run c_btnpad css 'padding: 2px 9px;' 'padding: 2px 8px;'
run c_press  css '[aria-pressed="true"] { background: rgb(var(--lift) / .16)' '[aria-pressed="true"] { background: rgb(var(--lift) / .2)'
run c_real   css '.lq-tag.real { color: var(--on-fill); background: var(--neutral);' '.lq-tag.real { color: var(--on-fill); background: var(--muted);'
run c_small  css '.lq-p header small { font-size: 11px;' '.lq-p header small { font-size: 11.5px;'
run c_colsb  css 'background: var(--soft-line); border: 1px solid var(--soft-line); border-radius: 12px;' 'background: var(--soft-line); border: 2px solid var(--soft-line); border-radius: 12px;'
run c_leg    css 'font-size: 10.5px; line-height: 1.4; color: var(--muted); }' 'font-size: 10.5px; line-height: 1.5; color: var(--muted); }'
run j_tod    js  '" · 띠 = 지난 " + B.n + "일"' '" · 띠 " + B.n + "일"'
run j_co     js  ' 주기 · 노란 칸 = 양방향 협공(둘 다 도달 50% 이상)' ' 주기 · 노란 칸 = 협공'
run j_1y     js  '(w === 365 ? "1년" : w + "일")' '(w + "일")'
run j_lab    js  '"180": "180일"' '"180": "180 일"'
run j_tag    js  'H("청산맵", "추정", "est", segL)' 'H("청산맵", "추정", "der", segL)'
fi
[ -n "${ONLY_JS:-}" ] && exit 0
rmut() {   # Rust 쪽 변이: liqv.rs 를 바꿔 지금 정답지로
  local n=$1 f=rtui/src/liqv.rs
  cp $f "$T/liqv.rs.bak"; sub "$T/liqv.rs.bak" $f "$2" "$3"
  cmp -s $f "$T/liqv.rs.bak" && { echo "✗ $n: 바뀐 곳 없음"; return; }
  if test_ "" "$n"; then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 -A1 'panicked' "$T/$n.log" | tail -1 | cut -c1-110)"; fi
  cp "$T/liqv.rs.bak" $f
}
rmut r_bot   '.max(330.0)' '.max(320.0)'
rmut r_basis 'w - (n - 1.0) - 22.0 * n' 'w - (n - 1.0) - 20.0 * n'
rmut r_hh    'hh: if *s { 26.0 } else { 18.0 }' 'hh: if *s { 26.0 } else { 17.0 }'
rmut r_btn   "m(&b.0, 11.0, 600, true) + 18.0" "m(&b.0, 11.0, 600, true) + 17.0"
rmut r_sync  'ch.rem.win = w; ch.rem.rv = None; ch.feed.set_liq_days(w);' 'ch.rem.win = w; ch.rem.rv = None;'
rmut r_tod   '5분 누적 · 띠 = 지난 {}일' '5분 누적 · 띠 {}일'
