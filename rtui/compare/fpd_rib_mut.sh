#!/usr/bin/env bash
# 양성 대조(범례 줄·롱·숏 리본): 원본 fp_daily.js 를 바꿔 글 정답지(fpd_js.mjs → fpd_rib.json)를 다시 짓거나 · styles.css 를 바꿔 자리 정답지(fpd_rib_layout.py)를 다시 재면
# rtui fpd::t::rib_parity 가 실패해야 한다 · Rust 쪽은 fpd.rs 를 바꿔 지금 정답지로.
# 갈래마다 하나: 판정 낱말 · 펀딩 분위 문턱·이력 길이 · 사분면 중립 폭 · 모델 몫 · 칸 크기·개수 · 펀딩 막대 · 남은 계약 글 · 범례 꼬리·등락 | 칸 안쪽 · 칸 사이 · 저울 폭·색 · 범례 여백 · 판정 글 줄 높이 · 리본 최소 높이
# 실행: unshare -rn bash -c 'ip link set lo up; bash rtui/compare/fpd_rib_mut.sh'   (작업 폴더 = 워크트리 · 변이 파일은 tmp/mut_rib 에)
# 결과(11-29): 원본 JS 11/11 · CSS 8/8 · Rust 4/4 잡음 (rib_hist·leg_tag·leg_chg 는 입력 17 -- 펀딩 이력 35일 · 범례 둘째 날 -- 을 더해 잡음)
set -u
export PATH=$HOME/.cargo/bin:$PATH
W=$PWD; T=$W/tmp/mut_rib; mkdir -p "$T"
F=$W/dashboard/live/fp_daily.js; C=$W/dashboard/live/styles.css
test_() { (cd rtui && ulimit -v 14000000 && export "$@" && cargo test --release -j 4 --offline --lib fpd::t::rib_parity > "$T/log" 2>&1); }
say() { if [ "$1" = 0 ]; then echo "✗ $2: 못 잡음"; else echo "✓ $2: 잡음 -- $(grep -m1 -A1 'panicked' "$T/log" | tail -1 | cut -c1-110)"; fi; }
js() {   # $1 이름 · $2 sed 식 (fp_daily.js)
  local f=$T/fp_daily.js
  sed "$2" "$F" > "$f"; cmp -s "$F" "$f" && { echo "✗ $1: 바뀐 곳 없음"; return; }
  TZ=Asia/Seoul FPD_JS=$f IN=$T/in.json OUT=$T/js.json RIB=$T/rib.json node rtui/compare/fpd_js.mjs > /dev/null 2>&1 || { echo "✓ $1: 잡음 -- 원본이 깨짐"; return; }
  test_ RIB=$T/rib.json; say $? "$1"
}
cs() {   # $1 이름 · $2 sed 식 (styles.css)
  local f=$T/styles.css
  sed "$2" "$C" > "$f"; cmp -s "$C" "$f" && { echo "✗ $1: 바뀐 곳 없음"; return; }
  STYLES_CSS=$f RIB_OUT=$T/lay.json python3 -I rtui/compare/fpd_rib_layout.py "$W" > /dev/null 2>&1 || { echo "✓ $1: 잡음 -- 재기 실패"; return; }
  test_ RIB_LAY=$T/lay.json; say $? "$1"
}
js rib_word   's/: up >= 2 ? "롱 우세"/: up >= 3 ? "롱 우세"/'
js rib_hist   's/var pr = hist.length >= 30 ?/var pr = hist.length >= 40 ?/'
js rib_pr     's/(pr >= 0.7 ? 1 : pr <= 0.3 ? -1 : 0)/(pr >= 0.6 ? 1 : pr <= 0.3 ? -1 : 0)/'
js rib_quad   's/Math.abs(netL - netS) < 0.1 \* gross/Math.abs(netL - netS) < 0.2 * gross/'
js rib_model  's/v: sh > 0.55 ? 1 : sh < 0.45 ? -1 : 0/v: sh > 0.5 ? 1 : sh < 0.45 ? -1 : 0/'
js rib_cell   's/Math.round(6 + 10 \* Math.sqrt(r\[2\] \/ qmx))/Math.round(5 + 10 * Math.sqrt(r[2] \/ qmx))/'
js rib_qn     's/var QN = 40, qd/var QN = 30, qd/'
js rib_bar    's/var hh = Math.max(1, Math.abs(v \/ fmx) \* sh_ \/ 2)/var hh = Math.max(2, Math.abs(v \/ fmx) * sh_ \/ 2)/'
js rib_tip    's/"(OI 의 "/"(OI "/'
js leg_tag    's/"체결 테이프" : "aggTrades 아카이브"/"체결 테이프" : "아카이브"/'
js leg_chg    's/chg = i > 0 ? D.c\[i\] \/ D.c\[i - 1\] - 1 : null/chg = i > 1 ? D.c[i] \/ D.c[i - 1] - 1 : null/'
cs c_pad      's/.fpd-rib > div { display: flex; flex-direction: column; justify-content: center; gap: 4px; min-width: 0; padding: 0 14px;/.fpd-rib > div { display: flex; flex-direction: column; justify-content: center; gap: 4px; min-width: 0; padding: 0 12px;/'
cs c_gap      's/.fpd-rib .qd { display: flex; align-items: center; gap: 3px;/.fpd-rib .qd { display: flex; align-items: center; gap: 4px;/'
cs c_bal      's/.fpd-rib .bal { display: flex; width: 220px;/.fpd-rib .bal { display: flex; width: 200px;/'
cs c_balc     's/.fpd-rib .bal .r { background: color-mix(in srgb, var(--bad) 18%/.fpd-rib .bal .r { background: color-mix(in srgb, var(--bad) 22%/'
cs c_k        's/.fpd-k { margin: 0 4px 0 10px;/.fpd-k { margin: 0 4px 0 9px;/'
cs c_tag      's/.fpd-tag { margin-left: 12px;/.fpd-tag { margin-left: 10px;/'
cs c_w        's|.fpd-rib .w { font: 700 15px/1.1|.fpd-rib .w { font: 700 15px/1.3|'
cs c_min      's/align-items: stretch; min-height: 46px;/align-items: stretch; min-height: 52px;/'
rmut() {
  local n=$1 ex=$2 f=rtui/src/fpd.rs
  cp $f "$T/fpd.rs.bak"; sed -i "$ex" $f
  cmp -s $f "$T/fpd.rs.bak" && { echo "✗ $n: 바뀐 곳 없음"; cp "$T/fpd.rs.bak" $f; return; }
  test_ X=1; say $? "$n"
  cp "$T/fpd.rs.bak" $f
}
rmut r_pad    's/let pad = |i: usize| if i == 0 { 16.0 } else { 29.0 };/let pad = |i: usize| if i == 0 { 16.0 } else { 30.0 };/'
rmut r_svg    's/width(ps).max(150.0) \* 26.0 \/ 150.0/width(ps).max(150.0) * 25.0 \/ 150.0/'
rmut r_flex   's/12.0 + if tot > 0.0 { 196.0 \* gr\[j\]/12.0 + if tot > 0.0 { 208.0 * gr[j]/'
rmut r_tag    's/"tag" => (11.0, 400, Col::Muted, 12.0, 0.0)/"tag" => (11.0, 400, Col::Muted, 11.0, 0.0)/'
