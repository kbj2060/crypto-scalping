#!/usr/bin/env bash
# 양성 대조(틱 보기 tick.rs): Rust 구현을 한 군데씩 망가뜨리면 원본 정답지 대조(tick::t::js_parity · fetch_flow)가 실패해야 한다.
#   POC 동률 · 고래 합치기 끔 · 위아래 여유 · 주문 칸 가격선 · 커서 가격 칸(다른 칸까지) · 봉 찾기 경계 · since 번호 · 거래량 높이.
# 실행: unshare -rn bash -c 'ip link set lo up; bash rtui/compare/tick_mut.sh'   (작업 폴더 = 워크트리 · 고친 tick.rs 는 끝나면 되돌린다 · M=<정규식> 이면 이름이 맞는 것만 · DRY=1 = 식이 걸리는지만)
# 11-29 결과 8/8 잡음(처음 7/8 -- poc_tie 는 체결량 동률 입력(tick_js.mjs tie)을 넣어 잡음)
# 12-01 지표 선 2종(칸 안 호가벽 3종은 그 그림을 뺄 때 같이 뺐다) · 지지/저항 2종
set -u
export PATH=$HOME/.cargo/bin:$PATH
W=$PWD; F=$W/rtui/src/tick.rs; T=$W/tmp/mut_tick; mkdir -p "$T"
cp "$F" "$T/tick.rs.bak"
trap 'cp "$T/tick.rs.bak" "$F"' EXIT
said() { grep -m2 'panicked\|입력 ' "$1" | tail -1 | cut -c1-160; }
run() {   # $1 이름 · $2 sed 식
  [ -n "${M:-}" ] && ! [[ "$1" =~ $M ]] && return
  cp "$T/tick.rs.bak" "$F"; sed -i "$2" "$F"
  cmp -s "$F" "$T/tick.rs.bak" && { echo "✗ $1: 바뀐 곳 없음"; return; }
  [ -n "${DRY:-}" ] && { echo "· $1: 바뀜(DRY)"; return; }
  if (cd rtui && ulimit -v 14000000 && cargo test --release -j 4 --offline --lib tick:: > "$T/$1.log" 2>&1); then echo "✗ $1: 못 잡음"
  elif grep -q "^error\[\|could not compile" "$T/$1.log"; then echo "? $1: 컴파일 실패"; else echo "✓ $1: 잡음 -- $(said "$T/$1.log")"; fi
}
run poc_tie 's/if \*e > bv {/if *e >= bv {/'
run bubble_merge_off 's/match by.iter_mut().find(|e| e.0 == key)/match by.iter_mut().find(|_| false)/'
run view_pad 's/let p = (hi - lo) \* 0\.14;/let p = (hi - lo) * 0.12;/'
run ord_cell_lines 's/if n != self.ord || !inp.ord_layer {/if true {/'
run hover_all_cells 's/\.filter(|y| hn == n \&\& /.filter(|y| /'
run idx_edge 's/if rows\[m as usize\]\.v\[1\] <= t {/if rows[m as usize].v[1] < t {/'
run since_off 's/num_str(r\.v\[0\] + 1\.0)/num_str(r.v[0])/'
run vol_h 's/12f64.max(round(h \* 0\.07))/12f64.max(round(h * 0.16))/'
# 12-01 지표 선
run ema_as_smma 's/let m = if sm {/let m = if true {/'
run bb_dash 's/vec!\[3\.0, 3\.0\], 0\.55/vec![3.0, 3.0], 0.9/'
# 12-01 지지/저항 점선
run sr_fade 's/c.s.a = 0\.75 - j as f64 \* 0\.15;/c.s.a = 0.75;/'
run sr_label_res_as_sup 's/(res, bad, "R"), (sup, good, "S")/(res, bad, "R"), (sup, good, "R")/'
