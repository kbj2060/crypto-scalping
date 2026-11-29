#!/usr/bin/env bash
# 양성 대조(주문 층 ord.rs): Rust 구현을 한 군데씩 망가뜨리면 원본 정답지 대조(tests/ord_parity.rs)가 실패해야 한다.
#   확인 단계 건너뛰기(대기 취소 두 번 · TAKER 두 번 · 선 지우기 두 번) · 가격 반올림 · LONG/SHORT 뒤집기 · 취소 확인 없이 재호가(바쁨 막음 풀기) · 실패 응답 무시(주문·수정) · 넘어간 손절 확인 건너뛰기.
# 실행: unshare -rn bash -c 'ip link set lo up; bash rtui/compare/ord_mut.sh'   (작업 폴더 = 워크트리 · 고친 ord.rs 는 끝나면 되돌린다)
# 11-29 결과 11/11 잡음(처음 9/11 -- price_half·requote_while_busy 는 동작 열에 100~1000 가격 장면 · 취소 중 PEG 누름을 넣어 잡음)
# 11-29 둘째 k2_ 11/11 잡음(M=k2_ · 먼저 지난 11개 식이 지금 ord.rs 에도 그대로 걸리는지 DRY=1 로 확인 -- 22/22 바뀜)
set -u
export PATH=$HOME/.cargo/bin:$PATH
W=$PWD; F=$W/rtui/src/ord.rs; T=$W/tmp/mut_ord; mkdir -p "$T"
cp "$F" "$T/ord.rs.bak"
trap 'cp "$T/ord.rs.bak" "$F"' EXIT
said() { grep -m3 ' 요청: \| 상태' "$1" | head -2 | cut -c1-160 | tr '\n' ' '; }
run() {   # $1 이름 · $2 sed 식 · M=<정규식> 이면 이름이 맞는 것만
  [ -n "${M:-}" ] && ! [[ "$1" =~ $M ]] && return
  cp "$T/ord.rs.bak" "$F"; sed -i "$2" "$F"
  cmp -s "$F" "$T/ord.rs.bak" && { echo "✗ $1: 바뀐 곳 없음"; return; }
  [ -n "${DRY:-}" ] && { echo "· $1: 바뀜(DRY)"; return; }
  if (cd rtui && ulimit -v 14000000 && cargo test --release -j 4 --offline --test ord_parity > "$T/$1.log" 2>&1); then echo "✗ $1: 못 잡음"
  elif grep -q "^error\[\|could not compile" "$T/$1.log"; then echo "? $1: 컴파일 실패"; else echo "✓ $1: 잡음 -- $(said "$T/$1.log")"; fi
}
run skip_cancel_confirm 's/        if !self.cancel_armed {$/        if false {/'
run skip_taker_confirm 's/if !(now < t.tk_arm) || t.tk_k != a {/if false {/'
run skip_line_off_confirm '0,/if self.ep_arm != id { let h = self.ep_arm_t;/s//if false \&\& self.ep_arm != id { let h = self.ep_arm_t;/'
run skip_cross_confirm 's/if self.cross_needed() { self.edit.as_mut().unwrap().cfm = true; }/if false { self.edit.as_mut().unwrap().cfm = true; }/'
run price_round 's/^pub fn line_px(v: f64) -> String { to_fixed(v, line_dig(v)) }/pub fn line_px(v: f64) -> String { to_fixed(v, 1) }/'
run price_half 's/^pub fn line_dig(v: f64) -> usize { if v >= 100.0 { 2 } else { 4 } }/pub fn line_dig(v: f64) -> usize { if v >= 1000.0 { 2 } else { 4 } }/'
run side_flip 's/if t.tp > r \&\& t.sl < r { "LONG" } else if t.tp < r \&\& t.sl > r { "SHORT" }/if t.tp > r \&\& t.sl < r { "SHORT" } else if t.tp < r \&\& t.sl > r { "LONG" }/'
run requote_while_busy 's/if !t.placed || t.busy || !(t.entry > 0.0) || t.asset != self.asset { return; }/if !t.placed || !(t.entry > 0.0) || t.asset != self.asset { return; }/'
run ignore_submit_fail 's/if !truthy(\&d\["ok"\]) { let m = format!("주문 실패: {}"/if false { let m = format!("주문 실패: {}"/'
run ignore_modify_fail 's/if (200..300).contains(\&s) \&\& truthy(\&d\["ok"\]) {/if true {/'
run busy_guard_off 's/        if self.busy { self.tool.as_mut().unwrap().fail = /        if false { self.tool.as_mut().unwrap().fail = /'
# 11-29 둘째(키보드·터치·덧말·배지·겹침): 키보드·터치 진입 두 번 확인 건너뛰기 · 터치 쓸기 안내 끄기(대기 선·들어간 선) · 청산 출처 뒤바꿈 · 배지 허용 넓힘(높이 · 움직임) ·
#   겹침 간격 · 끄는 중에도 겹침 정리 · 15분 확률 보간 · 낡은 레이더 그대로 · 24h 대체 끄기
run k2_key_confirm_skip 's/        if now < self.tool.as_ref().unwrap().arm { self.fire_line(now); return; }/        if true { self.fire_line(now); return; }/'
run k2_touch_hint_lt_off 's/if self.tool.as_ref().unwrap().placed \&\& far \&\& !d.moved \&\& d.touch/if false \&\& far \&\& !d.moved \&\& d.touch/'
run k2_touch_hint_am_off 's/        if far \&\& !e.moved \&\& e.touch \&\& now - e.t0 < ARMED_TOUCH_HOLD_MS {/        if false {/'
run k2_ep_src_swap 's/let src = if self.pop_touch { "ep-touch" } else { "ep-key" };/let src = if self.pop_touch { "ep-key" } else { "ep-touch" };/'
run k2_badge_tol 's/\.abs() <= 11\.0)/.abs() <= 30.0)/'
run k2_badge_moved 's/moved > 4\.0/moved > 40.0/'
run k2_overlap_gap 's/let (gap, lo, hi) = (26\.0, top + 11\.0, bot - 11\.0);/let (gap, lo, hi) = (20.0, top + 11.0, bot - 11.0);/'
run k2_overlap_while_drag 's/        if !self.adrag { \/\/ 1338/        if true { \/\/ 1338/'
run k2_reach15_interp 's/(k - kk\[i - 1\]) \/ (kk\[i\] - kk\[i - 1\])/0.5/'
run k2_reach_stale 's/!truthy(\&r\["stale"\])/true/'
run k2_reach24_off 's/.or_else(|| self.reach24(v).map(|r| format!("24h {}", pc(r))))/.or_else(|| None::<String>)/'
