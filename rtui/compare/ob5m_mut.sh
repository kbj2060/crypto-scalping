#!/usr/bin/env bash
# 양성 대조: 원본 app.js 의 5분 호가 덧그림을 한 군데씩 바꿔 정답지(ob5m_js.mjs)를 다시 지으면 rtui ob5m::t::js_parity 가 실패해야 한다 · Rust 쪽은 ob5m.rs 를 바꿔 지금 정답지로.
# 실행: unshare -rn bash -c 'ip link set lo up; bash rtui/compare/ob5m_mut.sh'   (작업 폴더 = 워크트리 · 변이 파일은 tmp/mut_ob5m 에)
set -u
export PATH=$HOME/.cargo/bin:$PATH
W=$PWD; T=$W/tmp/mut_ob5m; mkdir -p "$T"
F=$W/dashboard/live/app.js
test_() { (cd rtui && ulimit -v 14000000 && if [ -n "$1" ]; then export OB5M_JS=$1; fi && cargo test -j 4 --offline --lib ob5m::t::js_parity > "$T/$2.log" 2>&1); }
run() {
  local n=$1 ex=$2 f=$T/app.js
  sed "$ex" "$F" > "$f"; cmp -s "$F" "$f" && { echo "✗ $n: 바뀐 곳 없음"; return; }
  APP_JS=$f OUT=$T/js.json node rtui/compare/ob5m_js.mjs > /dev/null 2>&1 || { echo "✓ $n: 잡음 -- 원본이 깨짐(정답지 짓기 실패)"; return; }
  if test_ "$T/js.json" "$n"; then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 'panicked' -A1 "$T/$n.log" | tail -1 | cut -c1-110)"; fi
}
run wall_dash 's/col, 2.5, 0.9, "2 3"));/col, 2.5, 0.9, "3 3"));/'
run wall_end  's/tE = w.t_end \/ 1000 - 300;/tE = w.t_end \/ 1000;/'
run wall_x    's/segs.push(\[xAt(i0) + 1, xAt(i1) + bw - 1,/segs.push([xAt(i0) + 1, xAt(i1) + bw,/'
run live_al   's/const al = (k) => (a\[k\] ? 1 : 0.45);/const al = (k) => (a[k] ? 1 : 0.5);/'
run box_gap   's/yb = yAt(Math.min(c.low, el)) + (boxes ? 30 : 4);/yb = yAt(Math.min(c.low, el)) + (boxes ? 28 : 4);/'
run liq_dodge 's/(liqTopAt.get(c.time) ?? Infinity) - 3)/(liqTopAt.get(c.time) ?? Infinity) - 5)/'
rmut() {
  local n=$1 ex=$2 f=rtui/src/ob5m.rs
  cp $f "$T/ob5m.rs.bak"; sed -i "$ex" $f
  cmp -s $f "$T/ob5m.rs.bak" && { echo "✗ $n: 바뀐 곳 없음"; cp "$T/ob5m.rs.bak" $f; return; }
  if test_ "" "$n"; then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 'panicked' -A1 "$T/$n.log" | tail -1 | cut -c1-110)"; fi
  cp "$T/ob5m.rs.bak" $f
}
rmut r_tf    's/t - t.rem_euclid(300.0 \* tf_k as f64)/t - t.rem_euclid(300.0)/'
rmut r_stack 's/if on(0) { s \* 1.6 + 2.0 }/if on(0) { s * 1.6 }/'
