#!/usr/bin/env bash
# 양성 대조: 원본 app.js 의 1m 구역(refreshFootprint1m · fp1mBuild)을 한 군데씩 바꿔 정답지를 다시 지으면(fp1m_js.mjs) rtui fp1m::t 가 실패해야 한다 · Rust 쪽은 fp1m.rs 를 바꿔 지금 정답지로.
# 갈래마다 하나: 400ms 문 · since(최신 − 60) · 묵음 문턱(2봉) · full 갈아 끼움 · 120봉 자르기 · 코인 바뀜 비움 · 받는 사이 바뀜 버림 · OHLC 없는 봉 · 거래량
# 실행: unshare -rn bash -c 'ip link set lo up; bash rtui/compare/fp1m_mut.sh'   (작업 폴더 = 워크트리 · 변이 파일은 tmp/mut_fp1m 에)
# 결과(11-29): 원본 JS 9/9 · Rust 3/3 잡음
set -u
export PATH=$HOME/.cargo/bin:$PATH
W=$PWD; T=$W/tmp/mut_fp1m; mkdir -p "$T"
F=$W/dashboard/live/app.js
test_() { (cd rtui && ulimit -v 14000000 && if [ -n "$1" ]; then export FP1M_JS=$1; fi && cargo test --release -j 4 --offline --lib fp1m::t > "$T/$2.log" 2>&1); }
run() {
  local n=$1 ex=$2 f=$T/app.js
  sed "$ex" "$F" > "$f"; cmp -s "$F" "$f" && { echo "✗ $n: 바뀐 곳 없음"; return; }
  APP_JS=$f OUT=$T/js.json node rtui/compare/fp1m_js.mjs > /dev/null 2>&1 || { echo "✓ $n: 잡음 -- 원본이 깨짐(정답지 짓기 실패)"; return; }
  if test_ "$T/js.json" "$n"; then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 'panicked' -A1 "$T/$n.log" | tail -1 | cut -c1-110)"; fi
}
run gate     's/fp1m.busy || Date.now() - fp1m.at < FOOTPRINT_POLL_MS) return;/fp1m.busy || Date.now() - fp1m.at < 50) return;/'
run since    's/since=${newest \&\& !stale ? newest - 60 : 0}/since=${newest \&\& !stale ? newest - 120 : 0}/'
run stale    's/Date.now() \/ 1000 - newest > 60 \* FOOTPRINT_STALE_BARS;/Date.now() \/ 1000 - newest > 600 * FOOTPRINT_STALE_BARS;/'
run full     's/if (j.full || stale) fp1m.bars = new Map();/if (stale) fp1m.bars = new Map();/'
run trim     's/fp1m.bars.size - 120)).forEach/fp1m.bars.size - 100)).forEach/'
run reset    's/if (fp1m.asset !== asset) Object.assign(fp1m, { asset, bars: new Map(), payload: null });/if (fp1m.asset !== asset) Object.assign(fp1m, { asset, payload: null });/'
run discard  's/if (asset !== activeSnapshotAsset) return;\n    if (j.full/XX/; s/    if (asset !== activeSnapshotAsset) return;$/    if (false) return;/'
run ohlc     's/bars.filter((b) => Array.isArray(b.ohlc)).map/bars.map/'
run vol      's/x + (Number(l\[1\]) || 0) + (Number(l\[2\]) || 0), 0)/x + (Number(l[1]) || 0), 0)/'
rmut() {
  local n=$1 ex=$2 f=rtui/src/fp1m.rs
  cp $f "$T/fp1m.rs.bak"; sed -i "$ex" $f
  cmp -s $f "$T/fp1m.rs.bak" && { echo "✗ $n: 바뀐 곳 없음"; cp "$T/fp1m.rs.bak" $f; return; }
  if test_ "" "$n"; then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 'panicked' -A1 "$T/$n.log" | tail -1 | cut -c1-110)"; fi
  cp "$T/fp1m.rs.bak" $f
}
rmut r_trim  's/while self.bars.len() > 120/while self.bars.len() > 121/'
rmut r_since 's/{ newest - 60 } else { 0 }/{ newest - 30 } else { 0 }/'
rmut r_memo  's/        (self.cand, self.fpb) = (self.build_candles(),/        if self.cand.is_empty() { self.cand = self.build_candles(); } (self.fpb) = (/'
