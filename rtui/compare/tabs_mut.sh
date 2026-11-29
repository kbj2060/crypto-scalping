#!/usr/bin/env bash
# 양성 대조: 원본 app.js(renderChartWindowTabs)·styles.css 를 한 군데씩 바꿔 정답지를 다시 재면(tabs_layout.py) rtui tabs::t::js_parity 가 실패해야 한다 · Rust 쪽은 tabs.rs 를 바꿔 지금 정답지로.
# 실행: unshare -rn bash -c 'ip link set lo up; bash rtui/compare/tabs_mut.sh'   (작업 폴더 = 워크트리 · 변이 파일은 tmp/mut_tabs 에) · ONLY_R=1 = Rust 변이만
set -u
export PATH=$HOME/.cargo/bin:$PATH
W=$PWD; T=$W/tmp/mut_tabs; mkdir -p "$T"
A=$W/dashboard/live/app.js; C=$W/dashboard/live/styles.css
test_() { (cd rtui && ulimit -v 14000000 && if [ -n "$1" ]; then export TABS_JS=$1; fi && cargo test --release -j 4 --offline --lib tabs::t::js_parity > "$T/$2.log" 2>&1); }
run() {   # $1 이름 · $2 js|css · $3 sed 식
  local n=$1 kind=$2 ex=$3 aj=$A cs=$C
  if [ "$kind" = js ]; then aj=$T/app.js; sed "$ex" "$A" > "$aj"; cmp -s "$A" "$aj" && { echo "✗ $n: 바뀐 곳 없음"; return; }; fi
  if [ "$kind" = css ]; then cs=$T/s.css; sed "$ex" "$C" > "$cs"; cmp -s "$C" "$cs" && { echo "✗ $n: 바뀐 곳 없음"; return; }; fi
  APP_JS=$aj STYLES_CSS=$cs TABS_OUT=$T/js.json python3 -I rtui/compare/tabs_layout.py "$W" > /dev/null 2>&1 || { echo "✓ $n: 잡음 -- 원본이 깨짐(재기 실패)"; return; }
  if test_ "$T/js.json" "$n"; then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 -A1 'panicked' "$T/$n.log" | tail -1 | cut -c1-110)"; fi
}
if [ -z "${ONLY_R:-}" ]; then
run j_label  js  's/if (lab) lab.textContent = inPop ? onTab.textContent.trim() : "전체";/if (lab) lab.textContent = "전체";/'
# 못 잡음(원본에서 효과 없음): «전체» 단추가 셋째 칸이라 CSS :has(nth-child(3).active)::before { --i: 2 } 가 JS 의 --i 를 늘 덮는다
run j_idx    js  's/idx = inPop ? bar.indexOf(more) : Math.max(0, bar.indexOf(onTab));/idx = inPop ? bar.indexOf(more) - 1 : Math.max(0, bar.indexOf(onTab));/'
run j_zoom   js  's/host.classList.toggle("zoomed", !daily \&\& fpZoomed());/host.classList.toggle("zoomed", false);/'
run j_daily  js  's/const on = btn.id === "fpDailyBtn" ? daily \&\& per === "1d"/const on = btn.id === "fpDailyBtn" ? daily \&\& per !== "4h" \&\& false/'
run c_pad    css 's/^  .chart-mode-tabs .asset-tab { min-height: 26px; padding: 0 13px; }/  .chart-mode-tabs .asset-tab { min-height: 26px; padding: 0 12px; }/'
run c_track  css '1684s/^  padding: 3px;$/  padding: 4px;/'
run c_thumb  css 's/^  top: 3px; bottom: 3px; left: 3px;/  top: 3px; bottom: 3px; left: 4px;/'
run c_ink    css 's/^  --seg-ink: rgba(255, 255, 255, .72);/  --seg-ink: rgba(255, 255, 255, .7);/'
run c_bold   css '/^.chart-mode-tabs .asset-tab.active {/,/^}/s/  font-weight: 800;/  font-weight: 700;/'
run c_gap    css 's/^.chart-head-left { display: flex; align-items: center; gap: 18px;/.chart-head-left { display: flex; align-items: center; gap: 16px;/'
run c_chev   css 's/^#chartWindowTabs .tf-more-btn { display: inline-flex; align-items: center; justify-content: center; gap: 4px; }/#chartWindowTabs .tf-more-btn { display: inline-flex; align-items: center; justify-content: center; gap: 5px; }/'
run c_poptop css 's/^.tf-more-pop { position: absolute; top: calc(100% + 6px);/.tf-more-pop { position: absolute; top: calc(100% + 8px);/'
run c_popgap css 's/z-index: 30; display: grid; grid-auto-flow: row; gap: 2px; min-width: 88px; padding: 4px;/z-index: 30; display: grid; grid-auto-flow: row; gap: 3px; min-width: 88px; padding: 4px;/'
run c_popitm css 's/^.tf-more-pop .asset-tab { justify-content: flex-start; text-align: left; border-radius: 8px; padding: 8px 12px; }/.tf-more-pop .asset-tab { justify-content: flex-start; text-align: left; border-radius: 8px; padding: 8px 13px; }/'
fi
rmut() {   # Rust 쪽 변이: tabs.rs 를 바꿔 지금 정답지로
  local n=$1 ex=$2 f=rtui/src/tabs.rs
  cp $f "$T/tabs.rs.bak"; sed -i "$ex" $f
  cmp -s $f "$T/tabs.rs.bak" && { echo "✗ $n: 바뀐 곳 없음"; cp "$T/tabs.rs.bak" $f; return; }
  if test_ "" "$n"; then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(grep -m1 -A1 'panicked' "$T/$n.log" | tail -1 | cut -c1-110)"; fi
  cp "$T/tabs.rs.bak" $f
}
rmut r_gap   's/^const GAP: f64 = 18.0;/const GAP: f64 = 17.0;/'
rmut r_chev  's/v.push(chev(x + tw(m, \&b.0, b.1) + 4.0,/v.push(chev(x + tw(m, \&b.0, b.1) + 5.0,/'
rmut r_row   's/let iy = y + 5.0 + k as f64 \* 29.0;/let iy = y + 5.0 + k as f64 * 28.0;/'
rmut r_idx   's/let idx = if in_pop.is_some() { 2 }/let idx = if in_pop.is_some() { 1 }/'
