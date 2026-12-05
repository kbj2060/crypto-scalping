#!/usr/bin/env bash
# 양성 대조(주문 무관 입력 · inp.rs): 원본 app.js 를 한 군데씩 바꿔 정답지를 다시 만들면 rtui 시험이 실패해야 한다 · Rust inp.rs·ovl.rs 를 바꿔도 실패해야 한다.
# 칸마다 하나 이상: 지표 팝업 · FVG · 코인 탭 · 테마 · 알림(푸시) · 메모 · 오답노트.
# 11-29 결과: 원본 JS 18/19 · Rust 7/8 (push_soon 은 처음 못 잡아 D-7·D-8 판정 줄을 넣어 잡음). 못 잡은 둘 = fvg_life(생긴 뒤 80~100봉 사이 안 닿은 FVG 가 지어낸 봉에 없음 -- 입력이 안 닿음) ·
#   r_note_draft(저장 성공 뒤 초안 = 저장된 글이라 지워도 안 지워도 보이는 것이 같다 -- 같은 동작 변이).
# 실행: unshare -rn bash -c 'ip link set lo up; bash rtui/compare/inp_mut.sh'   (작업 폴더 = 워크트리 · 변이 파일은 tmp/mut_inp 에)
set -u
export PATH=$HOME/.cargo/bin:$PATH
W=$PWD; T=$W/tmp/mut_inp; mkdir -p "$T"
A=$W/dashboard/live/app.js
cp rtui/compare/fixture/ovl_in.json "$T/ovl_in.bak"
said() { grep -m1 -A3 'panicked' "$1" | tail -n +2 | head -3 | tr '\n' ' ' | cut -c1-120; }
run() {   # $1 이름 · $2 inp|ovl · $3 sed 식
  local n=$1 k=$2 ex=$3 aj=$T/app.js
  sed "$ex" "$A" > "$aj"; cmp -s "$A" "$aj" && { echo "✗ $n: 바뀐 곳 없음"; return; }
  if [ "$k" = inp ]; then
    APP_JS=$aj OUT=$T/inp.json node rtui/compare/inp_js.mjs > /dev/null 2>&1 || { echo "? $n: 돌리기 실패"; return; }
    if (cd rtui && ulimit -v 14000000 && INP_JS=$T/inp.json cargo test --release -j 4 --offline --lib inp::t:: > "$T/$n.log" 2>&1); then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(said "$T/$n.log")"; fi
  else
    APP_JS=$aj OUT=$T/ovl.json node rtui/compare/ovl_js.mjs > /dev/null 2>&1 || { echo "? $n: 돌리기 실패"; return; }
    if (cd rtui && ulimit -v 14000000 && OVL_JS=$T/ovl.json cargo test --release -j 4 --offline --lib ovl::t::js_parity > "$T/$n.log" 2>&1); then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(said "$T/$n.log")"; fi
  fi
}
# 지표 팝업
run ind_count inp '/^  const indOn = /s/"rsi2", "rdiv"\]/"rsi2"]/'
run ind_vsess inp 's/\${sub \&\& !mcLine.vwap ? " disabled" : ""}/${sub \&\& mcLine.vwap ? " disabled" : ""}/'
run ind_mig inp 's/^if (!mcLine.sw30mOn) { mcLine.sw30m = true;/if (!mcLine.sw30mOn) { mcLine.sw30m = false;/'
run ind_out inp 's/if (fpIndOpen \&\& !e.target.closest("#fpLineSwitch")) fpIndSet(false);/if (fpIndOpen \&\& !e.target.closest("#fpLineSwitch")) fpIndSet(true);/'
# FVG(차트 겹침)
run fvg_right ovl 's/    const right = x0 > G.ml + G.cw \* 0.6;/    const right = x0 > G.ml + G.cw * 0.5;/'
run fvg_life ovl 's/    let hit = closed - 1 - (i + 1) >= OB_LIFE;/    let hit = closed - 1 - (i + 1) >= OB_LIFE - 20;/'
run fvg_name ovl 's/name: `FVG ${z.d > 0 ? "지지" : "저항"}`, anchor/name: `FVG ${z.d > 0 ? "위" : "저항"}`, anchor/'
# 11-29 열셋째 «지표 방향» 판 FVG 줄(켠 FVG → fpBoard.rows → renderDirBoard) -- 판 그림은 dirb_in.json 의 FVG 입력(ovl_js.json 원본 줄)이 dirb::t::js_parity 로
run fvg_row_sub ovl 's/닿으면`, tip: ftip });/닿음`, tip: ftip });/'
run fvg_row_off ovl 's/    if (fpBoard) fpBoard.rows.push({ d: z.d, name: `FVG/    if (false) fpBoard.rows.push({ d: z.d, name: `FVG/'
# 코인 탭
run coin_pins inp 's/return new Set(\["eth", "sol", "xrp", "sndk"\]);/return new Set(["eth", "sol", "xrp"]);/'
run coin_grp inp 's/sec("코인", items.filter((x) => !STOCK_ASSETS.has(x.key))) + sec("주식", items.filter((x) => STOCK_ASSETS.has(x.key)))/sec("주식", items.filter((x) => STOCK_ASSETS.has(x.key))) + sec("코인", items.filter((x) => !STOCK_ASSETS.has(x.key)))/'
run coin_same inp 's/  if (!SNAPSHOT_ASSET_KEYS.includes(asset) || asset === activeSnapshotAsset) return;/  if (!SNAPSHOT_ASSET_KEYS.includes(asset)) return;/'
# 테마
run theme_lab inp 's/if (label) label.textContent = light ? "글래스" : "다크";/if (label) label.textContent = light ? "유리" : "다크";/'
# 알림(푸시)
run push_ua inp '/^async function setupNotifyPage/,/^}/s/label: navigator.userAgent.slice(0, 80)/label: navigator.userAgent.slice(0, 60)/'
run push_soon inp 's/n <= 0 ? "due" : n <= 7 ? "soon" : ""/n <= 0 ? "due" : n <= 6 ? "soon" : ""/'
run push_resub inp 's/if (sub \&\& !notifyState.devices.some((d) => d.endpoint_tail === sub.endpoint.slice(-12))) {/if (false) {/'
# 메모 · 오답노트
run note_body inp 's/body: JSON.stringify({ date: k, text }) });/body: JSON.stringify({ date: k, text: text.trim() }) });/'
run note_dirty inp 's/: dirty ? "저장 안 됨" : at ?/: dirty ? "저장 전" : at ?/'
run wrong_tag inp 's/text, tag: el("acctWrongTag").value });/text, tag: "" });/'
run wrong_keep inp 's/acctWrong.push(row); inp.value = ""; acctWrongRender(); inp.focus();/acctWrong.push(row); acctWrongRender(); inp.focus();/'
cp "$T/ovl_in.bak" rtui/compare/fixture/ovl_in.json
rmut() {   # Rust 쪽 변이: 지금 정답지로
  local n=$1 f=$2 ex=$3 t=$4
  cp "$f" "$T/r.bak"; sed -i "$ex" "$f"
  cmp -s "$f" "$T/r.bak" && { echo "✗ $n: 바뀐 곳 없음"; return; }
  if (cd rtui && ulimit -v 14000000 && cargo test --release -j 4 --offline --lib "$t" > "$T/$n.log" 2>&1); then echo "✗ $n: 못 잡음"; else echo "✓ $n: 잡음 -- $(said "$T/$n.log")"; fi
  cp "$T/r.bak" "$f"
}
rmut r_ind_store rtui/src/inp.rs 's/        self.store("mcLine", s);/        let _ = s;/' inp::t::ind_parity
rmut r_ind_vsess rtui/src/inp.rs 's/k == "vsess" \&\& !self.on("vwap")/k == "vsess" \&\& self.on("vwap")/' inp::t::ind_parity
rmut r_fvg_hatch rtui/src/ovl.rs 's/o.ob_body.push(E::Hatch { x: x0, y: y0, w: (xr - x0).max(0.0), h: (y1 - y0).max(1.0), d: z.d });/o.ob_body.push(E::Hatch { x: x0, y: y0, w: (xr - x0).max(0.0), h: (y1 - y0).max(2.0), d: z.d });/' ovl::t::js_parity
rmut r_fvg_row rtui/src/ovl.rs '/if right { x0 - 8.0 } else { x0 + 8.0 }/{n;s/o.rows.push(Row/let _ = (Row/}' ovl::t::js_parity
rmut r_coin_order rtui/src/inp.rs 's/None => self.pins.push(a.into()) }/None => self.pins.insert(0, a.into()) }/' inp::t::coin_parity
rmut r_theme rtui/src/inp.rs 's/let v = if self.light { "light" } else { "dark" };/let v = if self.light { "light" } else { "" };/' inp::t::theme_parity
rmut r_push_resub rtui/src/inp.rs 's/if self.push.step == "dev" \&\& tail/if false \&\& tail/' inp::t::push_parity
rmut r_note_draft rtui/src/inp.rs 's/self.drafts.remove(\&k);/let _ = \&k;/' inp::t::note_parity
rmut r_wrong_date rtui/src/inp.rs 's/let b = json!({"date": day, "text": text, "tag": self.wtag});/let b = json!({"date": day, "text": self.win, "tag": self.wtag});/' inp::t::note_parity
