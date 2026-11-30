"""주문 층 정답지(ord.rs): 원본 dashboard/live/app.js 의 주문 함수·처리기(ordFrame ~ entryPopOpen 문서 처리기 · entryNote ~ manualFireNow · 계좌 도우미)를 글자 그대로 잘라
헤드리스 크로미움의 빈 페이지(진짜 DOM · 원본 index.html 의 #ordStat 조각)에서 돌린다. 가짜 = 시계(Date.now·performance.now·setTimeout) · fetch(이 파일 안 응답 표) ·
차트 자리(chartGeo · svg.getScreenCTM) · 지금가 · 계좌 · renderBinanceAccount(받은 계좌를 그대로 쓰고 주문 층만 다시 그린다).
동작 열(fixture/ord_scn.json) 한 걸음마다 «보낸 요청(방법·주소 · 차례)» + 화면 상태(선 도구·상태 줄·들어간 선·초안·막대)를 적는다 → fixture/ord_js.json.
사람 손과 같게: 막힌(disabled) 단추·입력은 누르지 않는다(브라우저가 click·input 을 안 준다). 바깥 접속 없음(페이지 = route 로 지어낸 출처 · fetch 는 가짜).
실행: python3 -I rtui/compare/ord_js.py <worktree>   · APP_JS=<사본> OUT=<json> 로 변이 시험"""
import json, os, pathlib, sys
from playwright.sync_api import sync_playwright

W = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
src = pathlib.Path(os.environ.get("APP_JS") or W / "dashboard/live/app.js").read_text()
html = (W / "dashboard/live/index.html").read_text()
SCN = json.loads((W / "rtui/compare/fixture/ord_scn.json").read_text())


def fn(name):
    import re
    m = re.search(r"\n(async )?function " + name + r"\(", src)
    if not m: raise SystemExit(name)
    return src[m.start():src.index("\n}\n", m.start()) + 3]


def line(head):
    i = src.index("\n" + head)
    return src[i:src.index("\n", i + 1)]


def cut(a, b):
    i = src.index(a)
    return src[i:src.index(b, i + len(a))]


i0 = html.index('<div id="ordStat"'); STAT = html[i0:html.index("</div>\n", html.index('<button type="button" class="ord-x"', i0)) + 6]
CODE = "\n".join([cut("const ASSET_CONFIG = {", "\n// 풋프린트·1초"), line("const coinUnit = "), line("const API_BINANCE_ACCOUNT_URL"), fn("escapeHtml"), fn("execSymbolFor"), fn("snapshotAccountPosition"),
                  fn("entryUsdt"), fn("posMarginShare"), fn("fmtUsd"), line("const acctPx = "), fn("refreshBinanceAccount"),
                  cut("function ordFrame()", "async function refreshPositionProfile"), cut("function entryNote(text, tone)", "// 계좌 강제 조회"), fn("riskRadarNow")])
# 24h 닿을 확률(window.liqReach) = 원본 liq_tab.js 의 Phi·reach·allOf·liqReach 그대로 · S.all = 장면 걸음 ["all", …]
LQ = (W / "dashboard/live/liq_tab.js").read_text()
lq = lambda head: LQ[LQ.index(head):LQ.index("\n", LQ.index(head))]
CODE += "\n(function () { var S = window.__LQ = { all: null };\n" + "\n".join([lq("  var Phi = "), lq("  var reach = "), lq("  var allOf = ")]) \
    + "\n" + LQ[LQ.index("  window.liqReach = function"):LQ.index("\n  };\n", LQ.index("  window.liqReach = function")) + 5] + "\n})();"

PRE = r"""
const T = { now: __NOW, q: [], seq: 0 };
const __rst = window.setTimeout.bind(window);
window.setTimeout = (f, ms, ...a) => { const id = ++T.seq; T.q.push({ id, at: T.now + Math.max(0, Number(ms) || 0), f: () => f(...a) }); return id; };
window.clearTimeout = (id) => { T.q = T.q.filter((x) => x.id !== id); };
Date.now = () => T.now; performance.now = () => T.now;
Element.prototype.setPointerCapture = function () {}; Element.prototype.releasePointerCapture = function () {};
const __log = []; let __resp = {}, __acct0 = null, __inflight = 0;
window.fetch = async (url, opt) => {
  __log.push([(opt && opt.method) || "GET", url]);
  const path = url.split("?")[0], L = __resp[path];
  let r;
  if (window.__srv) { __inflight++; try { r = await window.__srv((opt && opt.method) || "GET", url); } finally { __inflight--; } }   // 끝에서 끝(ord_e2e.py): 가짜 서버와 같은 파이썬 응답 함수
  else r = L ? (L.length > 1 ? L.shift() : L[0]) : path === "/api/binance-account" ? { s: 200, b: __acct0 } : { s: 404, b: { ok: false, error: "not_found" } };
  if (r.net) throw new TypeError("Failed to fetch");
  const s = r.s || 200, b = typeof r.b === "string" ? r.b : JSON.stringify(r.b);
  return { ok: s >= 200 && s < 300, status: s, json: async () => JSON.parse(b), text: async () => b };
};
let chartGeo = null, latestLivePriceByAsset = {}, activeSnapshotAsset = "eth", latestBinanceAccount = null, lastGoodAccount = null, fpProfileSpan = null, fpIndOpen = false, latestRiskRadar = null, m0 = {};
let binanceAccountLastFetchAt = 0, accountReqSeq = 0, accountAppliedSeq = 0; const BINANCE_ACCOUNT_POLL_MS = 10000, MARKER_W = 8;
const el = (id) => document.getElementById(id), isMobileChartMode = () => false, fpAltOn = () => false, fpIndSet = () => {}, activePageTab = "snapshot";
function renderBinanceAccount(j) { latestBinanceAccount = j && j.ok ? j : null; renderLineTool(); renderArmedLines(); }
"""
POST = r"""
fpLineBtnEl(el("fpCard"));
const __q = (s) => document.querySelector(s);
const __vis = (n) => !!n && !n.closest("[hidden]") && n.style.display !== "none";   // 지운 선·조각으로 바뀐 선의 꼬리표(display:none)도 손에 안 잡힌다
const __P = (n, type, y, extra) => n.dispatchEvent(new PointerEvent(type, { bubbles: true, cancelable: true, pointerId: 1, pointerType: "mouse", isPrimary: true, clientX: 700, clientY: y, button: 0, buttons: type === "pointerup" ? 0 : 1, ...(extra || {}) }));
const __C = (n, detail = 1) => n.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true, detail }));
const __dis = (n) => !n || !!n.closest("button:disabled, input:disabled") || !__vis(n);
let __drag = null;
const __settle = async () => { for (let k = 0; k < 40 || (__inflight > 0 && k < 4000); k++) await new Promise((r) => __rst(r, 0)); };
const __render = () => { renderLineTool(); renderArmedLines(); };
async function __adv(ms) {
  const end = T.now + ms;
  for (;;) {
    T.q.sort((a, b) => a.at - b.at || a.id - b.id);
    const x = T.q[0];
    if (!x || x.at > end) break;
    T.q.shift(); T.now = Math.max(T.now, x.at); x.f(); await __settle(); __render();
  }
  T.now = end;
}
const __num = (v) => (v == null ? null : Number(v));
function __snap() {
  const t = lineTool, h = el("lineTool"), sh = __vis(h);
  const tx = (s) => (sh && h.querySelector(s) ? h.querySelector(s).textContent : null);
  const go = sh && h.querySelector(".lt-go");
  const lt = t && { tp: t.tp, sl: t.sl, entry: t.entry > 0 ? t.entry : null, placed: !!t.placed, wid: t.wid || null, busy: !!t.busy, err: t.err || "", fail: t.fail || "", add: !!t.add, q: t.plan ? __num(t.plan.quantity) : null,
    go: go ? [go.disabled, go.textContent] : null, rr: tx(".lt-rr"), side: tx(".lt-side"), qty: tx(".lt-qty"), mg: tx(".lt-mg-v"), en: tx(".lt-tag.en"), tpt: tx(".lt-tag.tp"), slt: tx(".lt-tag.sl") };
  const nt = (id) => { const n = el(id), b = n.querySelector("[data-entry-cancel]"), e = id === "snapEntryResult" ? n.querySelector(".entry-note") : id === "snapWait" ? el("snapWaitText") : n;
    return [n.hidden, e ? e.textContent : "", e ? (e.className.split(" ")[1] || "") : "", b ? [b.textContent, b.disabled, b.classList.contains("arm")] : null]; };
  const am = el("lineArmed"), dr = el("lineDraft"), e = armedEdit, d = lineDraft;
  return { lt, parked: lineParked.map((o) => [o.wid || 1, o.entry]), busy: manualOrderBusy, pct: linePct, lev: [lineLevAuto, lineLev, lineLevMax],
    res: nt("snapEntryResult"), wait: nt("snapWait"), say: nt("ordSay"), peg: pegOrder ? [pegOrder.side, pegOrder.action] : null,
    edit: e ? { k: e.k || null, tp: __num(e.tp), sl: __num(e.sl), busy: !!e.busy, cfm: !!e.cfm, err: e.err || "", hint: e.hint || "" } : null,
    tags: __vis(am) ? [...am.querySelectorAll(".lt-tag:not(.en)")].filter((t) => t.style.display !== "none" && t.style.top)   // 겹침 정리 뒤 자리(화면 y = 상자 기준 + 상자 위) · 글
      .map((t) => [t.dataset.k, t.dataset.i != null ? Number(t.dataset.i) : null, parseFloat(t.style.top) + am.parentElement.getBoundingClientRect().top, t.textContent]) : null,
    dtag: __vis(dr) ? dr.querySelector(".lt-tag").textContent : null,
    note: __vis(am) ? am.querySelector(".lt-am-note").textContent : null,
    draft: d ? { leg: d.leg, level: d.level, busy: !!d.busy, err: d.err || "", cfm: !!d.cfm, note: __vis(dr) ? dr.querySelector(".lt-am-note").textContent : null } : null,
    pop: el("entryPop") ? el("entryPop").dataset.pk : null, arm: epLnArm.k, epBusy: epLnBusy };
}
window.__do = async (s) => {
  const [a, b, c, d] = s;
  const lt = el("lineTool");
  if (a === "wait") await __adv(b);
  else if (a === "toggle") { const n = __q(`#fpLineBtn [data-lines="${b}"]`); __C(n); }
  else if (a === "down" || a === "tdown") {
    const [w, k] = b.split(":");
    const n = w === "lt" ? lt && lt.querySelector(`.lt-tag.${k}`) : w === "am" ? __q(k.includes(".") ? `#lineArmed .lt-legs .lt-tag.${k.split(".")[0]}[data-i="${k.split(".")[1]}"]` : `#lineArmed .lt-tag.${k}:not(.lt-leg)`) : __q("#lineDraft .lt-tag");
    if (!__dis(n)) { __P(n, "pointerdown", c, a === "tdown" ? { pointerType: "touch" } : null); __drag = n.closest(".lt"); } else __drag = null;
  }
  else if (a === "kgo") { const n = lt && lt.querySelector(".lt-go"); if (__vis(n) && !n.disabled) __C(n, 0); }   // 키보드 Enter·Space = click detail 0
  else if (a === "tgo") { const n = lt && lt.querySelector(".lt-go"); if (__vis(n) && !n.disabled) { const t = { pointerType: "touch" }; __P(n, "pointerdown", 0, t); __P(n, "pointerup", 0, t); __C(n); } }
  else if (a === "kclose") { const n = __q(`#entryPop button[data-pct="${b}"]`); if (n) __C(n, 0); }
  else if (a === "tclose") { const n = __q(`#entryPop button[data-pct="${b}"]`); if (n) { __P(n, "pointerdown", 0, { pointerType: "touch" }); __C(n); } }
  else if (a === "badge") { const s = el("candleSvgSnapshot"), x = d == null ? 1430 : d, o = { bubbles: true, cancelable: true, clientX: x, clientY: b };   // 차트 svg 오른쪽 가격 배지 칸(d = x · 없으면 1430) · c = 누름~뗌 사이 움직인 px
    s.dispatchEvent(new PointerEvent("pointerdown", { ...o, pointerId: 1, pointerType: "mouse", isPrimary: true, button: 0, buttons: 1 })); s.dispatchEvent(new MouseEvent("click", { ...o, clientX: x + (c || 0), detail: 1 })); }
  else if (a === "geo") { chartGeo = { ymax: b.ymax, ymin: b.ymin, mt: b.mt, pb: b.pb, ml: b.ml, cw: b.cw }; el("candleSvgSnapshot").getScreenCTM = () => ({ a: 1, b: 0, c: 0, d: 1, e: b.e, f: b.f }); }   // 끝에서 끝: 틱 보기 주문 칸 자리(ordFrame)
  else if (a === "radar") latestRiskRadar = b;
  else if (a === "all") window.__LQ.all = b;
  else if (a === "move") { if (__drag) __P(__drag, "pointermove", b); }
  else if (a === "up") { if (__drag) __P(__drag, "pointerup", __drag._lastY || 0); __drag = null; }
  else if (a === "go") { const n = lt && lt.querySelector(".lt-go"); if (__vis(n) && !n.disabled) { __P(n, "pointerdown", 0); __P(n, "pointerup", 0); __C(n); } }
  else if (a === "x") { const n = lt && lt.querySelector(".lt-x"); if (!__dis(n)) __C(n); }
  else if (a === "tx") { const n = lt && lt.querySelector(".lt-tag.en .lt-tx"); if (__vis(n)) __C(n); }
  else if (a === "rr") { const n = lt && lt.querySelector(`[data-rr="${b}"]`); if (!__dis(n)) __C(n); }
  else if (a === "pct" || a === "lev") { const n = lt && lt.querySelector(a === "pct" ? ".lt-mg-r" : ".lt-lv-r"); if (!__dis(n)) { n.value = String(b); n.dispatchEvent(new Event("input", { bubbles: true })); } }
  else if (a === "levauto") { const n = lt && lt.querySelector(".lt-lv-auto"); if (!__dis(n)) __C(n); }
  else if (a === "taker") { const n = lt && lt.querySelector(b === "peg" ? '.lt-tkr[data-a="peg"]' : ".lt-tkr:not([data-a])"); if (__vis(n)) __C(n); }
  else if (a === "parked" || a === "parkedx") { const n = __q(`#lineParked${b} ${a === "parked" ? ".lt-tag" : ".lt-tx"}`); if (__vis(n)) __C(n); }
  else if (a === "stat_x") __C(__q("#ordStat .ord-x"));
  else if (a === "ecancel") { const n = __q("#snapEntryResult [data-entry-cancel]"); if (!__dis(n)) __C(n); }
  else if (a === "pegx") { const n = el("pegTag"); if (__vis(n)) __C(n); }
  else if (a === "cf") { const n = [...document.querySelectorAll(".lt-cfm")].find(__vis); const x = n && n.querySelector(`[data-cf="${b}"]`); if (x) __C(x); }
  else if (a === "act") { const k = c, sel = b === "add" ? `[data-ln="${k}"][data-act="add"]` : d != null ? `[data-leg="rm"][data-kind="${k}"][data-i="${d}"]` : `[data-ln="${k}"][data-act="off"]`;
    const n = __q(`#lineArmed .lt-acts-box ${sel}`); if (!__dis(n)) __C(n); }
  else if (a === "pm") { const n = __q("#fpLineBtn [data-pm]"); if (__vis(n)) __C(n); }
  else if (a === "close") { const n = __q(`#entryPop button[data-pct="${b}"]`); if (n) __P(n, "pointerdown", 0); }
  else if (a === "ep") { const n = __q(`#entryPop button[data-ln="${b}"][data-act="${c}"]`); if (n && !n.disabled) __C(n); }
  else if (a === "epleg") { const n = __q(`#entryPop button[data-leg="${b}"][data-kind="${c}"][data-i="${d}"]`); if (n && !n.disabled) __C(n); }
  else if (a === "esc") document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  else if (a === "price") latestLivePriceByAsset[activeSnapshotAsset] = b;
  else if (a === "acct") renderBinanceAccount(b);
  else if (a === "asset") { activeSnapshotAsset = b; manualWaitPoll(); }
  else throw new Error("모르는 걸음 " + a);
  await __settle(); __render(); await __settle();
  const r = __log.splice(0);
  return { reqs: r, snap: __snap() };
};
"""


def scene(page, sc):
    setup(page, sc)
    return [step(page, s) for s in sc["steps"]]


def step(page, s):
    """한 걸음 → {reqs, snap} (끝에서 끝 ord_e2e.py 는 rtui 걸음마다 한 번씩 -- 정답지가 그 걸음에 보낸 요청을 rtui 가 다 보낼 때까지 기다린다)"""
    return page.evaluate("(s) => __do(s)", s)


def setup(page, sc):
    page.goto("http://ord.invalid/")
    page.evaluate("""(st) => { localStorage.clear(); for (const [k, v] of Object.entries(st)) localStorage.setItem(k, v); }""", sc["store"])
    g = sc.get("geo") or SCN["geo"]
    page.set_content(f'<!doctype html><html><body><div id="fpCard"><div class="chart-container candle-container"><svg id="candleSvgSnapshot" viewBox="0 0 1200 400"></svg>{STAT}</div></div></body></html>')
    page.add_script_tag(content=PRE.replace("__NOW", str(SCN["now"])) + CODE + POST)
    page.evaluate("""([sc, g]) => { __resp = JSON.parse(JSON.stringify(sc.resp)); __acct0 = sc.acct; latestBinanceAccount = JSON.parse(JSON.stringify(sc.acct)); latestLivePriceByAsset.eth = sc.price;
      chartGeo = { ymax: g.ymax, ymin: g.ymin, mt: g.mt, pb: g.pb, ml: g.ml, cw: g.cw }; el("candleSvgSnapshot").getScreenCTM = () => ({ a: 1, b: 0, c: 0, d: 1, e: g.e, f: g.f }); __render(); }""", [sc, g])


def page(scn, browser, srv=None):
    """정답지 페이지(가짜 출처 · 바깥 abort) → (page, 페이지 오류 목록) · srv(방법, 주소) → {s, b} 면 응답 표 대신(끝에서 끝 ord_e2e.py 와 같은 가짜 서버 함수)"""
    global SCN
    SCN = scn
    pg = browser.new_page()
    if srv: pg.expose_function("__srv", srv)
    pg.route("**/*", lambda r: r.fulfill(status=200, content_type="text/html", body="<!doctype html><title>ord</title>") if r.request.url.startswith("http://ord.invalid/") else r.abort())
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    return pg, errs


def run(scn, browser, srv=None):
    """scn = {"geo", "now", "scenes"} → {"scenes": [{name, rec}]}"""
    pg, errs = page(scn, browser, srv)
    out = {"scenes": [{"name": sc["name"], "rec": scene(pg, sc)} for sc in scn["scenes"]]}
    pg.close()
    if errs: raise SystemExit("페이지 오류: " + "; ".join(errs[:5]))
    return out


if __name__ == "__main__":
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--host-resolver-rules=MAP * ~NOTFOUND"])
        out = run(SCN, b)
        b.close()
    o = pathlib.Path(os.environ.get("OUT") or W / "rtui/compare/fixture/ord_js.json")
    o.write_text(json.dumps(out, ensure_ascii=False, indent=0))
    n = sum(len(r["reqs"]) for s in out["scenes"] for r in s["rec"])
    print(o, "걸음", sum(len(s["rec"]) for s in out["scenes"]), "요청", n)
