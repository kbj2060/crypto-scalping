// 주문 무관 입력 정답지(inp.rs): 지금 화면의 실제 함수·처리기(app.js)를 가짜 전역·가짜 DOM·가짜 fetch·가짜 navigator 에서 그대로 돌려 «입력 → 상태 변화 · 보낸 요청(주소·본문) · 저장값»을 적는다
//   → fixture/inp_js.json(입력 차례 + 결과). 지표 팝업(mcLine 시작·fpIndSet·change 처리기·lineSw 칩 HTML) · 코인 탭(assetPins·assetPinToggle·renderSnapshotAssetTabs·renderAssetPop·setupAssetPop·setActiveSnapshotAsset) ·
//   테마(applyTheme·setupThemeToggle) · 알림 센터(setupNotifyPage·refreshNotifyPage·renderNotifyMain·openNotifyCenter·renderNotifyCenter) · 계좌 메모·오답노트(acctNotesLoad … acctWrongAdd · 처리기).
// 서버·브라우저 답은 전부 지어낸 값(fetch 는 이 파일 안 표에서 답한다 -- 바깥 접속 없음). 실행: node rtui/compare/inp_js.mjs · APP_JS=<사본> OUT=<json> 로 변이 시험
import fs from "node:fs";
process.env.TZ = "Asia/Seoul";   // 보는 사람 시계(판정일 D-n · 최근 알림 시각) -- rtui 시험은 getTimezoneOffset −540
const here = new URL(".", import.meta.url).pathname;
const src = fs.readFileSync(process.env.APP_JS || here + "../../dashboard/live/app.js", "utf8");
const html = fs.readFileSync(here + "../../dashboard/live/index.html", "utf8");
const fn = (name) => { const i = src.search(new RegExp(`\\n(async )?function ${name}\\(`)); if (i < 0) throw name; return src.slice(i, src.indexOf("\n}\n", i) + 3); };
const line = (head) => { const i = src.indexOf("\n" + head); if (i < 0) throw head; return src.slice(i, src.indexOf("\n", i + 1)); };
const cut = (a, b) => { const i = src.indexOf(a), j = src.indexOf(b, i + a.length); if (i < 0 || j < 0) throw a; return src.slice(i, j); };
const NOW = 1795156790000;   // 2026-11-20 00:39:50 UTC
const tick = () => new Promise((r) => setTimeout(r, 0));
const settle = async () => { for (let k = 0; k < 30; k++) await tick(); };
// 모르는 이름 = 무엇이든 받는 빈 함수(부르면 자기 · 속성도 자기 · then 은 영영 안 부른다)
const stub = new Proxy(function () {}, { get: (t, k) => (k === Symbol.toPrimitive ? () => "" : stub), apply: () => stub, construct: () => stub });
const run = (env, code) => {
  const px = new Proxy(env, { has: (t, k) => k !== Symbol.unscopables, get: (t, k) => (k === Symbol.unscopables ? undefined : k in t ? t[k] : k in globalThis ? globalThis[k] : stub), set: (t, k, v) => { t[k] = v; return true; } });
  return new Function("px", `with (px) { ${code} }`)(px);
};
const mkStore = (init) => { const m = new Map(Object.entries(init || {}).filter(([, v]) => v != null)), log = []; return { log, getItem: (k) => (m.has(k) ? m.get(k) : null), setItem: (k, v) => { m.set(k, String(v)); log.push([k, String(v)]); } }; };
const evt = () => { const L = {}; return { L, addEventListener(t, f) { (L[t] = L[t] || []).push(f); }, fire(t, e) { for (const f of L[t] || []) f(e); } }; };
class D0 extends Date { constructor(...a) { super(...(a.length ? a : [NOW])); } static now() { return NOW; } }
const out = { now: NOW, ind: [], coin: [], theme: [], push: [], note: [] };

// ── 지표 팝업 ──
{
  const code = [cut("const mcLine = {", "\n// 2026-09-30 사용자 «세션은"), cut("\nconst LINE_DEF = ", "\nconst LS_DASH"), line("const LS_DASH = "), line("const LS_COL = "), fn("lineSt"), line("let lineCfg = "), fn("lineCfgHtml"),
    "function __sw() {", cut("  const swChip = ", "  // 2026-10-28 펜 메모 «지표 아이콘"), line("  const indOn = "), "  return { lineSw, indOn }; }",
    cut("let fpIndOpen = false;", "// 설정 버튼"), cut('["mcBody", "fpLineSwitch"].forEach((id) => el(id)?.addEventListener("change"', "\n\n\n")].join("\n");
  // 갈래: 저장 없음 · 옛 저장(sw30mOn 없음 → 30m 스윙 켬) · 새 저장 · 옛 VWAP 줄 설정(vwW → st.vwap) · 깨진 글
  const stores = [null, '{"vwap":false,"sw30m":false,"ob":false}', '{"sw30m":false,"sw30mOn":1,"fvg":true,"srl":false}', '{"vwW":3,"vwD":"dash","vwC":"warn","st":{"poc":{"w":"2"}}}', "{깨짐"];
  const steps = [["btn"], ["chip", "fvg"], ["chip", "vwap"], ["chip", "vsess"], ["chip", "vwap"], ["chip", "vsess"], ["out"], ["btn"], ["chip", "ema5"], ["esc"], ["btn"], ["btn"], ["chip", "poc"], ["chip", "rdiv"], ["out"]];
  for (const st of stores) {
    const ls = mkStore({ mcLine: st }), fs_ = evt(), doc = evt();
    const pop = { hidden: true }, btn = { attrs: {}, setAttribute(k, v) { this.attrs[k] = v; }, closest: (s) => (s === ".fp-ind-btn" ? btn : s === "#fpLineSwitch" ? fs_ : null), focus() {} };
    Object.assign(fs_, { querySelector: (s) => (s === ".fp-ind-pop" ? pop : s === ".fp-ind-btn" ? btn : null), contains: () => false });
    const env = { localStorage: ls, document: { ...doc, activeElement: null }, el: (id) => (id === "fpLineSwitch" ? fs_ : id === "mcBody" ? { ...evt(), _mcHtml: 1 } : null), scheduleSnapshotChartRender() {}, __out: null };
    run(env, code + "\n__out = { mcLine, sw: __sw, open: () => fpIndOpen };");
    const o = env.__out, rec = [];
    const chips = () => {
      const { lineSw, indOn } = o.sw();
      const cs = [...lineSw.matchAll(/<label class="mc-chip( sub)?"(?: title="[^"]*")?(?: style="--sw: ([^"]*)")?>\s*<input type="checkbox" class="chip-input" data-line="(\w+)"( checked)?( disabled)?>(?:<i class="mc-sw-key( dash)?"[^>]*><\/i>)?([^<]*)<\/label>/g)].map((m) => [m[3], m[7], !!m[4], !!m[5], !!m[1], m[2] || null, !!m[6]]);
      return { cs, indOn };
    };
    for (const s of steps) {
      if (s[0] === "btn") fs_.fire("click", { target: btn });
      if (s[0] === "out") doc.fire("pointerdown", { target: { closest: () => null } });
      if (s[0] === "esc") doc.fire("keydown", { key: "Escape" });
      if (s[0] === "chip") { const c = chips().cs.find((q) => q[0] === s[1]); if (!c[3]) fs_.fire("change", { target: { dataset: { line: s[1] }, checked: !c[2] } }); }   // 막힌(disabled) 칩은 change 가 안 난다
      const { cs, indOn } = chips();
      rec.push({ open: o.open(), popHidden: pop.hidden, expanded: btn.attrs["aria-expanded"] ?? null, line: JSON.parse(JSON.stringify(o.mcLine)), indOn, chips: cs, stored: ls.log.map((q) => q.slice()) });
      ls.log.length = 0;
    }
    out.ind.push({ store: st, steps, rec });
  }
}

// ── 코인 탭 ──
{
  const code = [line("const SNAPSHOT_ASSET_KEYS = "), line("let activeSnapshotAsset = "), line("let enabledAssets = "), line("const STOCK_ASSETS = "), fn("assetPins"), fn("assetPinToggle"), fn("assetPopClose"), fn("renderAssetPop"),
    fn("setupAssetPop"), fn("renderSnapshotAssetTabs"), fn("setActiveSnapshotAsset"), fn("escapeHtml")].join("\n");
  const tabs = [...html.slice(html.indexOf('<div id="snapshotAssetTabs"'), html.indexOf("</div>", html.indexOf('<div id="snapshotAssetTabs"'))).matchAll(/data-asset="(\w+)">(\w+)</g)].map((m) => [m[1], m[2]]);
  if (!html.includes('data-asset="hype"')) throw "hype";
  const stores = [null, '["btc","eth"]', '["mu","soxl","xrp"]', "[]", "{깨짐"];
  const steps = [["more"], ["pin", "btc"], ["pin", "eth"], ["pick", "soxl"], ["tab", "soxl"], ["more"], ["pin", "soxl"], ["out"], ["tab", "xrp"], ["more"], ["esc"], ["more"], ["more"], ["more"], ["pick", "btc"], ["tab", "btc"], ["more"], ["pin", "mu"], ["pick", "eth"]];
  for (const st of stores) {
    const ls = mkStore({ snapPins: st }), doc = evt();
    const mkBtn = ([a, t]) => { const cls = new Set(); return { dataset: { asset: a }, textContent: t, hidden: a === "hype", classList: { toggle(k, on) { if (on) cls.add(k); else cls.delete(k); }, contains: (k) => cls.has(k) }, cls }; };
    const btns = tabs.map(mkBtn);
    const node = (id) => ({ id, ...evt(), hidden: id === "assetPop", style: { setProperty(k, v) { this[k] = v; } }, attrs: {}, setAttribute(k, v) { this.attrs[k] = v; }, getAttribute(k) { return this.attrs[k]; },
      contains: () => false, focus() {}, getBoundingClientRect: () => ({ bottom: 40, left: 1500 }), textContent: "", innerHTML: "", value: "", querySelector: () => null });
    const E = Object.fromEntries(["assetMore", "assetPop", "assetSearch", "assetPopBody", "fpCoinBtn", "snapshotAssetTabs", "assetMoreN", "assetCur", "fpCoinSym", "fpCoinBtnSym"].map((id) => [id, node(id)]));
    const env = { localStorage: ls, el: (id) => E[id] || null, innerWidth: 1920, matchMedia: () => ({ matches: true }), isMobileChartMode: () => false,
      document: { ...doc, body: { appendChild() {}, classList: { toggle() {} }, dataset: {} }, querySelectorAll: (s) => (s === "#snapshotAssetTabs .asset-tab" ? btns : []), documentElement: { classList: { contains: () => false } } }, __o: null };
    run(env, code + "\nsetupAssetPop(); renderSnapshotAssetTabs();\n__o = { act: () => activeSnapshotAsset, set: setActiveSnapshotAsset, pins: () => [...assetPins()] };");
    const o = env.__o, rec = [];
    const popItems = () => {
      const b = E.assetPopBody.innerHTML, gs = [];
      for (const m of b.matchAll(/<div class="asset-grp">([^<]*)<\/div><div class="asset-grid">(.*?)<\/div><\/div>(?=<div class="asset-grp">|$)/g))
        gs.push([m[1], [...m[2].matchAll(/<div class="asset-cell( on)?"><button type="button" class="ac-pick" data-pick="(\w+)">(\w+)<\/button><button type="button" class="ac-pin( on)?" data-pin="\w+"/g)].map((q) => [q[2], !!q[1], !!q[4]])]);
      return gs;
    };
    for (const s of steps) {
      if (s[0] === "more") E.assetMore.fire("click", {});
      if (s[0] === "out") doc.fire("pointerdown", { target: {} });
      if (s[0] === "esc") doc.fire("keydown", { key: "Escape" });
      if (s[0] === "pin" || s[0] === "pick") {
        if (!E.assetPop.hidden && E.assetPopBody.innerHTML.includes(`data-${s[0]}="${s[1]}"`)) E.assetPop.fire("click", { target: { closest: (q) => (q === `[data-${s[0]}]` ? { dataset: { [s[0]]: s[1] } } : null) } });
      }
      if (s[0] === "tab") { const b = btns.find((q) => q.dataset.asset === s[1]); if (!b.hidden && !b.cls.has("off-chip")) o.set(s[1]); }   // 보이는 칩만 누를 수 있다
      await settle();
      const vis = btns.filter((b) => !b.hidden && !b.cls.has("off-chip"));
      rec.push({ active: o.act(), pins: o.pins(), popHidden: E.assetPop.hidden,
        chips: vis.map((b) => b.dataset.asset), i: E.snapshotAssetTabs.style["--i"], n: E.snapshotAssetTabs.style["--seg-n"], moreN: E.assetMoreN.textContent, pop: E.assetPop.hidden ? null : popItems(), stored: ls.log.map((q) => q.slice()) });
      ls.log.length = 0;
    }
    out.coin.push({ store: st, steps, rec });
  }
}

// ── 테마 ──
{
  const code = [line("const THEME_KEY = "), fn("currentTheme"), fn("applyTheme"), fn("setupThemeToggle")].join("\n");
  for (const st of [null, "light", "dark"]) {
    const ls = mkStore({ dashTheme: st }), btn = { ...evt(), dataset: {}, attrs: {}, setAttribute(k, v) { this.attrs[k] = v; } }, lab = { textContent: "" };
    const root = { attrs: {}, getAttribute(k) { return this.attrs[k] ?? null; }, setAttribute(k, v) { this.attrs[k] = v; }, removeAttribute(k) { delete this.attrs[k]; } };
    if (st === "light") root.attrs["data-theme"] = "light";   // index.html 인라인 스크립트가 첫 페인트 전에 입힌다
    const env = { localStorage: ls, document: { documentElement: root, getElementById: (id) => (id === "themeToggle" ? btn : id === "themeToggleLabel" ? lab : null), querySelector: () => null }, renderSnapshotChart() {}, latestMainState: null };
    run(env, code + "\nsetupThemeToggle();");
    const rec = [];
    for (let k = 0; k < 3; k++) {
      if (k) btn.fire("click", {});
      rec.push({ light: root.attrs["data-theme"] === "light", label: lab.textContent, pressed: btn.attrs["aria-pressed"], stored: ls.log.map((q) => q.slice()) });
      ls.log.length = 0;
    }
    out.theme.push({ store: st, rec });
  }
}

// ── 알림 센터 · 푸시 ──
{
  const code = [line("const NOTIFY_CENTER_POLL_MS = "), line("const NC_SEEN_KEY = "), line("let notifyCenterData = "), line("let notifyCenterLastFetchAt = "), fn("escapeHtml"),
    line("const PUSH_SW_URL = "), line("const notifyState = "), fn("urlBase64ToUint8Array"), fn("pushSupported"), fn("notifyCheckRow"), fn("renderNotifyChecks"), fn("renderNotifyMain"), fn("renderNotifyDevices"),
    fn("setNotifyTestResult"), fn("refreshNotifyPage"), fn("setupNotifyPage"), fn("ncDaysUntil"), fn("ncSeenAt"), fn("renderNotifyCenter"), fn("refreshNotifyCenter"), fn("openNotifyCenter"),
    cut('el("notifyCenterBtn")?.addEventListener("click", openNotifyCenter);', "\n\n")].join("\n");
  const KEY = "BEl62iUYgUivxIkv69yViEuiBIa-Ib9-SkvMeAtA3LFgDzkrxZJjSgSnfckjBJuBkr3qBUYIHBQFLXYp5Nksh8U";
  const nc = { verdicts: [{ date: "2026-11-20", title: "고래 맞대결", kind: "전진", what: "30일 전진 판정", how: "python -I x.py", doc: "docs/a.md" }, { date: "2026-11-21", title: "레벨 5분", kind: "사전등록", what: "w" },
    { date: "2026-12-17", title: "S/R", kind: "전진", what: "w2", done: "통과 후보" }, { date: "2027-01-08", title: "옵션", kind: "판정", what: "w3" }, { date: "2026-11-25", title: "무렵", kind: "건수", what: "w4", approx: true },
    { date: "2026-11-10", title: "지남", kind: "판정", what: "w5" }, { date: "2026-11-27", title: "D-7 경계", kind: "판정", what: "w6" }, { date: "2026-11-28", title: "D-8 경계", kind: "판정", what: "w7" }], kinds: [{ name: "포지션 위험", when: "보유 중 · 소리" }, { name: "판정일", when: "무음" }],
    recent: [{ ts: "2026-11-19T22:10:00Z", tier: "t1", title: "청산 급증", body: "ETH 롱\n둘째 줄" }, { ts: "2026-11-18T03:00:00Z", title: "판정", body: "x" }] };
  const EP = "https://push.invalid/send/ep-ABCDEFGH123456789", EP2 = "https://push.invalid/send/ep-NEW000111222333";
  // 갈래: (지원 · 권한 · 처음 구독 · 서버 기기 · 설정 · 권한 요청 답 · 누를 차례)
  const cases = [
    { name: "켜기", sup: true, perm: "default", sub: null, devs: [], cfg: { enabled: true, vapid_public_key: KEY }, ask: "granted", steps: ["open", "toggle", "test"] },
    { name: "끄기", sup: true, perm: "granted", sub: EP, devs: [{ id: "d1", endpoint_tail: EP.slice(-12), label: "Chrome Windows", subscribed_utc: "2026-11-01T00:00:00Z" }], cfg: { enabled: true, vapid_public_key: KEY }, steps: ["open", "toggle", "toggle"] },
    { name: "다시 등록", sup: true, perm: "granted", sub: EP, devs: [], cfg: { enabled: true, vapid_public_key: KEY }, steps: ["open", "test", "local"] },
    { name: "권한 거절", sup: true, perm: "default", sub: null, devs: [], cfg: { enabled: true, vapid_public_key: KEY }, ask: "denied", steps: ["open", "toggle"] },
    { name: "차단됨", sup: true, perm: "denied", sub: null, devs: [], cfg: { enabled: true, vapid_public_key: KEY }, steps: ["open"] },
    { name: "서버 키 없음", sup: true, perm: "default", sub: null, devs: [], cfg: { enabled: false }, steps: ["open"] },
    { name: "보낼 대상 없음", sup: true, perm: "granted", sub: EP, devs: [{ id: "d1", endpoint_tail: EP.slice(-12) }], cfg: { enabled: true, vapid_public_key: KEY }, sent: 0, steps: ["test"] },
    { name: "지원 안 됨", sup: false, perm: "default", sub: null, devs: [], cfg: { enabled: true }, steps: ["open"] },
    { name: "센터 실패", sup: true, perm: "granted", sub: EP, devs: [{ id: "d1", endpoint_tail: EP.slice(-12) }], cfg: { enabled: true, vapid_public_key: KEY }, ncFail: true, steps: ["open"] },
  ];
  for (const c of cases) {
    const log = [], ls = mkStore({ ncSeenAt: String(Date.parse("2026-11-19T00:00:00Z")) });
    let devs = c.devs.slice(), sub = null, reg = null, perm = c.perm;
    const mkSub = (ep) => ({ endpoint: ep, toJSON: () => ({ endpoint: ep, keys: { p256dh: "P", auth: "A" } }), unsubscribe: async () => { sub = null; return true; } });
    if (c.sub) sub = mkSub(c.sub);
    const R = (b, s = 200) => ({ ok: s < 300, status: s, json: async () => JSON.parse(b), text: async () => b });
    const fetch = async (url, o = {}) => {
      log.push([o.method || "GET", url, o.body == null ? null : JSON.parse(o.body)]);
      if (url === "/api/push/config") return R(JSON.stringify(c.cfg));
      if (url === "/api/push/devices") return R(JSON.stringify({ devices: devs }));
      if (url === "/api/push/subscribe") { const s = JSON.parse(o.body).subscription; devs.push({ id: "d" + (devs.length + 2), endpoint_tail: s.endpoint.slice(-12) }); return R('{"ok":true}'); }
      if (url === "/api/push/unsubscribe") { const s = JSON.parse(o.body).subscription; devs = devs.filter((d) => d.endpoint_tail !== s.endpoint.slice(-12)); return R('{"ok":true}'); }
      if (url === "/api/push/test") return R(JSON.stringify({ sent: c.sent ?? devs.length, pruned: 0, failed: 0 }));
      if (url === "/api/notify-center") return c.ncFail ? R("x", 500) : R(JSON.stringify(nc));
      throw new Error("모르는 주소 " + url);
    };
    const pm = { getSubscription: async () => sub, subscribe: async (o) => { if (!(o.applicationServerKey instanceof Uint8Array) || o.applicationServerKey.length !== 65) throw new Error("key"); sub = mkSub(EP2); return sub; } };
    const navigator = { userAgent: "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/140.0.0.0 Safari/537.36 가짜",
      serviceWorker: c.sup ? { register: async () => { reg = { active: {}, pushManager: pm, showNotification: async () => {} }; return reg; }, ready: Promise.resolve(), getRegistration: async () => reg } : undefined };
    const Notification = { get permission() { return perm; }, requestPermission: async () => { perm = c.ask; return perm; } };
    const nodes = {}, el = (id) => (nodes[id] = nodes[id] || { id, ...evt(), dataset: {}, classList: { toggle() {} }, attrs: {}, setAttribute(k, v) { this.attrs[k] = v; }, getAttribute(k) { return this.attrs[k]; }, querySelectorAll: () => [], textContent: "", innerHTML: "", hidden: id === "notifyCenterDot", disabled: false, className: "", showModal() { this.open = true; }, open: false });
    const env = { fetch, navigator, Notification, localStorage: ls, el, Date: D0, window: { PushManager: c.sup ? function () {} : undefined, isSecureContext: true }, location: { protocol: "http:" }, atob: (s) => Buffer.from(s, "base64").toString("binary"), console: { warn() {}, error() {} }, fmtMacroCalendarTime: (s) => s };
    run(env, code + "\nsetupNotifyPage();");
    await settle();
    const snap = () => ({ title: el("notifyStateTitle").textContent, tone: el("notifyStateTitle").dataset.tone ?? null, detail: el("notifyStateDetail").textContent, label: el("notifyToggleBtn").textContent, dis: el("notifyToggleBtn").disabled,
      local: el("notifyLocalTestBtn").disabled, server: el("notifyServerTestBtn").disabled, result: el("notifyTestResult").textContent, rtone: (el("notifyTestResult").className || "").replace("notify-test-result", "").trim(),
      dot: !el("notifyCenterDot").hidden, verdicts: [...el("ncVerdicts").innerHTML.matchAll(/<li class="nc-v ([a-z]*)">\s*<div class="nc-v-when"><b>([^<]*)<\/b>(?:<span>(\d+년)<\/span>)?<span>([^<]*)<\/span>/g)].map((m) => [m[2], m[4], m[3] || "", m[1]]),
      log: log.splice(0), stored: ls.log.splice(0).filter((q) => q[0] === "ncSeenAt").map((q) => [q[0], "<now>"]) });
    const rec = [snap()];
    for (const s of c.steps) {
      if (s === "open") el("notifyCenterBtn").fire("click", {});
      if (s === "toggle") { if (!el("notifyToggleBtn").disabled) el("notifyToggleBtn").fire("click", {}); }
      if (s === "test") { if (!el("notifyServerTestBtn").disabled) el("notifyServerTestBtn").fire("click", {}); }
      if (s === "local") { if (!el("notifyLocalTestBtn").disabled) el("notifyLocalTestBtn").fire("click", {}); }
      await settle();
      rec.push(snap());
    }
    out.push.push({ ...c, nc, ep2: EP2, ua: navigator.userAgent, rec });
  }
}

// ── 계좌 메모 · 오답노트 ──
{
  const code = [line("const ACCT_DAY = "), line("let acctSelDay = "), line("let acctNotes = "), line("const acctDraft = "), line("const acctKey = "), line("const acctHm = "), line("const acctMd = "), fn("escapeHtml"),
    cut("// 2026-11-04 펜 메모 «날을 누르면 상세 거래내역과 메모장", "// 2026-11-06 계좌 카드 아래 탭 한 칸"),
    'document.addEventListener("click", (e) => { if (e.target.closest("#acctNoteSave")) acctNoteSave(); });',
    cut('document.addEventListener("click", async (e) => {\n  const t = e.target.closest("#acctCard [data-at]")', "\n\n").replace(/const t = e\.target\.closest\("#acctCard \[data-at\]"\)/, "const t = null")].join("\n");
  const cases = [
    { name: "처음 → 쓰고 저장 → 비우고 저장", sel: null, notes: { "2026-11-19": { text: "어제 메모", at: NOW - 86400e3 } }, rows: [{ id: 1, date: "2026-11-18", text: "가짜 돌파 추격", tag: "가짜 돌파" }],
      steps: [["sync", "2026-11-20"], ["type", "오늘 복기 — 지어낸 글"], ["save"], ["sync", "2026-11-19"], ["sync", "2026-11-20"], ["type", "  "], ["save"], ["win", "  손절 늦음 "], ["wtag", "원칙 위반"], ["wadd"], ["wdel", 1], ["win", ""], ["wadd"]] },
    { name: "저장 실패 → 다시", sel: "2026-11-15", notes: {}, rows: [], saveFail: 1, wrongFail: 1,
      steps: [["sync", "2026-11-15"], ["type", "실패할 글"], ["save"], ["type", "실패할 글!"], ["save"], ["sync", "2026-11-16"], ["type", "다른 날 초안"], ["sync", "2026-11-15"], ["win", "사이징 과다"], ["wadd"], ["wadd"], ["enter"]] },
    { name: "못 받음", sel: null, notesFail: true, rows: [], steps: [["sync", "2026-11-20"], ["type", "x"], ["save"], ["win", "y"], ["wadd"]] },
  ];
  for (const c of cases) {
    const log = [];
    let saveFail = c.saveFail || 0, wrongFail = c.wrongFail || 0, rows = c.rows.slice(), nid = 10;
    const R = (b, s = 200) => ({ ok: s < 300, status: s, json: async () => JSON.parse(b), text: async () => b });
    const fetch = async (url, o = {}) => {
      log.push([o.method || "GET", url, o.body == null ? null : JSON.parse(o.body)]);
      if (url === "/api/acct-notes" && !o.method) return c.notesFail ? R("x", 503) : R(JSON.stringify({ notes: c.notes }));
      if (url === "/api/acct-notes") { if (saveFail-- > 0) return R('{"ok":false}', 500); return R(JSON.stringify({ ok: true, at: NOW + 5000 })); }
      if (url === "/api/acct-wrong" && !o.method) return R(JSON.stringify({ rows }));
      if (url === "/api/acct-wrong") {
        if (wrongFail-- > 0) return R('{"ok":false}', 500);
        const b = JSON.parse(o.body);
        if (b.del != null) { rows = rows.filter((r) => r.id !== b.del); return R('{"ok":true}'); }
        const r = { id: nid++, date: b.date, text: b.text, tag: b.tag }; rows.push(r); return R(JSON.stringify(r));
      }
      throw new Error(url);
    };
    const doc = evt(), nodes = {}, el = (id) => (nodes[id] = nodes[id] || { id, dataset: {}, value: "", textContent: "", innerHTML: "", className: "", disabled: false, focus() {} });
    const env = { fetch, el, document: doc, Date: D0, renderSnapshotAccount() {}, __o: null };
    run(env, code + `\nacctSelDay = ${JSON.stringify(c.sel)};\n__o = { sync: acctNoteSync };\nacctNotesLoad();`);
    await settle();
    const ta = el("acctNoteTa");
    const snap = () => ({ day: ta.dataset.day ?? null, text: ta.value, st: el("acctNoteSt").textContent, warn: el("acctNoteSt").className.includes("warn"), taOff: ta.disabled, saveOff: el("acctNoteSave").disabled,
      wrong: [...el("acctWrongList").innerHTML.matchAll(/<li><time>([^<]*)<\/time><span class="wt">([^<]*)<\/span>(?:<span class="wg">([^<]*)<\/span>|<span><\/span>)<button type="button" class="wx" data-wrong-del="(\d+)"/g)].map((m) => [m[1], m[2], m[3] || "", +m[4]]),
      wn: el("acctWrongN").textContent, wst: el("acctWrongSt").textContent, win: el("acctWrongIn").value, log: log.splice(0) });
    const rec = [snap()];
    for (const s of c.steps) {
      if (s[0] === "sync") env.__o.sync(s[1], "lab");
      if (s[0] === "type") { ta.value = s[1]; doc.fire("input", { target: ta }); }
      if (s[0] === "save") doc.fire("click", { target: { closest: (q) => (q === "#acctNoteSave" ? {} : null) } });
      if (s[0] === "win") el("acctWrongIn").value = s[1];
      if (s[0] === "wtag") el("acctWrongTag").value = s[1];
      if (s[0] === "wadd") doc.fire("click", { target: { closest: (q) => (q === "#acctWrongAdd" ? {} : null) } });
      if (s[0] === "enter") doc.fire("keydown", { target: el("acctWrongIn"), key: "Enter", isComposing: false, preventDefault() {} });
      if (s[0] === "wdel") doc.fire("click", { target: { closest: (q) => (q === "[data-wrong-del]" ? { dataset: { wrongDel: String(s[1]) } } : null) } });
      await settle();
      rec.push(snap());
    }
    out.note.push({ ...c, rec });
  }
}

fs.writeFileSync(process.env.OUT || here + "fixture/inp_js.json", JSON.stringify(out) + "\n");
console.log(`지표 ${out.ind.length}×${out.ind[0].rec.length} · 코인 ${out.coin.length}×${out.coin[0].rec.length} · 테마 ${out.theme.length} · 푸시 ${out.push.length} · 메모 ${out.note.length}`);
for (const c of out.push) console.log(c.name, "|", c.rec.map((r) => `${r.label}${r.dis ? "(막힘)" : ""} 요청 ${r.log.length}`).join(" → "));
for (const c of out.note) console.log(c.name, "|", c.rec.map((r) => r.st).join(" → "));
