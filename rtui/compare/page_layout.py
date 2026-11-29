"""한 화면(page.rs) 자리 정답지 + 살아 있는 대조 + 실데이터 캡처 · 첫 그림 시간.
127.0.0.1 가짜 서버(fakesrv.py -- 서버 rtserve 에서 GET 으로 받아 둔 응답 cap.json · 허브 녹화 · 계좌는 지어낸 값 fixture/acc_in.json[0])로
  1) 원본 화면(dashboard/live/ 그대로)을 헤드리스 크로미움 1920×1080 에 띄워 카드 상자를 잰다 → fixture/page_js.json(상자 숫자만 -- 응답은 저장소에 안 넣는다) · 시험 page::t::layout
  2) rtui 한 화면(rtui/index.html · ?card 없이 · 먼저 bash rtui/compare/build.sh)을 같은 시계로 띄워 그린 상자(rtui.page_boxes)를 원본과 ±1px 로 맞댄다(내용에 따라 바뀌는 ⑤ 높이 · Macro 요약 폭 · 단추 자리까지)
  3) [out] 이 있으면 두 화면 PNG(rust.png · js.png · diff.png = 차이 > 24 빨강)와 첫 그림 시간(탐색 시작 → 풋프린트 차트 첫 그림 · rtui 는 묶음 받기 끝·아무 그림 첫 장도)
실행: unshare -rn bash -c 'ip link set lo up; python3 -I rtui/compare/page_layout.py <worktree> <cap.json> [<out 폴더>]'   (바깥 접속 없음)"""
import json, os, pathlib, sys
from playwright.sync_api import sync_playwright

WT, CAP = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
OUT = pathlib.Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else None
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fakesrv
from harness import FONT_CSS, MONO_CSS, GROT_CSS

acct = json.loads((HERE / "fixture/acc_in.json").read_text())[0]["acct"]
# 지어낸 계좌를 받은 시각 가격에 맞춘다(진입가 3150·141 그대로면 전광판 손익이 허브 가격 1642·70 과 어긋난 큰 수가 된다) -- 같은 비율로 옮김
_px = next({r[0]: r[1] for r in json.loads(m)["rows"]} for m in json.loads(CAP.read_text())["hub"] if json.loads(m).get("type") == "prices")
for _p in acct["positions"]:
    _l = _px.get(_p["symbol"].lower().replace("usdc", "usdt"))
    if _l and _p.get("mark_price") and _p.get("entry_price"):
        _k = _l / _p["mark_price"]; _p["entry_price"] *= _k; _p["mark_price"] = _l; _p["unrealized_pnl"] = round(_p["unrealized_pnl"] * _k, 2)
log = []
base, _srv = fakesrv.start(WT, CAP, acct, log)
t_ms = json.loads(CAP.read_text())["t_ms"]
FONT = lambda s: s.replace("http://fx.invalid/font/", base + "/rtweb/fonts/")
# 원본 화면의 상자(페이지 px · 흐름 0): 이름 → 선택자 · accBody = 카드 머리 아래(acc_layout.py 와 같은 기준)
SEL = {"fpCard": "#fpCard", "mtCard": "#mtCard", "newsCard": "#newsCard", "optCard": "#optCard", "acctCard": "#acctCard",
       "chart": "#candleSvgSnapshot", "s1": "#candleSvgSnapshot > svg", "mc": "#mcBody .mc-strip-wall", "fc": "#mcBody .mc-fc", "ticker": "#pnlTicker",
       "mtBody": "#mtBody", "newsBody": "#newsBody", "mth": "#fpRates", "tabView": "#fpViewTabs", "tabWin": "#chartWindowTabs", "ind": "#fpLineSwitch",
       "coins": "#snapshotAssetTabs", "more": "#assetMore", "theme": "#themeToggle", "bell": "#notifyCenterBtn",
       "lock": "#fpLockBtn", "wide": "#fpWideBtn", **{f"rail{n}": f"#cardRail button:nth-child({n + 1})" for n in range(5)}}   # 11-29 레일·잠금·전체화면
JS_FIRST = """(() => { window.__first = NaN; const mo = new MutationObserver(() => { const s = document.getElementById('candleSvgSnapshot');
  if (s && s.querySelector('rect') && isNaN(window.__first)) { window.__first = performance.now(); mo.disconnect(); } });
  document.addEventListener('DOMContentLoaded', () => mo.observe(document.body, { childList: true, subtree: true })); })();"""


def route(base):
    def r(rq):
        u = rq.request.url
        if u.startswith(base) or u.startswith("data:") or u.startswith("blob:"): return rq.continue_()
        if "cdn.jsdelivr.net" in u and "pretendard" in u.lower(): return rq.fulfill(body=FONT(FONT_CSS), content_type="text/css", headers={"Access-Control-Allow-Origin": "*"})
        if "fonts.googleapis.com" in u: return rq.fulfill(body=FONT((MONO_CSS if "JetBrains" in u else "") + (GROT_CSS if "Space" in u else "")), content_type="text/css", headers={"Access-Control-Allow-Origin": "*"})
        return rq.abort()
    return r


def ctx_of(br):
    c = br.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1, service_workers="block", timezone_id="Asia/Seoul", locale="ko-KR")
    c.route("**/*", route(base)); c.add_init_script(fakesrv.clock(t_ms))
    return c


def near(a, b): return all(abs(x - y) <= 1.0 for x, y in zip(a, b))


with sync_playwright() as p:
    # 11-29: 원본 글자 폭 = 힌팅 없음(글리프 폭 소수 그대로 -- 서브픽셀 배치를 켠 윈도·맥·안드로이드 크롬과 같은 꼴 · rtui egui 도 힌팅 끔). 리눅스 헤드리스 기본은 글리프마다 정수 px 로
    #   반올림해 «체결 버블» 11px 600 이 40.6 → 43 이 된다(탭·단추 폭 2~10px 차이의 원인이었다) -- 옛 잣대 = PAGE_HINT=full
    br = p.chromium.launch(args=["--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1", "--enable-unsafe-swiftshader", "--use-angle=swiftshader"] + ([] if os.environ.get("PAGE_HINT") == "full" else ["--font-render-hinting=none"]))
    try:
        # ── 1) 원본 ──
        c = ctx_of(br); c.add_init_script(JS_FIRST)
        pg = c.new_page()
        pg.goto(base + "/dashboard/live/", wait_until="domcontentloaded")
        pg.wait_for_function("!isNaN(window.__first)", timeout=30000)
        js_first = pg.evaluate("window.__first")
        pg.wait_for_timeout(8000)
        # 원본 Option 첫 그림은 사다리 폭을 짐작해 svg 가 1.27배로 커져 있다(카드 1072) -- 다음 /api/gex(60초)에 다시 그리면 제 폭(카드 = minHeight 1008). 그 «자리 잡힌» 상태를 잰다
        pg.evaluate("renderOptions()"); pg.wait_for_timeout(1500)
        pg.evaluate("scrollTo(0, 10)"); pg.wait_for_timeout(300)   # 원본 첫 흐름 = load 때 카드 고정 scrollIntoView -- 그때 --apph(아직 없음 64 · 뒤에 62)·문서 높이에 따라 0~10(실측 0·4·10) -- rtui LOCK_Y 10 과 같은 순간으로 맞춘다
        js = pg.evaluate("""(sel) => { const R = (r) => [r.left, r.top + scrollY, r.width, r.height].map((v) => Math.round(v * 10) / 10), out = {};
            for (const [k, q] of Object.entries(sel)) { const e = document.querySelector(q); if (e && e.getClientRects().length) out[k] = R(e.getBoundingClientRect()); }
            const s1 = document.querySelector('#candleSvgSnapshot > svg'), cb = document.getElementById('candleSvgSnapshot').getBoundingClientRect();   // 1초 수급 = viewport(x·y·width·height 속성) -- 중첩 svg 의 getBoundingClientRect 는 내용 상자다
            out.s1 = R({ left: cb.left + +s1.getAttribute('x'), top: cb.top + +s1.getAttribute('y'), width: +s1.getAttribute('width'), height: +s1.getAttribute('height') });
            const a = document.getElementById('acctCard').getBoundingClientRect(), h = document.querySelector('#acctCard > .ops-health-head').getBoundingClientRect();
            out.accBody = R({ left: a.left, top: h.bottom, width: a.width, height: a.bottom - h.bottom });
            return { doc_h: document.documentElement.scrollHeight, boxes: out }; }""", SEL)
        if OUT: OUT.mkdir(parents=True, exist_ok=True); pg.screenshot(path=str(OUT / "js.png"))
        c.close()
        (HERE / "fixture/page_js.json").write_text(json.dumps(js, ensure_ascii=False, indent=1) + "\n")
        print("원본 상자", len(js["boxes"]), "· 문서 높이", js["doc_h"], "· 첫 차트", round(js_first), "ms")
        # ── 2) rtui 한 화면 ──
        c = ctx_of(br)
        pr = c.new_page()
        errs = []
        pr.on("pageerror", lambda e: errs.append(str(e)[:200]))
        pr.goto(base + "/rtweb/index.html?asset=eth")
        pr.wait_for_function("window.rtui && !isNaN(rtui.first_paint()[1])", timeout=60000)
        fp = pr.evaluate("rtui.first_paint()")
        t_init = pr.evaluate("performance.getEntriesByType('resource').filter((e) => e.name.endsWith('.wasm')).map((e) => e.responseEnd)[0] || NaN")
        pr.wait_for_timeout(8000)
        rt = json.loads(pr.evaluate("rtui.page_boxes()"))
        if OUT: pr.screenshot(path=str(OUT / "rust.png"))
        print("rtui 첫 장", round(fp[0]), "ms · 첫 차트", round(fp[1]), "ms · wasm 받기 끝", round(t_init), "ms · 페이지 오류", errs[:3])
        c.close()
    finally:
        br.close()

# 살아 있는 대조: rtui 가 그린 상자 = 원본 상자 ±1px
b, jb = rt["boxes"], js["boxes"]
hit = lambda arr, n: next(([h[0], h[1], h[2], h[3]] for h in arr if h[4] == n), None)
v = [h for h in rt["tabs"] if h[4].startswith("View:")]
w = [h for h in rt["tabs"] if h[4].startswith("Win:") or h[4] == "More"]
b["tabView"] = [v[0][0] - 3, v[0][1] - 3, v[-1][0] + v[-1][2] + 3 - (v[0][0] - 3), 32] if v else None
b["tabWin"] = [w[0][0] - 3, w[0][1] - 3, w[-1][0] + w[-1][2] + 3 - (w[0][0] - 3), 32] if w else None
b["ind"] = hit(rt["inp"], "Ind")
for k, n in (("bell", "Bell"), ("theme", "Theme"), ("more", "More")): b[k] = hit(rt["inp"], n)
tabs = [h for h in rt["inp"] if h[4].startswith("Tab:")]
b["coins"] = [tabs[0][0] - 3, tabs[0][1] - 3, tabs[-1][0] + tabs[-1][2] + 3 - (tabs[0][0] - 3), 32] if tabs else None
# 카드 상자 = 네 값 ±1 · 자리 잡는 기준점(page.rs 가 놓는 모서리) = 그 모서리·위 ±1 · 나머지 = 모듈 안 크기(글자 폭·아이콘)라 참고로만
EDGE = {"tabView": "left", "ind": "right", "mth": "right", "bell": "right"}
INNER = {"tabWin", "theme", "more", "coins", "ticker"}   # 앞 단추 폭을 따라 밀리는 것 · 전광판 = 세션 칸~코인 이름 틈 가운데(글 폭 따라)
bad, note, ok, n = [], [], 0, 0
for k in sorted(jb):
    r, e = b.get(k), jb[k]
    if r is None: bad.append(f"{k}: rtui 없음 (원본 {e})"); continue
    s4 = f"{k}: rtui {[round(x, 1) for x in r]} vs 원본 {e}"
    if k in INNER: note.append(s4); continue
    n += 1
    if k in EDGE:
        x = (lambda q: q[0]) if EDGE[k] == "left" else (lambda q: q[0] + q[2])
        good = abs(x(r) - x(e)) <= 1 and abs(r[1] - e[1]) <= 1
        if good and not near(r, e): note.append(s4 + " (기준점 맞음 · 폭 다름)")
    else: good = near(r, e)
    if good: ok += 1
    else: bad.append(s4)
if OUT:   # 차이 칠하기: 원본을 어둡게 깔고 채널 차이 > 24 인 픽셀 = 빨강
    from PIL import Image, ImageChops
    A, B = Image.open(OUT / "js.png").convert("RGB"), Image.open(OUT / "rust.png").convert("RGB")
    d = ImageChops.difference(A, B).convert("L")
    Image.composite(Image.new("RGB", A.size, (255, 40, 40)), A.convert("L").point(lambda v: v // 3).convert("RGB"), d.point(lambda v: 255 if v > 24 else 0)).save(OUT / "diff.png")
    hist = d.histogram(); print(f"픽셀 차이 > 24: {100 * sum(hist[25:]) / sum(hist):.2f}%")
print(f"자리 대조 ±1px: 카드 상자·기준점 맞음 {ok}/{n}")
for s in bad: print("  ✗", s)
for s in note: print("  · 모듈 안 크기", s)
sys.exit(1 if bad else 0)
