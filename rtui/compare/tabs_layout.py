"""풋프린트 카드 머리 보기·봉 단추 자리 정답지: 진짜 index.html(스크립트·바깥 링크만 뺌) + 원본 styles.css 를 헤드리스 크로미움 1920×1080(html.fit1 · 다크)에 띄우고,
원본 renderChartWindowTabs · fpDdSync(app.js) · setView(liq_profile.js)를 잘라 그대로 돌려 상태마다(5m·1m·30m·1h·4h·1d · 넓힘 · «전체» 열림 · 보기 넷) 잰다 → fixture/tabs_js.json.
덩이 둘(#fpViewTabs · #chartWindowTabs -- 열린 «전체» 목록은 그 안) 상자 왼쪽 위 기준 글·칠·테·svg + 선택 조각(::before -- 계산된 left·width·translateX·opacity) + 페이지 자리.
흐린 그림자(.tf-more-pop box-shadow 0 10px 28px)는 rtui 가 안 그려 뺀다. 네트워크 없음. 실행: unshare -rn bash -c 'ip link set lo up; python3 -I rtui/compare/tabs_layout.py <worktree>'"""
import json, os, pathlib, re, sys
from playwright.sync_api import sync_playwright

WT = pathlib.Path(sys.argv[1]).resolve()
HERE = pathlib.Path(__file__).resolve().parent
FX, FONTS = WT / "rtui/compare/fixture", WT / "rtui/fonts"
sys.path.insert(0, str(HERE))
from harness import FONT_CSS, MONO_CSS, LAUNCH

src = (HERE / "mt_layout.py").read_text()
DUMP = src[src.index('DUMP = r"""') + 11:src.index('"""', src.index('DUMP = r"""') + 11)]   # Macro Trend 하네스와 같은 재기
app = pathlib.Path(os.environ.get("APP_JS", WT / "dashboard/live/app.js")).read_text()
lp = (WT / "dashboard/live/liq_profile.js").read_text()
cut = lambda s, a, b: s[s.index(a):s.index(b, s.index(a))]
FN = cut(app, "function renderChartWindowTabs() {", 'addEventListener("fpview"') + cut(lp, "  function setView(view) {", "\n  function init()")
css = pathlib.Path(os.environ.get("STYLES_CSS", WT / "dashboard/live/styles.css")).read_text()
idx = (WT / "dashboard/live/index.html").read_text()
idx = re.sub(r"<script\b.*?</script>", "", idx, flags=re.S)
idx = re.sub(r"<link\b[^>]*>", "", idx)
idx = idx.replace("<html", '<html class="fit1"', 1).replace("</head>", f"<style>{FONT_CSS}{MONO_CSS}</style><style>{css}</style><style>*,*::before{{animation:none!important;transition:none!important}}</style></head>", 1)
# 상태: 보기 · tfK · 1m · 넓힘 · 일봉(None | 1d | 4h) · «전체» 열림
CASES = [
    {"view": "fp", "k": 1, "m1": False, "zoom": False, "daily": None, "pop": False},
    {"view": "fp", "k": 6, "m1": False, "zoom": False, "daily": None, "pop": False},
    {"view": "fp", "k": 12, "m1": False, "zoom": False, "daily": None, "pop": True},
    {"view": "fp", "k": 1, "m1": False, "zoom": False, "daily": "1d", "pop": False},
    {"view": "fp", "k": 1, "m1": False, "zoom": False, "daily": "4h", "pop": True},
    {"view": "fp", "k": 1, "m1": True, "zoom": False, "daily": None, "pop": False},
    {"view": "fp", "k": 1, "m1": False, "zoom": True, "daily": None, "pop": False},
    {"view": "fp", "k": 1, "m1": False, "zoom": False, "daily": None, "pop": True},
    {"view": "bubble", "k": 1, "m1": False, "zoom": False, "daily": None, "pop": False},
    {"view": "tick", "k": 6, "m1": False, "zoom": False, "daily": None, "pop": False},
    {"view": "liq", "k": 1, "m1": False, "zoom": False, "daily": None, "pop": False},
]
ROOTS = {"view": "#fpViewTabs", "win": "#chartWindowTabs"}
PAGE = """(sel) => { const e = document.querySelector(sel); if (!e || e.hidden) return null; const r = e.getBoundingClientRect(); return [r.left, r.top, r.width, r.height].map((v) => Math.round(v * 1000) / 1000); }"""
THUMB = """(sel) => { const e = document.querySelector(sel), b = getComputedStyle(e, "::before"), m = /matrix\\(([^)]*)\\)/.exec(b.transform);
  const q = (v) => Math.round(v * 1000) / 1000;
  return { l: q(parseFloat(b.left)), t: q(parseFloat(b.top)), w: q(parseFloat(b.width)), h: q(e.getBoundingClientRect().height - parseFloat(b.top) - parseFloat(b.bottom)),
           tx: m ? q(+m[1].split(",")[4]) : 0, op: +b.opacity, bg: b.backgroundColor, rad: b.borderTopLeftRadius }; }"""
out = []
with sync_playwright() as p:
    b = p.chromium.launch(args=LAUNCH)
    try:
        pg = b.new_page(viewport={"width": 1920, "height": 1080})
        def route(r):
            n = r.request.url.rsplit("/", 1)[-1]
            if "fx.invalid/font/" in r.request.url: return r.fulfill(body=(FONTS / n).read_bytes(), content_type="font/ttf")
            r.abort()
        pg.route("**/*", route)
        for c in CASES:
            pg.set_content(idx)
            pg.add_script_tag(content="(() => { const el = (id) => document.getElementById(id), $ = el, C = %s; let chartTfK = C.k, chart1m = C.m1;\n"
                              "const fpZoomed = () => C.zoom; window.fpDailyActive = () => !!C.daily; window.fpDailyPeriod = () => C.daily || '1d';\n%s\n"
                              "setView(C.view); renderChartWindowTabs();\n"
                              "if (C.pop) { el('tfMorePop').hidden = false; el('tfMoreBtn').setAttribute('aria-expanded', 'true'); } })();" % (json.dumps(c), FN))
            pg.evaluate("document.fonts.ready")
            pg.evaluate("() => Promise.all([...document.fonts].map((f) => f.load()))")
            page = {k: pg.evaluate(PAGE, v) for k, v in ROOTS.items()}
            d = {}
            for k, v in ROOTS.items():
                if page[k] is None: continue
                x = pg.evaluate(DUMP, v)
                x["boxes"] = [q for q in x["boxes"] if q["c"][3] > 0]
                x["lines"] = [q for q in x["lines"] if q["c"][3] > 0]
                x["rings"] = [q for q in x["rings"] if q["c"][3] > 0 and q["blur"] == 0]
                x["thumb"] = pg.evaluate(THUMB, v)
                d[k] = x
            out.append({**d, "page": page, "pop": pg.evaluate(PAGE, "#tfMorePop")})
    finally:
        b.close()
pathlib.Path(os.environ.get("TABS_OUT", FX / "tabs_js.json")).write_text(json.dumps({"cases": CASES, "out": out}, ensure_ascii=False) + "\n")
for k, o in enumerate(out):
    print(k, CASES[k], o["page"], o["pop"], " · ".join(f'{n} 글 {len(o[n]["texts"])} 칠 {len(o[n]["boxes"])} 테 {len(o[n]["lines"])} 고리 {len(o[n]["rings"])} svg {len(o[n]["svgs"])} 조각 {o[n]["thumb"]}' for n in ROOTS if n in o))
