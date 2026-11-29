"""풋프린트 카드 «청산» 보기 배치 정답지: 진짜 index.html(스크립트·바깥 링크만 뺌) + 원본 styles.css 를 헤드리스 크로미움 1920×1080(html.fit1 · 다크)에 띄우고,
원본 liq_tab.js 전체(가짜 전역 · fetch = 지어낸 /api/liq-tab 만)를 돌린 뒤 «청산» 보기를 켜서(#fpCard.lq-on + fpview 사건) 잰다 → fixture/liqv_js.json.
잰 것: #lqTab 자리(보기 단추 줄 기준) · .lq-cols 크기 · 줄 둘 · 판 다섯 상자 · 머리(header) 글·칠·테 · .lq-b·.lq-d 상자 · 남은 매물 범례·지표 줄 글(폭 재기) -- 판 안 그림은 liq.rs·rem.rs·liqx.rs 정답지 몫.
경우 넷(#lqTab 폭·높이 · 고른 기간): 원본 그대로(1080 = clamp 874) · rtui 페이지 크기 · 아래 줄 최소 330 이 걸리는 낮은 창 · 자료 있음(머리 오른쪽 글 갈래).
네트워크 없음. 실행: unshare -rn bash -c 'ip link set lo up; python3 -I rtui/compare/liqv_layout.py <worktree>'"""
import json, os, pathlib, re, sys
from playwright.sync_api import sync_playwright

WT = pathlib.Path(sys.argv[1]).resolve()
HERE = pathlib.Path(__file__).resolve().parent
FX, FONTS = WT / "rtui/compare/fixture", WT / "rtui/fonts"
sys.path.insert(0, str(HERE))
from harness import FONT_CSS, MONO_CSS, LAUNCH

src = (HERE / "mt_layout.py").read_text()
DUMP = src[src.index('DUMP = r"""') + 11:src.index('"""', src.index('DUMP = r"""') + 11)]
lt = pathlib.Path(os.environ.get("LIQ_JS", WT / "dashboard/live/liq_tab.js")).read_text()
css = pathlib.Path(os.environ.get("STYLES_CSS", WT / "dashboard/live/styles.css")).read_text()
idx = (WT / "dashboard/live/index.html").read_text()
idx = re.sub(r"<script\b.*?</script>", "", idx, flags=re.S)
idx = re.sub(r"<link\b[^>]*>", "", idx)
idx = idx.replace("<html", '<html class="fit1"', 1).replace("</head>", f"<style>{FONT_CSS}{MONO_CSS}</style><style>{css}</style><style>*,*::before{{animation:none!important;transition:none!important}}</style></head>", 1)
LX = json.loads((FX / "liqx_in.json").read_text())[0]   # 지어낸 값(liqx_js.mjs 첫 입력)
CASES = [
    {"size": None, "data": False, "win": 60, "lad": "7", "pp": "24H"},
    {"size": [1904, 1020], "data": False, "win": 30, "lad": "30", "pp": "1W"},
    {"size": [1500, 640], "data": False, "win": 365, "lad": "1", "pp": "12H"},
    {"size": [1838, 900], "data": True, "win": 7, "lad": "180", "pp": "1M"},   # 지도 «실측·HL» 원천은 rtui 에 없다(단추 모양만)
]
SECS = ["rem", "lad", "tod", "pain", "co"]
RECT = """([a, b]) => { const o = document.querySelector(a).getBoundingClientRect(), e = document.querySelector(b); if (!e) return null; const r = e.getBoundingClientRect(), q = (v) => Math.round(v * 1000) / 1000;
  return [r.left - o.left, r.top - o.top, r.width, r.height].map(q); }"""
PRE = """window.activeSnapshotAsset = 'eth'; window.latestLivePriceByAsset = {}; window.latestMarketCtx = null;
window.fetch = ((f) => (u, o) => f(new URL(u, 'http://fx.invalid/').href, o))(window.fetch);
window.__ls = %s;
Object.defineProperty(window, 'localStorage', { value: { getItem: (k) => (k in window.__ls ? window.__ls[k] : null), setItem: (k, v) => { window.__ls[k] = String(v); } } });
%s"""
out = []
with sync_playwright() as p:
    b = p.chromium.launch(args=LAUNCH)
    try:
        for c in CASES:
            pg = b.new_page(viewport={"width": 1920, "height": 1080})   # 경우마다 새 창(liq_tab.js 타이머·localStorage 가 안 남게)
            def route(r, _q=None, c=c):
                u = r.request.url
                if "fx.invalid/font/" in u: return r.fulfill(body=(FONTS / u.rsplit("/", 1)[-1]).read_bytes(), content_type="font/ttf")
                if c["data"] and "/api/liq-tab?asset=all" in u: return r.fulfill(body=json.dumps(LX["all"]), content_type="application/json")
                if c["data"] and "/api/liq-tab?asset=eth" in u: return r.fulfill(body=json.dumps(LX["tab"]), content_type="application/json")
                r.abort()
            pg.route("**/*", route)
            pg.set_content(idx)
            sz = c["size"]
            size_js = ("const t = document.getElementById('lqTab'); t.style.width = '%dpx'; t.style.height = '%dpx'; t.style.flex = 'none';" % tuple(sz)) if sz else ""
            pg.add_script_tag(content=PRE % (json.dumps({"liqTabWin": str(c["win"]), "liqLadWin": c["lad"], "liqPainPer": c["pp"]}), size_js))
            pg.add_script_tag(content=lt)
            pg.evaluate("() => { document.getElementById('fpCard').classList.add('lq-on'); window.dispatchEvent(new CustomEvent('fpview', { detail: 'liq' })); }")
            pg.evaluate("document.fonts.ready")
            pg.evaluate("() => Promise.all([...document.fonts].map((f) => f.load()))")
            pg.evaluate("() => new Promise((r) => setTimeout(r, 2400))")   # setOn 뒤 900·2200 다시 그리기
            o = {"tab": pg.evaluate(RECT, ["#fpViewTabs", "#lqTab"]), "cols": pg.evaluate(RECT, [".lq-cols", ".lq-cols"]),
                 "rows": [pg.evaluate(RECT, [".lq-cols", s]) for s in (".lq-top", ".lq-bot")]}
            o["leg"], o["kpi"] = pg.evaluate(DUMP, "#lqRemLeg"), pg.evaluate(DUMP, "#lqRemKpi")   # 글 폭 재기용(남은 매물 범례·지표 줄 높이)
            for s in SECS:
                f = ".lq-f-" + s
                d = {"p": pg.evaluate(RECT, [".lq-cols", f]), "head": pg.evaluate(RECT, [".lq-cols", f + " > header"]), "b": pg.evaluate(RECT, [".lq-cols", f + " .lq-b"]),
                     "d": pg.evaluate(RECT, [".lq-cols", f + " .lq-d"])}
                x = pg.evaluate(DUMP, f + " > header")
                for k in ("boxes", "lines", "rings"): x[k] = [q for q in x[k] if q["c"][3] > 0]
                d["dump"] = x
                d["tag"] = pg.evaluate("(s) => getComputedStyle(document.querySelector(s)).borderTopStyle", f + " > header .lq-tag")   # 꼬리표 테 꼴(점선 = 추정 -- 덤프는 테 꼴을 안 적는다)
                o[s] = d
            out.append(o)
            pg.close()
    finally:
        b.close()
pathlib.Path(os.environ.get("LIQV_OUT", FX / "liqv_js.json")).write_text(json.dumps({"cases": CASES, "out": out}, ensure_ascii=False) + "\n")
for k, o in enumerate(out):
    print(k, CASES[k], [[q["r"], q["c"]] for s_ in SECS for q in o[s_]["dump"]["boxes"] if q["c"][3] > 0.1], [t["s"] for s_ in ("tod", "co") for t in o[s_]["dump"]["texts"]])
    print(k, CASES[k], "tab", o["tab"], "cols", o["cols"], "rows", o["rows"])
    for s in SECS: print("  ", s, "p", o[s]["p"], "head", o[s]["head"], "b", o[s]["b"], "d", o[s]["d"], "글", [(t["s"], t["r"]) for t in o[s]["dump"]["texts"]][:4], len(o[s]["dump"]["texts"]))
