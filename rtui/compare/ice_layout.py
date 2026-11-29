"""알림 센터 «전진 검증 중» 아이스버그 칩 정답지 2/2: 진짜 index.html(스크립트·바깥 링크만 뺌) + 원본 styles.css 를 헤드리스 크로미움 1920×1080(html.fit1 · 다크)에 띄우고
알림 센터 <dialog id="notifyCenter"> 를 연 뒤(showModal) ice_js.mjs 가 원본 renderIceChip 으로 지은 HTML 을 #ncIce 에 넣고(멈춤이면 .stale) 그 칸(section.nc-sec «전진 검증 중») 왼쪽 위 기준으로 잰다
→ fixture/ice_js.json(재기 = Macro Trend 하네스 mt_layout.py 의 DUMP 그대로 · 줄바꿈된 글은 글자별 폭도). 네트워크 없음.
실행: unshare -rn bash -c 'ip link set lo up; python3 -I rtui/compare/ice_layout.py <worktree>'"""
import json, os, pathlib, re, sys
from playwright.sync_api import sync_playwright

WT = pathlib.Path(sys.argv[1]).resolve()
HERE = pathlib.Path(__file__).resolve().parent
FX, FONTS = WT / "rtui/compare/fixture", WT / "rtui/fonts"
sys.path.insert(0, str(HERE))
from harness import FONT_CSS, MONO_CSS, LAUNCH

src = (HERE / "mt_layout.py").read_text()
DUMP = src[src.index('DUMP = r"""') + 11:src.index('"""', src.index('DUMP = r"""') + 11)]
html = json.loads(pathlib.Path(os.environ.get("ICE_HTML", FX / "ice_html.json")).read_text())
css = pathlib.Path(os.environ.get("STYLES_CSS", WT / "dashboard/live/styles.css")).read_text()
idx = (WT / "dashboard/live/index.html").read_text()
idx = re.sub(r"<script\b.*?</script>", "", idx, flags=re.S)
idx = re.sub(r"<link\b[^>]*>", "", idx)
idx = idx.replace("<html", '<html class="fit1"', 1).replace("</head>", f"<style>{FONT_CSS}{MONO_CSS}</style><style>{css}</style><style>*{{animation:none!important;transition:none!important}}</style></head>", 1)
ROOT = 'section[aria-labelledby="ncIceTitle"]'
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
        for h in html:
            pg.set_content(idx)
            pg.evaluate("""(h) => { const c = document.getElementById("ncIce"); c.innerHTML = h.html; c.classList.toggle("stale", h.stale); document.getElementById("notifyCenter").showModal(); }""", h)
            pg.evaluate("document.fonts.ready")
            pg.evaluate("() => Promise.all([...document.fonts].map((f) => f.load()))")
            d = pg.evaluate(DUMP, ROOT)
            d["boxes"] = [x for x in d["boxes"] if x["c"][3] > 0]
            d["lines"] = [x for x in d["lines"] if x["c"][3] > 0]
            out.append(d)
        probe = pg.evaluate("""(ps) => ps.map(([s, z, w, mono]) => { const e = document.createElement("span");
            e.style.cssText = `font: ${w} ${z}px ${mono ? '"JetBrains Mono"' : '"Pretendard Variable"'}; white-space: pre; position: absolute`; e.textContent = s; document.body.append(e);
            const r = e.getBoundingClientRect().width; e.remove(); return [s, z, w, mono, Math.round(r * 1000) / 1000]; })""", [[" ", 12, 400, False]])
    finally:
        b.close()
pathlib.Path(os.environ.get("ICE_OUT", FX / "ice_js.json")).write_text(json.dumps({"cases": out, "probe": probe}, ensure_ascii=False) + "\n")
for k, o in enumerate(out): print(k, f'{o["w"]}x{o["h"]}', "글", len(o["texts"]), "칠", len(o["boxes"]), "테", len(o["lines"]), "고리", len(o["rings"]))
