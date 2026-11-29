"""일봉 풋프린트 범례 줄(#fpDailyLegend)·롱·숏 리본(#fpdRibbon) 자리 정답지: fpd_js.mjs 가 원본 legend()·renderRibbon() 으로 지은 HTML(fixture/fpd_rib.json)을
진짜 index.html(스크립트·바깥 링크만 뺌) + 원본 styles.css 를 헤드리스 크로미움 1920×1080(html.fit1 · 다크)에 띄운 #fpDaily(폭 = 그 장의 캔버스 폭)에 넣고 잰다 → fixture/fpd_rib_layout.json.
덩이 둘(범례 · 리본) 상자 왼쪽 위 기준 글·칠·테·고리·svg + #fpDaily 안 자리(머리 줄 · 범례 · 리본 · 캔버스). 도구 단추(#fpDailyTools)는 rtui 가 안 그려 숨긴다(자리는 남김 -- 머리 줄 높이).
네트워크 없음. 실행: unshare -rn bash -c 'ip link set lo up; python3 -I rtui/compare/fpd_rib_layout.py <worktree>'"""
import json, os, pathlib, re, sys
from playwright.sync_api import sync_playwright

WT = pathlib.Path(sys.argv[1]).resolve()
HERE = pathlib.Path(__file__).resolve().parent
FX, FONTS = WT / "rtui/compare/fixture", WT / "rtui/fonts"
sys.path.insert(0, str(HERE))
from harness import FONT_CSS, MONO_CSS, LAUNCH

src = (HERE / "mt_layout.py").read_text()
DUMP = src[src.index('DUMP = r"""') + 11:src.index('"""', src.index('DUMP = r"""') + 11)]
css = pathlib.Path(os.environ.get("STYLES_CSS", WT / "dashboard/live/styles.css")).read_text()
idx = (WT / "dashboard/live/index.html").read_text()
idx = re.sub(r"<script\b.*?</script>", "", idx, flags=re.S)
idx = re.sub(r"<link\b[^>]*>", "", idx)
idx = idx.replace("<html", '<html class="fit1"', 1).replace("</head>", f"<style>{FONT_CSS}{MONO_CSS}</style><style>{css}</style><style>*,*::before{{animation:none!important;transition:none!important}}</style></head>", 1)
rib = json.loads(pathlib.Path(os.environ.get("RIB", FX / "fpd_rib.json")).read_text())
inp = json.loads((FX / "fpd_in.json").read_text())
PAGE = """(sel) => { const o = document.querySelector('#fpDaily').getBoundingClientRect(), e = document.querySelector(sel); if (!e) return null; const r = e.getBoundingClientRect(); return [r.left - o.left, r.top - o.top, r.width, r.height].map((v) => Math.round(v * 1000) / 1000); }"""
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
        for k, (c, s) in enumerate(zip(rib, inp)):
            pg.set_content(idx)
            pg.evaluate("""([c, w]) => { const d = document.getElementById('fpDaily'); d.hidden = false; Object.assign(d.style, { left: '0px', top: '0px', width: w + 'px', height: '1000px' });
              document.getElementById('fpDailyTools').style.visibility = 'hidden';
              document.getElementById('fpDailyLegend').innerHTML = c.leg; document.getElementById('fpdRibbon').innerHTML = c.rib;
              // svg 선의 CSS opacity(.7 · .45)를 stroke-opacity 로 옮긴다(보이는 것은 같다 -- 재기(DUMP)가 요소 opacity 를 안 읽는다)
              document.querySelectorAll('#fpdRibbon svg line').forEach((l) => { const o = getComputedStyle(l).opacity; l.style.strokeOpacity = o; l.style.opacity = 1; }); }""", [c, s["W"]])
            pg.evaluate("document.fonts.ready")
            pg.evaluate("() => Promise.all([...document.fonts].map((f) => f.load()))")
            d = {}
            for nm, sel in [("leg", "#fpDailyLegend"), ("rib", "#fpdRibbon")]:
                x = pg.evaluate(DUMP, sel)
                x["boxes"] = [q for q in x["boxes"] if q["c"][3] > 0]
                x["lines"] = [q for q in x["lines"] if q["c"][3] > 0]
                x["rings"] = [q for q in x["rings"] if q["c"][3] > 0 and q["blur"] == 0]
                d[nm] = x
            d["page"] = {nm: pg.evaluate(PAGE, sel) for nm, sel in [("head", ".fpd-head"), ("leg", "#fpDailyLegend"), ("rib", "#fpdRibbon"), ("cv", "#fpDailyCanvas")]}
            out.append(d)
    finally:
        b.close()
pathlib.Path(os.environ.get("RIB_OUT", FX / "fpd_rib_layout.json")).write_text(json.dumps(out, ensure_ascii=False) + "\n")
for k, o in enumerate(out):
    print(k, o["page"], " · ".join(f'{n} 글 {len(o[n]["texts"])} 칠 {len(o[n]["boxes"])} 테 {len(o[n]["lines"])} 고리 {len(o[n]["rings"])} svg {len(o[n]["svgs"])}' for n in ("leg", "rib")))
