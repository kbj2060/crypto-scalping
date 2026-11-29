"""1단 호가 기둥·막대 계기 넷 정답지(bookcol.rs · 시험 bookcol::t::js_parity).
원본 화면(dashboard/live 그대로)을 1단 창(1440×900)에 127.0.0.1 실데이터(cap.json)로 띄운 뒤, 지어낸 호가 판(latestFlowHeatmap · 수는 f32 로 정확히 나타나는 값)을
  넣고 renderSnapshotChart() 를 불러 그 svg 층(#bkh0 무늬가 든 g = bookStrip)의 요소 + statTipHtml 글 + 차트 자리(chartGeo · footprint.bucket)를 잰다
  → fixture/bookcol_js.json(지어낸 입력 + 잰 값만 -- 서버 응답 원본은 안 넣는다).
실행: unshare -rn bash -c 'ip link set lo up; python3 -I rtui/compare/bookcol_layout.py <worktree> <cap.json>'   (바깥 접속 없음)"""
import json, os, pathlib, sys
from playwright.sync_api import sync_playwright

WT, CAP = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fakesrv
from harness import FONT_CSS, MONO_CSS, GROT_CSS

acct = json.loads((HERE / "fixture/acc_in.json").read_text())[0]["acct"]
base, _srv = fakesrv.start(WT, CAP, acct, [])
t_ms = json.loads(CAP.read_text())["t_ms"]
FONT = lambda s: s.replace("http://fx.invalid/font/", base + "/rtweb/fonts/")


def route(rq):
    u = rq.request.url
    if u.startswith(base) or u.startswith("data:") or u.startswith("blob:"): return rq.continue_()
    if "pretendard" in u.lower(): return rq.fulfill(body=FONT(FONT_CSS), content_type="text/css", headers={"Access-Control-Allow-Origin": "*"})
    if "fonts.googleapis.com" in u: return rq.fulfill(body=FONT((MONO_CSS if "JetBrains" in u else "") + (GROT_CSS if "Space" in u else "")), content_type="text/css", headers={"Access-Control-Allow-Origin": "*"})
    return rq.abort()


# 경우: 지어낸 판(가운데 가격 기준 상대) -- 호가 빈 4(풋프린트 행보다 커서 bs = 4) · 행 통계·접근행동 빈 0.5 · 요약 넷(하나는 null)
def case(mid, k):
    lo = int(round(mid / 4.0)) - 10
    q = [0.0] * 20
    for i in range(20):
        p = (lo + i) * 4.0
        v = [0, 12.5, 40, 3, 0, 77.5, 21, 9.5, 130, 4.5, 60, 2.5, 18, 0, 95, 7, 33.5, 11, 5.5, 48][i] * (1 + k)
        q[i] = v if p < mid else -v
    alo = int(round((mid - 50) / 0.5))
    n = 200
    pers = [float((i * 7) % 23) for i in range(n)]
    peak = [float(((i * 5) % 11) + (0 if i % 9 else 0)) for i in range(n)]
    refill = [float((i * 3) % 13) for i in range(n)]
    ap = [[0.5, 0.75, 1.25, 0.25, None][i % 5] for i in range(n)]
    sm = [{"vol_pct": 72, "vol_past_pct": 81, "vol_refill_pct": 55, "obi": -0.3125, "obi_band_pct": 0.5, "persist_share": 0.4375, "offtouch_leave_share": 0.625,
           "fill_source": "footprint", "offtouch_bins": 41, "window_s": 10800},
          {"vol_pct": 25, "obi": 0.75, "persist_share": None, "offtouch_leave_share": 0.125, "fill_source": None, "window_s": 0}][k]
    return {"book": {"bin_lo": lo, "bin_size": 4.0, "q": q}, "rows": {"bin_lo": alo, "bin_size": 0.5, "pers": pers, "peak": peak, "refill": refill,
            "approach": ap if k == 0 else None, "approach_bin_lo": alo, "approach_bin_size": 0.5}, "summary": sm}


JS = """(c) => { const F = (a) => a == null ? undefined : Float32Array.from(a.map((x) => x == null ? NaN : x));
  flowHeatmapLastFetchAt = 1e15;
  const r = c.rows, rows = { bin_lo: r.bin_lo, bin_size: r.bin_size, pers: F(r.pers), peak: F(r.peak), refill: F(r.refill) };
  if (r.approach) { rows.approach = F(r.approach); rows.approach_bin_lo = r.approach_bin_lo; rows.approach_bin_size = r.approach_bin_size; }
  latestFlowHeatmap = { book: { bin_lo: c.book.bin_lo, bin_size: c.book.bin_size, q: F(c.book.q) }, rows, summary: c.summary };
  renderSnapshotChart();
  const svg = document.getElementById('candleSvgSnapshot'), pt = svg.querySelector('[id^="bkh0-"]'), g = pt && pt.closest('g');
  const A = (e) => Object.fromEntries([...e.attributes].map((a) => [a.name, a.value]));
  const els = g ? [...g.querySelectorAll('rect, line, circle, text')].filter((e) => !e.closest('pattern')).map((e) => ({ tag: e.tagName, a: A(e), text: e.tagName === 'text' ? e.textContent : null })) : [];
  const tip = (h) => { const d = document.createElement('div'); d.innerHTML = h.replace(/<br>/g, '\\n'); return d.textContent; };
  const tips = ['vol', 'obi', 'persist', 'leave'].map((k) => tip(statTipHtml(k, c.summary)));
  return { geo: { mt: chartGeo.mt, pb: chartGeo.pb, ymin: chartGeo.ymin, ymax: chartGeo.ymax, ml: chartGeo.ml, cw: chartGeo.cw, w: chartGeo.wAll, h: chartGeo.hAll, off: Number(latestFootprint.bucket) / 2, region: window.fpRegion }, els, tips }; }"""

out = {"_": "bookcol_layout.py: 원본 1440×900 1단에 지어낸 호가 판을 넣고 잰 bookStrip 층·막대 계기 넷 요소 + statTipHtml 글(\\n = <br>) + 차트 자리", "cases": []}
with sync_playwright() as p:
    br = p.chromium.launch(args=["--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1", "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--font-render-hinting=none"])
    c = br.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1, service_workers="block", timezone_id="Asia/Seoul", locale="ko-KR")
    c.route("**/*", route); c.add_init_script(fakesrv.clock(t_ms))
    pg = c.new_page()
    pg.goto(base + "/dashboard/live/", wait_until="domcontentloaded")
    pg.wait_for_timeout(9000)
    mid = pg.evaluate("(chartGeo.ymin + chartGeo.ymax) / 2")
    for k in range(2):
        inp = case(mid, k)
        res = pg.evaluate(JS, inp)
        out["cases"].append({"in": inp, **res})
        print("경우", k, "요소", len(res["els"]), "bucket/2", res["geo"]["off"], flush=True)
    br.close()
(HERE / "fixture/bookcol_js.json").write_text(json.dumps(out, ensure_ascii=False) + "\n")
