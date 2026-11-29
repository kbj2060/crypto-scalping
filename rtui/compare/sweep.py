"""데스크톱 크기·배율 전수 «눌렀는데 반응 없음» 점검(docs/rtui_bug_sweep_20261129.md).
127.0.0.1 가짜 서버(fakesrv.py · cap.json = 서버 rtserve GET 캡처 · 계좌 = fixture/acc_in.json 지어낸 값) 위에 원본 화면(dashboard/live)과 rtui 한 화면(rtui/index.html)을 같은 크기로 띄우고,
  원본에서 눈에 보이는 눌러지는 것(button·a·summary·input·[role]·체결 칩)을 모두 모아 **같은 자리**를 두 화면에서 진짜 마우스로 누른다 → 반응 = 화면 픽셀 바뀜(가만히 둔 두 장의 흔들림은 뺀다) · 새 /api 요청 · 흐름 바뀜.
  rtui 는 그 크기의 원본 배치(html.fit1 · fit1 밖 2단 · 폭 < 1700 1단 -- page.rs Mode)를 옮긴 것이라 자리가 같다. 세로 창·폭 1200 미만만 rtui 가 1700×900 배치를 줄이므로(page.rs MIN_W·MIN_H) 원본도 그 논리 크기로 연다.
  더해 휠(차트 줌)·끌기(차트 옮김)·호버(십자선·툴팁)·Ctrl+휠(브라우저 확대 -- 막지 않아야)·Ctrl+=(egui 자체 확대 -- 없어야)·자리(누르기 상자·카드가 창 안) 점검.
실행: unshare -rn bash -c 'ip link set lo up; python3 -I rtui/compare/sweep.py <worktree> <cap.json> <out 폴더> [크기 이름,..] [--cards]'   (먼저 bash rtui/compare/build.sh · 바깥 접속 없음)
  --gest = 자리·몸짓만 · --hover = 원본 그림 툴팁 자리에 올리기 · --cards = 카드 넷(Macro·News·Option·Account)도 레일로 가서 그 안 눌러지는 것 전부(느림) · 결과 = <out>/sweep_<크기>.json + 표 한 줄씩."""
import json, pathlib, sys, time
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright
from PIL import Image, ImageChops, ImageFilter
import io

WT, CAP, OUT = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(), pathlib.Path(sys.argv[3]).resolve()
ONLY = [a for a in sys.argv[4].split(",")] if len(sys.argv) > 4 and not sys.argv[4].startswith("--") else None
CARD = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--cards=")), None)   # --cards=News 처럼 카드 하나만
CARDS = "--cards" in sys.argv or CARD is not None
GEST = "--gest" in sys.argv   # 몸짓·자리만(누르기 건너뜀 -- 고치기 전 묶음 대조용)
HOVER = "--hover" in sys.argv   # 원본 그림 툴팁(.fp-tip·[data-tip]) 자리에 올려 반응 대조
OUT.mkdir(parents=True, exist_ok=True)
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fakesrv
from harness import FONT_CSS, MONO_CSS

# (이름, 창 폭, 높이, devicePixelRatio) -- 브라우저 확대 z% = CSS 창 ÷ z · 배율 × z(1920×1080 화면)
SIZES = [("1920x1080", 1920, 1080, 1), ("2560x1440", 2560, 1440, 1), ("1680x1050", 1680, 1050, 1), ("1440x900", 1440, 900, 1), ("1366x768", 1366, 768, 1),
         ("3440x1440", 3440, 1440, 1), ("3840x2160", 3840, 2160, 1), ("dpr1.25", 1920, 1080, 1.25), ("dpr1.5", 1920, 1080, 1.5), ("dpr2", 1920, 1080, 2),
         ("zoom90", 2133, 1200, 0.9), ("zoom110", 1745, 982, 1.1), ("zoom125", 1536, 864, 1.25)]
MIN_W, MIN_H = 1700.0, 900.0   # page.rs
def zoom_of(vw, vh): return 1.0 if vw > vh and vw >= 1200 else min(1.0, vw / MIN_W, vh / MIN_H)   # page.rs Mode::of(가로 · 폭 1200 이상 = 제 배치) · 그 밖 = 줄여 보이기
ARGS = ["--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1", "--enable-unsafe-swiftshader", "--use-angle=swiftshader"]

acct = json.loads((HERE / "fixture/acc_in.json").read_text())[0]["acct"]
_px = next({r[0]: r[1] for r in json.loads(m)["rows"]} for m in json.loads(CAP.read_text())["hub"] if json.loads(m).get("type") == "prices")
for _p in acct["positions"]:   # page_layout.py 와 같게 -- 지어낸 계좌를 받은 시각 가격에
    _l = _px.get(_p["symbol"].lower().replace("usdc", "usdt"))
    if _l and _p.get("mark_price") and _p.get("entry_price"):
        _k = _l / _p["mark_price"]; _p["entry_price"] *= _k; _p["mark_price"] = _l; _p["unrealized_pnl"] = round(_p["unrealized_pnl"] * _k, 2)
LOG = []
base, _srv = fakesrv.start(WT, CAP, acct, LOG)
t_ms = json.loads(CAP.read_text())["t_ms"]
FONT = lambda s: s.replace("http://fx.invalid/font/", base + "/rtweb/fonts/")
EXT = {"js": [], "rt": []}   # 127.0.0.1 밖으로 나가려던 요청·소켓(화면마다 -- 이름공간에 바깥 망이 없어 실제로는 못 나간다 · rtui 는 0 이어야)


def route(who):
    def r(rq):
        u = rq.request.url
        if u.startswith(base) or u.startswith("data:") or u.startswith("blob:"): return rq.continue_()
        if "pretendard" in u.lower(): return rq.fulfill(body=FONT(FONT_CSS), content_type="text/css", headers={"Access-Control-Allow-Origin": "*"})
        if "fonts.googleapis.com" in u: return rq.fulfill(body=FONT(MONO_CSS) if "JetBrains" in u else "", content_type="text/css", headers={"Access-Control-Allow-Origin": "*"})
        EXT[who].append(u)
        return rq.abort()
    return r


# 원본에서 눈에 보이는 눌러지는 것(화면 px · 가운데) -- 같은 자리 이름이 겹치면 하나만
JS_TARGETS = """(top) => { const out = [], seen = new Set();
  const q = 'button, a[href], summary, input:not([type=hidden]), select, textarea, [role=button], [role=tab], .pnl-tk .it, [data-mt-go], [data-mtgo], .nw-item, .nw-chip';
  for (const e of document.querySelectorAll(q)) {
    const r = e.getBoundingClientRect(), cs = getComputedStyle(e);
    if (r.width < 4 || r.height < 4 || cs.visibility === 'hidden' || cs.pointerEvents === 'none') continue;
    const cx = r.left + Math.min(r.width / 2, 40), cy = r.top + r.height / 2;
    if (cy < top || cy > innerHeight - 4 || cx < 0 || cx > innerWidth - 16) continue;
    const hit = document.elementFromPoint(cx, cy); if (!hit || !(hit === e || e.contains(hit) || hit.contains(e))) continue;   // 덮여 있으면(팝업 아래 등) 안 누른다
    const t = (e.getAttribute('aria-label') || e.title || e.textContent || e.value || e.placeholder || '').replace(/\\s+/g, ' ').trim().slice(0, 24);
    const key = `${e.tagName}#${e.id}.${[...e.classList].slice(0, 2).join('.')}|${t}|${JSON.stringify(e.dataset).slice(0, 50)}`;
    if (seen.has(key)) continue; seen.add(key);
    out.push({ key, t, x: cx, y: cy, w: r.width, h: r.height });
  }
  return out; }"""
TOP_EXCLUDE = ('"lines":',)   # 선 주문 LONG·SHORT 단추 -- rtui 는 ?orders=1 일 때만(기본 = «주문 = 원래 화면» 링크) · 주문 층은 ord_e2e.py 가 맡는다


# 알려진 미이식(단추 모양만 -- 반응 없음을 따로 센다): 틱 보기(tick_charts.js 5분할 틱 차트) · 차트 전체화면(fp-wide 배치·떠 있는 도구 막대·오른쪽 서랍)
KNOWN = ('"view":"tick"', "fpWideBtn", "snapAcctRefresh")   # + 계좌 카드 머리(강제 조회 단추 · 순자산 줄 · 요약 알약 -- acc.rs 머리 주석)


def shot(pg):
    return Image.open(io.BytesIO(pg.screenshot(scale="css", timeout=180000))).convert("L")


def noise(pg, n=4, gap=350):
    m = None; a = shot(pg)
    for _ in range(n):
        pg.wait_for_timeout(gap); b = shot(pg)
        d = ImageChops.difference(a, b).point(lambda v: 255 if v > 12 else 0)
        m = d if m is None else ImageChops.lighter(m, d); a = b
    return m.filter(ImageFilter.MaxFilter(9)), a


def changed(a, b, mask):
    d = ImageChops.difference(a, b).point(lambda v: 255 if v > 12 else 0)
    d = ImageChops.subtract(d, mask)
    return sum(d.histogram()[255:])


# rtui = 캔버스 하나 -- 스크린샷(소프트웨어 GL 에서 장당 2~8초) 대신 페이지 안에서 캔버스를 폭 960 으로 줄여 읽고 비교(?pdb=1 preserveDrawingBuffer) · 수 = CSS px 넓이로 환산
RT_CAP = """(() => { const G = {}; let M = null;
  const cap = () => { const c = document.getElementById('c'), W = 960, H = Math.round(c.height * W / c.width), o = new OffscreenCanvas(W, H), x = o.getContext('2d', { willReadFrequently: true });
    x.drawImage(c, 0, 0, W, H); const d = x.getImageData(0, 0, W, H).data, g = new Uint8Array(W * H); for (let i = 0, j = 0; j < g.length; i += 4, j++) g[j] = (d[i] * 3 + d[i + 1] * 6 + d[i + 2]) / 10; return { g, W, H, k: (c.clientWidth / W) ** 2 }; };
  window.__cap = (n) => { G[n] = cap(); return 0; };
  window.__noise = (n) => { const a = G[n + 0], m = new Uint8Array(a.g.length); for (let s = 1; G[n + s]; s++) { const p = G[n + (s - 1)].g, q = G[n + s].g; for (let i = 0; i < m.length; i++) if (Math.abs(p[i] - q[i]) > 12) m[i] = 1; }
    const W = a.W, out = new Uint8Array(m.length); for (let i = 0; i < m.length; i++) if (m[i]) { const x = i % W, y = (i / W) | 0; for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) { const xx = x + dx, yy = y + dy; if (xx >= 0 && xx < W && yy >= 0 && yy < a.H) out[yy * W + xx] = 1; } }
    M = out; return 0; };
  window.__diff = (a, b) => { const p = G[a], q = G[b]; let n = 0; for (let i = 0; i < p.g.length; i++) if (Math.abs(p.g[i] - q.g[i]) > 12 && !(M && M[i])) n++; return Math.round(n * p.k); }; })()"""


class Side:
    """한 화면(원본 js 또는 rtui) -- 누르기·반응 재기"""
    def __init__(self, br, who, w, h, d, z):
        self.who, self.z = who, z
        # rtui = 진짜 창(배율 = 크로미움 --force-device-scale-factor · 창 = --window-size) -- 플레이라이트 배율 흉내(device_scale_factor)는 devicePixelContentBoxSize 를 CSS 크기로 둬
        #   eframe 캔버스가 CSS 해상도인 채 점 = CSS/배율이 되어 화면이 배율만큼 커져 잘린다(흉내만의 일 -- 진짜 배율 2 에선 캔버스 3840·배치 1785 정상 · 11-29 확인)
        self.c = br.new_context(**({"no_viewport": True} if who == "rt" else {"viewport": {"width": w, "height": h}, "device_scale_factor": d}), service_workers="block", timezone_id="Asia/Seoul", locale="ko-KR")
        self.c.route("**/*", route(who)); self.c.add_init_script(fakesrv.clock(t_ms))
        self.pg = self.c.new_page(); self.errs = []; self.pops = 0
        self.c.on("page", lambda q: setattr(self, "pops", self.pops + 1))   # 새 탭(기사 링크 등) = 반응(바깥 주소는 막혀 빈 탭)
        self.pg.on("pageerror", lambda e: self.errs.append(str(e)[:200]))
        self.pg.on("console", lambda m: self.errs.append(m.text[:200]) if m.type == "error" and "panicked" in m.text else None)
        self.pg.on("websocket", lambda ws: EXT[who].append(ws.url) if urlparse(ws.url).hostname != "127.0.0.1" else None)
        if who == "js":
            self.pg.goto(base + "/dashboard/live/", wait_until="domcontentloaded"); self.pg.wait_for_timeout(9000)
            self.pg.evaluate("scrollTo(0, 10)"); self.pg.wait_for_timeout(300)   # 원본 첫 흐름(load 때 카드 고정 0~10 흔들림) = rtui LOCK_Y 10
        else:
            self.pg.goto(base + f"/rtweb/index.html?asset=eth&pdb=1&ws=ws://127.0.0.1:{base.rsplit(':', 1)[1]}/nows/{{sym}}@trade")   # 풋프린트 @trade 직결도 127.0.0.1(없는 경로 -- 끊김)
            self.pg.wait_for_function("window.rtui && !isNaN(rtui.first_paint()[1])", timeout=90000); self.pg.wait_for_timeout(7000)
            self.pg.evaluate("rtui.page_scroll(10)"); self.pg.wait_for_timeout(300)   # fit1 밖 rtui 첫 흐름 = 카드 위(62) -- 원본과 같은 흐름 10 으로
            self.pg.evaluate(RT_CAP)
            fr = self.pg.evaluate("new Promise((ok) => { let n = 0; const t = performance.now(); const f = () => { n++; if (performance.now() - t < 1500) requestAnimationFrame(f); else ok(1500 / n); }; requestAnimationFrame(f); })")
            self.settle = max(450, round(3 * fr))   # 소프트웨어 GL 한 장 시간 × 3(4K 는 한 장 300ms+)
        self.noise()

    def noise(self, n=4):
        if self.who == "js": self.mask, _ = noise(self.pg, n); return
        for s in range(n + 1): self.pg.evaluate(f"__cap('n{s}')"); self.pg.wait_for_timeout(max(350, self.settle // 2))
        self.pg.evaluate("__noise('n')")

    def settle_scroll(self, most=30000):
        """흐름이 0.6초 동안 안 바뀔 때까지(최대 most ms)"""
        t, y = time.time(), None
        while (time.time() - t) * 1000 < most:
            self.pg.wait_for_timeout(600); y2 = self.scroll_y()
            if y is not None and abs(y2 - y) < 0.5: return
            y = y2

    def scroll_y(self):
        return self.pg.evaluate("scrollY") if self.who == "js" else json.loads(self.pg.evaluate("rtui.page_boxes()"))["y"]

    def act(self, f, settle=450):
        """f(pg, z) 한 뒤 반응: (픽셀 수, 새 요청 수, 흐름 바뀜)"""
        n0, y0, p0 = len(LOG), self.scroll_y(), self.pops
        if self.who == "js":
            a = shot(self.pg); f(self.pg, self.z); self.pg.wait_for_timeout(settle); b = shot(self.pg)
            px = changed(a, b, self.mask)
        else:
            self.pg.evaluate("__cap('a')"); f(self.pg, self.z); self.pg.wait_for_timeout(max(settle, self.settle)); self.pg.evaluate("__cap('b')")
            px = self.pg.evaluate("__diff('a', 'b')")
        return px, len(LOG) - n0, abs(self.scroll_y() - y0) > 2 or self.pops > p0   # 셋째 = 흐름 바뀜 또는 새 탭

    def click(self, x, y):
        """먼저 그 자리에 올려 둔 뒤(호버 모양은 반응에서 뺀다) 누른다"""
        self.pg.mouse.move(x * self.z, y * self.z); self.pg.wait_for_timeout(250 if self.who == "js" else self.settle)
        return self.act(lambda pg, z: pg.mouse.click(x * z, y * z))

    def esc(self):
        self.pg.mouse.move(2, 400 * self.z); self.pg.keyboard.press("Escape"); self.pg.wait_for_timeout(250)


def rt_react(r): return r[0] > 200 or r[2]   # rtui 는 흔들림을 빼고 나면 반응 없음 = 0~14(실측) -- 단추 색만 바뀌는 작은 반응(860·1472)도 반응
def react(r, k=1.0): return r[0] > 800 * max(1.0, k) or r[2]   # 바뀐 넓이(CSS px · 가만히 둔 흔들림 뺌) 800×(창 넓이 ÷ 1920×1080 · 1 이상) 이상 또는 흐름 -- 800 미만 = 호버 꼬리·커서 깜빡임(실측 160~670 · 4K 는 1000 대) · 요청 수(r[1])는 적어만 둔다(두 화면 모두 폴링이 섞인다)


def run(p, br, name, vw, vh, d):
    z = zoom_of(vw, vh)
    lw, lh = round(vw / z), round(vh / z)
    res = {"size": name, "vw": vw, "vh": vh, "dpr": d, "z": round(z, 4), "logical": [lw, lh], "layout": [], "clicks": [], "gestures": []}
    print(f"  {name}: 원본 여는 중", flush=True); js = Side(br, "js", lw, lh, d * z, 1.0)
    rbr = p.chromium.launch(args=ARGS + [f"--force-device-scale-factor={d}", f"--window-size={vw},{vh}"])
    print(f"  {name}: rtui 여는 중", flush=True); rt = Side(rbr, "rt", vw, vh, d, z)
    iw = rt.pg.evaluate("[innerWidth, innerHeight, devicePixelRatio]")
    if [round(iw[0]), round(iw[1])] != [vw, vh] or abs(iw[2] - d) > 0.01: res["layout"].append(f"rtui 창이 {iw} (기대 {vw}×{vh}·배율 {d})")
    print(f"  {name}: 누르기 시작 (rtui 한 장 기다림 {rt.settle}ms)", flush=True)
    # ── 자리: rtui 누르기 상자·카드가 창 안 · 원본 상자와 같은 자리 ──
    pb, th = json.loads(rt.pg.evaluate("rtui.page_boxes()")), json.loads(rt.pg.evaluate("rtui.test_hits()"))
    res["rt_zoom"] = pb.get("z", 1.0)
    if abs(pb.get("z", 1.0) - z) > 0.01: res["layout"].append(f"확대 비율 {pb.get('z')} ≠ 기대 {z:.3f}")
    for hname, arr in (("inp", th["inp"]), ("tabs", th["tabs"])):
        for hx in arr:
            if hx[0] < -1 or hx[1] < -1 or (hx[0] + hx[2]) * z > vw + 1 or (hx[1] + hx[3]) * z > vh + 1: res["layout"].append(f"{hname} {hx[4]} 창 밖 {[round(v) for v in hx[:4]]}")
    for k in ("fpCard", "chart", "s1", "mc", "fc", "mth"):
        b = pb["boxes"].get(k)
        if b and (b[0] + b[2]) * z > vw + 1: res["layout"].append(f"{k} 오른쪽이 창 밖 {[round(v) for v in b]} (창 {vw}·확대 {z:.3f})")
    jb = js.pg.evaluate("""() => { const R = (q) => { const e = document.querySelector(q); if (!e) return null; const r = e.getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; };
        return { fpCard: R('#fpCard'), chart: R('#candleSvgSnapshot'), bell: R('#notifyCenterBtn'), ind: R('#fpLineSwitch'), sw: document.documentElement.scrollWidth, iw: innerWidth }; }""")
    if pb["boxes"].get("fpCard") and jb["fpCard"]:
        a, e = pb["boxes"]["fpCard"], jb["fpCard"]
        if abs(a[2] - e[2]) > 1 or abs(a[3] - e[3]) > 1: res["layout"].append(f"풋프린트 카드 크기 rtui {a[2]:.0f}×{a[3]:.0f} vs 원본 {e[2]:.0f}×{e[3]:.0f}")
    rt.pg.screenshot(path=str(OUT / f"{name}_rt.png"), timeout=180000); js.pg.screenshot(path=str(OUT / f"{name}_js.png"), timeout=180000)

    # ── 누르기 ──
    def sweep(section, top):
        ts = [t for t in js.pg.evaluate(JS_TARGETS, top) if not any(x in t["key"] for x in TOP_EXCLUDE)]
        for t in ts:
            try: rj = js.click(t["x"], t["y"]); rr = rt.click(t["x"], t["y"])
            except Exception as e: res["clicks"].append({"sec": section, "key": t["key"], "t": t["t"], "x": round(t["x"]), "y": round(t["y"]), "js": [0, 0, False], "rt": [0, 0, False], "err": str(e)[:120]}); continue
            res["clicks"].append({"sec": section, "key": t["key"], "t": t["t"], "x": round(t["x"]), "y": round(t["y"]), "js": list(rj), "rt": list(rr)})
            js.esc(); rt.esc()
            undo(js, t); undo(rt, t)

    def undo(s, t):   # 상태를 처음처럼(코인 · 보기 · 봉 · 잠금 · 흐름 · 테마 · 전체화면) -- 두 화면 모두 진짜 누르기로
        if any(x in t["key"] for x in ("themeToggle", "fpWideBtn", "fpLockBtn", "지표 방향")): s.pg.mouse.click(t["x"] * s.z, t["y"] * s.z); s.pg.wait_for_timeout(200); s.esc()
        if s.who == "js":
            s.pg.evaluate("""() => { const c = (q) => { const e = document.querySelector(q); if (e && !e.classList.contains('active')) e.click(); };
                c('#snapshotAssetTabs .asset-tab[data-asset="eth"]'); c('[data-view="fp"]'); c('[data-bars="36"]');
                if (!document.documentElement.classList.contains('fp-lock')) fpLockSet(true); scrollTo(0, 10); }""")
        else:
            pb = json.loads(s.pg.evaluate("rtui.page_boxes()"))
            if not pb["lock"]:
                s.pg.evaluate("rtui.page_scroll(0)"); s.pg.wait_for_timeout(150)
                l = pb["boxes"]["lock"]; s.pg.mouse.click((l[0] + 20) * s.z, (l[1] + 20) * s.z); s.pg.wait_for_timeout(600)
            hits = {h[4]: h for h in json.loads(s.pg.evaluate("rtui.test_hits()"))["inp"] + json.loads(s.pg.evaluate("rtui.test_hits()"))["tabs"]}
            for n in ("Tab:eth", "View:fp", "Win:M5"):
                h = hits.get(n)
                if h: s.pg.mouse.click((h[0] + h[2] / 2) * s.z, (h[1] + h[3] / 2) * s.z); s.pg.wait_for_timeout(120)
            s.pg.evaluate("rtui.page_scroll(10)")
        s.pg.mouse.move(2, 400 * s.z)
        s.pg.wait_for_timeout(200)

    if not GEST: sweep("top", 0)
    # ── 몸짓: 차트 위 호버·휠·끌기 · Ctrl+휠(브라우저 확대 막지 않음) · Ctrl+=(egui 자체 확대 없음) ──
    c = jb["chart"]; px, py = c[0] + c[2] * 0.35, c[1] + c[3] * 0.45
    for gname, f in (("호버(차트)", lambda pg, z: pg.mouse.move(px * z, py * z)),
                     ("휠(차트 줌)", lambda pg, z: (pg.mouse.move(px * z, py * z), pg.mouse.wheel(0, -400))),
                     ("끌기(차트 옮김)", lambda pg, z: (pg.mouse.move(px * z, py * z), pg.mouse.down(), pg.mouse.move((px + 180) * z, py * z, steps=8), pg.mouse.up()))):
        rj, rr = js.act(f, 600), rt.act(f, 600)
        res["gestures"].append({"g": gname, "js": list(rj), "rt": list(rr)})
        js.pg.mouse.move(2, 400); rt.pg.mouse.move(2, 400 * z)
    for s in (js, rt):   # Ctrl+휠: 페이지가 기본 동작을 막으면(defaultPrevented) 브라우저 확대가 안 된다
        s.pg.evaluate("window.__wp = null; (document.getElementById('c') || window).addEventListener('wheel', (e) => { if (e.ctrlKey) window.__wp = e.defaultPrevented; })")   # rtui = 캔버스에 뒤로 단 처리기(eframe 이 전파를 멈춘다)
        s.pg.mouse.move(px * s.z, py * s.z); s.pg.keyboard.down("Control"); s.pg.mouse.wheel(0, -100); s.pg.keyboard.up("Control"); s.pg.wait_for_timeout(300)
    res["gestures"].append({"g": "Ctrl+휠 막음(브라우저 확대)", "js": js.pg.evaluate("window.__wp"), "rt": rt.pg.evaluate("window.__wp")})
    # Ctrl+=: 헤드리스 키로는 브라우저 확대가 안 일어난다 -- 화면이 통째로 바뀌면 egui 자체 확대(브라우저 확대와 겹쳐 두 번 커지던 것)
    rt.pg.mouse.move(2, 400 * z)
    zr = rt.act(lambda pg, z: pg.keyboard.press("Control+Equal"), 900)
    res["gestures"].append({"g": "Ctrl+= 뒤 rtui 화면 바뀜(egui 자체 확대)", "js": None, "rt": list(zr)})
    rt.pg.keyboard.press("Control+Minus"); rt.pg.wait_for_timeout(300)

    if HOVER:   # 원본 그림 툴팁(.fp-tip · [data-tip] -- 브라우저 title 툴팁은 헤드리스 화면에 안 그려져 못 잰다): 빈 자리에서 그 위로 옮겨 반응
        js.esc(); rt.esc()
        seen = set()
        for t in js.pg.evaluate("""() => [...document.querySelectorAll('.fp-tip, [data-tip]')].map((e) => { const r = e.getBoundingClientRect();
                return { t: (e.getAttribute('aria-label') || e.dataset.tip || e.textContent || '').replace(/\\s+/g, ' ').trim().slice(0, 24), x: r.left + Math.min(r.width / 2, 30), y: r.top + r.height / 2, w: r.width, h: r.height }; })
              .filter((q) => q.w > 4 && q.h > 4 && q.y > 70 && q.y < innerHeight - 4)"""):
            k = (round(t["x"] / 8), round(t["y"] / 8))
            if k in seen: continue
            seen.add(k)
            f = lambda pg, z, t=t: pg.mouse.move(t["x"] * z, t["y"] * z)
            rj, rr = js.act(f, 700), rt.act(f, 700)
            res["hovers"] = res.get("hovers", []) + [{"t": t["t"], "x": round(t["x"]), "y": round(t["y"]), "js": list(rj), "rt": list(rr)}]
            js.pg.mouse.move(2, 400); rt.pg.mouse.move(2, 400 * z); js.pg.wait_for_timeout(200); rt.pg.wait_for_timeout(rt.settle)
    if CARDS:   # 카드 넷: 레일로 가서(두 화면 같은 흐름) 그 안 전부
        for n, sec in [q for q in ((1, "Macro"), (2, "News"), (3, "Option"), (4, "Account")) if not CARD or q[1] == CARD]:
            rail = js.pg.evaluate(f"(() => {{ const r = document.querySelectorAll('#cardRail button')[{n}].getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }})()")
            for s in (js, rt): s.pg.mouse.click(rail[0] * s.z, rail[1] * s.z)
            for s in (js, rt): s.settle_scroll()   # 부드러운 이동이 멈출 때까지(소프트웨어 GL 은 한 장이 느려 2.5초로는 가는 중이었다)
            res.setdefault("rail_y", {})[sec] = [js.scroll_y(), rt.scroll_y()]
            js.noise(3); rt.noise(3)
            ts = [t for t in js.pg.evaluate(JS_TARGETS, 64)]
            for t in ts:
                rj = js.click(t["x"], t["y"]); rr = rt.click(t["x"], t["y"])
                res["clicks"].append({"sec": sec, "key": t["key"], "t": t["t"], "x": round(t["x"]), "y": round(t["y"]), "js": list(rj), "rt": list(rr)})
                js.esc(); rt.esc()
                y0 = res["rail_y"][sec]
                if abs(js.scroll_y() - y0[0]) > 2: js.pg.evaluate(f"scrollTo(0, {y0[0]})")
                if abs(rt.scroll_y() - y0[1]) > 2: rt.pg.evaluate(f"rtui.page_scroll({y0[1]})")
    res["errs"] = {"js": js.errs[:5], "rt": rt.errs[:5]}
    js.c.close(); rt.c.close(); rbr.close()
    return res


def summarize(r, w, h, secs=None):
    """한 크기 → 표 한 줄(+ 어긋난 것). 이미 켜진 단추(.active·.on)를 다시 누른 것 = 원본만 다시 그리는 일이라 따로 센다"""
    k = w * h / (1920 * 1080)
    miss0 = [c for c in r["clicks"] if react(c["js"], k) and not rt_react(c["rt"])]
    known = [c for c in miss0 if any(q in c["key"] for q in KNOWN)]
    again = [c for c in miss0 if c not in known and any(q in c["key"].split("|")[0] for q in (".active", ".on"))]
    miss = [c for c in miss0 if c not in known and c not in again]
    g = {x["g"]: x for x in r["gestures"]}
    gmiss = [q for q, x in g.items() if isinstance(x["js"], list) and react(x["js"], k) and not rt_react(x["rt"])]
    wheel_blocked = g["Ctrl+휠 막음(브라우저 확대)"]["rt"] is True
    zoom_bad = g["Ctrl+= 뒤 rtui 화면 바뀜(egui 자체 확대)"]["rt"][0] > 0.3 * w * h   # 통째 확대 = 화면 대부분 · 앞 몸짓(끌기) 꼬리 그림은 작다
    hv = r.get("hovers", []); hm = [q for q in hv if react(q["js"], k) and not rt_react(q["rt"])]
    row = (r["size"], len(r["clicks"]), sum(react(c["js"], k) for c in r["clicks"]), len(miss), len(r["layout"]), gmiss, wheel_blocked, zoom_bad)
    print(f"{r['size']}: 누름 {row[1]} · 원본 반응 {row[2]} · rtui 반응 없음 {len(miss)}(+ 미이식 {len(known)} · 켜진 단추 다시 {len(again)}) · 자리 문제 {row[4]} · 몸짓 반응 없음 {gmiss} · Ctrl+휠 막음 {wheel_blocked} · Ctrl+= 확대 {zoom_bad}"
          + (f" · 호버 {len(hv)} 중 rtui 안 뜸 {len(hm)}" if hv else "") + (f" · {secs:.0f}초" if secs else ""), flush=True)
    for c in miss0: print(f"   {'✗' if c in miss else '·'} [{c['sec']}] {c['t']!r} ({c['x']},{c['y']}) js {c['js']} rt {c['rt']} {c['key'][:70]}")
    for s in r["layout"]: print("   ✗ 자리", s)
    ce = [c for c in r["clicks"] if c.get("err")]
    if ce: print(f"   ! 누르기 시간 넘김 {len(ce)}: {[c['t'] for c in ce]}")
    for q in hm: print(f"   ✗ 호버 {q['t']!r} ({q['x']},{q['y']}) js {q['js'][0]} rt {q['rt'][0]}")
    if r["errs"]["rt"]: print("   ✗ rtui 오류", r["errs"]["rt"])
    return row


if "--table" in sys.argv:   # 받아 둔 결과(<out>/sweep_*.json)만 다시 표로
    rows = [summarize(json.loads((OUT / f"sweep_{n}.json").read_text()), w, h) for n, w, h, d in SIZES if (OUT / f"sweep_{n}.json").exists() and (not ONLY or n in ONLY)]
    sys.exit(1 if sum(r[3] + r[4] + len(r[5]) + r[6] + r[7] for r in rows) else 0)

with sync_playwright() as p:
    br = p.chromium.launch(args=ARGS)
    rows = []
    for name, w, h, d in SIZES:
        if ONLY and name not in ONLY: continue
        t0 = time.time()
        try: r = run(p, br, name, w, h, d)
        except Exception as e:   # 한 크기가 넘어져도(4K 원본 스크린샷 시간 넘김 등) 나머지 크기는 돈다
            print(f"{name}: 실패 {str(e)[:200]}", flush=True); rows.append((name, 0, 0, 1, 0, [], False, False)); continue
        r["dist"] = (WT / "rtui/dist/VERSION").read_text().strip()   # 이 크기를 연 묶음(빌드가 돌던 중 바뀌었을 수 있다 -- 연 뒤 읽음)
        (OUT / f"sweep_{name}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
        rows.append(summarize(r, w, h, time.time() - t0))
    br.close()
print("127.0.0.1 밖 요청 -- rtui", len(EXT["rt"]), EXT["rt"][:3], "· 원본(참고 -- 바이낸스 직결)", len(EXT["js"]))
bad = sum(r[3] + r[4] + len(r[5]) + r[6] + r[7] for r in rows) + len(EXT["rt"])
sys.exit(1 if bad else 0)
