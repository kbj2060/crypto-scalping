"""기기별 갈라 보내기 끝까지 시험(docs/rtui_device_split_design_20261129.md): 진짜 rtserve 실행 파일(127.0.0.1 · REST·허브 없음) + 헤드리스 크로미움으로
서버 302(쿠키 → Sec-CH-UA-Mobile → UA) 와 두 화면 head 교정 줄(matchMedia 720·세로·pointer:coarse)을 지난 «최종 pathname» 표를 낸다.
뿌리 = 임시 폴더(작업 폴더의 dashboard/live 복사 + rtui/index.html 을 build.sh 처럼 rtui/dist/index.html 로 -- 웹어셈블리 묶음은 없어도 된다: 받으러 가는지만 센다).
--strip = 교정 줄 둘을 뺀 판(양성 대조: 표가 틀려야 = 종료 1). 종료 0 = 표 전부 맞음.
실행: unshare -rn bash -c 'ip link set lo up; python3 -I rtserve/tools/ui_split_e2e.py <worktree> [--strip]'   (먼저 cargo build --release · rtserve/target/release/rtserve)"""
import os, pathlib, re, shutil, socket, subprocess, sys, tempfile, time
from playwright.sync_api import sync_playwright

W = pathlib.Path(sys.argv[1]).resolve()
STRIP = "--strip" in sys.argv
BIN = pathlib.Path("/var/tmp/rt-target/ws/release/rtserve")  # 작업공간 빌드 폴더(.cargo/config.toml)
WIN = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
IPHONE = "Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1"
ANDROID = "Mozilla/5.0 (Linux; Android 14; SM-S921N) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36"
IPAD_MAC = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Safari/605.1.15"
SPLIT_LINE = re.compile(r"^.*<script(?: id=\"ui-split\" data-on=\"0\")?>if\(.*location\.replace\(.*</script>\n", re.M)

root = pathlib.Path(tempfile.mkdtemp(prefix="uisplit_"))
shutil.copytree(W / "dashboard/live", root / "dashboard/live")
(root / "rtui/dist").mkdir(parents=True)
(root / "rtui/dist/index.html").write_text((W / "rtui/index.html").read_text().replace("./dist/", "./"))
for f in (root / "dashboard/live/index.html", root / "rtui/dist/index.html"):
    t = f.read_text()
    n = len(SPLIT_LINE.findall(t))
    assert n == 1, f"{f}: 교정 줄 {n}개"
    if STRIP:
        f.write_text(SPLIT_LINE.sub("", t))


def serve(split):
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = {"PATH": "/usr/bin:/bin", "RTSERVE_ROOT": str(root), "RTSERVE_ADDR": f"127.0.0.1:{port}", "DASHBOARD_ASSETS": "eth", "RTSERVE_UI_SPLIT": split}
    p = subprocess.Popen([str(BIN)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close(); break
        except OSError:
            time.sleep(0.05)
    return p, f"http://127.0.0.1:{port}"


# (이름, 켬/끔, 시작 주소, UA, 폭×높이, 터치·모바일, 쿠키, 기대 최종 pathname)
CASES = [
    ("데스크톱 1920×1080", "1", "/", WIN, (1920, 1080), False, None, "/rtweb/"),
    ("⭐데스크톱 UA + 폭 700 → JS", "1", "/", WIN, (700, 900), False, None, "/dashboard/live/"),
    ("데스크톱 UA 세로 1080×1920", "1", "/", WIN, (1080, 1920), False, None, "/dashboard/live/"),
    ("아이패드-맥 UA 가로 1366×1024 터치", "1", "/", IPAD_MAC, (1366, 1024), True, None, "/dashboard/live/"),
    ("아이폰 390×844", "1", "/", IPHONE, (390, 844), True, None, "/dashboard/live/"),
    ("안드로이드 412×915", "1", "/", ANDROID, (412, 915), True, None, "/dashboard/live/"),
    ("⭐쿠키 ui=rust + 아이폰 → rtui 유지", "1", "/", IPHONE, (390, 844), True, "rust", "/rtweb/"),
    ("쿠키 ui=js + 데스크톱 1920", "1", "/", WIN, (1920, 1080), False, "js", "/dashboard/live/"),
    ("/dashboard/live/ 직접 · 1920", "1", "/dashboard/live/", WIN, (1920, 1080), False, None, "/rtweb/"),
    ("/rtweb/ 직접 · 폭 700", "1", "/rtweb/", WIN, (700, 900), False, None, "/dashboard/live/"),
    ("쿠키 ui=rust + /dashboard/live/ 직접 · 아이폰", "1", "/dashboard/live/", IPHONE, (390, 844), True, "rust", "/dashboard/live/"),
    ("아이폰 /?ui=rust → 쿠키 → rtui", "1", "/?ui=rust", IPHONE, (390, 844), True, None, "/rtweb/"),
    ("끔(RTSERVE_UI_SPLIT=0) 데스크톱 1920 → JS 고정", "0", "/", WIN, (1920, 1080), False, None, "/dashboard/live/"),
    ("끔 · /rtweb/ 직접 1920", "0", "/rtweb/", WIN, (1920, 1080), False, None, "/rtweb/"),
]

bad = []
with sync_playwright() as pw:
    br = pw.chromium.launch(args=["--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"])
    srv = {s: serve(s) for s in ("1", "0")}
    print(f"{'시험':44} 기대               최종               rtui 묶음 요청 · 쿠키")
    for name, split, start, ua, (w, h), touch, cookie, want in CASES:
        base = srv[split][1]
        ctx = br.new_context(user_agent=ua, viewport={"width": w, "height": h}, has_touch=touch, is_mobile=touch and ua != IPAD_MAC)
        if cookie:
            ctx.add_cookies([{"name": "ui", "value": cookie, "url": base}])
        reqs = []
        ctx.on("request", lambda r: reqs.append(r.url))
        pg = ctx.new_page()
        pg.goto(base + start)
        pg.wait_for_timeout(1200)
        got = pg.evaluate("location.pathname")
        # rtui 묶음(VERSION · rtui-*.js · wasm)을 받으러 갔나 -- 교정으로 JS 로 넘어간 경우엔 0 이어야(«wasm 받기 전에»)
        bundle = sum(1 for u in reqs if re.search(r"/rtweb/(VERSION|rtui-[^/]*\.(js|wasm))", u))
        ck = next((c["value"] for c in ctx.cookies() if c["name"] == "ui"), "-")
        ok = got == want
        print(f"{'✓' if ok else '✗'} {name:42} {want:18} {got:18} {bundle} · {ck}")
        if not ok:
            bad.append(name)
        ctx.close()
    br.close()
    for p, _ in srv.values():
        p.terminate()
shutil.rmtree(root)
print(("교정 줄 뺀 판 · " if STRIP else "") + (f"틀림 {len(bad)}/{len(CASES)}: {bad}" if bad else f"전부 맞음 {len(CASES)}/{len(CASES)}"))
sys.exit(1 if bad else 0)
