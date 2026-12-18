//! 기능 시험: 앱을 창 없이 통째로 돌린다(egui Context::run_ui) -- 진짜 화면 코드·진짜 접착(HTTP)·127.0.0.1 가짜 서버(tests/fake/api = rtui 시험 입력으로 지은 값).
//! 손가락 = 포인터 사건(누르기·떼기·끌기·길게 누르기·휠). 디버그 빌드라 egui 단언(같은 위젯 두 번 등)도 죽음으로 잡힌다.
//!     cargo test -p rtapp e2e -- --nocapture
//! ponytail: 두 손가락 벌리기는 pinch_wheel 단위 시험 + 휠 사건으로 대신한다(Touch 사건 합성은 안 함) · 그림이 «맞게» 보이는지는 못 본다(죽음·상태·요청만)
use super::*;
use egui::{Event, Pos2, Rect};
use std::io::{Read, Write};
use std::sync::{Arc, Mutex};

type Log = Arc<Mutex<Vec<String>>>;

/// 가짜 서버: /api/<이름>?… → tests/fake/api/<이름>(없으면 404 · 소켓 올리기도 404) → (주소, 받은 경로들)
fn serve() -> (String, Log) {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let (base, log) = (format!("http://{}", l.local_addr().unwrap()), Log::default());
    let lg = log.clone();
    std::thread::spawn(move || for s in l.incoming() {
        let (Ok(mut s), lg) = (s, lg.clone()) else { continue };
        std::thread::spawn(move || {
            let mut buf = [0u8; 8192];
            let mut n = s.read(&mut buf).unwrap_or(0);
            // 올리기: 본문이 다 올 때까지(머리 끝 + Content-Length)
            let want = |t: &str| t.find("\r\n\r\n").map(|h| h + 4 + t.to_lowercase().split("content-length:").nth(1).and_then(|v| v.lines().next()?.trim().parse::<usize>().ok()).unwrap_or(0));
            while want(&String::from_utf8_lossy(&buf[..n])).is_none_or(|w| n < w) && n < buf.len() { match s.read(&mut buf[n..]) { Ok(k) if k > 0 => n += k, _ => break } }
            let q = String::from_utf8_lossy(&buf[..n]).to_string();
            let path = q.split_whitespace().nth(1).unwrap_or("").to_string();
            lg.lock().unwrap().push(if q.starts_with("POST") { format!("POST {path} {}", q.split("\r\n\r\n").nth(1).unwrap_or("")) } else { path.clone() });
            let name = path.trim_start_matches("/api/").split('?').next().unwrap_or("").to_string();
            let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fake/api").join(&name);
            let body = if q.to_lowercase().contains("upgrade: websocket") || name.contains("..") { None } else { std::fs::read(file).ok() };
            // 주문 주소(rtui/compare/ord_e2e.py 가짜 서버와 같은 모양) · 계좌에 주문 심볼을 붙인다(없으면 주문 층이 «이 코인은 주문 없음»)
            let j = |v: serde_json::Value| Some(v.to_string().into_bytes());
            let body = match name.as_str() {
                "binance-account" => body.map(|b| { let mut v: serde_json::Value = serde_json::from_slice(&b).unwrap(); v["exec_symbols"] = serde_json::json!({"eth": "ETHUSDC"}); v.to_string().into_bytes() }),
                "manual-entry/status" => j(if path.contains("asset=") { serde_json::json!({"wait_list": []}) } else { serde_json::json!({"state": {"phase": "idle"}}) }),
                "manual-entry/preview" => j(serde_json::json!({"ok": true, "plan": {"quantity": 0.25, "target_leverage": 10, "leverage_steps": [5, 10, 20, 25, 50], "projection": {"equity_usdt": 1000}}})),
                "manual-entry/submit" => { lg.lock().unwrap().push(format!("SUBMIT {}", q.split_whitespace().next().unwrap_or(""))); j(serde_json::json!({"ok": true, "state": {"side": "LONG", "asset": "eth", "kind": "entry", "quantity": 0.25, "phase": "submitting", "filled": 0}})) }
                _ => body,
            };
            let post_echo = q.starts_with("POST") && !name.starts_with("manual-");
            // 올리기 답: 오답노트 = 보낸 줄에 id 를 붙여 · 메모 = 저장 시각
            let body = if post_echo { let mut v: serde_json::Value = serde_json::from_str(q.split("\r\n\r\n").nth(1).unwrap_or("")).unwrap_or_default(); v["id"] = 77.into(); v["at"] = 1.into(); Some(v.to_string().into_bytes()) } else { body };
            let (code, body) = body.map_or((404, b"{}".to_vec()), |b| (200, b));
            let _ = write!(s, "HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            let _ = s.write_all(&body);
        });
    });
    (base, log)
}

struct Rig { ctx: egui::Context, app: App, t: f64, size: egui::Vec2, log: Log, mouse: bool, /** 앱이 열려고 한 주소(기사 열기) */ opened: Vec<String>, /** below 가 멈춘 자리 */ at: Pos2 }
const PORT: egui::Vec2 = vec2(412.0, 915.0);

impl Rig {
    fn new(live: bool, size: egui::Vec2, tab: usize) -> Rig {
        let ctx = egui::Context::default();
        let (cfg, log) = if live { let (api, log) = serve(); (Some(glue::Cfg { api, trade_ws: None, headers: vec![] }), log) } else { (None, Log::default()) };
        let app = make(&ctx, cfg, None, tab);
        let mut r = Rig { ctx, app, t: 1.0, size, log, mouse: false, opened: vec![], at: Pos2::ZERO };
        r.frames(3);
        r
    }
    fn frame(&mut self, events: Vec<Event>) {
        let raw = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.size)), time: Some(self.t), events, focused: true, ..Default::default() };
        self.t += 1.0 / 60.0;
        let app = &mut self.app;
        let mut out = self.ctx.run_ui(raw, |ui| app.frame(ui, None));
        out.textures_delta.clear(); // 그리지 않는다(글꼴 판을 올릴 화면이 없다)
        for c in &out.platform_output.commands { if let egui::OutputCommand::OpenUrl(o) = c { self.opened.push(o.url.clone()); } }
        // PC 창의 전체화면 = 창 크기 맞바꿈 명령(lib.rs wants) -- 창이 없으니 여기서 들어 준다
        for v in out.viewport_output.into_values() { for c in v.commands { if let egui::ViewportCommand::InnerSize(s) = c { self.size = s; } } }
    }
    fn frames(&mut self, n: usize) { for _ in 0..n { self.frame(vec![]); } }
    /// 서버 답을 기다린다(진짜 시계 -- 접착은 스레드 · 500ms 박자)
    fn until(&mut self, what: &str, secs: f64, mut ok: impl FnMut(&Rig) -> bool) {
        let t0 = std::time::Instant::now();
        while !ok(self) {
            assert!(t0.elapsed().as_secs_f64() < secs, "{secs}초 안에 안 됨: {what} · 받은 요청 {:?}", self.log.lock().unwrap());
            std::thread::sleep(std::time::Duration::from_millis(10));
            self.frames(1);
        }
    }
    fn btn(p: Pos2, pressed: bool) -> Event { Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() } }
    /// 손가락처럼: 떼면 포인터가 사라진다(egui-winit 의 터치 끝 = PointerGone) · mouse = 떼도 그 자리에 머문다(PC 창)
    fn up(&mut self, p: Pos2) { let mut e = vec![Self::btn(p, false)]; if !self.mouse { e.push(Event::PointerGone); } self.frame(e); self.frames(1); }
    /// 마우스는 누르기 전에 먼저 그 자리로 온다(같은 장에 오면 egui 가 «한 장에 그만큼 끌었다»로 읽는다)
    fn down(&mut self, p: Pos2) { if self.mouse { self.frame(vec![Event::PointerMoved(p)]); } self.frame(vec![Event::PointerMoved(p), Self::btn(p, true)]); }
    fn tap(&mut self, p: Pos2) { self.down(p); self.up(p); }
    fn hold(&mut self, p: Pos2, secs: f64, mut mid: impl FnMut(&Rig)) {
        self.down(p);
        self.frames((secs * 60.0) as usize);
        mid(self);
        self.up(p);
    }
    fn drag(&mut self, a: Pos2, b: Pos2) {
        self.down(a);
        for k in 1..=8 { self.frame(vec![Event::PointerMoved(a + (b - a) * (k as f32 / 8.0))]); }
        self.up(b);
    }
    fn wheel(&mut self, p: Pos2, dy: f32) {
        self.frame(vec![Event::PointerMoved(p), Event::MouseWheel { unit: MouseWheelUnit::Point, delta: vec2(0.0, dy), phase: TouchPhase::Move, source: MouseWheelSource::Unknown, modifiers: Default::default() }]);
        self.frames(1);
    }
    fn key(&mut self, k: egui::Key) {
        self.frame(vec![Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() }]);
        self.frame(vec![Event::Key { key: k, physical_key: None, pressed: false, repeat: false, modifiers: Default::default() }]);
    }
    fn lay(&self) -> phone::Lay { phone::lay(Rect::from_min_size(Pos2::ZERO, self.size), 0.0, 0.0) }
    fn nav(&self, i: usize) -> Pos2 { let n = self.lay().nav.expect("세로 화면"); pos2(n.min.x + n.width() / 5.0 * (i as f32 + 0.5), n.center().y) }
    fn land(&self) -> bool { self.size.x > self.size.y }
    fn link(&self) -> glue::Link { self.app.live.as_ref().unwrap().glue.link }
    fn asked(&self, part: &str) -> bool { self.log.lock().unwrap().iter().any(|p| p.contains(part)) }
    /// 서버에 붙어 첫 자료(봉)가 올 때까지
    fn live(size: egui::Vec2, tab: usize) -> Rig {
        let mut r = Rig::new(true, size, tab);
        r.until("연결됨 + 봉", 8.0, |r| r.link() == glue::Link::Ok && !r.app.ph.chart.feed.candles.is_empty());
        r
    }
    /// 지금 화면의 본문(머리 아래 ~ 아래 탭 위)을 격자로 눌러 가며(page 번 아래로 밀며) 읽은 값들을 모은다
    fn sweep<T: PartialEq + std::fmt::Debug>(&mut self, step: f32, pages: usize, mut read: impl FnMut(&Rig) -> T) -> Vec<T> {
        let top = self.lay().bar.max.y;
        self.below(top, step, pages, |_| false, &mut read)
    }
    /// sweep 인데 from 아래만(밀면 from 도 같이 올라간다 -- 맨 아래 구역 자리로 잰다) · stop 이 참이면 거기서 멈춤
    fn below<T: PartialEq + std::fmt::Debug>(&mut self, mut from: f32, step: f32, pages: usize, stop: impl Fn(&T) -> bool, mut read: impl FnMut(&Rig) -> T) -> Vec<T> {
        let mut seen = vec![read(self)];
        let l = self.lay();
        let (y0, y1) = (l.bar.max.y, l.nav.map_or(self.size.y, |n| n.min.y) - 4.0);
        let last = |r: &Rig| r.app.ph.taps.last().map_or(0.0, |t| t.0.min.y);
        for page in 0..pages {
            if page > 0 { let a = last(self); self.wheel(pos2(self.size.x / 2.0, (y0 + y1) / 2.0), -(y1 - y0) * 0.6); self.frames(20); from += last(self) - a; }
            let mut y = from.max(y0) + 4.0;
            while y < y1 { let mut x = 6.0; while x < self.size.x { self.tap(pos2(x, y)); let v = read(self); let end = stop(&v); if !seen.contains(&v) { seen.push(v); } if end { self.at = pos2(x, y); return seen; } x += step; } y += step; }
        }
        seen
    }
    /// 아래 탭 i 로 가서 카드가 그려질 때까지
    fn go(&mut self, i: usize, api: &str) {
        let p = self.nav(i);
        self.tap(p);
        self.until(&format!("탭 {i}: {api}"), 8.0, |r| r.asked(api) && r.app.ph.tab_h[i - 1] > 50.0 && !r.app.ph.taps.is_empty());
        self.frames(30);
    }
    /// 가로 줄(y)을 왼쪽부터 6px 씩 눌러 가며 값이 무엇무엇이 되는지 모은다(단추 자리를 몰라도 «닿는가»를 본다)
    fn scan<T: PartialEq + std::fmt::Debug>(&mut self, y: f32, x0: f32, x1: f32, mut read: impl FnMut(&Rig) -> T) -> Vec<T> {
        let mut seen = vec![read(self)];
        let mut x = x0;
        while x <= x1 { self.tap(pos2(x, y)); let v = read(self); if !seen.contains(&v) { seen.push(v); } x += 6.0; }
        seen
    }
}

// ───────────── 합성 자료(서버 없음)

#[test]
fn demo_every_view_and_tab_draws() {
    let mut r = Rig::new(false, PORT, 0);
    assert!(!r.app.ph.chart.feed.candles.is_empty() && r.app.ph.tabs.is_none());
    for v in 0..3 { r.app.ph.set_view(v); r.frames(3); }
    for t in 0..5 { r.app.ph.tab = t; r.frames(3); }
    r.size = vec2(915.0, 412.0);
    for v in 0..3 { r.app.ph.tab = 0; r.app.ph.set_view(v); r.frames(3); }
    for i in [5, 4, 0, 1] { r.app.ph.set_tf(i); r.frames(3); } // 일봉·4시간봉·1분봉도 그려진다
}

// ───────────── 서버 연결

#[test]
fn live_boot_asks_and_fills() {
    let r = Rig::live(PORT, 0);
    assert_eq!(r.app.ph.tag.as_ref().map(|t| t.0.as_str()), Some(""), "연결됨 = 글 없는 초록 점");
    for p in ["/api/footprint?asset=eth", "/api/market-history?asset=eth"] { assert!(r.asked(p), "{p} 를 안 물었다: {:?}", r.log.lock().unwrap()); }
}

#[test]
fn nav_switches_tabs_and_cards_fill() {
    let mut r = Rig::live(PORT, 0);
    for i in [1, 2, 3, 4, 0, 4, 1] { let p = r.nav(i); r.tap(p); assert_eq!(r.app.ph.tab, i, "아래 탭 {i}"); }
    for i in 1..5 {
        let p = r.nav(i);
        r.tap(p);
        let api = ["/api/macro-trend", "/api/news", "/api/gex", "/api/binance-account"][i - 1];
        r.until(&format!("탭 {i}: {api} 를 묻고 카드가 그려지고 누를 구역이 생김"), 8.0, |r| r.asked(api) && r.app.ph.tab_h[i - 1] > 50.0 && !r.app.ph.taps.is_empty());
    }
}

#[test]
fn view_and_timeframe_buttons() {
    let mut r = Rig::live(PORT, 0);
    let y = 26.0; // 머리 줄
    // 봉: 단추 하나 → 여섯 칸 판(1m·5m·30m·1h·4h·1d) -- 고르면 판이 닫히고 그 봉이 된다
    for i in [2usize, 3, 4, 5, 1, 0] {
        r.tap(pos2(330.0, y));
        assert!(r.app.ph.pick_tf, "봉 단추가 판을 열어야");
        r.tap(pos2(14.0 + i as f32 * (344.0 / 6.0 + 8.0) + 28.0, 84.0));
        assert!(!r.app.ph.pick_tf && r.app.ph.tf_now() == i, "봉 {i} 을 골랐는데 {}", r.app.ph.tf_now());
    }
    r.until("일봉·4시간봉·1분봉 자료를 물음", 8.0, |r| r.asked("/api/footprint-daily") && r.asked("/api/footprint-4h") && r.asked("tf=1m"));
    r.app.ph.set_tf(1);
    let views = r.scan(y, 70.0, 215.0, |r| r.app.ph.view);
    assert!((0..3).all(|v| views.contains(&v)), "보기 셋(풋프린트·청산·틱)이 다 눌려야: {views:?}");
    // 도구 판: 머리 줄 단추 → 그 아래 판 → 지표 칩들을 누르면 켠 지표 수가 바뀐다 · 밖을 누르면 닫힌다
    r.app.ph.set_view(0);
    r.frames(2);
    r.tap(pos2(271.0, y));
    assert!(r.app.ph.sheet, "도구 단추가 판을 열어야");
    let ns = r.scan(142.0, 30.0, 380.0, |_| rtui::inp::with(|s| s.count()));
    assert!(ns.len() >= 2 && r.app.ph.sheet, "지표 칩이 켜고 꺼져야: {ns:?}");
    r.tap(pos2(200.0, 500.0));
    assert!(!r.app.ph.sheet, "밖을 누르면 닫혀야");
    // 틱 보기: 칸 크기 단추
    r.app.ph.set_view(2);
    r.frames(2);
    for i in [0usize, 4, 2] {
        r.tap(pos2(320.0, y));
        assert!(r.app.ph.pick_tf && r.app.ph.view == 2, "틱 크기 단추가 판을 열어야");
        r.tap(pos2(14.0 + i as f32 * (352.0 / 5.0 + 8.0) + 28.0, 84.0));
        assert!(!r.app.ph.pick_tf && r.app.ph.tick_n == rtui::tick::SIZES[i], "틱 크기 {i}: {}", r.app.ph.tick_n);
    }
}

#[test]
fn back_closes_innermost_first_end_to_end() {
    let mut r = Rig::live(PORT, 0);
    r.tap(pos2(30.0, 26.0)); // 코인 이름
    assert!(r.app.ph.pick, "코인 고르기 판이 열려야");
    r.key(egui::Key::BrowserBack);
    assert!(!r.app.ph.pick);
    let p = r.nav(3);
    r.tap(p);
    r.key(egui::Key::BrowserBack);
    assert_eq!(r.app.ph.tab, 0);
    r.app.ph.set_view(1);
    r.key(egui::Key::BrowserBack);
    assert_eq!(r.app.ph.view, 0);
    r.key(egui::Key::BrowserBack); // 닫을 것 없음 = 앱 밖(PC 는 아무 일 없음) -- 죽지 않는다
    r.frames(2);
}

#[test]
fn fullscreen_rotates_and_back_returns() {
    let mut r = Rig::live(PORT, 0);
    let full = |r: &Rig| pos2(r.size.x - 14.0 - 17.0, 22.0 + if r.land() { 0.0 } else { 4.0 });
    let p = full(&r);
    r.tap(p);
    r.frames(2);
    assert!(r.app.ph.full && r.land(), "전체화면 = 가로: full {} size {:?}", r.app.ph.full, r.size);
    for v in 0..3 { r.app.ph.set_view(v); r.frames(3); }
    r.app.ph.set_view(0);
    r.key(egui::Key::BrowserBack);
    r.frames(2);
    assert!(!r.app.ph.full && !r.land(), "뒤로 = 세로 복귀");
    let p = full(&r);
    r.tap(p);
    r.frames(2);
    let p = full(&r);
    r.tap(p);
    r.frames(2);
    assert!(!r.app.ph.full && !r.land(), "단추로 켰다 끄기");
}

#[test]
fn asset_picker_switches_coin() {
    let mut r = Rig::live(PORT, 0);
    r.tap(pos2(30.0, 26.0));
    assert!(r.app.ph.pick);
    r.tap(pos2(200.0, 500.0)); // 판 밖
    assert!(!r.app.ph.pick, "밖을 누르면 닫힌다");
    r.until("계좌", 8.0, |r| r.app.ph.chart.feed.acct.is_some());
    r.tap(pos2(30.0, 26.0));
    // 판: 머리 줄 안 46 · 네 칸 × 두 줄 -- 둘째 칸 = BTC
    let w = PORT.x - 28.0;
    let cw = (w - 24.0) / 4.0;
    r.tap(pos2(14.0 + cw * 1.5 + 8.0, 46.0 + 8.0 + 22.0));
    r.frames(2);
    assert_eq!(r.app.ph.chart.feed.asset, "btc", "BTC 로 바뀌어야");
    assert!(r.app.ph.chart.feed.acct.is_some(), "종목을 바꿔도 계좌(보유 줄·청산·관리 단추)는 바로 남아 있어야");
    assert!(!r.app.ph.pick);
    r.until("새 코인 자료를 묻는다", 5.0, |r| r.asked("/api/footprint?asset=btc"));
    for t in [1, 2, 3, 4, 0] { let p = r.nav(t); r.tap(p); r.frames(5); } // 바꾼 뒤 모든 탭이 돈다
}

#[test]
fn long_press_peeks_and_drag_pans() {
    let mut r = Rig::live(PORT, 0);
    r.frames(3);
    let c = r.app.ph.plot.center();
    assert!(r.app.ph.plot.is_positive(), "플롯 자리: {:?}", r.app.ph.plot);
    r.tap(c);
    assert!(!r.app.ph.peek, "짧게 누르면 캔들 정보가 안 뜬다");
    r.hold(c, 0.6, |r| assert!(r.app.ph.peek, "0.35초 넘게 누르면 캔들 정보"));
    assert!(!r.app.ph.peek, "떼면 사라진다");
    let before = (r.app.ph.chart.view.pan_end, r.app.ph.chart.view.pan_frac, r.app.ph.chart.view.pan_right);
    r.drag(c, c + vec2(120.0, 0.0));
    let after = (r.app.ph.chart.view.pan_end, r.app.ph.chart.view.pan_frac, r.app.ph.chart.view.pan_right);
    assert_ne!(before, after, "플롯에서 옆으로 끌면 차트가 움직인다");
    let bars = r.app.ph.chart.view.bars;
    r.wheel(c, 120.0);
    assert_ne!(bars, r.app.ph.chart.view.bars, "휠(= 두 손가락 벌리기) = 봉 수가 바뀐다");
}

#[test]
fn page_scrolls_outside_plot_but_not_inside() {
    let mut r = Rig::live(PORT, 0);
    r.frames(3);
    let (bot, c) = (r.app.ph.plot.max.y, r.app.ph.plot.center());
    r.drag(c, c - vec2(0.0, 200.0));
    assert_eq!(bot, r.app.ph.plot.max.y, "플롯에서 위로 끌어도 페이지는 안 밀린다");
    let below = pos2(200.0, bot + 60.0); // 바닥 레인(가격 칸 밑)
    r.drag(below, below - vec2(0.0, 200.0));
    assert!(r.app.ph.plot.max.y < bot - 100.0, "플롯 밖에서 끌면 페이지가 밀린다: {bot} → {:?}", r.app.ph.plot);
}
#[test]
fn chart_fills_first_screen_and_grip_scrolls() { // 12-10 펜 메모: 첫 화면에 호가 흐름·청산이 안 보인다 · 24봉 · 손잡이 = 한 화면 아래로
    let mut r = Rig::live(PORT, 0);
    r.frames(3);
    let end = r.lay().tools.expect("주문 줄").min.y;
    let bot = r.app.ph.plot.max.y;
    assert!((bot + 142.0 - end).abs() < 1.0, "차트 끝 = 주문 줄 윗변: {bot} {end}");
    assert_eq!(r.app.ph.chart.view.bars, 24.0);
    r.tap(pos2(206.0, end - 8.0));
    r.frames(40);
    assert!(r.app.ph.plot.max.y < bot - 300.0, "손잡이를 누르면 내려간다: {bot} → {:?}", r.app.ph.plot);
}
#[test]
fn page_scrolls_with_mouse_too() { // PC 창: 마우스는 떼도 그 자리에 머문다 -- 플롯 위에 있던 마우스로 밖을 눌러 끌어도 밀려야
    let mut r = Rig::live(PORT, 0);
    r.mouse = true;
    r.frames(3);
    let (bot, c) = (r.app.ph.plot.max.y, r.app.ph.plot.center());
    r.drag(c, c - vec2(0.0, 100.0));
    let below = pos2(200.0, bot + 60.0);
    r.drag(below, below - vec2(0.0, 200.0));
    assert!(r.app.ph.plot.max.y < bot - 100.0, "{bot} → {:?}", r.app.ph.plot);
}



// ───────────── 탭 카드 안 누르기(화면 밖에 그린 카드로 누르기가 «맞는 단추»에 닿는가)

#[test]
fn macro_rows_select() {
    let mut r = Rig::live(PORT, 0);
    r.go(1, "/api/macro-trend");
    r.until("매크로 표", 8.0, |r| r.app.ph.tabs.as_ref().unwrap()[0].feed.mt.as_ref().is_some_and(|m| !m.rows.is_empty()));
    let sel = r.sweep(14.0, 3, |r| r.app.ph.tabs.as_ref().unwrap()[0].feed.mt.as_ref().and_then(|m| m.sel.clone()));
    assert!(sel.len() >= 5, "표의 줄을 누르면 그 지표가 골라져야(다섯 줄 이상): {sel:?}");
}

#[test]
fn news_chips_and_article_open() {
    let mut r = Rig::live(PORT, 0);
    r.go(2, "/api/news");
    r.until("기사", 8.0, |_| rtui::news::peek(|s| !s.links.is_empty()).unwrap_or(false));
    let chips = r.sweep(14.0, 2, |_| rtui::news::peek(|s| (s.rel_only, s.coin_only)).unwrap());
    assert!(chips.iter().any(|c| !c.0) && chips.iter().any(|c| c.0) && chips.iter().any(|c| c.1), "칩 둘(관련만·코인만)이 켜지고 꺼져야: {chips:?}");
    assert!(!r.opened.is_empty(), "기사 제목을 누르면 그 주소가 열려야");
}

#[test]
fn option_scope_chips() {
    let mut r = Rig::live(PORT, 0);
    r.go(3, "/api/gex");
    let scopes = r.sweep(10.0, 3, |_| rtui::opt::scope());
    for k in ["front", "week", "all"] { assert!(scopes.contains(&k), "사다리 범위 칩 {k}: {scopes:?} · {}", rtui::opt::scope_dbg()); }
}

#[test]
fn account_spans_tabs_and_calendar() {
    let mut r = Rig::live(PORT, 0);
    r.go(4, "/api/binance-account");
    r.until("계좌 자료", 8.0, |_| rtui::acc::peek(|s| s.acct.is_some()).unwrap_or(false));
    r.frames(5);
    let st = r.sweep(10.0, 4, |_| rtui::acc::peek(|s| (s.span, s.shown.clone(), s.back, s.sel.is_some())).unwrap());
    let has = |f: &dyn Fn(&(usize, String, i64, bool)) -> bool| st.iter().any(f);
    for k in 0..4 { assert!(has(&|s| s.0 == k), "손익 곡선 기간 칩 {k}: {:?}", st.iter().map(|s| s.0).collect::<Vec<_>>()); }
    for k in ["cy", "st", "cal", "wr"] { assert!(has(&|s| s.1 == k), "아래 탭 {k}: {:?}", st.iter().map(|s| s.1.clone()).collect::<Vec<_>>()); }
    // 달력 안: 탭 줄을 다시 건드리지 않게 «달력·복기»를 찾아 멈춘 뒤 그 아래만 누른다
    r.wheel(pos2(200.0, 400.0), 5000.0); r.frames(20);
    let top = r.lay().bar.max.y;
    r.below(top, 10.0, 4, |t: &String| t == "cal", |_| rtui::acc::peek(|s| s.shown.clone()).unwrap());
    assert_eq!(rtui::acc::peek(|s| s.shown.clone()).unwrap(), "cal");
    let from = r.at.y + 64.0; // 탭 줄 높이(≈30) + 넓힌 누르는 자리(위아래 ≈17)보다 넉넉히
    let cal = r.below(from, 8.0, 2, |_| false, |_| rtui::acc::peek(|s| (s.shown.clone(), s.back > 0, s.sel.is_some())).unwrap());
    assert!(cal.iter().all(|c| c.0 == "cal"), "달력 안 누르기가 탭을 바꾸면 안 됨: {cal:?}");
    assert!(cal.iter().any(|c| c.1), "달력 «이전 달»: {cal:?}");
    assert!(cal.iter().any(|c| c.2), "달력 날짜 고르기: {cal:?}");
}

// ───────────── 막 누르기(죽지 않는가) · 서버 끊김

/// 화면 크기 셋(보통 폰 · 작은 폰 · 가로) × 탭 다섯에서 누르기·끌기·길게 누르기·휠·뒤로를 섞어 600번 -- 죽음(단언·범위 밖·0 나누기) 0
#[test]
fn monkey_never_panics() {
    let mut seed = 0x2545F4914F6CDD1Du64; // 고정 씨앗(다시 돌려도 같은 차례)
    let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 11) as f32 / (1u64 << 53) as f32 };
    for size in [PORT, vec2(320.0, 568.0), vec2(915.0, 412.0)] {
        let mut r = Rig::live(size, 0);
        for n in 0..600 {
            let mut p = |r: &Rig| pos2(rnd() * r.size.x, rnd() * r.size.y);
            let (a, b) = (p(&r), p(&r));
            match n % 11 {
                0..=4 => r.tap(a),
                5 | 6 => r.drag(a, b),
                7 => r.hold(a, 0.6, |_| ()),
                8 => { r.wheel(a, b.y - a.y); r.frames(2); }
                9 => if r.lay().nav.is_some() { let q = r.nav(n / 11 % 5); r.tap(q); r.frames(4); },
                _ => r.key(egui::Key::Escape),
            }
            let l = r.lay();
            assert!(l.bar.is_positive() && r.app.ph.tab < 5 && r.app.ph.plot.width() >= 0.0, "{size:?} {n}: 배치 깨짐");
        }
    }
}

#[test]
fn server_down_says_so_and_keeps_drawing() {
    let ctx = egui::Context::default();
    // 아무도 안 듣는 포트(잡았다 놓음)
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let app = make(&ctx, Some(glue::Cfg { api: format!("http://127.0.0.1:{port}"), trade_ws: None, headers: vec![] }), None, 0);
    let mut r = Rig { ctx, app, t: 1.0, size: PORT, log: Log::default(), mouse: false, opened: vec![], at: Pos2::ZERO };
    r.until("끊김 표시", 8.0, |r| r.link() == glue::Link::Down);
    assert!(r.app.ph.tag.as_ref().is_some_and(|t| !t.0.is_empty()), "머리 줄에 끊김 꼬리표: {:?}", r.app.ph.tag.as_ref().map(|t| &t.0));
    for i in 1..5 { let p = r.nav(i); r.tap(p); r.frames(5); assert_eq!(r.app.ph.tab, i); } // 자료가 없어도 탭은 넘어가고 죽지 않는다
}

// ───────────── 계좌: 오답노트·메모 쓰기(가짜 서버가 올리기를 받는다)

impl Rig {
    /// 화면을 격자로 눌러 글 칸(키보드를 바라는 위젯)을 잡는다 → 잡은 자리
    fn focus(&mut self) -> Pos2 {
        let top = self.lay().bar.max.y;
        self.below(top, 12.0, 3, |on: &bool| *on, |r| r.ctx.egui_wants_keyboard_input());
        assert!(self.ctx.egui_wants_keyboard_input(), "글 칸을 못 찾음");
        self.at
    }
    fn typed(&mut self, s: &str) { self.frame(vec![Event::Text(s.into())]); self.frames(2); }
    fn posted(&self, part: &str) -> bool { self.log.lock().unwrap().iter().any(|p| p.starts_with("POST") && p.contains(part)) }
}

#[test]
fn wrong_note_add_and_memo_save() {
    let mut r = Rig::live(PORT, 0);
    r.go(4, "/api/binance-account");
    // 오답노트: 한 줄 쓰고 엔터 → 서버에 올라가고 목록이 늘어난다
    rtui::acc::poke(|s| s.tab = "wr".into());
    r.until("오답노트 받음", 8.0, |r| r.asked("/api/acct-wrong") && rtui::inp::wrong_n().as_deref() == Some("2"));
    r.focus();
    r.typed("추격 매수");
    r.key(egui::Key::Enter);
    r.until("오답 올림", 8.0, |r| r.posted("acct-wrong") && r.posted("추격 매수"));
    r.until("목록 3줄", 8.0, |_| rtui::inp::wrong_n().as_deref() == Some("3"));
    // 메모: 달력 탭에서 쓰고 «저장»
    rtui::acc::poke(|s| s.tab = "cal".into());
    r.until("메모 목록 물음", 8.0, |r| r.asked("/api/acct-notes"));
    std::thread::sleep(std::time::Duration::from_millis(400)); // 답이 와야 칸·저장이 풀린다
    r.frames(10);
    // 메모 칸은 페이지 맨 아래 → 끝까지 밀고 아래에서 위로 찾는다(위에서부터 누르면 탭 줄을 건드린다)
    r.wheel(pos2(200.0, 500.0), -5000.0); r.frames(30);
    let (mut at, bottom) = (Pos2::ZERO, r.lay().nav.unwrap().min.y);
    'find: for k in 1..70 { for x in [60.0, 200.0, 340.0] { at = pos2(x, bottom - 12.0 * k as f32); r.tap(at); if r.ctx.egui_wants_keyboard_input() { break 'find; } } }
    assert!(r.ctx.egui_wants_keyboard_input(), "메모 칸을 못 찾음");
    r.typed("메모 시험");
    assert_eq!(rtui::inp::with(|s| s.ta.2.clone()), "메모 시험", "쓴 글이 칸에 들어가야");
    // 화면 키보드가 아래 절반을 가린다 → 쓰는 동안 메모 칸은 화면 위쪽으로 올라와 있어야
    r.frames(40);
    let top = rtui::inp::with(|s| s.rects.0).expect("메모 칸")[1] as f32;
    assert!(top < PORT.y * 0.3, "메모 칸이 키보드에 가린다: 위 y = {top}");
    let at = pos2(at.x, top + 80.0);
    r.below(at.y - 160.0, 8.0, 1,|on: &bool| *on, |r| r.posted("acct-notes"));
    r.until("메모 올림", 8.0, |r| r.posted("acct-notes") && r.posted("메모 시험"));
}

/// 청산: 아래 주문 줄 «MANAGE» → (잠금 풀림) → 관리 판 → 100% 한 번 = 안 나감 · 같은 단추 한 번 더 = 청산 올리기 한 번. 가짜 서버로만
#[test]
fn manage_button_closes_on_second_tap() {
    let mut r = Rig::live(PORT, 0);
    r.mouse = true;
    r.until("계좌(포지션)", 8.0, |r| r.app.ph.chart.feed.acct.is_some());
    let t = r.lay().tools.expect("도구 줄");
    r.tap(pos2(t.min.x + t.width() / 6.0, t.center().y));
    r.frames(10);
    assert!(r.app.ask.is_some() && !rtui::ord::on() && !r.asked("/api/manual-"), "잠긴 채: 지문을 기다린다");
    r.app.pc_ord = true;
    let hit = |k: &str| serde_json::from_str::<serde_json::Value>(&rtui::ordui::test_hits()).unwrap().as_array().unwrap().iter().find(|h| h[0] == k).map(|h| pos2((h[1].as_f64().unwrap() + h[3].as_f64().unwrap() / 2.0) as f32, (h[2].as_f64().unwrap() + h[4].as_f64().unwrap() / 2.0) as f32));
    r.until("관리 판의 100% 단추", 8.0, |_| hit("Close(100.0)").is_some());
    let at = hit("Close(100.0)").unwrap();
    assert!(Rect::from_min_size(Pos2::ZERO, PORT).contains(at), "청산 단추가 화면 밖 {at:?}");
    r.tap(at);
    r.frames(20);
    assert!(!r.posted("/api/manual-exit/submit"), "한 번 눌러서는 안 나간다");
    r.tap(hit("Close(100.0)").expect("무장된 단추"));
    r.until("청산 올림", 8.0, |r| r.posted("/api/manual-exit/submit"));
    let n = r.log.lock().unwrap().iter().filter(|p| p.starts_with("POST /api/manual-exit/submit")).inspect(|p| assert!(p.contains("pct=100") && p.contains("side=LONG"), "{p}")).count();
    assert_eq!(n, 1, "청산 올리기는 한 번");
}

/// 잠긴 화면(12-18 펜 메모): 걸린 손절·익절 꼬리표와 보유 칩의 진입 비율이 처음부터 보인다 · 꼬리표를 눌러도 주문 층은 안 켜지고 주문 요청도 없다 · 추가 진입 선을 여는 동안에도 남는다
#[test]
fn armed_lines_and_ratio_while_locked() {
    let mut r = Rig::live(PORT, 0);
    r.until("계좌", 8.0, |r| r.app.ph.chart.feed.acct.is_some());
    r.frames(3);
    let arm = |r: &mut Rig| {
        let f = &mut r.app.ph.chart.feed;
        let px = f.candles.last().expect("봉").close;
        let a = f.acct.as_mut().unwrap();
        a["positions"][0]["entry_price"] = px.into();
        a["bracket_armed"] = serde_json::json!({"ETHUSDC:LONG": {"lines": true, "tp_level": px + 2.0, "sl_level": px - 2.0, "sl_up": false, "tp_resting": true}});
        a.to_string()
    };
    fn texts(r: &mut Rig) -> Vec<(String, Pos2)> {
        let raw = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, r.size)), time: Some(r.t), focused: true, ..Default::default() };
        let app = &mut r.app;
        let mut out = r.ctx.run_ui(raw, |ui| app.frame(ui, None));
        out.textures_delta.clear();
        out.shapes.iter().filter_map(|s| if let egui::Shape::Text(t) = &s.shape { Some((t.galley.text().to_string(), t.pos + t.galley.size() / 2.0)) } else { None }).collect()
    }
    let has = |t: &[(String, Pos2)], s: &str| t.iter().find(|x| x.0 == s).map(|x| x.1);
    arm(&mut r);
    let t = texts(&mut r);
    assert!(has(&t, "28%").is_some() && has(&t, "91%").is_some(), "진입 비율 {t:?}"); // 2701 ÷ 5 ÷ 1903.9 · 1707.3 ÷ 3 ÷ 628.5
    let (tp, sl) = (has(&t, "+$1.7").expect("익절"), has(&t, "−$1.7").expect("손절"));
    assert!(tp.y < sl.y, "롱 = 익절이 위");
    r.tap(sl);
    r.frames(5);
    assert!(!rtui::ord::on() && r.app.ask.is_none() && !r.asked("/api/manual-"), "꼬리표는 읽기 전용");
    // 풀린 뒤 추가 진입 선을 열어도 걸린 선은 그대로
    r.app.pc_ord = true;
    let l = r.lay().tools.expect("도구 줄").center();
    r.tap(l);
    r.until("추가 진입 선", 8.0, |_| rtui::ord::with(|s| s.tool.as_ref().is_some_and(|t| t.add)) == Some(true));
    let a = arm(&mut r);
    rtui::ord::with(|s| s.on_acct(Some(&a)));
    let t = texts(&mut r);
    assert!(has(&t, "+$1.7").is_some() && has(&t, "−$1.7").is_some(), "추가 진입 중 {t:?}");
    rtui::ord::disable();
}

/// 주문: 잠긴 채 LONG 을 눌러도 주문 주소는 하나도 안 간다 → 풀리면(시험 = 지문 대신 깃발) 주문 층이 켜져 선 도구가 열리고 미리보기를 묻는다 → «진입» = 올리기 한 번 · 앱이 뒤로 가면 층이 꺼진다
/// 가짜 서버로만(127.0.0.1) -- 진짜 주문 서버에는 닿지 않는다
#[test]
fn order_locked_until_unlocked() {
    let mut r = Rig::live(PORT, 0);
    r.mouse = true;
    let t = r.lay().tools.expect("도구 줄");
    let long = t.center();
    r.tap(long);
    r.frames(30);
    assert!(r.app.ask.is_some() && !rtui::ord::on(), "잠긴 채: 지문을 기다리고 주문 층은 꺼져 있다");
    assert!(!r.asked("/api/manual-"), "잠긴 채 주문 주소를 물었다");
    r.app.pc_ord = true;
    r.until("주문 층 켜짐 + 선 도구 + 미리보기", 8.0, |r| rtui::ord::with(|s| s.tool.is_some()) == Some(true) && r.asked("/api/manual-entry/preview") && r.asked("/api/manual-entry/status"));
    assert!(r.app.ask.is_none());
    // «진입» 단추(주문 층이 알려 주는 자리)
    let go = || serde_json::from_str::<serde_json::Value>(&rtui::ordui::test_hits()).unwrap().as_array().unwrap().iter().find(|h| h[0] == "Go").map(|h| pos2((h[1].as_f64().unwrap() + h[3].as_f64().unwrap() / 2.0) as f32, (h[2].as_f64().unwrap() + h[4].as_f64().unwrap() / 2.0) as f32));
    r.until("진입 단추 열림", 8.0, |_| go().is_some() && rtui::ord::with(|s| !s.go_view().0) == Some(true));
    let at = go().unwrap();
    assert!(Rect::from_min_size(Pos2::ZERO, PORT).contains(at), "진입 단추가 화면 밖 {at:?}");
    r.tap(at);
    r.until("진입 올림", 8.0, |r| r.asked("SUBMIT POST"));
    assert_eq!(r.log.lock().unwrap().iter().filter(|p| p.starts_with("SUBMIT")).count(), 1, "올리기는 한 번");
    // 앱이 뒤로 가면(초점 잃음) 다시 잠근다
    r.app.pc_ord = false;
    let raw = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, r.size)), time: Some(r.t), focused: false, ..Default::default() };
    let app = &mut r.app;
    let _ = r.ctx.run_ui(raw, |ui| app.frame(ui, None));
    assert!(!rtui::ord::on(), "초점을 잃으면 주문 층이 꺼져야");
}
