//! rtapp -- 트레이딩룸 안드로이드 앱. 설계 = docs/android_app_design_20261206.md.
//! 지금: 휴대폰 배치(phone.rs)에 rtui 풋프린트 차트를 합성 픽스처로 띄운다 -- 접착(통신)·주문은 A1 부터.
pub mod glue;
pub mod phone;
#[cfg(test)]
mod e2e;
use eframe::egui::{self, Event, MouseWheelSource, MouseWheelUnit, TouchPhase, pos2, vec2};

// 시스템 줄(상태 표시줄·아래 단추 줄) 여백은 MainActivity 가 화면 자체를 들여서 낸다 -- 여기서는 0
const TOP: f32 = 0.0;
const BOTTOM: f32 = 0.0;
/// 두 손가락 벌리기 배율(자연로그) → 휠 px. ponytail: 손에 맞는 값은 폰에서 보고 고친다
const PINCH_PX: f32 = 300.0;

/// 두 손가락 벌리기 → rtui 가 아는 입력(휠). 배율 1 이면 사건 없음
pub fn pinch_wheel(zoom: f32) -> Option<Event> {
    (zoom > 0.0 && zoom != 1.0).then(|| Event::MouseWheel {
        unit: MouseWheelUnit::Point, delta: vec2(0.0, zoom.ln() * PINCH_PX), phase: TouchPhase::Move,
        source: MouseWheelSource::Unknown, modifiers: Default::default(),
    })
}

/// 서버 연결: 접착 + 마지막 500ms 박자(웹 접착의 setInterval(tick, 500))
struct Live { glue: glue::Glue, at: f64, /** 주문 층용 계좌를 마지막으로 물은 시각 */ acct_at: f64, /** 체결 번호 긴 대기(rtui feed::SeqWait · 12-10) */ seqw: rtui::feed::SeqWait }
struct App { ph: phone::Phone, live: Option<Live>, shot: Option<String>, frames: u32, /** 지문을 기다리는 주문 방향 · 누른 시각 */ ask: Option<(&'static str, f64)>, /** PC 창·시험: 지문 대신(RTAPP_ORD 를 주고 띄웠을 때만 주문 층이 열린다) */ pc_ord: bool, /** 받은 새 판을 설치 화면에 못 넘겼다(칩 글) */ inst_fail: bool, /** 글 칸을 쓰는 동안 화면 키보드가 가진 글(지난 장) */ #[allow(dead_code)] ime: Option<String> }

/// 화면 키보드의 글이 prev → cur 로 바뀌었을 때 글 칸에 줄 것: (지울 글자 수, 넣을 글). 한글 조합(ㅎ → 하 → 한)은 끝 글자가 바뀌므로 지우고 다시 넣는다
#[allow(dead_code)]
fn ime_diff(prev: &str, cur: &str) -> (usize, String) {
    let same = prev.chars().zip(cur.chars()).take_while(|(a, b)| a == b).count();
    (prev.chars().count() - same, cur.chars().skip(same).collect())
}
fn now_ms() -> f64 { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64() * 1000.0) }

impl App {
    /// 온 답을 카드에 나눠 주고(rtui::route) 500ms 마다 카드들이 물을 것을 낸다 -- 카드 차례: 0 풋프린트(제 체결 소켓) · 1 1초 수급(허브 소켓 주인) · 2 시장 맥락 · 3 예측(허브 «모든 종목» 가격도 받음) = page.rs 와 같은 규칙
    fn pump(&mut self, focused: bool) {
        let (Some(l), Some(side), Some(tabs)) = (self.live.as_mut(), self.ph.side.as_mut(), self.ph.tabs.as_mut()) else { return };
        let (now, main) = (now_ms(), &mut self.ph.chart);
        self.ph.now = now;
        // 주문 잠금(설계 §4): LONG·SHORT → 지문·화면 잠금 확인(MainActivity.unlock) → 통과해야 주문 층(rtui ord)이 켜지고 그 방향 선이 열린다. 켜지기 전에는 주문 요청이 하나도 없다.
        // 앱이 뒤로 가면(초점 잃음) 다시 잠근다 -- 걸어 둔 손절·익절은 서버(rtorder)가 지킨다
        let focused = focused || self.pc_ord; // PC 창(캡처)은 초점이 없을 수 있다
        if !focused && rtui::ord::on() { guard("lock"); rtui::ord::disable(); }
        // MANAGE = 청산·관리 판(선 도구는 닫고) · 나머지 = 그 방향 선
        let open = |sd: &str| { rtui::ord::with(|s| if sd == "MANAGE" { s.x(false); s.pm_click(); } else { s.toggle(sd, now) }); };
        if let Some(sd) = self.ph.want_side.take() { if rtui::ord::on() { open(sd); } else { guard("ask"); self.ask = Some((sd, now)); } }
        // 주문 층은 계좌(주문 심볼·포지션·걸린 손절)를 봐야 열린다 -- 웹은 머리 칸이 10초마다 묻는다(feed.rs ACCT_POLL_MS) · 앱 풋프린트 탭엔 그 칸이 없어 켜진 동안 여기서
        // 계좌: 주문 층이 켜져 있으면 10초 · 아니면 20초(보유 종목 줄 -- 읽기만 · 계좌 탭도 잠금 없이 보는 값)
        if let Some(u) = l.seqw.due(now) { l.glue.ord(vec![serde_json::json!({"Get": {"kind": "AcctSeq", "url": format!("{}{u}", l.glue.api())}})]); } // 체결이면 아래 계좌를 바로
        if now - l.acct_at >= if rtui::ord::on() { 10_000.0 } else { 20_000.0 } { l.acct_at = now; l.glue.ord(vec![serde_json::json!({"Get": {"kind": "Acct", "url": format!("{}/api/binance-account", l.glue.api())}})]); }
        if let Some((sd, t0)) = self.ask {
            if now - t0 > 60_000.0 { self.ask = None; }
            else if !rtui::ord::on() { if focused && (self.pc_ord || guard("get")) { rtui::ord::enable(&main.feed.asset, l.glue.api(), now, &store_load()); l.acct_at = 0.0; } }
            else if rtui::ord::with(|s| s.geo.is_some_and(|g| g.ok()) && s.price > 0.0 && !s.acct.is_null()) == Some(true) { open(sd); self.ask = None; } // 자리·지금가는 첫 그림 뒤 · 계좌는 답이 온 뒤에 생긴다
        }
        l.glue.inp(now);
        // 새 판(설계 §5): 있으면 머리 줄 칩 → 누르면 받기 → 다 받으면 시스템 설치 화면(취소하면 칩이 남아 다시 누를 수 있다)
        l.glue.upd_check(now);
        if std::mem::take(&mut self.ph.want_upd) { l.glue.upd_get(data_dir()); }
        if let glue::Upd::Ready(p) = &l.glue.upd { self.inst_fail = !install(p); l.glue.upd = glue::Upd::New; }
        self.ph.upd = match l.glue.upd { glue::Upd::New if self.inst_fail => Some("설치 화면 실패 · 다시"), glue::Upd::New => Some("새 판 설치"), glue::Upd::Loading => Some("새 판 받는 중…"), glue::Upd::Fail => Some("받기 실패 · 다시"), _ => None };
        for ev in l.glue.poll() {
            match ev {
                // 계좌를 못 받았으면 받아 둔 값을 지우지 않고 2초 뒤 다시(전엔 보유 줄·청산·관리 단추가 다음 20초 박자까지 사라졌다)
                glue::Ev::Get { at: 0, kind, body } if kind == "AcctSeq" => if l.seqw.on(body.as_deref(), now) { l.acct_at = now; l.glue.ord(vec![serde_json::json!({"Get": {"kind": "Acct", "url": format!("{}/api/binance-account", l.glue.api())}})]); },
                glue::Ev::Get { at: 0, kind, body: None } if kind == "Acct" => l.acct_at = l.acct_at.min(now - 18_000.0),
                glue::Ev::Get { at, kind, body } => rtui::route(match at { 0 => &mut *main, 1..=3 => &mut side[at - 1], _ => &mut tabs[(at - 4).min(3)] }, &kind, body.as_deref(), now),
                glue::Ev::Ws { at: 0, text } => main.feed.on_ws(&text, now),
                glue::Ev::Ws { text, .. } => { side[0].feed.on_ws(&text, now); if text.starts_with("{\"s\":\"*\"") { side[2].feed.on_ws(&text, now); tabs[2].feed.on_ws(&text, now); } }
                glue::Ev::WsClose { at: 0 } => main.feed.on_ws_close(),
                glue::Ev::WsClose { .. } => { side[0].feed.on_ws_close(); side[2].feed.on_ws_close(); }
            }
        }
        if now - l.at >= 500.0 {
            l.at = now;
            let w = main.view.want_week();
            rtui::set_cur(rtui::slot::MAIN); // 1분봉(fp1m)은 제 카드 깃발일 때만 묻는다
            main.feed.tick(now, false, w);
            rtui::set_cur(rtui::slot::NONE);
            for s in side.iter_mut() { s.feed.tick(now, false, false); }
            if let Some(r) = side[2].feed.fc[3].clone() { rtui::ord::with(|s| s.radar = r); } // 주문 꼬리표 «15분 닿을 확률»(page.rs tick 과 같은 값)
            // 나머지 탭 = 보고 있는 것만 묻는다(page.rs tick 의 자리 깃발 -- 뉴스·계좌는 제 깃발일 때만 제 주소를 묻는다)
            if let Some(i) = self.ph.tab.checked_sub(1) { rtui::set_cur(TAB_SLOT[i]); tabs[i].feed.tick(now, false, false); rtui::set_cur(rtui::slot::MAIN); }
        }
        let (word, col) = match l.glue.link { glue::Link::Wait => ("연결 중", rtui::fp::Col::Muted), glue::Link::Ok => ("", rtui::fp::Col::Good), glue::Link::Down => ("끊김", rtui::fp::Col::Amber), glue::Link::Auth => ("인증 실패", rtui::fp::Col::Bad) };
        self.ph.tag = Some((if l.glue.link == glue::Link::Ok || l.glue.why.is_empty() { word.to_string() } else { format!("{word} · {}", l.glue.why) }, col));
    }
    /// 화면이 바란 것: 전체화면(안드로이드 = 화면 방향 · PC 창 = 폭·높이 맞바꿈) · 코인 바꾸기(카드를 새 코인으로 다시 짓고 옛 물음·소켓은 버린다)
    fn wants(&mut self, ctx: &egui::Context) {
        if let Some(on) = self.ph.want_full.take() {
            self.ph.full = on;
            #[cfg(target_os = "android")]
            orient(on);
            #[cfg(not(target_os = "android"))]
            { let s = ctx.content_rect().size(); if (s.x > s.y) != on { ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(vec2(s.y, s.x))); } }
        }
        let _ = ctx;
        if let (Some(a), Some(l)) = (self.ph.want_asset.take(), self.live.as_mut()) {
            l.glue.reset();
            rtui::ord::with(|s| s.switch(a, now_ms()));
            let (mut m, s, t) = live_cards(l, phone_cfg(), a);
            m.feed.acct = self.ph.chart.feed.acct.take(); // 계좌는 종목과 무관 -- 새 카드가 빈 채로 다음 박자(최대 20초)를 기다리지 않게 넘겨 준다
            (self.ph.chart, self.ph.side, self.ph.tabs, self.ph.liqx, l.at) = (m, Some(s), Some(t), None, 0.0);
            self.ph.set_view(self.ph.view);
            if rtui::fpd::on() { rtui::fpd::set_on(true, rtui::fpd::period(), a); } // 일봉·4시간봉도 새 종목으로(없는 종목이면 꺼진다 · rtui inp::switch 와 같다)
        }
    }
    /// 이번 장에 쌓인 할 일을 접착으로
    fn flush(&mut self) {
        let (Some(l), Some(side), Some(tabs)) = (self.live.as_mut(), self.ph.side.as_mut(), self.ph.tabs.as_mut()) else { return };
        for (i, t) in tabs.iter_mut().enumerate() { l.glue.exec(i + 4, std::mem::take(&mut t.feed.out), false); }
        l.glue.exec(0, std::mem::take(&mut self.ph.chart.feed.out), true);
        for (i, s) in side.iter_mut().enumerate() { l.glue.exec(i + 1, std::mem::take(&mut s.feed.out), i == 0); }
        let o = rtui::ord::take_out(); // 주문 층(켜져 있을 때만 할 일이 있다)
        store_put(&o); store_put(&std::mem::take(&mut l.glue.kept)); // 기억(Store): 주문 비중·접기 · 지표 켬
        l.glue.ord(o);
        rtui::tick::take_out(); // ponytail: 틱 주문 칸 기억(tickOrd2k)은 안 읽는다 -- 틱 보기 주문을 옮길 때 같이
    }
}

impl eframe::App for App {
    /// 안드로이드 화면 키보드: winit 0.30 은 키보드가 쓴 글(한글 조합 포함)을 사건으로 주지 않는다 → 글 칸을 쓰는 동안 키보드의 글을 장마다 읽어 달라진 만큼 넣는다
    /// ponytail: 칸 끝에만 이어 쓴다(가운데 고치기는 지우고 다시) · 폰 실기 확인 전
    #[cfg(target_os = "android")]
    fn raw_input_hook(&mut self, ctx: &egui::Context, raw: &mut egui::RawInput) {
        use winit::platform::android::activity::input::{TextInputState, TextSpan};
        let Some(app) = APP.get() else { return };
        if !ctx.egui_wants_keyboard_input() { self.ime = None; return; }
        ctx.request_repaint_after(std::time::Duration::from_millis(50));
        let Some(prev) = self.ime.as_mut() else {
            app.set_text_input_state(TextInputState { text: String::new(), selection: TextSpan { start: 0, end: 0 }, compose_region: None });
            self.ime = Some(String::new());
            return;
        };
        let cur = app.text_input_state().text;
        let (del, add) = ime_diff(prev, &cur);
        *prev = cur;
        if del == 0 && add.is_empty() { return; }
        raw.events.retain(|e| !matches!(e, Event::Text(_)));
        let key = |k| [true, false].map(|pressed| Event::Key { key: k, physical_key: None, pressed, repeat: false, modifiers: Default::default() });
        for _ in 0..del { raw.events.extend(key(egui::Key::Backspace)); }
        for (n, part) in add.split('\n').enumerate() {
            if n > 0 { raw.events.extend(key(egui::Key::Enter)); }
            if !part.is_empty() { raw.events.push(Event::Text(part.to_string())); }
        }
    }
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) { self.frame(ui, frame.info().cpu_usage.map(|s| s * 1000.0)); }
}
impl App {
    /// 한 장(eframe 없이도 돈다 -- 기능 시험 e2e.rs 가 창 없이 부른다)
    fn frame(&mut self, ui: &mut egui::Ui, cpu_ms: Option<f32>) {
        let ctx = ui.ctx().clone();
        if let Some(e) = ctx.multi_touch().filter(|_| self.ph.tab == 0).and_then(|m| pinch_wheel(m.zoom_delta)) { ctx.input_mut(|i| i.events.push(e)); }
        // 폰 «뒤로»(winit 안드로이드 = BrowserBack) · PC 창 = Esc
        if ctx.input(|i| i.key_pressed(egui::Key::BrowserBack) || i.key_pressed(egui::Key::Escape)) && !self.ph.back() { leave(); }
        self.pump(ctx.input(|i| i.focused));
        self.ph.ui(ui, TOP, BOTTOM, cpu_ms);
        self.wants(&ctx);
        self.flush();
        if self.live.is_some() { ctx.request_repaint_after(std::time::Duration::from_millis(250)); }
        if let Some(path) = self.shot.clone() {
            self.frames += 1;
            let at = if self.live.is_some() { 150 } else { 3 }; // 첫 장은 글꼴 배치 -- 셋째 장을 찍는다(서버 연결이면 답이 올 때까지 150장)
            // 캡처용: RTAPP_MT=지표 이름(매크로 탭에서 그 줄을 펼친 채)
            if self.frames == 5 && let Ok(v) = std::env::var("RTAPP_ORD") { self.ph.want_side = Some(if v == "SHORT" { "SHORT" } else { "LONG" }); } // 캡처용: 주문 선을 연 채(가짜 서버로만)
            if self.frames == 100 && std::env::var("RTAPP_ORD").is_ok_and(|v| v == "MANAGE") { rtui::ord::with(|s| { s.x(false); if std::env::var_os("RTAPP_ARMED").is_none() { s.pm_click(); } }); } // 캡처용: 선 도구를 닫고 MANAGE 판을 연 채
            if self.frames == 100 && let Ok(v) = std::env::var("RTAPP_MT") && let Some(m) = self.ph.tabs.as_mut().and_then(|t| t[0].feed.mt.as_mut()) { m.sel = Some(v); }
            // 캡처용: RTAPP_ACC=아래탭[:기간[:달 뒤로[:날짜]]] (예 cal:2:1:2026-11-12)
            if self.frames == 100 && let Ok(v) = std::env::var("RTAPP_ACC") { let q: Vec<&str> = v.split(':').collect(); rtui::acc::poke(|s| { s.tab = q[0].into(); if let Some(k) = q.get(1).and_then(|k| k.parse().ok()) { s.span = k; } if let Some(k) = q.get(2).and_then(|k| k.parse().ok()) { s.back = k; } s.sel = q.get(3).map(|d| d.to_string()); }); }
            if self.frames < at { ctx.request_repaint(); }
            if self.frames == at { ctx.request_screenshot(move |img| { save_png(&path, &img); std::process::exit(0); }); }
        }
    }
}

#[cfg(not(target_os = "android"))]
fn save_png(path: &str, img: &egui::ColorImage) {
    let mut e = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(path).expect("png 만들기")), img.size[0] as u32, img.size[1] as u32);
    e.set_color(png::ColorType::Rgba);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().and_then(|mut w| w.write_image_data(img.as_raw())).expect("png 쓰기");
}
#[cfg(target_os = "android")]
fn save_png(_: &str, _: &egui::ColorImage) {}

fn get_of(v: &serde_json::Value, k: &str) -> Option<serde_json::Value> { Some(v[k].clone()).filter(|v| !v.is_null()) }

/// 서버 연결 카드 넷(page.rs card 와 같은 깃발): 풋프린트 = 묻기(Poll · 1주일 늘) · 나머지 = 허브·제 주소
const TAB_SLOT: [u8; 4] = [rtui::slot::NONE, rtui::slot::NEWS, rtui::slot::NONE, rtui::slot::ACC];

fn live_cards(l: &Live, cfg: rtui::fp::Cfg, asset: &str) -> (rtui::Chart, [rtui::Chart; 3], [rtui::Chart; 4]) {
    use rtui::feed::{Feed, Source, Urls};
    let (sym, dp, unit) = rtui::asset_cfg(asset).or(rtui::asset_cfg("eth")).unwrap();
    let urls = || { let d = Urls::default(); Urls { api: l.glue.api().to_string(), trade_ws: l.glue.trade_ws().map_or(d.trade_ws, str::to_string), hub: d.hub } };
    let mk = |src: Source, main: bool| { let mut c = rtui::default_cfg(phone::BARS, 412.0, 700.0, cfg.tz_off_min); (c.split, c.phone, c.dp, c.unit) = (cfg.split, cfg.phone, dp, unit.into()); rtui::Chart::new(Feed::new(asset, sym, src, urls(), main), c, pos2(0.0, 0.0), egui::Color32::TRANSPARENT) };
    let (mut main, mut s1, mut mc, mut fc) = (mk(Source::Poll, true), mk(Source::Push, false), mk(Source::Push, false), mk(Source::Push, false));
    main.view.bars = phone::BARS;
    (s1.feed.s1_only, mc.feed.mc_only, fc.feed.dirs_only) = (true, true, true);
    // 나머지 탭(page.rs card 의 Mt·News·Opt·Acc 깃발)
    let (mut mt, news, mut opt, acc) = (mk(Source::Push, false), mk(Source::Push, false), mk(Source::Push, false), mk(Source::Push, false));
    mt.feed.mt = Some(Box::default());
    (opt.feed.opt.on, opt.feed.opt.ck) = (true, 1.0);
    rtui::news::start(); rtui::news::set_natural(true); rtui::acc::start();
    rtui::set_cur(rtui::slot::MAIN);
    (main, [s1, mc, fc], [mt, news, opt, acc])
}

/// 합성 자료(서버 주소가 없을 때): rtui 시험 입력을 그대로 싣는다 -- (차트, 카드 자료가 지어진 시각, 청산 아랫줄 자료)
fn demo_chart(cfg: rtui::fp::Cfg) -> (rtui::Chart, f64, rtui::liqx::State) {
    let mut chart = rtui::Chart::from_json(include_str!("../../rtui/compare/fixture/footprint.json"), include_str!("../../rtui/compare/fixture/market-history.json"), cfg, pos2(0.0, 0.0), eframe::egui::Color32::TRANSPARENT);
    chart.view.bars = phone::BARS;
    // 아래 카드의 합성 자료 = rtui 시험 입력(지어낸 값 · 서버 연결 A1 전까지 -- 머리 줄 «합성 자료» 꼬리표가 알린다)
    let fx = |s: &str| serde_json::from_str::<serde_json::Value>(s).unwrap();
    let f = &mut chart.feed;
    for m in fx(include_str!("../../rtui/compare/fixture/s1_in.json")).as_array().unwrap() { f.s1.apply(m); }
    f.mc = Some(fx(include_str!("../../rtui/compare/fixture/mc_in.json"))[0].clone());
    let d = fx(include_str!("../../rtui/compare/fixture/fc_in.json"))[0].clone();
    let get = |k: &str| Some(d[k].clone()).filter(|v| !v.is_null());
    (f.fc, f.pred) = ([get("trend"), None, get("rb"), get("rr"), None, None], get("pred"));
    if let Some(px) = d["price"].as_f64() { f.prices.insert(f.asset.clone(), px); }
    let demo_now = d["now"].as_f64().unwrap_or(0.0);
    // «청산» 보기·청산 기둥·틱 보기 합성 자료(같은 시험 입력)
    let lx = fx(include_str!("../../rtui/compare/fixture/liqx_in.json"))[0].clone();
    let lq = fx(include_str!("../../rtui/compare/fixture/liq_in.json"));
    (f.liq_tab, f.liq_map) = (get_of(&lx, "tab"), get_of(&lq[0], "map"));
    if let Some(t) = f.liq_tab.as_mut() { t["remain"] = fx(include_str!("../../rtui/compare/fixture/rem_in.json"))[0]["tab"]["remain"].clone(); }
    f.on_fpl_map(0, Some(&lq[2]["map"].to_string()));
    let mut x = rtui::liqx::State::new("24H").unwrap();
    x.on_all(Some(&lx["all"].to_string()));
    x.on_bars(Some(&serde_json::json!({ "bars": lx["bars"] }).to_string()));
    rtui::tick::demo(&fx(include_str!("../../rtui/compare/fixture/tick_in.json"))[8]);
    (chart, demo_now, x)
}

fn new_app(cc: &eframe::CreationContext, shot: Option<String>, tab: usize) -> App { make(&cc.egui_ctx, glue::Cfg::load(), shot, tab) }
/// 앱 만들기 -- server = 서버 주소·머리(없으면 합성 자료)
fn make(ctx: &egui::Context, server: Option<glue::Cfg>, shot: Option<String>, tab: usize) -> App {
    ctx.set_fonts(rtui::draw::fonts());
    rtui::draw::canvas_like(ctx);
    let cfg = phone_cfg();
    let live = server.map(|c| Live { glue: glue::Glue::new(c, ctx.clone()), at: 0.0, acct_at: 0.0, seqw: Default::default() });
    let (chart, side, tabs, demo_now, x) = match &live { Some(l) => { let (m, s, t) = live_cards(l, cfg, &std::env::var("RTAPP_ASSET").unwrap_or("eth".into())); (m, Some(s), Some(t), 0.0, None) } None => { let (c, t, x) = demo_chart(cfg); (c, None, None, t, Some(x)) } };
    rtui::liqv::set_phone(true);
    let env = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<f32>().ok()); // 캡처용: RTAPP_SCROLL(밀어 둘 px) · RTAPP_VIEW(보기 번호)
    // 캡처용: RTAPP_LAND(전체화면 켠 채) · RTAPP_PICK(코인 고르기 판 연 채)
    let mut ph = phone::Phone { full: env("RTAPP_LAND").is_some(), want_full: None, want_asset: None, taps: vec![], pick: env("RTAPP_PICK").is_some(), peek: false, tabs, tab_h: [0.0; 4], chart, tab, note: None, want_side: None, upd: None, want_upd: false, plot: eframe::egui::Rect::NOTHING, demo_now, side, now: 0.0, tag: None, view: 0, tick_n: 2000, liqx: x, help: None, jump: env("RTAPP_SCROLL"), pick_tf: env("RTAPP_TFPICK").is_some(), sheet: env("RTAPP_SHEET").is_some() };
    if let Some(i) = env("RTAPP_TF") { ph.set_tf(i as usize); } // 캡처용: 봉 번호(phone.rs TFS)
    rtui::inp::with(|s| s.init(&store_load())); // 지표 켬(mcLine) -- 웹 localStorage 몫
    ph.set_view(env("RTAPP_VIEW").map_or(0, |v| v as usize));
    rtui::ord::disable(); // 새 앱 = 잠긴 채(주문 층은 스레드 전역)
    rtui::ordui::set_pt(if cfg!(target_os = "android") { "touch" } else { "mouse" }); // 터치 규칙: 진입 두 번 확인 · 실주문 선은 0.25초 누른 뒤 끌기
    App { ph, live, shot, frames: 0, ime: None, ask: None, inst_fail: false, pc_ord: cfg!(not(target_os = "android")) && std::env::var_os("RTAPP_ORD").is_some() }
}

/// 1단 · 휴대폰 기하(옆 기둥은 아래 칸 · 좌우 여백 0)
fn phone_cfg() -> rtui::fp::Cfg {
    let mut cfg = rtui::default_cfg(phone::BARS, 412.0, 700.0, -540);
    (cfg.split, cfg.phone) = (0.0, true);
    cfg
}

/// 전체화면 = 화면을 가로로(Activity.setRequestedOrientation · 6 = 가로(센서 따라 좌우) · −1 = 기기 설정대로). 실패는 조용히 넘긴다(화면은 그대로 세로 -- 단추만 켜진 채)
#[cfg(target_os = "android")]
static APP: std::sync::OnceLock<winit::platform::android::activity::AndroidApp> = std::sync::OnceLock::new();
#[cfg(target_os = "android")]
fn orient(land: bool) {
    let Some(app) = APP.get() else { return };
    let vm = unsafe { jni::JavaVM::from_raw(app.vm_as_ptr().cast()) };
    let _ = vm.attach_current_thread(|env| -> jni::errors::Result<()> {
        let act = unsafe { jni::objects::JObject::from_raw(env, app.activity_as_ptr().cast()) };
        env.call_method(&act, jni::jni_str!("setRequestedOrientation"), jni::jni_sig!((jint) -> void), &[jni::JValue::Int(if land { 6 } else { -1 })])?;
        Ok(())
    });
}

/// 닫을 것이 없을 때의 «뒤로» = 앱을 뒤로 보낸다(Activity.moveTaskToBack -- 끝내지 않는다 · 다시 열면 그대로)
#[cfg(target_os = "android")]
fn leave() {
    let Some(app) = APP.get() else { return };
    let vm = unsafe { jni::JavaVM::from_raw(app.vm_as_ptr().cast()) };
    let _ = vm.attach_current_thread(|env| -> jni::errors::Result<()> {
        let act = unsafe { jni::objects::JObject::from_raw(env, app.activity_as_ptr().cast()) };
        env.call_method(&act, jni::jni_str!("moveTaskToBack"), jni::jni_sig!((jboolean) -> jboolean), &[jni::JValue::Bool(true)])?;
        Ok(())
    });
}
#[cfg(not(target_os = "android"))]
fn leave() {}

/// 주문 잠금(MainActivity.java): "ask" = 지문·화면 잠금 확인 창 띄우기 · "lock" = 다시 잠그기 · "get" = 풀렸는가. 실패(옛 안드로이드·화면 잠금 없음·예외)는 잠긴 채
#[cfg(target_os = "android")]
fn guard(op: &str) -> bool {
    let Some(app) = APP.get() else { return false };
    let vm = unsafe { jni::JavaVM::from_raw(app.vm_as_ptr().cast()) };
    vm.attach_current_thread(|env| -> jni::errors::Result<bool> {
        let act = unsafe { jni::objects::JObject::from_raw(env, app.activity_as_ptr().cast()) };
        let r = match op {
            "ask" => env.call_method(&act, jni::jni_str!("unlock"), jni::jni_sig!(() -> void), &[]).map(|_| false),
            "lock" => env.call_method(&act, jni::jni_str!("lock"), jni::jni_sig!(() -> void), &[]).map(|_| false),
            _ => env.call_method(&act, jni::jni_str!("isUnlocked"), jni::jni_sig!(() -> jboolean), &[]).and_then(|v| v.z()),
        };
        if r.is_err() { env.exception_clear(); }
        Ok(r.unwrap_or(false))
    }).unwrap_or(false)
}
#[cfg(not(target_os = "android"))]
fn guard(_: &str) -> bool { false }

/// 앱 저장(웹 localStorage 몫): 앱 files 폴더의 rtapp_store.json {이름: 글} -- rtui 가 내놓는 {"Store":{key,val}} 를 그대로 적는다(지표 켬 mcLine · 주문 비중 linePct · 접기 ltFold)
/// 시험에서는 읽지도 쓰지도 않는다(시험끼리 섞인다)
fn store_load() -> serde_json::Value {
    if cfg!(test) { return serde_json::json!({}); }
    std::fs::read_to_string(data_dir().join("rtapp_store.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).filter(serde_json::Value::is_object).unwrap_or_else(|| serde_json::json!({}))
}
fn store_put(reqs: &[serde_json::Value]) {
    let kv: Vec<(&str, &str)> = reqs.iter().filter_map(|r| Some((r["Store"]["key"].as_str()?, r["Store"]["val"].as_str()?))).collect();
    if kv.is_empty() || cfg!(test) { return; }
    let mut v = store_load();
    for (k, x) in kv { v[k] = x.into(); }
    let _ = std::fs::write(data_dir().join("rtapp_store.json"), v.to_string());
}
/// 받은 APK 를 두는 곳(안드로이드 = 앱 files 폴더 -- manifest 의 FileProvider 가 내주는 자리)
fn data_dir() -> std::path::PathBuf {
    #[cfg(target_os = "android")]
    return APP.get().and_then(|a| a.internal_data_path()).unwrap_or_default();
    #[cfg(not(target_os = "android"))]
    std::env::temp_dir()
}
/// 받은 APK 를 시스템 설치 화면에 넘긴다: FileProvider 주소(manifest «dev.tradingroom.m0.apk») + Intent VIEW. 설치를 누르는 것은 사용자(안드로이드가 조용한 설치를 막는다)
/// 실패 = false → 칩 글이 «설치 화면 실패»(조용히 넘기면 눌러도 아무 일이 없어 보인다 -- 12-08) · 폰 실기 확인 전
#[cfg(target_os = "android")]
fn install(path: &std::path::Path) -> bool {
    use jni::{JValue, jni_sig, jni_str, objects::JObject};
    fn go(env: &mut jni::Env, act: &JObject, path: &str) -> jni::errors::Result<()> {
        let p = env.new_string(path)?;
        let file = env.new_object(jni_str!("java/io/File"), jni_sig!("(Ljava/lang/String;)V"), &[JValue::Object(&p)])?;
        let auth = env.new_string("dev.tradingroom.m0.apk")?;
        // 앱 클래스는 FindClass 로 안 잡힌다 -- android-activity 가 이 스레드에 걸어 둔 앱 클래스 로더로
        let fp = env.load_class(jni_str!("androidx.core.content.FileProvider"))?;
        let uri = env.call_static_method(fp, jni_str!("getUriForFile"), jni_sig!("(Landroid/content/Context;Ljava/lang/String;Ljava/io/File;)Landroid/net/Uri;"), &[JValue::Object(act), JValue::Object(&auth), JValue::Object(&file)])?.l()?;
        let view = env.new_string("android.intent.action.VIEW")?;
        let it = env.new_object(jni_str!("android/content/Intent"), jni_sig!("(Ljava/lang/String;)V"), &[JValue::Object(&view)])?;
        let mime = env.new_string("application/vnd.android.package-archive")?;
        env.call_method(&it, jni_str!("setDataAndType"), jni_sig!("(Landroid/net/Uri;Ljava/lang/String;)Landroid/content/Intent;"), &[JValue::Object(&uri), JValue::Object(&mime)])?;
        env.call_method(&it, jni_str!("addFlags"), jni_sig!("(I)Landroid/content/Intent;"), &[JValue::Int(1)])?; // 1 = FLAG_GRANT_READ_URI_PERMISSION
        env.call_method(act, jni_str!("startActivity"), jni_sig!("(Landroid/content/Intent;)V"), &[JValue::Object(&it)])?;
        Ok(())
    }
    let Some(app) = APP.get() else { return false };
    let vm = unsafe { jni::JavaVM::from_raw(app.vm_as_ptr().cast()) };
    vm.attach_current_thread(|env| -> jni::errors::Result<bool> {
        let act = unsafe { JObject::from_raw(env, app.activity_as_ptr().cast()) };
        let ok = go(env, &act, &path.to_string_lossy()).is_ok();
        if !ok { env.exception_clear(); } // 걸린 예외를 두면 다음 JNI 호출에서 앱이 죽는다
        Ok(ok)
    }).unwrap_or(false)
}
#[cfg(not(target_os = "android"))]
fn install(_: &std::path::Path) -> bool { true }

fn options() -> eframe::NativeOptions {
    eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([412.0, 915.0]).with_decorations(false).with_title("트레이딩룸"),
        #[cfg(not(target_os = "android"))]
        renderer: eframe::Renderer::Glow, // WSLg 에서 되는 것
        #[cfg(target_os = "android")]
        renderer: eframe::Renderer::Wgpu, // GameActivity + wgpu = 11-20 사용자 폰에서 확인한 조합
        ..Default::default()
    }
}

/// PC 창(w×h · 기본 412×915) · shot = 셋째 장을 png 로 찍고 끝 · tab = 처음 탭
pub fn run(shot: Option<String>, size: [f32; 2], tab: usize) -> eframe::Result {
    let mut o = options();
    o.viewport = o.viewport.with_inner_size(size);
    eframe::run_native("트레이딩룸", o, Box::new(move |cc| Ok(Box::new(new_app(cc, shot, tab)))))
}

/// 12-14 지지·저항 알림 상주 서비스 켜기(MainActivity.startAlerts → AlertService.java) -- 주소·머리는 이 빌드의 접속 설정(glue::Cfg) 그대로. 설정 없거나 실패면 조용히(앱은 그대로)
#[cfg(target_os = "android")]
fn alerts() {
    let (Some(app), Some(c)) = (APP.get(), glue::Cfg::load()) else { return };
    let hdr = c.headers.iter().map(|(k, v)| format!("{k}: {v}")).collect::<Vec<_>>().join("; ");
    let vm = unsafe { jni::JavaVM::from_raw(app.vm_as_ptr().cast()) };
    let _ = vm.attach_current_thread(|env| -> jni::errors::Result<()> {
        let act = unsafe { jni::objects::JObject::from_raw(env, app.activity_as_ptr().cast()) };
        let (a, h) = (env.new_string(&c.api)?, env.new_string(&hdr)?);
        env.call_method(&act, jni::jni_str!("startAlerts"), jni::jni_sig!("(Ljava/lang/String;Ljava/lang/String;)V"), &[jni::JValue::Object(&a), jni::JValue::Object(&h)])?;
        Ok(())
    });
}

#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
fn android_main(app: winit::platform::android::activity::AndroidApp) {
    let _ = APP.set(app.clone());
    alerts();
    let mut o = options();
    o.android_app = Some(app);
    eframe::run_native("트레이딩룸", o, Box::new(|cc| Ok(Box::new(new_app(cc, None, 0))))).unwrap();
}

#[cfg(test)]
mod t {
    use super::*;
    #[test]
    fn ime() {
        assert_eq!(ime_diff("", "ㅎ"), (0, "ㅎ".into()));
        assert_eq!(ime_diff("ㅎ", "하"), (1, "하".into()));
        assert_eq!(ime_diff("한", "한그"), (0, "그".into()));
        assert_eq!(ime_diff("한글", "한"), (1, String::new()));
        assert_eq!(ime_diff("abc", "abc"), (0, String::new()));
    }
    #[test]
    fn pinch() {
        assert!(pinch_wheel(1.0).is_none());
        let dy = |z| match pinch_wheel(z) { Some(Event::MouseWheel { delta, .. }) => delta.y, _ => panic!() };
        assert!(dy(1.1) > 0.0 && dy(0.9) < 0.0); // 벌리면 휠 위(확대) · 오므리면 아래
        assert!((dy(2.0) + dy(0.5)).abs() < 1e-3); // 벌렸다 오므리면 제자리
    }
}
