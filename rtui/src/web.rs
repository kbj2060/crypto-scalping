//! 웹어셈블리 입구. 입출력(fetch·WebSocket·타이머·탭 숨김)은 index.html 의 얇은 접착이 한다:
//! Rust 가 할 일(feed::Req)을 `window.rtui_io(JSON)` 로 넘기고, 접착은 결과를 on_get · on_ws · on_ws_close 로 돌려준다. 타이머 = 접착의 500ms tick(app.js POLL_MS 16).
use super::*;
use eframe::egui::pos2;
use std::rc::Rc;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = performance)]
    fn now() -> f64;
    #[wasm_bindgen(js_namespace = Date, js_name = now)]
    fn date_now() -> f64;
    /// at = 카드 차례(한 화면 page.rs · 혼자 뜨는 페이지 = 0) -- 접착은 응답·소켓 글을 같은 차례로 돌려준다
    #[wasm_bindgen(js_namespace = window)]
    fn rtui_io(reqs: &str, at: u32);
}

thread_local! {
    static CH: RefCell<Option<Rc<RefCell<Chart>>>> = Default::default();
    /// 한 화면(?card 없이 · page.rs) -- 있으면 CH 대신(차례 0 = 풋프린트)
    static PG: RefCell<Option<Rc<RefCell<crate::page::Page>>>> = Default::default();
    /// 첫 장(performance.now): [아무 그림, 풋프린트 차트] -- compare/page_onepage.py 첫 그림 시간
    static FIRST: RefCell<[f64; 2]> = const { RefCell::new([f64::NAN; 2]) };
    static CTX: RefCell<Option<Context>> = Default::default();
    /// 마지막으로 그린 장면 -- JSON 은 하네스가 scene() 을 부를 때만 만든다(매 프레임 만들면 프레임당 3~4ms: rtui/bench 측정)
    static LAST: RefCell<Option<(fp::Scene, Option<hover::Hover>)>> = Default::default();
    /// 측정(compare/live_bench.py): ui() 끝 시각(performance.now) · ui() 시간(ms)
    static LAT: RefCell<(Vec<f64>, Vec<f64>)> = Default::default();
}

fn with<R>(f: impl FnOnce(&mut Chart) -> R) -> Option<R> { with_at(0, f) }
/// 차례 at 카드(한 화면) · 혼자 뜨는 페이지는 늘 그 카드 하나
fn with_at<R>(at: usize, f: impl FnOnce(&mut Chart) -> R) -> Option<R> {
    if let Some(pg) = PG.with(|p| p.borrow().clone()) {
        let mut pg = pg.borrow_mut();
        let r = f(&mut pg.cards.get_mut(at)?.ch);
        flush_page(&mut pg);
        return Some(r);
    }
    let ch = CH.with(|c| c.borrow().clone())?;
    let r = f(&mut ch.borrow_mut());
    flush(&mut ch.borrow_mut(), 0);
    Some(r)
}
fn with_page<R>(f: impl FnOnce(&mut crate::page::Page) -> R) -> Option<R> {
    let pg = PG.with(|p| p.borrow().clone())?;
    let mut pg = pg.borrow_mut();
    let r = f(&mut pg);
    flush_page(&mut pg);
    Some(r)
}
/// 쌓인 할 일을 접착에 넘기고, 그릴 것이 바뀌었으면 다시 그리기를 부른다(바뀐 게 없으면 egui 는 프레임을 안 돈다)
fn flush(ch: &mut Chart, at: u32) {
    crate::inp::with(|s| s.sent(ch.feed.out.iter().filter_map(|r| match r { feed::Req::Get { kind, url } => Some(format!("{at}|{kind:?}|{url}")), _ => None }))); // 코인 바꾼 뒤 옛 응답 버리기(inp.rs stale · 요청마다 그때 코인 세대)
    let io = crate::inp::take_out(); if !io.is_empty() { rtui_io(&serde_json::Value::Array(io).to_string(), at); } // 지표·코인·알림·메모 할 일(inp.rs)
    let io = crate::ord::take_out(); if !io.is_empty() { rtui_io(&serde_json::Value::Array(io).to_string(), at); } // 주문 층 요청(ord.rs · ?orders=1 일 때만 생긴다)
    let io = crate::tick::take_out(); if !io.is_empty() { rtui_io(&serde_json::Value::Array(io).to_string(), at); } // 틱 보기 기억(tickOrd2k)
    if !ch.feed.out.is_empty() { rtui_io(&serde_json::to_string(&std::mem::take(&mut ch.feed.out)).unwrap(), at); }
    if ch.feed.take_dirty() { CTX.with(|c| if let Some(c) = c.borrow().as_ref() { c.request_repaint(); }); }
}
/// 한 화면: 카드마다 -- 허브 소켓은 주인 카드만 연다(나머지 카드의 소켓 할 일은 버린다 · 글은 page.on_hub 가 나눠 준다)
fn flush_page(pg: &mut crate::page::Page) {
    for i in 0..pg.cards.len() {
        let own = pg.owns_ws(i);
        let ch = &mut pg.cards[i].ch;
        if !own { ch.feed.out.retain(|r| matches!(r, feed::Req::Get { .. })); }
        flush(ch, i as u32);
    }
}

/// 마지막으로 그린 장면(JSON) -- 비교 하네스
#[wasm_bindgen]
pub fn scene() -> Option<String> { LAST.with(|l| l.borrow().as_ref().map(|(sc, hv)| scene_json(sc, hv.as_ref()))) }
/// 창 상태(JSON) -- 비교 하네스
#[wasm_bindgen]
pub fn state() -> Option<String> { with(|c| c.state_json().to_string()) }
#[wasm_bindgen]
pub fn tick(hidden: bool) {
    if with_page(|p| p.tick(date_now(), hidden)).is_some() { return; }
    with(|c| { let w = c.view.want_week(); c.feed.tick(date_now(), hidden, w) });
}
/// kind = "Footprint" | "History" | "Week" | "LiqSig" | "Liq" | "LiqTail" · body = 응답 글자(실패면 null)
/// at = 물은 카드 차례(한 화면 · 없으면 0)
#[wasm_bindgen]
pub fn on_get(kind: &str, body: Option<String>, at: Option<u32>, url: Option<String>) {
    if let Some(u) = url.as_deref() { if crate::inp::with(|s| s.stale(&format!("{}|{kind}|{u}", at.unwrap_or(0)))) { release(kind); return; } } // 코인을 바꾸기 전에 나간 응답(inp.rs · 12-03 요청마다 세대)
    with_at(at.unwrap_or(0) as usize, |c| match kind {
        k if k.starts_with("Inp") => { let api = c.feed.urls.api.clone(); crate::inp::with(|s| s.on_get(k, body.as_deref(), date_now(), &api)); c.feed.dirty = true; }
        "OrdAll" => crate::ord::with(|s| s.on_all(body.as_deref())).unwrap_or(()), // 주문 층 24h 닿을 확률(/api/liq-tab?asset=all -- 보통 GET)
        "TickBars" => { crate::tick::on_get(body.as_deref()); c.feed.dirty = true; }
        k if k.starts_with("Ord") => { // 주문 층 답 = {"s": 상태, "b": 글} · 끊김 = null
            let r = body.as_deref().and_then(|b| serde_json::from_str::<serde_json::Value>(b).ok()).map(|v| (v["s"].as_u64().unwrap_or(0) as u16, v["b"].as_str().unwrap_or("").to_string()));
            crate::ord::with(|s| s.on_resp(k, r, date_now())); c.feed.dirty = true;
        }
        "Footprint" => c.feed.on_footprint(body.as_deref()),
        "History" => c.feed.on_history(body.as_deref(), date_now()),
        "Week" => c.feed.on_week(body.as_deref(), date_now()),
        "Oi" => c.feed.on_oi(body.as_deref()),
        "LiqSig" => c.feed.on_liq_sig(body.as_deref()),
        "Liq" => c.feed.on_liq(body.as_deref()),
        "LiqTail" => c.feed.on_liq_tail(body.as_deref()),
        "Mc" => c.feed.on_mc(body.as_deref()),
        "Acct" => { crate::ord::with(|s| s.on_acct(body.as_deref())); crate::tick::on_acct(body.as_deref()); c.feed.on_acct(body.as_deref()) } // 주문 층도 같은 계좌(원본 latestBinanceAccount 하나)
        "DirShort" => c.feed.on_dirs(body.as_deref()),
        "PredRec" => c.feed.on_pred(body.as_deref()),
        "Trend" => c.feed.on_fc(feed::Kind::Trend, body.as_deref()),
        "Tex" => c.feed.on_fc(feed::Kind::Tex, body.as_deref()),
        "Vol4h" => c.feed.on_fc(feed::Kind::Vol4h, body.as_deref()),
        "Dir4h" => c.feed.on_fc(feed::Kind::Dir4h, body.as_deref()),
        "Band" => c.feed.on_fc(feed::Kind::Band, body.as_deref()),
        "Radar" => c.feed.on_fc(feed::Kind::Radar, body.as_deref()),
        "LiqTab" => c.feed.on_liq_tab(body.as_deref()),
        "LiqMap" => c.feed.on_liq_map(body.as_deref()),
        "FplMap1" => c.feed.on_fpl_map(0, body.as_deref()),
        "FplMap7" => c.feed.on_fpl_map(1, body.as_deref()),
        "FplMap30" => c.feed.on_fpl_map(2, body.as_deref()),
        "Book" => { crate::book::on_get(body.as_deref()); c.feed.dirty = true; }
        "BookLong" => { crate::book::on_long(body.as_deref()); c.feed.dirty = true; }
        "BookFine" => { crate::book::on_fine(body.as_deref()); c.feed.dirty = true; }
        "BookCol" => { crate::bookcol::on_get(body.as_deref(), &c.feed.asset); c.feed.dirty = true; }
        "Tilt" => { crate::book::on_tilt(body.as_deref()); c.feed.dirty = true; }
        "LiqAll" => { crate::ovl::on_get(kind, body.as_deref()); c.feed.dirty = true; if let Some(x) = c.feed.liqx.as_mut() { x.on_all(body.as_deref()) } } // 풋프린트 꼬리표도 쓴다(ovl.rs)
        "LiqBars" => if let Some(x) = c.feed.liqx.as_mut() { x.on_bars(body.as_deref()) },
        "MtTrend" | "MtToday" | "MtTreas" | "MtXyz" | "MtCal" => if let Some(m) = c.feed.mt.as_mut() {
            use feed::Kind::*;
            m.on_get(match kind { "MtTrend" => MtTrend, "MtToday" => MtToday, "MtTreas" => MtTreas, "MtXyz" => MtXyz, _ => MtCal }, body.as_deref(), date_now());
            c.feed.dirty = true;
        },
        "Gex" => c.feed.on_gex(body.as_deref(), date_now()),
        "Smile" => c.feed.on_smile(body.as_deref()),
        "OvlTrend" | "OvlSwing" | "OvlSit" | "OvlTex" => { crate::ovl::on_get(kind, body.as_deref()); c.feed.dirty = true; }
        "Situation" => { crate::dirb::on_get(body.as_deref()); c.feed.dirty = true; }
        "HeadState" | "HeadAlert" | "HeadSpk" => { crate::head::on_get(kind, body.as_deref(), date_now()); c.feed.dirty = true; }
        "News" | "NewsMc" | "NewsGex" | "NewsCal" => { crate::news::on_get(kind, body.as_deref()); c.feed.dirty = true; }
        "Ob5m" => { crate::ob5m::on_get(body.as_deref(), &c.feed.asset.clone()); c.feed.dirty = true; }
        "Fp1m" => { crate::fp1m::on_get(body.as_deref(), &c.feed.asset.clone()); c.feed.dirty = true; }
        "FpdPp" => { let api = c.feed.urls.api.clone(); crate::fpd::on_get(kind, body.as_deref(), &api, &mut c.feed.out); c.feed.dirty = true; }
        "FpdDays" | "FpdCells" | "FpdHeat" | "FpdX" => { let api = c.feed.urls.api.clone(); crate::fpd::on_get(kind, body.as_deref(), &api, &mut c.feed.out); c.feed.dirty = true; }
        "BbmTape" | "BbmHeatF" | "BbmHeatC" => { crate::bbm::on_get(kind, body.as_deref()); c.feed.dirty = true; }
        "AccAcct" | "AccPath" => { crate::acc::on_get(kind, body.as_deref(), date_now()); c.feed.dirty = true; }
        "Ice" => { crate::ice::on_get(body.as_deref(), date_now()); c.feed.dirty = true; }
        _ => {}
    });
}
/// 버린 옛 코인 답(inp stale)도 «답 기다림»은 푼다 -- 안 풀면 코인을 오간 뒤 그 칸이 다시 안 묻고 멈춘다(12-07 호가 띠 · 같은 꼴 점검: 1분 풋프린트·버블 테이프·히트맵) ·
///   각 칸의 «실패» 경로(None)가 기다림만 풀고 받은 것은 그대로 두는 칸만 -- 1단 호가 기둥(bookcol)은 10초 보호가 따로 있고 None 이 그림을 지워서 빼고, 일봉 풋프린트(fpd)는 코인 바꿀 때 set_on 이 비운다
fn release(kind: &str) {
    match kind {
        "Book" | "BookLong" | "BookFine" | "Tilt" => crate::book::on_stale(kind),
        "TickBars" => crate::tick::release(),
        "Fp1m" => crate::fp1m::on_get(None, ""),
        "BbmTape" | "BbmHeatF" | "BbmHeatC" => crate::bbm::on_get(kind, None),
        _ => {}
    }
}
/// at = 소켓을 연 카드 차례(한 화면 · 허브 주인이면 가격 줄을 나눠 준다)
#[wasm_bindgen]
pub fn on_ws(text: &str, at: Option<u32>) {
    let at = at.unwrap_or(0) as usize;
    if with_page(|p| if at == p.hub() { p.on_hub(text, date_now()) } else if let Some(c) = p.cards.get_mut(at) { c.ch.feed.on_ws(text, date_now()) }).is_some() { return; }
    with(|c| c.feed.on_ws(text, date_now()));
}
#[wasm_bindgen]
pub fn on_ws_close(at: Option<u32>) {
    let at = at.unwrap_or(0) as usize;
    if with_page(|p| if at == p.hub() { p.on_hub_close() } else if let Some(c) = p.cards.get_mut(at) { c.ch.feed.on_ws_close() }).is_some() { return; }
    with(|c| c.feed.on_ws_close());
}
/// rtcore 밀기 자리(아직 연결 없음 -- rtcore/src/proto.rs Footprint JSON)
#[wasm_bindgen]
pub fn on_push(json: &str) -> Result<(), JsValue> {
    let p: feed::Push = serde_json::from_str(json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    with(|c| c.feed.apply_push(p));
    Ok(())
}
/// 하네스: 창 봉 수를 바로(지금 화면 쪽은 chartWindowBars 를 바로 쓴다 -- compare/capture.py)
#[wasm_bindgen]
pub fn set_bars(n: f64) { with(|c| { c.view.bars = n; c.feed.dirty = true; }); }
/// 5m·30m·1h 버튼 = 1·6·12
#[wasm_bindgen]
pub fn tf(k: i32) { with(|c| c.tf(k as i64, date_now())); }
/// 카드 머리 보기·봉 단추 줄을 켠다(혼자 뜨는 풋프린트 페이지 · tabs.rs -- 차트 상자를 줄 높이만큼 내린다)
#[wasm_bindgen]
pub fn tabs_on() { with(crate::tabs::enable); }
/// localStorage 값(JSON {snapPins, mcLine, dashTheme, ncSeenAt} · 없으면 null) -- start 바로 뒤(inp.rs init)
#[wasm_bindgen]
pub fn inp_init(json: &str) { let v: serde_json::Value = serde_json::from_str(json).unwrap_or_default(); crate::tick::init(&v); with(|c| { crate::inp::with(|s| s.init(&v)); c.feed.dirty = true; }); }
/// 맨 위 줄 오른쪽 지표·코인·테마·알림을 켠다(혼자 뜨는 풋프린트 페이지 · inp.rs)
#[wasm_bindgen]
pub fn inp_on() { with(|c| { let (a, api) = (c.feed.asset.clone(), c.feed.urls.api.clone()); crate::inp::enable(&a, date_now(), &api); }); }
#[wasm_bindgen]
pub fn inp_tick(hidden: bool) { with(|c| { let api = c.feed.urls.api.clone(); crate::inp::tick(date_now(), hidden, &api); }); }
/// 접착의 서비스워커·PushManager 답(inp.rs St::on_push)
#[wasm_bindgen]
pub fn inp_push(json: &str) { let v: serde_json::Value = serde_json::from_str(json).unwrap_or_default(); with(|c| { let api = c.feed.urls.api.clone(); crate::inp::with(|s| s.on_push(&v, &api)); c.feed.dirty = true; }); }
/// 시험(compare/inp_e2e.py · liqv_e2e.py): 누르기 자리 JSON {inp, acc, tabs: [[x,y,w,h,이름]..], liqv: [[x,y,w,h,이름,눌림]..], note, wr: [[x,y,w,h]]} -- 화면 px
#[wasm_bindgen]
pub fn test_hits() -> String {
    let o = PG.with(|p| p.borrow().as_ref().and_then(|p| p.borrow().cards.iter().find(|c| c.k == crate::page::K::Acc).map(|c| c.ch.origin)))
        .or_else(|| CH.with(|c| c.borrow().as_ref().map(|c| c.borrow().origin))).unwrap_or(pos2(0.0, 0.0));
    let row = |r: [f64; 4], n: String| serde_json::json!([r[0], r[1], r[2], r[3], n]);
    let (inp, rects, push) = crate::inp::with(|s| (s.hits.iter().map(|(r, h)| row(*r, crate::inp::hit_name(h))).collect::<Vec<_>>(), s.rects,
        serde_json::json!({"step": s.push.step, "perm": s.push.perm, "supported": s.push.supported, "reg": s.push.reg, "sub": s.push.sub, "busy": s.push.busy, "main": format!("{:?}", s.main()), "result": s.push.result.0})));
    let acc: Vec<_> = crate::acc::tab_hits().into_iter().map(|(r, n)| row([r[0] + o.x as f64, r[1] + o.y as f64, r[2], r[3]], n)).collect();
    let tabs: Vec<_> = crate::tabs::test_hits().into_iter().map(|(r, n)| row(r, n)).collect();
    let liqv: Vec<_> = crate::liqv::test_hits().into_iter().map(|(r, n, on)| serde_json::json!([r[0], r[1], r[2], r[3], n, on])).collect();
    serde_json::json!({"push": push, "inp": inp, "acc": acc, "tabs": tabs, "liqv": liqv, "note": rects.0.map_or(vec![], |r| vec![r]), "wr": rects.1.map_or(vec![], |r| vec![r])}).to_string()
}
/// 시험: 모달 단추·✕ 처리기(inp.rs act)
/// 기본 켬(11-30 · ?orders=0 이면 끔): 차트 위 주문 층을 켠다 -- store = 브라우저 기억 {linePct, ltFold} · 켜기 전엔 주문 단추·요청이 하나도 없다
#[wasm_bindgen]
pub fn orders_on(store: &str) {
    let v: serde_json::Value = serde_json::from_str(store).unwrap_or_default();
    with(|c| { let (a, api) = (c.feed.asset.clone(), c.feed.urls.api.clone()); crate::ord::enable(&a, &api, date_now(), &v); c.feed.dirty = true; });
}
/// 하네스(compare/ord_e2e.py): 주문 층 단추 자리 [이름, x, y, w, h] · 자리·지금가·선 값
#[wasm_bindgen]
pub fn ord_hits() -> String { crate::ordui::test_hits() }
/// 접착: 창 pointerdown(잡기 단계)의 pointerType -- 주문 층 터치 규칙(원본 linePt · entryPop touched)
#[wasm_bindgen]
pub fn ord_pt(pt: &str) { crate::ordui::set_pt(pt); }
#[wasm_bindgen]
pub fn ord_state() -> String {
    crate::ord::with(|s| serde_json::json!({"geo": s.geo.map(|g| [g.ymax, g.ymin, g.mt, g.pb, g.ml, g.cw, g.e, g.f]), "price": s.price, "asset": s.asset,
        "tool": s.tool.as_ref().map(|t| serde_json::json!({"tp": t.tp, "sl": t.sl, "entry": t.entry, "placed": t.placed, "arm": t.arm})), "pt": s.pt, "pop": s.pop, "acct": !s.acct.is_null(), "armed": s.armed().map(|a| a.0), "edit": s.edit.as_ref().map(|e| format!("{e:?}")), "adrag": s.adrag, "drag": s.drag.is_some(), "shown": s.armed_shown(), "focus": crate::ordui::focus_name(), "tick": s.tick, "alt": s.alt, "inflight": s.inflight()}).to_string()).unwrap_or_default()
}
#[wasm_bindgen]
pub fn inp_act(name: &str) { with(|c| { let api = c.feed.urls.api.clone(); crate::inp::act(name, &api); c.feed.dirty = true; }); }
pub fn perf_now() -> f64 { now() }
/// 측정: 한 화면 프레임을 나눈 평균 ms(이름 → ms) 를 비우며 돌려준다
#[wasm_bindgen]
pub fn prof() -> String {
    let names = ["main", "head", "ticker", "mth", "s1", "mc", "fc", "mt", "news", "opt", "acc", "pre", "post"];
    crate::PROF.with(|p| { let mut p = p.borrow_mut(); let n = p.1.max(1) as f64;
        let v: serde_json::Map<String, serde_json::Value> = names.iter().zip(p.0.iter()).map(|(k, s)| (k.to_string(), serde_json::json!((s / n * 100.0).round() / 100.0))).collect();
        let out = serde_json::json!({"frames": p.1, "ms": v}).to_string(); *p = ([0.0; 13], 0); out })
}
/// 측정: [ui() 끝 시각..] NaN [ui() 시간 ms..] 를 비우며 돌려준다
#[wasm_bindgen]
pub fn take_lat() -> Vec<f64> { LAT.with(|l| { let mut l = l.borrow_mut(); let mut v = std::mem::take(&mut l.0); v.push(f64::NAN); v.extend(std::mem::take(&mut l.1)); v }) }

struct WebApp(Rc<RefCell<Chart>>);
impl eframe::App for WebApp {
    fn clear_color(&self, _v: &egui::Visuals) -> [f32; 4] { self.0.borrow().bg.to_normalized_gamma_f32() }
    fn ui(&mut self, ui: &mut egui::Ui, _f: &mut eframe::Frame) {
        let t0 = now();
        let mut ch = self.0.borrow_mut();
        let r = ch.ui(ui, date_now());
        flush(&mut ch, 0);
        if r.is_some() { LAST.with(|l| *l.borrow_mut() = r); }
        let t1 = now();
        LAT.with(|l| { let mut l = l.borrow_mut(); l.0.push(t1); l.1.push(t1 - t0); });
    }
}

struct PageApp(Rc<RefCell<crate::page::Page>>);
impl eframe::App for PageApp {
    fn clear_color(&self, _v: &egui::Visuals) -> [f32; 4] { Color32::from_rgb(0x1a, 0x1f, 0x27).to_normalized_gamma_f32() }
    fn ui(&mut self, ui: &mut egui::Ui, _f: &mut eframe::Frame) {
        let t0 = now();
        let mut pg = self.0.borrow_mut();
        let r = pg.ui(ui, date_now());
        flush_page(&mut pg);
        let t1 = now();
        FIRST.with(|f| { let mut f = f.borrow_mut(); if f[0].is_nan() { f[0] = t1; } if f[1].is_nan() && r.is_some() { f[1] = t1; } });
        if r.is_some() { LAST.with(|l| *l.borrow_mut() = r); }
        LAT.with(|l| { let mut l = l.borrow_mut(); l.0.push(t1); l.1.push(t1 - t0); });
    }
}
/// 측정: 첫 장 시각(performance.now) [아무 그림, 풋프린트 차트] -- 아직이면 NaN
#[wasm_bindgen]
pub fn first_paint() -> Vec<f64> { FIRST.with(|f| f.borrow().to_vec()) }
/// 시험(compare/page_layout.py): 지난 장에 그린 카드 상자(페이지 px · 흐름 0) + 누르기 자리(tabs · inp -- 화면 px) + 흐름
#[wasm_bindgen]
pub fn page_boxes() -> String {
    let (b, y, lock, nat) = PG.with(|p| p.borrow().as_ref().map(|p| { let p = p.borrow(); (p.drawn.clone(), p.y, p.lock, p.nat()) })).unwrap_or_default();
    let inp: Vec<_> = crate::inp::with(|s| s.hits.iter().map(|(r, h)| serde_json::json!([r[0], r[1] + y, r[2], r[3], crate::inp::hit_name(h)])).collect());
    let tabs: Vec<_> = crate::tabs::test_hits().into_iter().map(|(r, n)| serde_json::json!([r[0], r[1] + y, r[2], r[3], n])).collect();
    let z = CTX.with(|c| c.borrow().as_ref().map_or(1.0, |c| c.zoom_factor())); // 점 → CSS px(작은 창 맞춤 확대 -- page.rs)
    serde_json::json!({"y": y, "z": z, "lock": lock, "nat": nat, "boxes": b.into_iter().map(|(n, r)| (n.to_string(), serde_json::json!(r))).collect::<serde_json::Map<_, _>>(), "inp": inp, "tabs": tabs}).to_string()
}
/// 시험: Option 사다리 범위(opt.rs 칩) · 지난 장 칩 자리
#[wasm_bindgen]
pub fn opt_scope() -> String { crate::opt::scope_dbg() }
/// 시험: 흐름을 바로(페이지 px)
#[wasm_bindgen]
pub fn page_scroll(y: f64) { with_page(|p| { p.y = y.max(0.0); p.goal = None; }); CTX.with(|c| if let Some(c) = c.borrow().as_ref() { c.request_repaint(); }); }

/// 한 화면(?card 없이 -- page.rs): 창 = 1920×1080 데스크톱 배치 · 카드 열하나가 제 주소로 받는다(같은 주소 한 번 = 접착) · api·ws·hub = start 와 같다
#[wasm_bindgen]
pub async fn start_page(canvas_id: String, asset: String, tz: i32, api: String, ws: String, hub: String) -> Result<(), JsValue> {
    use eframe::wasm_bindgen::JsCast;
    let mut urls = feed::Urls::default();
    if !api.is_empty() { urls.api = api; }
    if !ws.is_empty() { urls.trade_ws = ws; }
    if !hub.is_empty() { urls.hub = hub; }
    let pg = crate::page::Page::new(&asset, &urls, tz as i64, date_now()).ok_or_else(|| JsValue::from_str("흐름 코인이 아니다(app.js FLOW_ASSETS)"))?;
    let pg = Rc::new(RefCell::new(pg));
    PG.with(|p| *p.borrow_mut() = Some(pg.clone()));
    let canvas = eframe::web_sys::window().unwrap().document().unwrap().get_element_by_id(&canvas_id).unwrap()
        .dyn_into::<eframe::web_sys::HtmlCanvasElement>()?;
    // 확대 = 브라우저 몫(원본처럼): Ctrl+휠·핀치는 브라우저로 넘기고(eframe 기본은 막는다) · egui 키보드 확대(Ctrl +/−)는 끈다(브라우저 확대와 겹쳐 두 번 커졌다) -- 작은 창 맞춤 확대는 page.rs 하나만
    let opts = eframe::WebOptions { should_prevent_default: Box::new(|e| !matches!(e, egui::Event::Zoom(_) | egui::Event::MouseWheel { modifiers: egui::Modifiers { ctrl: true, .. }, .. })), ..Default::default() };
    eframe::WebRunner::new().start(canvas, opts, Box::new(move |cc| {
        cc.egui_ctx.set_fonts(draw::fonts());
        draw::canvas_like(&cc.egui_ctx);
        cc.egui_ctx.options_mut(|o| o.zoom_with_keyboard = false);
        CTX.with(|c| *c.borrow_mut() = Some(cc.egui_ctx.clone()));
        Ok(Box::new(PageApp(pg)))
    })).await
}

/// asset = ?asset= · (x, y) = 상자 왼쪽 위 · w·h = viewBox(0 이면 창에 맞춤) · tz = getTimezoneOffset · bg = 0xRRGGBB(0xFFFFFFFF 투명)
/// week = 지표 스위치 기본값이 1주일을 늘 부르나(feed::Feed::week_always) · api·ws·hub = 주소(feed::Urls -- 빈 글자면 기본) · push = 풋프린트·체결을 rtcore 허브에서(feed::Source::Push)
/// card = "s1" 이면 1초 수급 카드만(s1.rs · push 여야 자료가 온다) · "mc" 면 시장 맥락 ①② 만(mc.rs · 같은 출처 /api/market-context) · "acct" 면 계좌 칩만(acct.rs) · "dirs" 면 ⑤ 예측 줄 전체(fc.rs · 같은 출처 /api/trend · dir-short · dir4h · regime-band · risk-radar · pred-record + 허브 가격 · push 로 연다) · "liq7"(liqN · N = 지도 기간 1·7·30·60·90·180·365) 이면 «청산» 탭 청산맵만(liq.rs · push 로 연다) · "rem60"(remN · N = 입력 기간 7·30·60·90·180·365) 이면 «청산» 탭 «남은 매물 일봉별»만(rem.rs · push 로 연다)
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub async fn start(canvas_id: String, asset: String, x: f32, y: f32, w: f64, h: f64, tz: i32, bg: u32, week: bool, api: String, ws: String, push: bool, hub: String, card: String) -> Result<(), JsValue> {
    use eframe::wasm_bindgen::JsCast;
    let (sym, dp, unit) = asset_cfg(&asset).ok_or_else(|| JsValue::from_str("흐름 코인이 아니다(app.js FLOW_ASSETS)"))?;
    let mut urls = feed::Urls::default();
    if !api.is_empty() { urls.api = api; }
    if !ws.is_empty() { urls.trade_ws = ws; }
    if !hub.is_empty() { urls.hub = hub; }
    let bgc = if bg == u32::MAX { Color32::TRANSPARENT } else { Color32::from_rgb((bg >> 16) as u8, (bg >> 8) as u8, bg as u8) };
    let mut cfg = default_cfg(view::FP_BARS, w, h, tz as i64);
    (cfg.dp, cfg.unit) = (dp, unit.into());
    let mut ch = Chart::new(feed::Feed::new(&asset, sym, if push { feed::Source::Push } else { feed::Source::Poll }, urls, week), cfg, pos2(x, y), bgc);
    ch.fill = w == 0.0;
    ch.feed.s1_only = card == "s1"; // 1초 수급 카드만(index.html ?card=s1 -- 허브 밀기로 연다)
    ch.feed.mc_only = card == "mc";
    ch.feed.dirs_only = card == "dirs";
    ch.feed.opt.on = card == "opt"; // Option 카드만(opt.rs · w = 카드 폭 · h = 사다리 높이 · push 로 연다)
    if let Some(d) = card.strip_prefix("liq").and_then(|d| d.parse::<u32>().ok()).filter(|d| [1, 7, 30, 60, 90, 180, 365].contains(d)) { (ch.feed.liq_only, ch.feed.liq_days) = (true, d); }
    if let Some(d) = card.strip_prefix("rem").and_then(|d| d.parse::<u32>().ok()).filter(|d| [7, 30, 60, 90, 180, 365].contains(d)) { (ch.feed.rem_only, ch.rem.win) = (true, d); }
    if let Some(x) = card.strip_prefix("liqx").and_then(crate::liqx::State::new) { (ch.feed.liqx, ch.feed.rem_only, ch.feed.source) = (Some(x), true, feed::Source::Push); } // «청산» 탭 아랫줄(?card=liqx · liqx1W 처럼 주기) -- 허브 가격이라 늘 밀기
    ch.feed.acct_only = card == "acct"; // 계좌 칩(맨 위 전광판)만 -- 같은 출처 /api/binance-account + 허브 «모든 종목» 가격(push 로 연다)
    // card = "mt" 면 Macro Trend 카드(mt.rs · /api/macro-trend · macro-today · treasury-futures · xyz100 · macro-calendar · w·h = #mtBody) · "mth" 면 풋프린트 머리 «Macro» 요약만(오른쪽 붙임)
    if card == "mt" || card == "mth" { let mut s = Box::<mt::Store>::default(); s.head = card == "mth"; ch.feed.mt = Some(s); }
    if card == "dirb" { crate::dirb::enable(); } // 왼쪽 위 «지표 방향» 판만(dirb.rs · /api/situation 1초 · ETH 만 · 판 왼쪽 위 = x·y)
    if card == "head" { crate::head::start(); ch.feed.acct_only = true; } // 풋프린트 머리 작은 칸(head.rs · 세션·발표 배지·급변 칩·코인 이름·포지션 요약 · 상자 = 1920×136 페이지 자리 · 계좌 + 허브 가격 = acct_only)
    if card == "news" { crate::news::start(); } // News 카드 + ⑤ 다음 24시간(news.rs · /api/news · market-context · gex · macro-calendar · w·h = #newsBody)
    if card == "acc" { crate::acc::start(); } // Account 카드(acc.rs · /api/binance-account 10초 · /api/cycle-path · w·h = 머리 아래 본문 1872×934)
    if card == "ice" { crate::ice::start(); } // 알림 센터 «전진 검증 중» 아이스버그 칩(ice.rs · /api/iceberg 30초 · ETH·XRP · 폭 602)
    let ch = Rc::new(RefCell::new(ch));
    CH.with(|c| *c.borrow_mut() = Some(ch.clone()));
    let canvas = eframe::web_sys::window().unwrap().document().unwrap().get_element_by_id(&canvas_id).unwrap()
        .dyn_into::<eframe::web_sys::HtmlCanvasElement>()?;
    eframe::WebRunner::new().start(canvas, eframe::WebOptions::default(), Box::new(move |cc| {
        cc.egui_ctx.set_fonts(draw::fonts());
        draw::canvas_like(&cc.egui_ctx);
        CTX.with(|c| *c.borrow_mut() = Some(cc.egui_ctx.clone()));
        Ok(Box::new(WebApp(ch)))
    })).await
}

/// 측정: 창 없이 n 프레임(앞 30 버림) -- [구성 ms, 테셀레이션 ms] × n 을 펼친 배열
#[wasm_bindgen]
pub fn bench(fp_json: String, mh_json: String, w: f64, h: f64, bars: f64, tz: i32, n: usize) -> Vec<f64> {
    let mut ch = Chart::from_json(&fp_json, &mh_json, default_cfg(bars, w, h, tz as i64), pos2(113.0, 126.0), Color32::from_rgb(0x1e, 0x22, 0x29));
    let ctx = new_ctx();
    let mut out = vec![];
    for f in 0..n + 30 {
        ch.nudge(f);
        let (a, b) = bench_frame(&ctx, &mut ch, &now);
        if f >= 30 { out.push(a); out.push(b); }
    }
    out
}
