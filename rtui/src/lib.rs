//! rtui -- 웹 대시보드 화면을 egui(네이티브 + 웹어셈블리)로. 첫 카드: 데스크톱 1920 풋프린트 카드(지금 화면 그대로 옮김).
//! data = 응답 모양 · feed = 자료가 들어오는 자리(묻기/밀기 · @trade 형성 봉 · 현재가) · view = 창 상태·마우스 조작·30m/1h 묶기
//! · fp = 차트 가공(기하·칸·캔들·델타·POC·축·알약) · lane = 아래 레인 · profile = 체결·델타·TPO 기둥 · marks = 스택·청산 동그라미
//! · hover = 십자선·가격 배지·툴팁 · draw = egui 그리기.
pub mod acct;
pub mod bbm;
pub mod book;
pub mod bookcol;
pub mod brk;
pub mod data;
pub mod dirs;
pub mod eqs;
pub mod eqopt;
pub mod dirb;
pub mod fc;
pub mod draw;
pub mod feed;
pub mod fp;
pub mod fpd;
pub mod fp1m;
pub mod force;
pub mod head;
pub mod help;
pub mod ice;
pub mod inp;
pub mod hover;
pub mod lane;
pub mod liq;
pub mod liqcol;
pub mod liqx;
pub mod liqv;
pub mod marks;
pub mod profile;
pub mod rem;
pub mod mc;
pub mod meas;
pub mod rng;
pub mod sg;
pub mod mt;
pub mod opt;
pub mod ord;
pub mod ordui;
pub mod ob5m;
pub mod ovl;
pub mod news;
pub mod acc;
pub mod page;
pub mod s1;
pub mod srl;
pub mod tabs;
pub mod tick;
pub mod view;
pub mod zz;

use eframe::egui::{self, Color32, Context, Event, MouseWheelUnit, PointerButton, Pos2, Rect, vec2};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};

/// 한 화면(page.rs)에서 지금 묻고 그리는 카드 -- 전역 상태 모듈(head·news·acc·inp·tabs·fp1m)이 제 카드에서만 켜지게. 혼자 뜨는 페이지 = 늘 전부(!0).
pub mod slot { pub const MAIN: u8 = 1; pub const HEAD: u8 = 2; pub const NEWS: u8 = 4; pub const ACC: u8 = 8; pub const NONE: u8 = 0; pub const ALL: u8 = u8::MAX; }
thread_local! { static CUR: Cell<u8> = const { Cell::new(slot::ALL) }; }
pub fn cur(s: u8) -> bool { CUR.with(|c| c.get() & s != 0) }
pub fn set_cur(s: u8) { CUR.with(|c| c.set(s)); }
thread_local! { static QUIET: Cell<bool> = const { Cell::new(false) }; }
/// 휴대폰 앱: true 인 동안 차트의 캔들 정보(호버)와 «지표 방향» 판을 안 그린다(앱이 길게 누를 때만 false) · 기본 false = 데스크톱 그대로
pub fn set_quiet(q: bool) { QUIET.with(|c| c.set(q)); }
pub(crate) fn quiet() -> bool { QUIET.with(|c| c.get()) }
thread_local! { static TAP: Cell<Option<eframe::egui::Pos2>> = const { Cell::new(None) }; }
/// 앱(rtapp): 카드를 화면 밖 자리에 그리는 동안, 그 자리 좌표로 옮긴 누르기 한 번(그린 뒤 None 으로) -- 카드는 `click_at` 으로 읽는다
pub fn set_tap(p: Option<eframe::egui::Pos2>) { TAP.with(|c| c.set(p)); }
thread_local! { static PLAIN: Cell<bool> = const { Cell::new(false) }; }
/// 앱(rtapp): 카드를 화면 밖 자리에 여러 폭으로 그릴 때 egui 입력 위젯(계좌 메모·오답노트 칸)은 안 만든다 -- 같은 위젯을 한 장에 두 번 만들면 egui 가 죽고, 화면 밖 위젯은 어차피 못 누른다
pub fn set_plain(on: bool) { PLAIN.with(|c| c.set(on)); }
pub(crate) fn plain() -> bool { PLAIN.with(|c| c.get()) }
thread_local! { static SHIELD: Cell<Option<u64>> = const { Cell::new(None) }; }
/// 팝업·서랍·주문 단추처럼 뒤 차트로 누르기를 안 넘기는 자리 위에 마우스가 있다(이번 장) -- 누르기 사건은 각자 지우지만 더블클릭은 포인터 상태라 이것으로 막는다
pub(crate) fn shield(ctx: &Context) { SHIELD.with(|c| c.set(Some(ctx.cumulative_frame_nr()))); }
/// 이번·지난 장에 가림막 위였다 = 뒤 차트는 더블클릭을 받지 않는다(그리는 차례와 무관하게)
pub(crate) fn shielded(ctx: &Context) -> bool { SHIELD.with(|c| c.get()).is_some_and(|n| ctx.cumulative_frame_nr() <= n + 1) }
/// 이번 장의 누르기 자리(화면 좌표) -- 앱이 넘긴 것이 있으면 그것
pub(crate) fn click_at(ui: &eframe::egui::Ui) -> Option<eframe::egui::Pos2> { TAP.with(|c| c.get()).or_else(|| ui.input(|i| if i.pointer.primary_clicked() { i.pointer.interact_pos() } else { None })) }

/// 마지막 그림의 자리(app.js chartGeo -- 끌기·휠이 화면 px → 봉으로 바꾼다)
/// 청산 탭 툴팁(원본 showTooltip · 맨 위 층) -- 빈 줄이면 안 띄운다
pub(crate) fn show_tip(ui: &egui::Ui, rows: rem::Rows, q: Pos2) {
    if let Some(mut t) = hover::tip_rows(rows, [q.x as f64, q.y as f64]) { let sr = ui.ctx().content_rect(); draw::tip(&draw::tip_painter(ui.ctx()), &mut t, sr.width(), sr.height()); }
}
#[derive(Clone, Copy, Default)]
pub struct LastGeo { pub ml: f64, pub cw: f64, pub n: f64, pub mt: f64, pub pb: f64, pub side_x: f64, /** 가격축 · 지금가(주문 층 ordui.rs) */ pub ymin: f64, pub ymax: f64, pub cur: f64 }

pub struct Chart {
    pub feed: feed::Feed,
    pub view: view::View,
    pub cfg: fp::Cfg,
    /// svg 상자 왼쪽 위(화면 px) -- 비교 캡처에서 지금 화면과 같은 자리
    pub origin: Pos2,
    /// 바탕(투명이면 칠하지 않는다: 비교 캡처는 지금 화면의 바탕을 뒤에 깐다)
    pub bg: Color32,
    /// 창 크기에 맞춰 cfg.w_all·h_all 을 매 프레임 다시 잡는다(혼자 뜨는 페이지)
    pub fill: bool,
    pub geo: Option<LastGeo>,
    /// 4417 pillWMax: 글자 수 → 본 가장 넓은 알약 폭
    pill_max: RefCell<HashMap<usize, f64>>,
    /// 1초 수급 카드가 마지막으로 그린 것(새 봉 첫 1~2초에 흐리게 남긴다 -- app.js 7180)
    s1_last: Option<Vec<fp::Prim>>,
    /// «남은 매물» 카드(feed.rem_only): 기간 · 보기 · 끌기 · 마지막 자리
    pub rem: rem::Rem,
    /// 청산 원 입력 기억: (tf, 받은 feed.liq, feed.week_liq) → byTs(초 → tf 봉) -- 셋이 그대로면 매 장 2천 봉 iso 글 읽기·복사를 건너뛴다
    liq_by: LiqMemo,
    /// Shift+끌기 측정 박스(meas.rs)
    pub meas: meas::St,
    /// 구간 분석(rng.rs · 머리 단추·A 로 켬)
    pub rng: rng::St,
}

impl Chart {
    pub fn new(feed: feed::Feed, cfg: fp::Cfg, origin: Pos2, bg: Color32) -> Self {
        Self { feed, view: view::View::default(), cfg, origin, bg, fill: false, geo: None, pill_max: Default::default(), s1_last: None, rem: Default::default(), liq_by: None, meas: Default::default(), rng: Default::default() }
    }

    /// 1초 수급 카드 한 장(feed.s1_only) -- 상자 = cfg.w_all×h_all(fill 이면 창)
    pub fn ui_s1(&mut self, ui: &mut egui::Ui) {
        if self.fill { let r = ui.ctx().content_rect(); (self.cfg.w_all, self.cfg.h_all) = ((r.width() - 2.0 * self.origin.x) as f64, (r.height() - 2.0 * self.origin.y) as f64); }
        let (w, h) = (self.cfg.w_all, self.cfg.h_all);
        let p = ui.painter();
        if self.bg.a() > 0 { p.rect_filled(p.clip_rect(), 0.0, self.bg); }
        let measure = |s: &str, z: f64, wt: u16| draw::measure(p, s, z, wt);
        let all = [0.0, 0.0, w, h];
        match s1::scene(&self.feed.s1, w, h, self.cfg.tz_off_min, &measure) {
            Some(v) => { draw::paint(p, &v, self.origin, all, all, 1.0); self.s1_last = Some(v); }
            None => match &self.s1_last { Some(v) => draw::paint(p, v, self.origin, all, all, 0.35), None => draw::paint(p, &s1::wait_text(w, h), self.origin, all, all, 1.0) },
        }
    }
    /// 시장 맥락 ①② 한 장(feed.mc_only) -- 폭 = cfg.w_all(fill 이면 창) · 높이 = mc::H
    pub fn ui_mc(&mut self, ui: &mut egui::Ui) {
        if self.fill { self.cfg.w_all = (ui.ctx().content_rect().width() - 2.0 * self.origin.x) as f64; }
        let p = ui.painter();
        if self.bg.a() > 0 { p.rect_filled(p.clip_rect(), 0.0, self.bg); }
        let all = [0.0, 0.0, self.cfg.w_all, mc::H];
        draw::paint(p, &mc::scene(self.feed.mc.as_ref(), &self.feed.asset, self.cfg.w_all), self.origin, all, all, 1.0);
    }
    /// 1단 시장 맥락 판 셋(mc::wide · 한 화면 page.rs Narrow) -- 폭 = cfg.w_all · 반환 = 높이(⑤ 예측 줄 위)
    pub fn ui_mc_wide(&mut self, ui: &mut egui::Ui, now: f64) -> f64 {
        let p = ui.painter();
        let measure = |s: &str, z: f64, wt: u16, mono: bool| if mono { p.layout_no_wrap(s.to_owned(), draw::mono(z as f32, wt), egui::Color32::WHITE).size().x as f64 } else { draw::measure(p, s, z, wt) };
        let (v, h) = mc::wide(self.feed.mc.as_ref(), &self.feed.asset, self.cfg.w_all, now, self.cfg.dp, &self.cfg.unit, &measure);
        let all = [0.0, 0.0, self.cfg.w_all, h];
        draw::paint(p, &v, self.origin, all, all, 1.0);
        h
    }
    /// 계좌 칩 한 장(feed.acct_only) -- 폭 = cfg.w_all(fill 이면 창) · 높이 = acct::H · 숫자가 흐르는 동안 계속 다시 그린다
    pub fn ui_acct(&mut self, ui: &mut egui::Ui, now: f64) {
        if self.fill { self.cfg.w_all = (ui.ctx().content_rect().width() - 2.0 * self.origin.x) as f64; }
        let p = ui.painter();
        if self.bg.a() > 0 { p.rect_filled(p.clip_rect(), 0.0, self.bg); }
        let cs = acct::chips(self.feed.acct.as_ref(), &self.feed.prices);
        if acct::paint(p, &cs, self.origin.x, self.origin.y, self.cfg.w_all, now) { ui.ctx().request_repaint(); }
    }
    /// ⑤ 예측 줄 전체(feed.dirs_only · fc.rs) -- 폭 = cfg.w_all(fill 이면 창) · 15분·90분 지연 판정·레벨 5분 남은 초가 시간에 걸리니 1초마다 다시 그린다
    pub fn ui_dirs(&mut self, ui: &mut egui::Ui, now: f64) -> f64 {
        if self.fill { self.cfg.w_all = (ui.ctx().content_rect().width() - 2.0 * self.origin.x) as f64; }
        let p = ui.painter();
        if self.bg.a() > 0 { p.rect_filled(p.clip_rect(), 0.0, self.bg); }
        let f = &self.feed;
        let i = fc::In { asset: &f.asset, now, price: f.prices.get(&f.asset).copied(), trend: f.fc[0].as_ref(),
                         pred: f.pred.as_ref(), rb: f.fc[2].as_ref(), rr: f.fc[3].as_ref(), tex: f.fc[4].as_ref(), mfe: f.fc[5].as_ref() };
        let measure = |s: &str, z: f64, wt: u16, mono: bool| if mono { p.layout_no_wrap(s.to_owned(), draw::mono(z as f32, wt), egui::Color32::WHITE).size().x as f64 } else { draw::measure(p, s, z, wt) };
        let w = self.cfg.w_all;
        let (groups, h) = fc::section(&i, w, &measure);
        let all = [0.0, 0.0, w, h];
        for (y, v) in &groups { draw::paint(p, v, self.origin + vec2(0.0, *y as f32), all, all, 1.0); }
        ui.ctx().request_repaint_after(std::time::Duration::from_secs(1));
        h
    }
    /// «청산» 탭 청산맵 한 장(feed.liq_only) -- svg 상자 = cfg.w_all×h_all(fill 이면 창 − 범례 줄) · 범례는 그 아래
    pub fn ui_liq(&mut self, ui: &mut egui::Ui) {
        if self.fill { let r = ui.ctx().content_rect(); (self.cfg.w_all, self.cfg.h_all) = ((r.width() - 2.0 * self.origin.x) as f64, (r.height() - 2.0 * self.origin.y - 20.0) as f64); }
        let pa = ui.painter();
        if self.bg.a() > 0 { pa.rect_filled(pa.clip_rect(), 0.0, self.bg); }
        self.liq_at(ui, self.origin, self.cfg.w_all, self.cfg.h_all);
    }
    /// 지금 코인 가격: 체결마다 오는 가격(latestLivePriceByAsset) → 허브 «모든 종목» -- 12-03 펜 메모 «청산 탭에 현재가가 바로바로 안 들어온다»(모든 종목 묶음만 봤다)
    pub fn live_px(&self) -> f64 { let f = &self.feed; if f.price > 0.0 { f.price } else { f.prices.get(&f.asset).copied().unwrap_or(0.0) } }
    /// 청산맵 svg 상자(o · w×h) + 그 아래 범례(«청산» 보기 liqv.rs 도)
    pub fn liq_at(&mut self, ui: &egui::Ui, o: Pos2, w: f64, h: f64) {
        let live = self.live_px();
        let f = &mut self.feed;
        let p = liq::price(live, f.liq_tab.as_ref());
        let mp = f.liq_map.as_ref().and_then(|m| liq::live_tp(m, &mut f.liq_sw, live, &f.candles)).and_then(|t| liq::map_of(&t, p));
        let pa = ui.painter();
        let measure = |s: &str, z: f64, wt: u16| draw::measure(pa, s, z, wt);
        let mut v = liq::scene(mp.as_ref(), f.liq_tab.as_ref(), f.liq_days as usize, p, w, h).unwrap_or_else(liq::empty);
        v.extend(liq::legend(h, &measure));
        let all = [0.0, 0.0, w, h + 20.0];
        draw::paint(pa, &v, o, all, all, 1.0);
        if let Some(q) = ui.input(|i| i.pointer.hover_pos()).filter(|q| q.x >= o.x && q.y >= o.y && ((q.x - o.x) as f64) <= w && ((q.y - o.y) as f64) <= h) {
            show_tip(ui, liq::tip(mp.as_ref(), f.liq_tab.as_ref(), f.liq_days as usize, p, w, (q.x - o.x) as f64), q);
        }
    }
    /// «청산» 탭 «남은 매물 일봉별» 한 장(feed.rem_only) -- 위 = 지표 줄(.lq-rib) · 가운데 = svg 상자 cfg.w_all×h_all(fill 이면 창 − 지표 − 범례) · 아래 = 범례 · 간격 5(.lq-b gap)
    /// Macro Trend 카드(feed.mt) -- 본문 = cfg.w_all×h_all(fill 이면 창 · 1920 화면 #mtBody 1838×917) · 머리 요약(head) = 오른쪽 붙임 · 줄을 누르면 그 지표
    /// 본문은 원본처럼 응답이 올 때 지은 시각(Store::drawn)으로 · 머리 요약은 다음 발표까지 남은 시간이 흐르니 1초마다
    /// 반환 = 머리 요약이면 그린 (폭, 높이)
    pub fn ui_mt(&mut self, ui: &mut egui::Ui, now: f64) -> Option<(f64, f64)> {
        if self.fill { let r = ui.ctx().content_rect(); (self.cfg.w_all, self.cfg.h_all) = ((r.width() - 2.0 * self.origin.x) as f64, (r.height() - 2.0 * self.origin.y) as f64); }
        let (w, h, o, tz) = (self.cfg.w_all, self.cfg.h_all, self.origin, self.cfg.tz_off_min);
        let p = ui.painter();
        if self.bg.a() > 0 { p.rect_filled(p.clip_rect(), 0.0, self.bg); }
        let measure = |s: &str, z: f64, wt: u16, mono: bool| if mono { p.layout_no_wrap(s.to_owned(), draw::mono(z as f32, wt), Color32::WHITE).size().x as f64 } else { draw::measure(p, s, z, wt) };
        let click = click_at(ui);
        let eq =if eqs::on(&self.feed.asset) { self.feed.asset.clone() } else { String::new() };
        let Some(m) = self.feed.mt.as_mut() else { return None };
        if m.eq != eq { (m.eq, m.drawn) = (eq, 0.0); m.ver += 1; } // 12-07 주식·ETF: 코인 열 접기·상관 줄(mt.rs)
        if m.head {
            let (v, hw, hh) = mt::head(&m.input(now, tz), &measure);
            let all = [0.0, 0.0, hw, hh];
            draw::paint(p, &mt::prims(&v, &measure), o + vec2((w - hw) as f32, 0.0), all, all, 1.0);
            ui.ctx().request_repaint_after(std::time::Duration::from_secs(1));
            return Some((hw, hh));
        }
        if let Some(c) = click { if m.click((c.x - o.x) as f64, (c.y - o.y) as f64, now) { ui.ctx().request_repaint(); } }
        let out = mt::body(&m.input(if m.drawn > 0.0 { m.drawn } else { now }, tz), w, h, &measure);
        (m.sel, m.rows, m.left, m.h) = (out.sel, out.rows, out.left, out.h);
        draw::paint(p, &mt::prims(&out.items, &measure), o, out.det, out.det, 1.0);
        None
    }
    /// Macro Trend 본문 내용 높이만(안 그림 · 누르기 안 받음 -- 한 화면 fit1 밖 카드가 화면 밖일 때) -- 자료 전이면 None
    pub fn mt_natural(&mut self, ui: &egui::Ui, now: f64) -> Option<f64> {
        let (w, tz) = (self.cfg.w_all, self.cfg.tz_off_min);
        let p = ui.painter();
        let measure = |s: &str, z: f64, wt: u16, mono: bool| if mono { p.layout_no_wrap(s.to_owned(), draw::mono(z as f32, wt), Color32::WHITE).size().x as f64 } else { draw::measure(p, s, z, wt) };
        let m = self.feed.mt.as_mut()?;
        let out = mt::body(&m.input(if m.drawn > 0.0 { m.drawn } else { now }, tz), w, 0.0, &measure);
        (out.h > 0.0).then(|| { m.h = out.h; out.h })
    }
    /// Option 카드 한 장(feed.opt.on) -- 폭 = cfg.w_all(fill 이면 창) · 사다리 높이 = cfg.h_all(0 이면 1080 창 fitLadderFormula 514) · /api/gex 가 온 시각·가격으로 그린다(원본도 그때만 다시 그린다)
    pub fn ui_opt(&mut self, ui: &mut egui::Ui, wall: f64) -> f64 {
        if self.fill { self.cfg.w_all = (ui.ctx().content_rect().width() - 2.0 * self.origin.x) as f64; }
        if let Some(c) = click_at(ui) { opt::scope_click((c.x - self.origin.x) as f64, (c.y - self.origin.y) as f64); } // 사다리 범위 칩(5327)
        let p = ui.painter();
        if self.bg.a() > 0 { p.rect_filled(p.clip_rect(), 0.0, self.bg); }
        let f = &self.feed;
        let c: Vec<(i64, f64)> = f.candles.iter().map(|c| (c.time, c.close)).collect();
        let eq = eqs::on(&f.asset); // 12-07 주식·ETF = 예시 옵션 카드(eqopt) -- /api/gex 를 기다리지 않고 지금 시각·허브 가격
        let i = opt::In { asset: &f.asset, now: if eq { wall } else { f.opt.at }, tz: self.cfg.tz_off_min as f64, price: if eq { Some(f.price).filter(|p| *p > 0.0) } else { f.opt.px }, gex: f.opt.gex.as_ref(), smile: &f.opt.smile, candles: &c,
                          acct: f.acct.as_ref(),
                          lad: if self.cfg.h_all > 0.0 { self.cfg.h_all } else { 514.0 }, ck: if f.opt.ck > 0.0 { f.opt.ck } else { 0.9 }, hd: f.opt.hd };
        let measure = |s: &str, z: f64, wt: u16, mono: bool| if mono { p.layout_no_wrap(s.to_owned(), draw::mono(z as f32, wt), egui::Color32::WHITE).size().x as f64 } else { draw::measure(p, s, z, wt) };
        let w = self.cfg.w_all;
        let o = opt::card(&i, w, &measure);
        let all = [0.0, 0.0, w, o.h];
        draw::paint(p, &o.html, self.origin, all, all, 1.0);
        for (x, y, v) in &o.svgs { draw::paint(p, v, self.origin + vec2(*x as f32, *y as f32), all, all, 1.0); }
        o.h
    }
    pub fn ui_rem(&mut self, ui: &mut egui::Ui, now: f64) {
        let pa = ui.painter();
        if self.bg.a() > 0 { pa.rect_filled(pa.clip_rect(), 0.0, self.bg); }
        if self.fill {
            let r = ui.ctx().content_rect();
            self.cfg.w_all = (r.width() - 2.0 * self.origin.x) as f64;
            let (top, lh) = self.rem_top_lh(ui, now, self.cfg.w_all);
            self.cfg.h_all = (r.height() - 2.0 * self.origin.y) as f64 - top - 5.0 - lh;
        }
        self.rem_at(ui, now, self.origin, self.cfg.w_all, self.cfg.h_all);
    }
    /// 남은 매물 .lq-b 안 세로: (지표 줄 + 사이 5, 범례 높이) -- svg 상자 높이 = .lq-b − 이것 − 사이 5
    pub fn rem_top_lh(&self, ui: &egui::Ui, now: f64, w: f64) -> (f64, f64) {
        let (f, pa) = (&self.feed, ui.painter());
        let tab = f.liq_tab.as_ref();
        let k = rem::kpi(tab, self.rem.win, liq::price(self.live_px(), tab));
        let age = tab.and_then(|t| t["generated_ms"].as_f64()).map(|g| (now - g) / 3_600_000.0);
        (rem::kpi_h(&k) + 5.0, rem::legend(self.rem.win, age, w, 0.0, &|s: &str, z: f64, wt: u16| draw::measure(pa, s, z, wt)).1)
    }
    /// 남은 매물 한 장: o = 지표 줄 위 · w × h = svg 상자(지표 줄 아래 · 범례 위) · 끌기·휠·더블클릭
    pub fn rem_at(&mut self, ui: &egui::Ui, now: f64, o0: Pos2, w: f64, h: f64) {
        let f = &self.feed;
        let tab = f.liq_tab.as_ref();
        let p = liq::price(self.live_px(), tab);
        let pa = ui.painter();
        let measure = |s: &str, z: f64, wt: u16| draw::measure(pa, s, z, wt);
        let win = self.rem.win;
        let k = rem::kpi(tab, win, p);
        let top = rem::kpi_h(&k) + 5.0;
        let age = tab.and_then(|t| t["generated_ms"].as_f64()).map(|g| (now - g) / 3_600_000.0);
        let o = o0 + vec2(0.0, top as f32);
        let sv = |q: Pos2| ((q.x - o.x) as f64, (q.y - o.y) as f64);
        let inb = |q: Pos2| { let (x, y) = sv(q); x >= 0.0 && y >= 0.0 && x <= w && y <= h };
        let (events, hover, dbl) = ui.input(|i| (i.events.clone(), i.pointer.hover_pos(), i.pointer.button_double_clicked(PointerButton::Primary)));
        for ev in events {
            let e = match ev {
                Event::PointerButton { pos, button: PointerButton::Primary, pressed: true, .. } if inb(pos) => { let (x, y) = sv(pos); rem::Ev::Down(x, y) }
                Event::PointerButton { button: PointerButton::Primary, pressed: false, .. } => rem::Ev::Up,
                Event::PointerMoved(pos) => { let (x, y) = sv(pos); rem::Ev::Move(x, y) }
                Event::MouseWheel { unit, delta, modifiers, .. } if hover.is_some_and(inb) => {
                    let (x, y) = sv(hover.unwrap());
                    let k = match unit { MouseWheelUnit::Line => 40.0, MouseWheelUnit::Page => 800.0, _ => 1.0 };
                    rem::Ev::Wheel { x, y, dx: -delta.x as f64 * k, dy: -delta.y as f64 * k, shift: modifiers.shift }
                }
                _ => continue,
            };
            self.rem.event(e);
        }
        if dbl && hover.is_some_and(inb) && !shielded(ui.ctx()) { self.rem.event(rem::Ev::Dbl); }
        if hover.is_some_and(inb) { ui.ctx().set_cursor_icon(if self.rem.panning() { egui::CursorIcon::Grabbing } else { egui::CursorIcon::Crosshair }); }
        let all = [0.0, 0.0, w, top + h + 5.0 + 60.0];
        draw::paint(pa, &rem::ribbon(&k, w, &measure), o0, all, all, 1.0);
        let out = rem::scene(tab, win, p, w, h, &mut self.rem.rv);
        self.rem.geo = out.as_ref().map(|q| q.1);
        match out {
            Some((mut v, g)) => {
                if let Some(q) = hover { let (x, y) = sv(q); v.extend(rem::xh(&g, x, y)); }
                let (plot, lane) = rem::clips(&g);
                draw::paint(pa, &v, o, plot, lane, 1.0);
                if let Some(q) = hover.filter(|q| inb(*q) && !self.rem.panning()) { let (x, y) = sv(q); show_tip(ui, rem::tip(tab, win, &g, x, y), q); }
            }
            None => draw::paint(pa, &liq::empty_msg("남은 매물 계산 전입니다"), o, all, all, 1.0),
        }
        draw::paint(pa, &rem::legend(win, age, w, h + 5.0, &measure).0, o, all, all, 1.0);
    }
    /// 합성 자료로 바로(측정·네이티브 창): 풋프린트 응답 + 캔들 이력을 받은 것처럼
    pub fn from_json(fp_json: &str, mh_json: &str, cfg: fp::Cfg, origin: Pos2, bg: Color32) -> Self {
        let mut f = feed::Feed::new("eth", "ETHUSDT", feed::Source::Poll, feed::Urls::default(), false);
        f.on_history(Some(mh_json), 0.0);
        f.on_footprint(Some(fp_json));
        let mut ch = Self::new(f, cfg, origin, bg);
        ch.view.bars = ch.cfg.window;
        ch
    }

    /// 5m·30m·1h 버튼(1985) -- now = Date.now()
    pub fn tf(&mut self, k: i64, now: f64) {
        if self.view.tf_button(k) { self.feed.kick_footprint(now, self.view.want_week()); }
        self.feed.dirty = true; // 창이 바뀌었다 -- 다시 그린다(자료가 그대로여도)
    }

    /// 마우스 → 창 상태(app.js 7935-8016 · 지난 그림의 자리로 잰다). t = 이 프레임 시각(ms)
    fn input(&mut self, ui: &egui::Ui, t: f64, full: &[data::Candle]) {
        let Some(g) = self.geo else { return };
        let o = self.origin;
        let sv = |p: Pos2| ((p.x - o.x) as f64, (p.y - o.y) as f64); // 화면 px → svg 좌표(데스크톱 배율 1)
        let (wa, ha) = (self.cfg.w_all, self.cfg.h_all);
        let inbox = |p: Pos2| { let (x, y) = sv(p); x >= 0.0 && y >= 0.0 && x <= wa && y <= ha }; // svg 상자 안에서만 이벤트를 받는다
        let plot = |p: Pos2| { let (x, y) = sv(p); inbox(p) && y >= g.mt && y <= g.pb && x <= g.side_x }; // zoneY = "plot" · zoneX ≠ "side"
        let px = g.cw / g.n; // chartSlotPx
        let at = |p: Pos2| ((sv(p).0 - g.ml) / g.cw).clamp(0.0, 1.0);
        let (events, hover, down, dbl) = ui.input(|i| (i.events.clone(), i.pointer.hover_pos(), i.pointer.primary_down(), i.pointer.button_double_clicked(PointerButton::Primary)));
        let typing = ui.ctx().egui_wants_keyboard_input(); // 글 칸(주문 수량 등)에 A 를 칠 때는 켜고 끄지 않는다
        for ev in events {
            match ev {
                Event::MouseWheel { unit, delta, modifiers, .. } => {
                    let Some(p) = hover else { continue };
                    if modifiers.ctrl || !inbox(p) || sv(p).0 > g.side_x { continue; } // 7936-7937 (오른쪽 수급 칸은 풋프린트 줌을 안 건드린다)
                    let k = match unit { MouseWheelUnit::Line => 40.0, MouseWheelUnit::Page => 800.0, _ => 1.0 };
                    self.view.wheel(full, -delta.x as f64 * k, -delta.y as f64 * k, px, at(p));
                }
                Event::PointerButton { pos, button, pressed: true, modifiers, .. } => {
                    self.view.fling = None; // 7958 chartFlingStop(어느 단추든)
                    if button != PointerButton::Primary { continue; }
                    let (x, y) = sv(pos);
                    if self.meas.press(x, y, modifiers.shift, plot(pos)) { continue; } // Shift = 측정 박스(안 옮김 · meas.rs) · × = 지우기
                    if self.rng.press(x, y, plot(pos), &self.feed.asset) { continue; } // 구간 분석 켜짐 = 끌어서 구간 고르기(안 옮김 · rng.rs) · × = 지우기
                    if plot(pos) { self.view.press(pos.x as f64, pos.y as f64, px); }
                }
                Event::PointerMoved(pos) => {
                    let (x, y) = sv(pos);
                    if self.meas.moved(x, y, down, &self.feed.asset) { continue; }
                    if self.rng.moved(x, down) { continue; }
                    if self.view.drag.is_none() { continue; }
                    if !down { self.view.drag = None; continue; } // 7993 !(ev.buttons & 1)
                    self.view.drag_to(full, pos.x as f64, pos.y as f64, t, px);
                }
                Event::PointerButton { button: PointerButton::Primary, pressed: false, .. } => if !self.meas.release() && !self.rng.release() { self.view.release(full, t) },
                Event::Key { key: egui::Key::Escape, pressed: true, .. } => { self.meas.clear(); self.rng.clear(); }
                Event::Key { key: egui::Key::A, pressed: true, repeat: false, modifiers, .. } if !typing && modifiers.is_none() => { rng::set(!rng::on()); if !rng::on() { self.rng.clear(); } }
                _ => {}
            }
        }
        // 8012 더블클릭 = 칸 숫자가 들어가는 가장 넓은 창 · 실시간 + 빈 칸 2
        if dbl && hover.is_some_and(plot) && !shielded(ui.ctx()) { self.view.fit_qty(g.cw); }
    }

    /// 한 장: 입력 → 가공(prep) + 그리기 + 호버. now = Date.now() · 반환 = 그린 장면·호버(좌표 대조용)
    pub fn ui(&mut self, ui: &mut egui::Ui, now: f64) -> Option<(fp::Scene, Option<hover::Hover>)> {
        if self.feed.s1_only { self.ui_s1(ui); return None; }
        if self.feed.mc_only { self.ui_mc(ui); return None; }
        if head::on() { head::ui(self, ui, now); return None; } // 풋프린트 머리 작은 칸(?card=head · head.rs -- 계좌·가격은 acct_only 몫)
        if self.feed.acct_only { self.ui_acct(ui, now); return None; }
        if self.feed.dirs_only { self.ui_dirs(ui, now); return None; }
        if self.feed.liq_only { self.ui_liq(ui); return None; }
        if self.feed.liqx.is_some() && !tabs::on() { self.ui_liqx(ui, now); return None; } // 풋프린트 페이지 «청산» 보기도 liqx 를 든다(liqv.rs)
        if self.feed.rem_only { self.ui_rem(ui, now); return None; }
        if self.feed.mt.is_some() { self.ui_mt(ui, now); return None; }
        if self.feed.opt.on { self.ui_opt(ui, now); return None; }
        if dirb::on() { self.ui_dirb(ui, now); return None; } // 왼쪽 위 «지표 방향» 판(?card=dirb · dirb.rs)
        if news::on() { news::ui(self, ui, now); return None; }
        if acc::on() { acc::ui(self, ui, now); return None; } // Account 카드(?card=acc · acc.rs)
        if ice::on() { ice::ui(self, ui, now); return None; } // 알림 센터 «전진 검증 중» 아이스버그 칩(?card=ice · ice.rs)
        if inp::on() { inp::ui(self, ui, now); } // 맨 위 줄 오른쪽 지표·코인·테마·알림(inp.rs -- 팝업 위 누르기는 아래 차트가 안 받는다)
        if tabs::on() && tabs::ui(self, ui, now) { return None; } // 카드 머리 보기·봉 단추 + 일봉·4시간봉 풋프린트(tabs.rs · fpd.rs)
        let t = ui.input(|i| i.time) * 1000.0;
        if self.fill { // 혼자 뜨는 페이지: 창 = 화면 -- 가격 플롯 왼쪽 열(w)이 화면 폭을 채우는 viewBox 폭(8429-8430 을 거꾸로)
            let r = ui.ctx().content_rect();
            let target = r.width() as f64 - 2.0 * self.origin.x as f64;
            let mut wa = target.ceil();
            while wa - 20.0 - (((wa - 20.0) * 0.25).round() + 35.0) < target { wa += 1.0; }
            (self.cfg.w_all, self.cfg.h_all) = (wa, (r.height() - 2.0 * self.origin.y) as f64);
        }
        // chartFull · tf 봉 -- 한 장에 한 번(입력·플링·가공·겹침이 같은 것을 읽는다 · tf 는 이 아래에서 안 바뀐다)
        let k = self.view.tf_k;
        let c5 = self.feed.chart_full();
        let full = view::tf_candles(&c5, k);
        self.input(ui, t, &full);
        if self.view.fling.is_some() && self.view.fling_step(&full, t) { ui.ctx().request_repaint(); }
        let want = self.view.want_week();
        self.feed.maybe_week(now, want); // 7287·7339·7302 옮기기·넓히기·더블클릭이 1주일을 부른다
        self.cfg.window = self.view.bars;

        // ── renderSnapshotChart 8245-8258 의 입력 ──
        if full.is_empty() { return None; }
        let (bucket, merged) = self.feed.for_chart(want)?; // ponytail: 풋프린트가 없으면(웜업·첫 응답 전) 그리지 않는다 -- 지금 화면은 채운 캔들로 그린다
        let bars = self.feed.bars_now(want);
        let m1 = fp1m::chart_if_on(&self.feed.asset); // 6964 chart1m = 1분봉 칸 · 형성 봉 합치기 없음(fp1m.rs)
        let ((bucket, merged), bars) = match &m1 { Some(Some((b, v))) => ((*b, None), v.iter().collect()), Some(None) => return None, None => ((bucket, merged), bars) };
        let mut by5: BTreeMap<i64, &Vec<Vec<f64>>> = bars.iter().filter(|b| !b.levels.is_empty()).map(|b| (b.time, &b.levels)).collect();
        if let Some((tm, lv)) = &merged { by5.insert(*tm, lv); }
        let tf_cells = if k > 1 { Some(view::tf_levels(&by5, bucket, k)) } else { None };
        let by_time = match &tf_cells { Some(m) => m.iter().map(|(t, v)| (*t, v)).collect(), None => by5 };
        // 고래 주문(서버 봉별 · tf 봉으로 묶음) -- 1분봉 칸 보기는 없음(ponytail: 주문이 5분봉 단위로만 온다)
        let mut big: HashMap<i64, Vec<[f64; 3]>> = HashMap::new();
        if m1.is_none() { for b in &bars { for o in b.big.iter().filter(|o| o.len() >= 3) { big.entry(if k > 1 { view::tft(k, b.time) } else { b.time }).or_default().push([o[0], o[1], o[2]]); } } }
        let win = fp::Win { edge: self.view.edge(&full), panned: self.view.panned(), pan_y: self.view.pan_y };
        // 레인·OI 는 보이는 봉 시각으로만 찾는다(lane::rows · marks::liq) -- 그 시각 범위 밖 봉은 넣지 않는다(찾는 값 그대로)
        let (t0, t1) = fp::visible(full.len(), self.cfg.window, win.edge).map_or((1, 0), |(s0, s1)| full[s0..s1].iter().fold((i64::MAX, i64::MIN), |a, c| (a.0.min(c.time), a.1.max(c.time))));
        let zz_on = inp::line_on("zz"); // 지그재그는 받은 봉 전체로 꼭지를 찾는다(확대·축소에 안 바뀌게 -- lane.rs) → 레인·OI 를 거르지 않는다(보이는 봉 찾기는 그대로)
        let vis = |t: i64| zz_on || (t >= t0 && t <= t1);
        // 8528 레인 = tfFpBars(fpBarsNow()) -- 서버 봉 그대로(형성 봉도 서버 값 · 30m/1h 면 dhl 없음)
        let tf_lane = if k > 1 { Some(view::tf_levels(&bars.iter().map(|b| (b.time, &b.levels)).collect(), bucket, k)) } else { None };
        let mut lane: HashMap<i64, (&Vec<Vec<f64>>, Option<[f64; 3]>)> = HashMap::new();
        match &tf_lane {
            Some(m) => for (t, v) in m.iter().filter(|e| vis(*e.0)) { lane.entry(*t).or_insert((v, None)); },
            None => for b in bars.iter().filter(|b| vis(b.time)) { lane.entry(b.time).or_insert((&b.levels, b.dhl.as_ref().filter(|d| d.len() >= 3).map(|d| [d[0], d[1], d[2]]))); },
        }
        let last_close = { let n = full.len().min((win.edge - 1e-6).ceil().max(1.0) as usize); full[n - 1].close };
        let or_close = |v: f64| if v > 0.0 { v } else { last_close };
        let pill_w = |tw: f64, len: usize| { let w = ((tw + 18.0) / 4.0).ceil() * 4.0; let mut m = self.pill_max.borrow_mut(); let e = m.entry(len).or_insert(w); *e = e.max(w); *e };
        let none = HashMap::new();
        let liq = if m1.is_some() { &none } else { liq_by(&mut self.liq_by, &self.feed, k) }; // 8524 청산 원 = 5분 원천 -- 1m 에선 끔
        // 8757 oiBars: 풋프린트 차트 · 흐름 코인 · 1m 아님 -- tfOi(weekJoin) · 같은 시각이면 뒤 것(new Map)
        let oi: HashMap<i64, [f64; 2]> = if m1.is_some() { HashMap::new() } else { view::tf_oi(&self.feed.oi_full(), k as i64).iter().map(|b| (b[0] as i64, [b[1], b[2]])).filter(|b| vis(b.0)).collect() };
        let inp = fp::Input { full: &full, bucket, by_time, lane, oi, current: or_close(self.feed.price), shown: or_close(self.feed.shown), liq, pill_w: &pill_w, whale_min: self.feed.fp.as_ref().map_or(0.0, |f| f.whale_min_usd), big: &big };

        let p = ui.painter();
        if self.bg.a() > 0 { p.rect_filled(p.clip_rect(), 0.0, self.bg); }
        let measure = |s: &str, z: f64, wt: u16| draw::measure(p, s, z, wt);
        zz::set(inp::line_on("zz").then(|| ovl::par(&self.feed.asset).zz)); // 지그재그 켬 · 이 차트 코인의 예민도(지표 팝업 조절 칸)
        let mut sc = fp::prep(&inp, &win, &self.cfg, &measure)?;
        if m1.is_none() { // 5분 호가 요약(호가벽 점선 · ▲▼◆ -- 청산 원 뒤 · 시간축 앞 · 1m 봉엔 안 얹는다) -- ob5m.rs
            let liq_top: HashMap<u64, f64> = sc.groups.iter().find(|q| q.0 == "liq").map_or(HashMap::new(), |q| sc.prims[q.1..q.2].iter().filter_map(|p| if let fp::Prim::Circle { x, y, r, .. } = p { Some((x.to_bits(), y - r)) } else { None }).collect());
            let (g, cs) = (&sc.g, &sc.candles);
            let boxes = g.draw_cells && !inp.lane.is_empty();
            let ext = |t: i64| inp.lane.get(&t).map_or((f64::NEG_INFINITY, f64::INFINITY), |(lv, _)| ob5m::ext_of(lv));
            let v = ob5m::with(&self.feed.asset, |ob| ob5m::draw(g, cs, k, ob, &ext, &|i| liq_top.get(&(g.x_at(i) + g.bw / 2.0).to_bits()).copied(), boxes)).unwrap_or_default();
            sc.insert_before("svg", "ob5m", v);
        }
        self.add_side_columns(&mut sc, k);
        if let Some(a) = sc.gp.clone() { sc.mirror(&["liqcol"], a.c_tpo, a.c_tpo + a.dt_w + 6.0, &measure); } // 휴대폰 앱(12-07 사용자 «청산 프로파일은 좌우 반전»): 아래 칸 청산 = 오른쪽 끝이 바닥
        if let Some((x0, x1)) = sc.g.cols_left() { sc.mirror(&["profile", "liqcol"], x0, x1, &measure); } // 12-03 시안 B: 왼쪽 기둥 좌우 반전(맨 왼쪽 = 청산)
        let sc = ovl::add(sc, &c5, k, win.panned, self.feed.price, or_close(self.feed.shown), &self.feed.asset, self.feed.fpl_maps[0].as_ref(), &self.feed.candles, if m1.is_some() { &[] } else { &self.feed.week_pre }, now, &measure); // 차트 겹침 + «지표 방향» 판 + 가격 꼬리표(ovl.rs)
        let sc = if eqs::on(&self.feed.asset) { eqopt::fp(eqs::add(sc, &c5, now), &c5, now) } else { sc }; // 12-07 주식·ETF 탭만: 장 경계·전일 본장 종가(eqs.rs)
        let sc = ovl::add_notes(sc); // 가격 꼬리표 칸(지지·저항·고통·추세 전환 · 선 이름 색 눈금·위 범례 · 현재가 알약 겹침 회피)
        let mut sc = sc;
        if brk::shown() && m1.is_none() && !self.cfg.phone { brk::add(&mut sc, &full, &c5, k, self.feed.fpl_maps[0].as_ref(), &measure); } // 12-11 층 계단(카드 머리 단추 · 데스크톱 · 1m 칸 보기엔 없음)
        sc.add("board", force::take()); // 12-15 «지표 방향»·«매수 vs 매도 힘» 판 = 지지·저항선·꼬리표·층 계단 위(불투명 판 -- 뒤는 가린다)
        sc.hide_in_lane(&["ovl_pills", "ovl_veto", "obfvg", "dirmk", "notes"]); // 12-03 펜 메모: 레인(CVD 판) 안으로 내려온 겹침 칩·꼬리표는 안 그린다
        if !self.cfg.phone { // (휴대폰 앱: 높이 15 단추는 손가락에 작다 -- 앱 도구 줄의 기간 칩이 대신한다) 청산 기간 단추(원본 HTML 층 = svg 위 · liqcol::win_btns) -- 누르면 막대 기간만 바꾼다(지도 1·7·30일은 이미 받는다)
            let (bv, hits) = liqcol::win_btns(&sc.g, &measure);
            let o = self.origin;
            let hit = |q: Pos2| { let (x, y) = ((q.x - o.x) as f64, (q.y - o.y) as f64); hits.iter().find(|(r, _)| x >= r[0] && x < r[0] + r[2] && y >= r[1] && y < r[1] + r[3]).map(|h| h.1) };
            if ui.input(|i| i.pointer.hover_pos()).and_then(hit).is_some() { ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand); }
            if let Some(d) = ui.input(|i| if i.pointer.primary_clicked() { i.pointer.interact_pos() } else { None }).and_then(hit) { liqcol::set_win(d); ui.ctx().request_repaint(); }
            sc.add("liqwin", bv);
        }
        let g = &sc.g;
        self.view.y_per_px = g.y_span / g.ch.max(1.0); // 8690 chartYPerPx
        self.geo = Some(LastGeo { ml: g.ml, cw: g.cw, n: self.cfg.window.min(full.len() as f64), mt: g.mt, pb: g.plot_bottom, side_x: g.w - g.mr, ymin: g.y_min, ymax: g.y_max, cur: g.current }); // 8589 fpProfileSpan[1]
        // svg.onmousemove(10727) -- 끄는 중에도 호버는 그대로(지금 화면도 다시 그린 뒤 마지막 커서로 재생 8299)
        let mut hv = ui.input(|i| i.pointer.hover_pos()).filter(|_| !quiet() && !shielded(ui.ctx())).and_then(|pos| {
            let (mx, my) = ((pos.x - self.origin.x) as f64, (pos.y - self.origin.y) as f64);
            if mx < 0.0 || my < 0.0 || mx > self.cfg.w_all || my > self.cfg.h_all { return None; }
            Some(hover::hover(&sc, mx, my, [pos.x as f64, pos.y as f64], self.cfg.tz_off_min, &measure))
        });
        // 층: 호버 층(10683 hoverGroup)은 프로파일 기둥 뒤 · 레인 글자(11158)와 알약(post 10522) 앞 · 툴팁은 HTML 이라 맨 위
        let k = sc.groups.iter().find(|g| g.0 == "lane_text").map_or(sc.prims.len(), |g| g.1);
        draw::paint_prims(p, &sc.prims[..k], &sc, self.origin);
        if let Some(h) = &hv { draw::paint_prims(p, &h.prims, &sc, self.origin); }
        draw::paint_prims(p, &sc.prims[k..], &sc, self.origin);
        { // 측정 박스(meas.rs · 원본 .lt-meas = 선 층 · 툴팁·팝업 아래)
            let pos = ord::with(|s| s.pos().map(|q| (data::js_number(&q["qty"]).abs(), if ord::js_str(&q["side"]).eq_ignore_ascii_case("SHORT") { -1.0 } else { 1.0 }))).flatten();
            let mono = |s: &str| p.layout_no_wrap(s.to_owned(), draw::mono(11.5, 700), Color32::WHITE).size().x as f64;
            let mv = self.meas.prims(&sc.g, sc.candles.iter().map(|c| c.time).collect(), &self.feed.asset, pos, &self.cfg.unit, &mono);
            let all = [-1e5, -1e5, 2e5, 2e5];
            if !mv.is_empty() { draw::paint(p, &mv, self.origin, all, all, 1.0); }
            let rv = self.rng.prims(&sc, &self.feed.asset, self.cfg.tz_off_min, &|s: &str| p.layout_no_wrap(s.to_owned(), draw::mono(10.0, 700), Color32::WHITE).size().x as f64,
                &|s: &str, size: f64, wt: u16| p.layout_no_wrap(s.to_owned(), draw::fid(size as f32, wt), Color32::WHITE).size().x as f64);
            if !rv.is_empty() { draw::paint(p, &rv, self.origin, all, all, 1.0); }
        }
        if let Some(t) = hv.as_mut().and_then(|h| h.tip.as_mut()) { let sr = ui.ctx().content_rect(); draw::tip(&draw::tip_painter(ui.ctx()), t, sr.width(), sr.height()); } // 12-03 툴팁 = 맨 위 층(주문 선·꼬리표·팝업 위)
        Some((sc, hv))
    }
    /// 오른쪽 기둥: 맨 왼쪽 = 지난 5분 호가 띠(book.rs) · 옛 TPO 칸 = 청산(liqcol.rs) -- 원본 층 차례대로 프로파일 묶음 앞
    fn add_side_columns(&mut self, sc: &mut fp::Scene, k: i64) {
        let show = liqcol::shown();
        let f = &mut self.feed;
        let live = f.prices.get(&f.asset).copied().unwrap_or(0.0);
        let mc = f.mc.as_ref().filter(|m| m["asset"].as_str() == Some(f.asset.as_str()));
        let p = liqcol::price(live, mc, f.liq_tab.as_ref());
        let tps: Vec<Option<liq::Tp>> = (0..3).map(|ix| f.fpl_maps[ix].as_ref().and_then(|m| liq::live_tp(m, &mut f.fpl_sw[ix], live, &f.candles))).collect();
        let maps: Vec<Option<liq::Map>> = tps.iter().map(|t| t.as_ref().and_then(|t| liq::map_of(t, p))).collect();
        let beta = f.liq_tab.as_ref().map(|t| &t["beta"]).filter(|b| b.is_object()).map(|b| (b["dn"].as_f64().unwrap_or(0.0), b["up"].as_f64().unwrap_or(0.0)));
        let win = liqcol::win(); // fpLiqWin(기간 단추 liqcol::win_btns)
        let li = liqcol::In { tp: tps[0].as_ref(), maps: [maps[0].as_ref(), maps[1].as_ref(), maps[2].as_ref()], p, beta, mc, win };
        let (lv, info) = liqcol::draw(sc.cg(), &li, sc.g.current);
        // 12-09 진단 D2: 축·금액 글이 곡선·막대보다 먼저 그려져 선이 글을 덮었다 -- 글만 맨 뒤로(그림 자체는 원본 그대로)
        let (txt, mut lv): (Vec<_>, Vec<_>) = lv.into_iter().partition(|q| matches!(q, fp::Prim::Mono { .. } | fp::Prim::Text { .. }));
        lv.extend(txt);
        sc.liqi = info;
        let (bv, bi) = book::draw_now(sc.cg());
        sc.booki = bi;
        if self.cfg.split == 0.0 && !self.cfg.phone { // 1단만: 오른쪽 끝 호가 기둥 + 위 막대 계기 넷(bookcol.rs -- 원본 2단엔 없다)
            if let Some(h) = bookcol::now_hm(&f.asset) { let (v, i) = bookcol::draw(sc.cg(), &h); sc.insert_before("pill", "bookcol", v); sc.bcol = i.map(|i| (i, h.sm.clone(), f.asset.clone())); }
        }
        sc.insert_before("profile", "book", bv);
        sc.insert_before("profile", "liqcol", lv);
        // 청산 밀도 층(bg 맨 아래 · 격자 앞) + 가격축 자(svg · 체결 기둥 왼쪽) -- 1일 지도 heatmap_history(app.js liquidationDensityHistory)
        if let Some(d) = f.fpl_maps[0].as_ref().filter(|_| show).and_then(liqcol::dens) {
            let (bg, mut ruler) = liqcol::dens_draw(&sc.g, &sc.candles, &d, k, sc.g.current, sc.dp);
            // 12-09 진단 DP5: 파란 칸이 무엇인지 꼬리표가 없었다 -- 플롯 왼쪽 아래 한 줄
            ruler.push(fp::Prim::Text { x: sc.g.ml + 8.0, y: sc.g.plot_bottom - 8.0, s: "청산맵 · 진한 칸 = 그 가격 청산 물량 많음(1일 지도)".into(), size: 11.0, wt: 600, c: fp::Col::Lev10, a: 0.9, anchor: fp::Anchor::Start, halo: true, clip: fp::Clip::No });
            sc.insert_before("bg", "dens", bg);
            sc.insert_before("lane_text", "ruler", ruler);
        }
    }
    /// 형성 봉 칸에 체결이 들어온 것처럼 값을 바꾼다(측정용 -- rtui_proto/bench_js.py 의 자바스크립트 측정과 같은 식)
    pub fn nudge(&mut self, f: usize) {
        if let Some((_, b)) = self.feed.fp_bars.iter_mut().next_back() {
            for (j, l) in b.levels.iter_mut().enumerate() {
                l[1] += 0.37 + ((f + j) % 5) as f64 * 0.11;
                l[2] += 0.29 + ((f * 3 + j) % 7) as f64 * 0.07;
            }
        }
    }
    /// 창 상태(비교 하네스가 지금 화면의 전역 변수와 맞댄다)
    pub fn state_json(&self) -> serde_json::Value {
        let v = &self.view;
        serde_json::json!({"bars": v.bars, "tfk": v.tf_k, "end": v.pan_end, "frac": v.pan_frac, "right": v.pan_right, "py": v.pan_y, "ypp": v.y_per_px})
    }
}

/// 8284 tfLiq(weekJoin("liq", latestLiquidation5mHist)) → 11248 byTs(초 → 봉 · 같은 초면 뒤 것) -- 받은 청산·tf 가 지난 장과 같으면 지난 것(Chart::liq_by)
type LiqMemo = Option<(i64, Vec<data::LiqBar>, Vec<data::LiqBar>, HashMap<i64, data::LiqBar>)>;
fn liq_by<'a>(memo: &'a mut LiqMemo, f: &feed::Feed, k: i64) -> &'a HashMap<i64, data::LiqBar> {
    if !memo.as_ref().is_some_and(|m| m.0 == k && m.1 == f.liq && m.2 == f.week_liq) {
        let by = view::tf_liq(&f.liq_full(), k).into_iter().filter_map(|b| Some((data::iso_sec(&b.ts)?, b))).collect();
        *memo = Some((k, f.liq.clone(), f.week_liq.clone(), by));
    }
    &memo.as_ref().unwrap().3
}

pub fn new_ctx() -> Context {
    let ctx = Context::default();
    ctx.set_fonts(draw::fonts());
    draw::canvas_like(&ctx);
    ctx
}

/// 창 없이 egui 한 프레임: UI 구성(가공 포함) + 테셀레이션 -- 웹·네이티브가 같은 코드. 반환 (구성 ms, 테셀레이션 ms)
pub fn bench_frame(ctx: &Context, ch: &mut Chart, now: &dyn Fn() -> f64) -> (f64, f64) {
    let raw = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1920.0, 1080.0))), ..Default::default() };
    let t0 = now();
    let out = ctx.run_ui(raw, |ui| { ch.ui(ui, 0.0); });
    let t1 = now();
    let _ = ctx.tessellate(out.shapes, out.pixels_per_point);
    (t1 - t0, now() - t1)
}

pub fn stats(v: &[f64]) -> String {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let q = |a: f64| s[((a * s.len() as f64) as usize).min(s.len() - 1)];
    format!("n={} med={:.3} p99={:.3} max={:.3}", s.len(), q(0.5), q(0.99), s[s.len() - 1])
}

/// 좌표 대조용: 그린 목록을 JSON 으로(비교 하네스가 지금 화면의 캔버스 명령·svg 요소와 맞댄다) · g = 묶음 이름(fp.rs Scene::add)
pub fn prims_json(prims: &[fp::Prim], groups: &[(&str, usize, usize)]) -> Vec<serde_json::Value> {
    use fp::Prim::*;
    let grp = |i: usize| groups.iter().find(|g| g.1 <= i && i < g.2).map_or("", |g| g.0);
    prims.iter().enumerate().map(|(i, p)| { let g = grp(i); match p {
        Rect { x, y, w, h, c, a, rx, clip } => serde_json::json!({"g": g, "k": "rect", "x": x, "y": y, "w": w, "h": h, "c": format!("{c:?}"), "a": a, "rx": rx, "clip": format!("{clip:?}")}),
        StrokeRect { x, y, w, h, c, a, lw, .. } => serde_json::json!({"g": g, "k": "srect", "x": x, "y": y, "w": w, "h": h, "c": format!("{c:?}"), "a": a, "lw": lw}),
        Line { pts, c, a, lw, dash, .. } => serde_json::json!({"g": g, "k": "line", "pts": pts, "c": format!("{c:?}"), "a": a, "lw": lw, "dash": dash}),
        Text { x, y, s, size, wt, c, a, anchor, halo, .. } => serde_json::json!({"g": g, "k": "text", "x": x, "y": y, "s": s, "size": size, "wt": wt, "c": format!("{c:?}"), "a": a, "anchor": format!("{anchor:?}"), "halo": halo}),
        Circle { x, y, r, c, a, .. } => serde_json::json!({"g": g, "k": "circle", "x": x, "y": y, "r": r, "c": format!("{c:?}"), "a": a}),
        Dashed { pts, c, a, lw, on, off, .. } => serde_json::json!({"g": g, "k": "line", "pts": pts, "c": format!("{c:?}"), "a": a, "lw": lw, "dash": [on, off]}),
        Area { pts, base, c, a } => serde_json::json!({"g": g, "k": "area", "pts": pts, "base": base, "c": format!("{c:?}"), "a": a}),
        AreaX { pts, base, c, a, .. } => serde_json::json!({"g": g, "k": "areax", "pts": pts, "base": base, "c": format!("{c:?}"), "a": a}),
        Diamond { x, y, r, c, edge } => serde_json::json!({"g": g, "k": "diamond", "x": x, "y": y, "r": r, "c": format!("{c:?}"), "edge": format!("{edge:?}")}),
        Ring { x, y, r, c, lw, .. } => serde_json::json!({"g": g, "k": "ring", "x": x, "y": y, "r": r, "c": format!("{c:?}"), "lw": lw}),
        Fill { pts, c, a, .. } => serde_json::json!({"g": g, "k": "fill", "pts": pts, "c": format!("{c:?}"), "a": a}),
        Mono { x, y, s, size, wt, c, a, anchor, halo, .. } => serde_json::json!({"g": g, "k": "text", "mono": true, "x": x, "y": y, "s": s, "size": size, "wt": wt, "c": format!("{c:?}"), "a": a, "anchor": format!("{anchor:?}"), "halo": halo}),
    }}).collect()
}

pub fn scene_json(sc: &fp::Scene, hv: Option<&hover::Hover>) -> String {
    let g = &sc.g;
    serde_json::json!({"geo": {"w": g.w, "mr": g.mr, "ml": g.ml, "cw": g.cw, "mt": g.mt, "ch": g.ch, "pb": g.plot_bottom, "lane_top": g.lane_top, "quad_y": g.quad_y,
        "ymin": g.y_min, "ymax": g.y_max, "slot": g.slot, "bw": g.bw, "row_px": g.row_px, "cp": g.current, "off": g.x0b},
        "t0": sc.candles.first().map(|c| c.time), "t1": sc.candles.last().map(|c| c.time), "nc": sc.candles.len(),
        "prims": prims_json(&sc.prims, &sc.groups),
        "hover": hv.map(|h| serde_json::json!({"prims": prims_json(&h.prims, &[]), "tip": h.tip.as_ref().map(|t| serde_json::json!({
            "x": t.x, "y": t.y, "w": t.w, "h": t.h, "lines": t.lines.iter().map(|l| l.runs.iter().map(|r| r.0.clone()).collect::<String>()).collect::<Vec<_>>()}))}))}).to_string()
}

/// 창 있는 앱(네이티브 glow · 웹 WebGL)
/// last = 마지막으로 그린 장면 JSON(비교 하네스가 읽는다 -- 장면이 바뀐 프레임만 만든다)
/// 답 하나를 카드에 나눠 준다(kind = feed::Kind 이름 또는 접착이 붙인 이름 · body = 응답 글 · 실패면 None) -- 웹 접착(web.rs on_get)과 앱 접착(rtapp glue.rs)이 같이 부른다
pub fn route(c: &mut Chart, kind: &str, body: Option<&str>, now: f64) {
    match kind {
        k if k.starts_with("Inp") => { let api = c.feed.urls.api.clone(); crate::inp::with(|s| s.on_get(k, body, now, &api)); c.feed.dirty = true; }
        "OrdAll" => crate::ord::with(|s| s.on_all(body)).unwrap_or(()), // 주문 층 24h 닿을 확률(/api/liq-tab?asset=all -- 보통 GET)
        "TickBars" => { crate::tick::on_get(body); c.feed.dirty = true; }
        k if k.starts_with("Ord") => { // 주문 층 답 = {"s": 상태, "b": 글} · 끊김 = null
            let r = body.and_then(|b| serde_json::from_str::<serde_json::Value>(b).ok()).map(|v| (v["s"].as_u64().unwrap_or(0) as u16, v["b"].as_str().unwrap_or("").to_string()));
            crate::ord::with(|s| s.on_resp(k, r, now)); c.feed.dirty = true;
        }
        "Footprint" => c.feed.on_footprint(body),
        "History" => c.feed.on_history(body, now),
        "Week" => c.feed.on_week(body, now),
        "Oi" => c.feed.on_oi(body),
        "LiqSig" => c.feed.on_liq_sig(body),
        "Liq" => c.feed.on_liq(body),
        "LiqTail" => c.feed.on_liq_tail(body),
        "Mc" => c.feed.on_mc(body),
        "Acct" => { crate::ord::with(|s| s.on_acct(body)); crate::tick::on_acct(body); c.feed.on_acct(body) } // 주문 층도 같은 계좌(원본 latestBinanceAccount 하나)
        "AcctSeq" => c.feed.on_acct_seq(body, now),
        "PredRec" => c.feed.on_pred(body),
        "Trend" => c.feed.on_fc(feed::Kind::Trend, body),
        "Tex" => c.feed.on_fc(feed::Kind::Tex, body),
        "Mfe" => c.feed.on_fc(feed::Kind::Mfe, body),
        "Band" => c.feed.on_fc(feed::Kind::Band, body),
        "Radar" => c.feed.on_fc(feed::Kind::Radar, body),
        "LiqTab" => c.feed.on_liq_tab(body),
        "LiqMap" => c.feed.on_liq_map(body),
        "FplMap1" => c.feed.on_fpl_map(0, body),
        "FplMap7" => c.feed.on_fpl_map(1, body),
        "FplMap30" => c.feed.on_fpl_map(2, body),
        "Book" => { crate::book::on_get(body); c.feed.dirty = true; }
        "BookLong" => { crate::book::on_long(body); c.feed.dirty = true; }
        "BookFine" => { crate::book::on_fine(body); c.feed.dirty = true; }
        "BookCol" => { crate::bookcol::on_get(body, &c.feed.asset); c.feed.dirty = true; }
        "Tilt" => { crate::book::on_tilt(body); c.feed.dirty = true; }
        "SgBook" | "SgTilt" => { crate::sg::on_get(kind, body); c.feed.dirty = true; }
        "LiqAll" => { crate::ovl::on_get(kind, body); c.feed.dirty = true; if let Some(x) = c.feed.liqx.as_mut() { x.on_all(body) } } // 풋프린트 꼬리표도 쓴다(ovl.rs)
        "LiqBars" => if let Some(x) = c.feed.liqx.as_mut() { x.on_bars(body) },
        "MtTrend" | "MtToday" | "MtTreas" | "MtXyz" | "MtCal" => if let Some(m) = c.feed.mt.as_mut() {
            use feed::Kind::*;
            m.on_get(match kind { "MtTrend" => MtTrend, "MtToday" => MtToday, "MtTreas" => MtTreas, "MtXyz" => MtXyz, _ => MtCal }, body, now);
            c.feed.dirty = true;
        },
        "Gex" => c.feed.on_gex(body, now),
        "Smile" => c.feed.on_smile(body),
        "OvlTrend" | "OvlSwing" | "OvlSit" | "OvlTex" => { crate::ovl::on_get(kind, body); c.feed.dirty = true; }
        "Situation" => { crate::dirb::on_get(body); c.feed.dirty = true; }
        "HeadState" | "HeadAlert" | "HeadSpk" => { crate::head::on_get(kind, body, now); c.feed.dirty = true; }
        "News" | "NewsMc" | "NewsGex" | "NewsCal" => { crate::news::on_get(kind, body); c.feed.dirty = true; }
        "Ob5m" => { crate::ob5m::on_get(body, &c.feed.asset.clone()); c.feed.dirty = true; }
        "Fp1m" => { crate::fp1m::on_get(body, &c.feed.asset.clone()); c.feed.dirty = true; }
        "Force1m" | "ForceBook" | "ForceFight" => { crate::force::on_get(kind, body); c.feed.dirty = true; }
        "FpdPp" => { let api = c.feed.urls.api.clone(); crate::fpd::on_get(kind, body, &api, &mut c.feed.out); c.feed.dirty = true; }
        "FpdDays" | "FpdCells" | "FpdHeat" | "FpdX" => { let api = c.feed.urls.api.clone(); crate::fpd::on_get(kind, body, &api, &mut c.feed.out); c.feed.dirty = true; }
        "BbmTape" | "BbmHeatF" | "BbmHeatC" => { crate::bbm::on_get(kind, body); c.feed.dirty = true; }
        "AccAcct" | "AccPath" => { crate::acc::on_get(kind, body, now); c.feed.dirty = true; }
        "Ice" => { crate::ice::on_get(body, now); c.feed.dirty = true; }
        _ => {}
    }
}

pub struct App { pub chart: Chart, pub last: Option<String>, pub now: fn() -> f64 }
impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if let Some((sc, hv)) = self.chart.ui(ui, (self.now)()) { self.last = Some(scene_json(&sc, hv.as_ref())); }
    }
}

pub fn default_cfg(window: f64, w_all: f64, h_all: f64, tz_off_min: i64) -> fp::Cfg {
    fp::Cfg { w_all, h_all, split: 0.25, wide: false, phone: false, window, tz_off_min, dp: 1, unit: "ETH".into() }
}

/// app.js 44-53 ASSET_CONFIG(흐름 코인 FLOW_ASSETS 55 만) -- (심볼, dp, 이름)
pub fn asset_cfg(a: &str) -> Option<(&'static str, usize, &'static str)> {
    Some(match a {
        "eth" => ("ETHUSDT", 1, "ETH"), "sol" => ("SOLUSDT", 2, "SOL"), "btc" => ("BTCUSDT", 0, "BTC"), "xrp" => ("XRPUSDT", 4, "XRP"),
        "sndk" => ("SNDKUSDT", 2, "SNDK"), "soxl" => ("SOXLUSDT", 2, "SOXL"), "skhynix" => ("SKHYNIXUSDT", 2, "SKHYNIX"), "mu" => ("MUUSDT", 2, "MU"),
        "qqq" => ("QQQUSDT", 2, "QQQ"), "spy" => ("SPYUSDT", 2, "SPY"), // 2026-12-07
        _ => return None,
    })
}

/// 측정용 시계(ms · performance.now) -- 네이티브 시험은 0
#[cfg(target_arch = "wasm32")]
pub fn clock() -> f64 { web::perf_now() }
#[cfg(not(target_arch = "wasm32"))]
pub fn clock() -> f64 { 0.0 }
thread_local! { /** 한 화면 프레임 나눠 재기(카드 11 + 앞 + 뒤 · 합 ms · 장 수) -- web.rs prof() 가 비우며 돌려준다 */ pub static PROF: std::cell::RefCell<([f64; 13], u32)> = const { std::cell::RefCell::new(([0.0; 13], 0)) }; }
pub fn prof_add(k: usize, ms: f64) { PROF.with(|p| p.borrow_mut().0[k] += ms); }
#[cfg(target_arch = "wasm32")]
mod web;

#[cfg(test)]
mod t {
    use super::*;
    /// 가림막(팝업 등) 위에 있던 장과 그다음 장만 뒤 차트 더블클릭을 막는다
    #[test]
    fn shield_blocks_two_frames() {
        let ctx = Context::default();
        let step = || ctx.run_ui(Default::default(), |_| {}).textures_delta.clear();
        assert!(!shielded(&ctx));
        shield(&ctx);
        assert!(shielded(&ctx));
        step();
        assert!(shielded(&ctx));
        step();
        assert!(!shielded(&ctx));
    }
    /// 청산 byTs 기억: 받은 청산(꼬리·1주일)이나 tf 가 바뀌면 다시 만든다
    #[test]
    fn liq_memo_follows_input() {
        let mut f = feed::Feed::new("eth", "ETHUSDT", feed::Source::Poll, feed::Urls::default(), false);
        let bar = |t: i64, usd: f64| data::LiqBar { ts: data::iso_of(t), long_usd: usd, ..Default::default() };
        f.liq = (0..4).map(|i| bar(1_800_000 + i * 300, 1.0)).collect();
        let fresh = |f: &feed::Feed, k: i64| { let mut m = None; liq_by(&mut m, f, k).clone() };
        let mut memo = None;
        assert_eq!(liq_by(&mut memo, &f, 1), &fresh(&f, 1));
        f.liq[3].long_usd = 7.0; // 꼬리 봉 금액이 바뀜
        assert_eq!(liq_by(&mut memo, &f, 1)[&(1_800_000 + 900)].long_usd, 7.0);
        f.week_liq = vec![bar(1_800_000 - 300, 2.0)]; // 1주일 몫이 붙음
        assert_eq!(liq_by(&mut memo, &f, 1), &fresh(&f, 1));
        assert_eq!(liq_by(&mut memo, &f, 6), &fresh(&f, 6)); // 30m
        assert_ne!(fresh(&f, 6), fresh(&f, 1));
    }
}
