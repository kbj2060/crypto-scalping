//! 한 화면(?card 없이 · 데스크톱 1920×1080): 원본 dashboard/live(index.html · styles.css html.fit1 · 왼쪽 카드 레일 보임)의 배치 그대로 카드를 한 페이지에 모은다.
//!   맨 위 줄 = 세션·코인 이름·발표 배지·머리 포지션(head) · 보유 종목 전광판(acct) · 코인 탭·전체·테마·알림(inp)
//!   Footprint 카드 = 머리 보기·봉 단추(tabs) · 머리 Macro 요약(mth) · 차트(fp + 겹침 ovl · 지표 방향 판 · 보기 전환 fpd·bbm·fp1m·liqv) · 지표 단추(inp) · 오른쪽 칸 1초 수급(s1)·①②(mc)·⑤(fc)
//!   아래로 Macro Trend(mt) · News(news) · Option(opt) · Account(acc) -- 카드 사이 16 · 페이지는 휠로 흐른다(차트 위 = 차트 줌 · 기사 목록 위 = 목록).
//! 자리 = 원본을 헤드리스 크로미움 1920×1080 에 실데이터로 띄워 잰 상자(compare/page_layout.py → fixture/page_js.json · 시험 t::layout · 살아 있는 화면 대조도 page_layout.py).
//! 카드마다 Chart 하나(제 Feed · 제 깃발) -- 그리기·받기는 각 모듈 그대로. 같은 주소는 접착(index.html)이 한 번만 묻고 기다리는 카드 모두에 준다 ·
//!   허브 /rt = 1초 수급 카드 소켓 하나(구독 = 지금 코인 · 원본 ensureRtStream 과 같다) -- «모든 종목» 가격 줄은 가격을 쓰는 카드(head·전광판·⑤·Option)에 나눠 준다.
//! 빈 자리(아직 Rust 에 없음): 왼쪽 카드 레일 · 머리 잠금·전체화면 단추 · 선 주문(LONG·SHORT 줄)·대기선·손절선·주문 상태 줄 · 틱 보기 -- 맨 위 오른쪽 «주문 = 원래 화면» 링크(/dashboard/live/?ui=js).
//! ponytail: 맨 위 줄 고정(sticky) 안 함(페이지와 같이 흐른다) · 카드 면 = 단색(원본 세로 그라디언트·그림자·바탕 원형 빛 없음) · 카드 제목 글꼴 = Pretendard(원본 Space Grotesk 500)
//!   · 글래스 테마의 카드 면은 다크 값 -- 고칠 때는 styles.css 의 --panel 토큰을 옮긴다.
use crate::{feed, slot, Chart};
use eframe::egui::{self, Color32, Event, MouseWheelUnit, Pos2, Rect, Stroke, pos2, vec2};

/// 카드 종류(차례 = 그리기 차례 · 0 = 풋프린트 -- web.rs 의 «지금 차트»)
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum K { Main, Head, Ticker, Mth, S1, Mc, Fc, Mt, News, Opt, Acc }
const KS: [K; 11] = [K::Main, K::Head, K::Ticker, K::Mth, K::S1, K::Mc, K::Fc, K::Mt, K::News, K::Opt, K::Acc];
impl K {
    fn slot(self) -> u8 { match self { K::Main => slot::MAIN, K::Head => slot::HEAD, K::News => slot::NEWS, K::Acc => slot::ACC, _ => slot::NONE } }
    /// 허브 «모든 종목» 가격을 쓰는 카드(소켓은 S1 하나)
    fn prices(self) -> bool { matches!(self, K::Head | K::Ticker | K::Fc | K::Opt) }
}

// ── 자리(페이지 px · 흐름 0) -- 원본 1920×1080 실측(compare/page_layout.py) ──
pub const X: f64 = 96.0;
pub const W: f64 = 1785.0;
/// 카드 높이(창 높이 1080 − 72 · html.fit1) · 사이
pub const CARD_H: f64 = 1008.0;
pub const GAP: f64 = 16.0;
pub const FP_Y: f64 = 62.0;
/// 처음 흐름 = 원본 «카드 고정»(html.fp-lock 기본 켬 -- 풋프린트 카드를 앱바 아래로 · 실측 scrollY 10). ponytail: 원본은 고정 중 페이지 휠을 막고 레일로 옮긴다 -- 레일이 없어 휠로 흐르게 둔다
const LOCK_Y: f64 = 10.0;
/// 마지막 카드 아래 여백(문서 높이 − 마지막 카드 바닥)
const FOOT: f64 = 45.7;
/// 풋프린트 차트 svg 상자(#candleSvgSnapshot)
pub const CHART: [f64; 4] = [113.0, 136.0, 1751.0, 927.0];
/// 오른쪽 칸: 1초 수급 svg · ①② 줄(.mc-strip-wall) · ⑤ 줄(.mc-fc) 왼쪽 위·폭
pub const S1: [f64; 4] = [1400.0, 146.0, 460.0, 375.0];
pub const MC: [f64; 3] = [1397.0, 542.0, 452.0];
pub const FC: [f64; 3] = [1397.0, 674.0, 452.0];
/// 보유 종목 전광판(#pnlTicker 틈 왼쪽 · 폭 = 칸 셋) · 머리 Macro 요약 오른쪽 끝·위(#fpRates) · 머리 보기 단추 줄 왼쪽 위(#fpViewTabs)
pub const TICKER: [f64; 3] = [331.0, 21.0, 396.0];
pub const MTH: [f64; 2] = [1830.0, 88.0];
pub const TABS: [f64; 2] = [235.3, 91.0];
/// 맨 위 줄 오른쪽 끝·위(#notifyCenterBtn) · 지표 단추 오른쪽 끝·위(#fpLineSwitch -- 누르기 상자는 1 위)
pub const ROW: [f64; 2] = [1881.0, 26.0];
pub const IND: [f64; 2] = [1367.0, 144.0];
/// 카드 본문 = 카드 위 + 이것(머리 아래 -- #mtBody·#newsBody 는 안쪽 17 · Account 는 카드 폭 그대로)
const BODY_DY: f64 = 72.0;
/// 카드 제목(.card-title) 왼쪽 · 위(카드 위에서) · 덧말(muted) 왼쪽
const TITLE_X: f64 = 131.0;

/// 카드 위(페이지 px): [풋프린트, Macro Trend, News, Option, Account] -- Option 높이 = max(내용 opt::card, 창 높이 − 72 -- 원본 fitApplyCached minHeight)
pub fn tops(opt_h: f64) -> [f64; 5] {
    let mt = FP_Y + CARD_H + GAP;
    let news = mt + CARD_H + GAP;
    let opt = news + CARD_H + GAP;
    [FP_Y, mt, news, opt, opt + opt_h + GAP]
}
/// 이름 붙은 상자(페이지 px · 흐름 0) -- 시험이 원본 실측과 맞댄다. 내용에 따라 바뀌는 상자(⑤ 높이 · Macro 요약 폭 · 단추 폭)는 web page_boxes 가 그린 값으로 낸다.
pub fn boxes(opt_h: f64) -> Vec<(&'static str, [f64; 4])> {
    let t = tops(opt_h);
    vec![("fpCard", [X, t[0], W, CARD_H]), ("mtCard", [X, t[1], W, CARD_H]), ("newsCard", [X, t[2], W, CARD_H]), ("optCard", [X, t[3], W, opt_h]), ("acctCard", [X, t[4], W, CARD_H]),
         ("chart", CHART), ("s1", S1), ("mc", [MC[0], MC[1], MC[2], crate::mc::H]),
         ("ticker", [TICKER[0], TICKER[1], TICKER[2], crate::acct::H]),
         ("mtBody", [CHART[0], t[1] + BODY_DY, CHART[2], CARD_H - BODY_DY - 17.0]), ("newsBody", [CHART[0], t[2] + BODY_DY, CHART[2], CARD_H - BODY_DY - 17.0]),
         ("accBody", [X, t[4] + BODY_DY, W, CARD_H - BODY_DY])]
}

pub struct Card { pub k: K, pub ch: Chart }
pub struct Page {
    pub cards: Vec<Card>,
    /// 흐름(페이지 px · 0 = 맨 위) · Option 카드 높이(지난 장) · 지금 코인(풋프린트가 바꾸면 나머지 카드를 새로)
    pub y: f64, pub opt_h: f64, pub asset: String,
    /** Option 카드를 안 보일 때 마지막으로 잰 시각(높이가 아래 Account 자리를 정한다 -- 1초마다) */ opt_at: f64,
    /// 지난 장에 그린 상자(page_boxes -- 흐름 0 기준)
    pub drawn: Vec<(&'static str, [f64; 4])>,
}

fn urls(u: &feed::Urls) -> feed::Urls { feed::Urls { api: u.api.clone(), trade_ws: u.trade_ws.clone(), hub: u.hub.clone() } }

/// 카드 하나(web.rs start 의 ?card= 깃발과 같은 것) -- main = 풋프린트(Poll · 1주일 늘 받음 · 바이낸스 @trade 직결)
fn card(k: K, asset: &str, u: &feed::Urls, tz: i64) -> Option<Chart> {
    let (sym, dp, unit) = crate::asset_cfg(asset)?;
    let src = if k == K::Main { feed::Source::Poll } else { feed::Source::Push };
    let mut cfg = crate::default_cfg(crate::view::FP_BARS, 0.0, 0.0, tz);
    (cfg.dp, cfg.unit) = (dp, unit.into());
    let mut ch = Chart::new(feed::Feed::new(asset, sym, src, urls(u), k == K::Main), cfg, Pos2::ZERO, Color32::TRANSPARENT);
    let f = &mut ch.feed;
    match k {
        K::Main => { (ch.cfg.w_all, ch.cfg.h_all) = (CHART[2], CHART[3]); ch.view.bars = ch.cfg.window; }
        K::Head => f.acct_only = true,
        K::Ticker => { f.acct_only = true; ch.cfg.w_all = TICKER[2]; }
        K::Mth => { let mut s = Box::<crate::mt::Store>::default(); s.head = true; f.mt = Some(s); ch.cfg.w_all = MTH[0]; }
        K::S1 => { f.s1_only = true; (ch.cfg.w_all, ch.cfg.h_all) = (S1[2], S1[3]); }
        K::Mc => { f.mc_only = true; ch.cfg.w_all = MC[2]; }
        K::Fc => { f.dirs_only = true; ch.cfg.w_all = FC[2]; }
        K::Mt => { f.mt = Some(Box::default()); (ch.cfg.w_all, ch.cfg.h_all) = (CHART[2], CARD_H - BODY_DY - 17.0); }
        K::News => (ch.cfg.w_all, ch.cfg.h_all) = (CHART[2], CARD_H - BODY_DY - 17.0),
        K::Opt => { f.opt.on = true; f.opt.ck = 1.0; (ch.cfg.w_all, ch.cfg.h_all) = (W, 515.0); } // 원본 1080 창 실측: fitLadderFormula 515 · fitOptChartK 1 -- ponytail: fitLayout 되먹임(창 높이·칸 넘침)은 안 옮김, 창이 1080 이 아니면 원본과 다르다
        K::Acc => (ch.cfg.w_all, ch.cfg.h_all) = (W, CARD_H - BODY_DY),
    }
    Some(ch)
}

impl Page {
    /// 전역 모듈 켜기(head·news·acc·inp·tabs) + 카드 열하나
    pub fn new(asset: &str, u: &feed::Urls, tz: i64, now: f64) -> Option<Self> {
        let cards = KS.iter().map(|&k| card(k, asset, u, tz).map(|ch| Card { k, ch })).collect::<Option<Vec<_>>>()?;
        crate::head::start(); crate::news::start(); crate::acc::start();
        crate::tabs::place((TABS[0] - CHART[0]) as f32, (TABS[1] - CHART[1]) as f32);
        crate::inp::enable(asset, now, &u.api);
        crate::inp::with(|s| s.at = Some([ROW[0] - CHART[0], ROW[1] - CHART[1], IND[0] - CHART[0], IND[1] - CHART[1]]));
        Some(Self { cards, y: LOCK_Y, opt_h: CARD_H, asset: asset.into(), drawn: vec![], opt_at: f64::NEG_INFINITY })
    }
    pub fn main(&mut self) -> &mut Chart { &mut self.cards[0].ch }
    /// 허브 소켓 주인(1초 수급 카드 차례)
    pub fn hub(&self) -> usize { self.cards.iter().position(|c| c.k == K::S1).unwrap_or(0) }
    /// 이 카드의 소켓 할 일을 접착에 넘기나(허브는 주인만 · 풋프린트는 제 @trade)
    pub fn owns_ws(&self, i: usize) -> bool { i == 0 || i == self.hub() }
    /// 500ms(web.rs tick): 카드마다 제 자리 깃발로 받기
    pub fn tick(&mut self, now: f64, hidden: bool) {
        for c in &mut self.cards {
            crate::set_cur(c.k.slot());
            let w = c.k == K::Main && c.ch.view.want_week();
            c.ch.feed.tick(now, hidden, w);
        }
        crate::set_cur(slot::ALL);
    }
    /// 허브 글 하나(주인 소켓) → 주인 + «모든 종목» 가격 줄은 가격 카드에도
    pub fn on_hub(&mut self, text: &str, now: f64) {
        let (h, all) = (self.hub(), text.starts_with("{\"s\":\"*\""));
        for (i, c) in self.cards.iter_mut().enumerate() { if i == h || (all && c.k.prices()) { c.ch.feed.on_ws(text, now); } }
    }
    pub fn on_hub_close(&mut self) {
        let h = self.hub();
        for (i, c) in self.cards.iter_mut().enumerate() { if i == h || c.k.prices() { c.ch.feed.on_ws_close(); } }
    }
    /// 풋프린트가 코인을 바꿨으면(inp.rs switch) 나머지 카드를 새 코인으로
    fn follow_asset(&mut self) {
        let a = self.cards[0].ch.feed.asset.clone();
        if a == self.asset { return; }
        let (u, tz) = (urls(&self.cards[0].ch.feed.urls), self.cards[0].ch.cfg.tz_off_min);
        for c in self.cards.iter_mut().skip(1) {
            if let Some(mut n) = card(c.k, &a, &u, tz) {
                if c.k == K::S1 { n.feed.out.push(feed::Req::WsClose); } // 옛 코인 허브 소켓(inp.rs switch 와 같은 까닭)
                c.ch = n;
            }
        }
        self.asset = a;
    }
    /// 흐름 최대(문서 높이 − 창)
    fn y_max(&self, view_h: f64) -> f64 { (tops(self.opt_h)[4] + CARD_H + FOOT - view_h).max(0.0) }

    /// 한 장: 흐름 → 바탕·카드 면·제목 → 카드(풋프린트 먼저 -- 그 안의 팝업·단추가 누르기를 먼저 가져간다) · 반환 = 풋프린트 장면(하네스 scene())
    pub fn ui(&mut self, ui: &mut egui::Ui, now: f64) -> Option<(crate::fp::Scene, Option<crate::hover::Hover>)> {
        let sr = ui.ctx().content_rect();
        self.scroll(ui, sr.height() as f64);
        let y = self.y;
        let off = |x: f64, yy: f64| pos2(x as f32, (yy - y) as f32);
        let t = tops(self.opt_h);
        let lt = crate::inp::light();
        let p = ui.painter().clone();
        p.rect_filled(sr, 0.0, if lt { Color32::from_rgb(0xdf, 0xe4, 0xee) } else { Color32::from_rgb(0x1a, 0x1f, 0x27) });
        let panel = |top: f64, h: f64| {
            let r = Rect::from_min_size(off(X, top), vec2(W as f32, h as f32));
            p.rect(r, 18.0, if lt { Color32::from_rgba_unmultiplied(255, 255, 255, 107) } else { Color32::from_rgba_unmultiplied(35, 41, 50, 209) }, Stroke::new(1.0, crate::draw::rgba(crate::fp::Col::Line, 1.0)), egui::StrokeKind::Inside);
        };
        let text = |x: f64, yy: f64, s: &str, z: f32, c: crate::fp::Col| { p.text(off(x, yy), egui::Align2::LEFT_TOP, s, crate::draw::fid(z, 400), crate::draw::rgba(c, 1.0)); };
        for (k, top) in t.iter().enumerate() { panel(*top, if k == 3 { self.opt_h } else { CARD_H }); }
        use crate::fp::Col::{Muted, Text};
        text(TITLE_X, t[0] + 36.5, "Footprint", 17.0, Text);
        text(TITLE_X, t[1] + 35.5, "Macro Trend", 17.0, Text);
        text(258.1, t[1] + 35.5, "ETF 이후 기준 · 13주 · 표본내 연구, 신호 아님", 12.0, Muted);
        text(TITLE_X, t[2] + 35.5, "News", 17.0, Text);
        text(200.7, t[2] + 35.5, "jevk5:4b 판정 · 참고, 신호 아님", 12.0, Muted);
        text(TITLE_X, t[4] + 35.45, "Account", 17.0, Text); // Option 제목은 opt.rs 가 그린다
        self.order_link(ui, &p, off(ROW[0], LOCK_Y)); // 맨 위 줄 위 빈 띠(원본 header.top 위 안쪽 10 -- 처음 흐름에서 화면 0~15)

        let vis = |top: f64, h: f64| top + h > y && top < y + sr.height() as f64;
        let mut drawn: Vec<(&'static str, [f64; 4])> = vec![];
        let mut sc = None;
        let (opt_top, acc_top) = (t[3], t[4]);
        for i in 0..self.cards.len() {
            let k = self.cards[i].k;
            crate::set_cur(k.slot());
            let ch = &mut self.cards[i].ch;
            match k {
                K::Main => {
                    ch.origin = off(CHART[0], CHART[1]);
                    if vis(t[0], CARD_H) { sc = ch.ui(ui, now); }
                    drawn.push(("chart", CHART));
                    if let Some(g) = ch.geo { drawn.push(("plot", [CHART[0], CHART[1], g.side_x, CHART[3]])); }
                }
                K::Head => { ch.origin = off(0.0, 0.0); if vis(0.0, crate::head::H) { crate::head::ui(ch, ui, now); } }
                K::Ticker => { ch.origin = off(TICKER[0], TICKER[1]); if vis(TICKER[1], crate::acct::H) { ch.ui_acct(ui, now); } drawn.push(("ticker", [TICKER[0], TICKER[1], TICKER[2], crate::acct::H])); }
                K::Mth => { ch.origin = off(0.0, MTH[1]); if vis(MTH[1], 40.0) { if let Some((w, h)) = ch.ui_mt(ui, now) { drawn.push(("mth", [MTH[0] - w, MTH[1], w, h])); } } }
                K::S1 => { ch.origin = off(S1[0], S1[1]); if vis(S1[1], S1[3]) { ch.ui_s1(ui); } drawn.push(("s1", S1)); }
                K::Mc => { ch.origin = off(MC[0], MC[1]); if vis(MC[1], crate::mc::H) { ch.ui_mc(ui); } drawn.push(("mc", [MC[0], MC[1], MC[2], crate::mc::H])); }
                K::Fc => { ch.origin = off(FC[0], FC[1]); if vis(FC[1], 400.0) { let h = ch.ui_dirs(ui, now); drawn.push(("fc", [FC[0], FC[1], FC[2], h])); } }
                K::Mt => { ch.origin = off(CHART[0], t[1] + BODY_DY); if vis(t[1], CARD_H) { ch.ui_mt(ui, now); } drawn.push(("mtBody", [CHART[0], t[1] + BODY_DY, ch.cfg.w_all, ch.cfg.h_all])); }
                K::News => { ch.origin = off(CHART[0], t[2] + BODY_DY); if vis(t[2], CARD_H) { crate::news::ui(ch, ui, now); } drawn.push(("newsBody", [CHART[0], t[2] + BODY_DY, ch.cfg.w_all, ch.cfg.h_all])); }
                K::Opt => { // 안 보여도 1초마다 그려 높이를 잰다(화면 밖 모양은 테셀레이션에서 버려진다) -- 높이가 Account 자리
                    ch.origin = off(X, opt_top);
                    if vis(opt_top, self.opt_h) || now - self.opt_at >= 1000.0 { self.opt_at = now; self.opt_h = ch.ui_opt(ui).max(CARD_H); ui.ctx().request_repaint_after(std::time::Duration::from_secs(1)); }
                    drawn.push(("optCard", [X, opt_top, W, self.opt_h]));
                }
                K::Acc => { ch.origin = off(X, acc_top + BODY_DY); if vis(acc_top, CARD_H) { crate::acc::ui(ch, ui, now); } drawn.push(("accBody", [X, acc_top + BODY_DY, W, CARD_H - BODY_DY])); }
            }
        }
        crate::set_cur(slot::ALL);
        for (k, n) in ["fpCard", "mtCard", "newsCard", "optCard", "acctCard"].iter().enumerate() { if k != 3 { drawn.push((n, [X, t[k], W, CARD_H])); } }
        self.drawn = drawn;
        self.follow_asset();
        sc
    }

    /// 휠: 차트 그림 칸(오른쪽 칸 빼고) = 차트 줌 · 기사 목록 = 목록 · 그 밖 = 페이지(쓴 휠은 지운다 -- 카드가 또 안 쓰게)
    fn scroll(&mut self, ui: &egui::Ui, view_h: f64) {
        let y = self.y;
        let at = |q: Pos2, r: [f64; 4]| { let (x, yy) = (q.x as f64, q.y as f64 + y); x >= r[0] && x < r[0] + r[2] && yy >= r[1] && yy < r[1] + r[3] };
        let side = self.cards[0].ch.geo.map_or(CHART[2], |g| g.side_x);
        let news = crate::news::list_rect().map(|r| [CHART[0] + r[0], tops(self.opt_h)[2] + BODY_DY + r[1], r[2], r[3]]);
        let Some(q) = ui.input(|i| i.pointer.hover_pos()) else { return };
        if at(q, [CHART[0], CHART[1], side, CHART[3]]) || news.is_some_and(|r| at(q, r)) { return; }
        let d: f64 = ui.input(|i| i.events.iter().filter_map(|e| match e {
            Event::MouseWheel { unit, delta, modifiers, .. } if !modifiers.ctrl => Some(-delta.y as f64 * match unit { MouseWheelUnit::Line => 40.0, MouseWheelUnit::Page => view_h, _ => 1.0 }),
            _ => None }).sum());
        if d == 0.0 { return; }
        self.y = (self.y + d).clamp(0.0, self.y_max(view_h));
        ui.ctx().input_mut(|i| i.events.retain(|e| !matches!(e, Event::MouseWheel { .. })));
        ui.ctx().request_repaint();
    }

    /// 맨 위 오른쪽 작은 링크 -- 주문(선 주문·대기선·손절선·주문 상태)은 아직 원래 화면에만
    fn order_link(&self, ui: &egui::Ui, p: &egui::Painter, right_top: Pos2) {
        let s = "주문 = 원래 화면 ↗";
        let w = crate::draw::measure(p, s, 10.0, 700) as f32 + 14.0;
        let r = Rect::from_min_size(right_top - vec2(w, 0.0), vec2(w, 15.0));
        let hov = ui.input(|i| i.pointer.hover_pos()).is_some_and(|q| r.contains(q));
        p.rect(r, 7.5, crate::draw::rgba(crate::fp::Col::White, if hov { 0.1 } else { 0.035 }), Stroke::new(1.0, crate::draw::rgba(crate::fp::Col::Line, 1.0)), egui::StrokeKind::Inside);
        p.text(r.center(), egui::Align2::CENTER_CENTER, s, crate::draw::fid(10.0, 700), crate::draw::rgba(crate::fp::Col::Muted, 1.0));
        if hov { ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand); }
        if hov && ui.input(|i| i.pointer.primary_clicked()) { ui.ctx().open_url(egui::OpenUrl::same_tab("/dashboard/live/?ui=js")); }
    }
}

#[cfg(test)]
mod t {
    use super::*;
    use serde_json::Value;

    fn fx() -> Value { serde_json::from_str(&std::fs::read_to_string(format!("{}/compare/fixture/page_js.json", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap() }
    /// 어긋난 상자 목록(±1px) -- 원본 실측(js) 에 없는 이름은 실패
    fn diff(rt: &[(&str, [f64; 4])], js: &Value) -> Vec<String> {
        rt.iter().filter_map(|(n, r)| {
            let Some(e) = js["boxes"][*n].as_array() else { return Some(format!("{n}: 원본 상자 없음")) };
            let e: Vec<f64> = e.iter().map(|v| v.as_f64().unwrap()).collect();
            (r.iter().zip(&e).any(|(a, b)| (a - b).abs() > 1.0)).then(|| format!("{n}: rtui {r:?} vs 원본 {e:?}"))
        }).collect()
    }

    /// 원본 index.html+styles.css 를 1920×1080 에 실데이터로 띄워 잰 카드 상자(compare/page_layout.py → fixture/page_js.json)와 한 화면 상자 ±1px
    #[test]
    fn layout() {
        let js = fx();
        let rt = boxes(js["boxes"]["optCard"][3].as_f64().unwrap());
        assert!(rt.len() >= 12);
        let d = diff(&rt, &js);
        assert!(d.is_empty(), "{d:#?}");
        // 문서 높이 = 마지막 카드 바닥 + 아래 여백
        assert!((tops(js["boxes"]["optCard"][3].as_f64().unwrap())[4] + CARD_H + FOOT - js["doc_h"].as_f64().unwrap()).abs() <= 1.0, "문서 높이");
        // 양성 대조 둘: 카드 하나 자리를 밀면 · 높이를 바꾸면 잡는다
        let mut a = rt.clone(); a.iter_mut().find(|b| b.0 == "s1").unwrap().1[0] += 2.0;
        assert_eq!(diff(&a, &js).len(), 1, "s1 을 2px 밀면 한 줄");
        let mut b = rt.clone(); b.iter_mut().find(|b| b.0 == "newsCard").unwrap().1[3] -= 16.0;
        assert_eq!(diff(&b, &js).len(), 1, "News 카드 높이를 바꾸면 한 줄");
        eprintln!("page layout: 상자 {} 개 ±1px", rt.len());
    }
}
