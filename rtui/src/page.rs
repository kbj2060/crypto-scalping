//! 한 화면(?card 없이 · 데스크톱 1920×1080): 원본 dashboard/live(index.html · styles.css html.fit1 · 왼쪽 카드 레일 보임)의 배치 그대로 카드를 한 페이지에 모은다.
//!   맨 위 줄 = 세션·코인 이름·발표 배지·머리 포지션(head) · 보유 종목 전광판(acct) · 코인 탭·전체·테마·알림(inp)
//!   Footprint 카드 = 머리 보기·봉 단추(tabs) · 머리 Macro 요약(mth) · 차트(fp + 겹침 ovl · 지표 방향 판 · 보기 전환 fpd·bbm·fp1m·liqv) · 지표 단추(inp) · 오른쪽 칸 1초 수급(s1)·①②(mc)·⑤(fc)
//!   아래로 Macro Trend(mt) · News(news) · Option(opt) · Account(acc) -- 카드 사이 16 · 페이지는 휠로 흐른다(차트 위 = 차트 줌 · 기사 목록 위 = 목록).
//! 자리 = 원본을 헤드리스 크로미움 1920×1080 에 실데이터로 띄워 잰 상자(compare/page_layout.py → fixture/page_js.json · 시험 t::layout · 살아 있는 화면 대조도 page_layout.py).
//! 카드마다 Chart 하나(제 Feed · 제 깃발) -- 그리기·받기는 각 모듈 그대로. 같은 주소는 접착(index.html)이 한 번만 묻고 기다리는 카드 모두에 준다 ·
//!   허브 /rt = 1초 수급 카드 소켓 하나(구독 = 지금 코인 · 원본 ensureRtStream 과 같다) -- «모든 종목» 가격 줄은 가격을 쓰는 카드(head·전광판·⑤·Option)에 나눠 준다.
//! 11-29 둘째: 왼쪽 카드 레일(누르면 그 카드로 · 고정 풀림) · 머리 잠금(기본 켬 = 페이지 휠 막음)·전체화면 단추 · 맨 위 줄 고정(sticky 앱바 0~62 · 바탕 = 페이지 바탕) ·
//!   페이지 바탕 = 원본 --page-bg(창에 고정 세로 그라디언트 + 왼쪽 위 원형 빛) · 카드 면 = --panel + 위→아래 흰 8% 그라디언트 · 테 · 그림자 0 20 54 .28 · 위 안쪽 빛 1px.
//! 11-30 전체화면(fpWideSet): 카드가 창을 덮고 오른쪽 칸 0 · 머리 = 왼쪽 위 떠 있는 도구 줄 · Esc 나가기 · 기억(fpWide). ponytail: 원본 도구 줄의 코인 이름 단추·보기/봉 펼침 목록 대신 지금 보기·봉 단추 줄 ·
//!   오른쪽 칸 서랍(#fpSide 손잡이) · 지표 방향 판 top 16 · 끝 꼬리표 두 줄 내림은 안 옮김.
//! 빈 자리(아직 Rust 에 없음): 선 주문(LONG·SHORT 줄)·대기선·손절선·주문 상태 줄 · 틱 보기 -- 맨 위 오른쪽 «주문 = 원래 화면» 링크(/dashboard/live/?ui=js).
//! ponytail: 글래스 테마는 바탕·카드 면이 단색(다크만 그라디언트) -- 고칠 때는 styles.css 의 라이트 --page-bg 를 옮긴다.
//! 11-30 창 크기 갈래(Mode): fit1(위) · fit1 밖 2단(폭 ≥ 1700 · 높이 < 900 -- 머리 +10 · 차트 872 · 카드 높이 = 내용) · 1단(폭 1200~1699 -- 레일 없음 · 앱바 흐름 · 카드 최대 1352 가운데 ·
//!   차트 1272(아래 1초 수급 368 · fp.rs split 0) · 시장 맥락 ①②④ 넓은 판(mc::wide) · ⑤ 전폭 · Macro 한 단(≤1500) · 코인 탭 가운데). 자리 = 원본 실측(fixture/page_js_sizes.json · 시험 t::layout_sizes ·
//!   살아 있는 대조 PAGE_VIEW=WxH page_layout.py). 세로 창·폭 1200 미만만 옛 줄여 보이기.
use crate::{feed, slot, Chart};
use eframe::egui::{self, Color32, Event, Id, LayerId, Mesh, MouseWheelUnit, Order, Painter, Pos2, Rect, Shape, Stroke, UiBuilder, pos2, vec2};

/// 카드 종류(차례 = 그리기 차례 · 0 = 풋프린트 -- web.rs 의 «지금 차트»)
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum K { Main, Head, Ticker, Mth, S1, Mc, Fc, Mt, News, Opt, Acc }
const KS: [K; 11] = [K::Main, K::Head, K::Ticker, K::Mth, K::S1, K::Mc, K::Fc, K::Mt, K::News, K::Opt, K::Acc];
impl K {
    fn slot(self) -> u8 { match self { K::Main => slot::MAIN, K::Head => slot::HEAD, K::News => slot::NEWS, K::Acc => slot::ACC, _ => slot::NONE } }
    /// 허브 «모든 종목» 가격을 쓰는 카드(소켓은 S1 하나)
    fn prices(self) -> bool { matches!(self, K::Head | K::Ticker | K::Fc | K::Opt) }
}

// ── 자리(페이지 px · 흐름 0) -- 원본 1920×1080 실측(compare/page_layout.py) · 창 따라 바뀌는 것 = L(원본 html.fit1 규칙 · 7 크기 실측 fixture/page_js_sizes.json) ──
pub const X: f64 = 96.0;
pub const GAP: f64 = 16.0;
pub const FP_Y: f64 = 62.0;
/// 처음 흐름 = 원본 «카드 고정»(html.fp-lock 기본 켬 -- 풋프린트 카드를 앱바 아래로 · 실측 scrollY 10). ponytail: 원본은 고정 중 페이지 휠을 막고 레일로 옮긴다 -- 레일이 없어 휠로 흐르게 둔다
const LOCK_Y: f64 = 10.0;
/// 마지막 카드 아래 여백(문서 높이 − 마지막 카드 바닥)
const FOOT: f64 = 45.7;
/// 보유 종목 전광판(#pnlTicker 틈 왼쪽 · 폭 = 칸 셋 -- 세션 전 자리) · 머리 보기 단추 줄 왼쪽 위(#fpViewTabs)
pub const TICKER: [f64; 3] = [331.0, 18.0, 3.0 * crate::acct::CW]; // 12-07 앱바 44: 한 줄 칩(높이 acct::H 28)의 위 = 화면 8 → 가운데 22
pub const TABS: [f64; 2] = [239.3, 91.0]; // 11-30: Space Grotesk 제목(766a654c) 뒤 힌팅 full 폭 다시 잼(fixture/page_js_sizes.json 과 같은 잣대) -- 그리기는 글 폭으로(Page::ui tabs_x)
/// 카드 본문 = 카드 위 + 이것(머리 아래 -- #mtBody·#newsBody 는 안쪽 17 · Account 는 카드 폭 그대로)
const BODY_DY: f64 = 72.0;
/// 고정 앱바(header.top sticky · 화면 0~62 · 왼쪽 96 폭 1785) · 왼쪽 레일 폭(.card-rail 72 · 오른쪽 테 1) · 카드 이동 끝 = 카드 위가 앱바 아래(scroll-margin-top 62)
/// 12-07 펜 메모 «높이를 최소한으로»: 앱바 62 → 44(한 줄 · 내용 가운데 22) -- 줄인 18 만큼 판 전체가 위로(처음 흐름 +18 · 판 높이 +18 · 바 안 자리 −10)
const APP_H: f64 = 44.0;
const BAR_CUT: f64 = 18.0;
const RAIL_W: f64 = 72.0;
/// 레일 단추(화면 px · 원본 실측): 왼쪽 6.5 · 첫 위 18 · 간격 63 · 58×57 · 아이콘 22(위 +10) · 글 11px 600(위 +37)
const RAIL: [(&str, usize); 5] = [("풋프린트", 0), ("매크로", 1), ("뉴스", 2), ("옵션", 3), ("계좌", 4)];
/// 머리 잠금·전체화면 단추(페이지 px · 40×40 동그라미)
const LOCK: [f64; 2] = [743.3, 87.0];
/// 카드 제목(.card-title) 왼쪽 · 위(카드 위에서) · 덧말(muted) 왼쪽
const TITLE_X: f64 = 131.0;
/// 원본 fitOn(app.js 3965) 밖 = 세로 창·폭 1200 미만: 1700×900 배치를 egui 확대 비율로 줄여 다 보이게(Page::ui 의 z)
pub const MIN_W: f64 = 1700.0;
pub const MIN_H: f64 = 900.0;

/// 배치 갈래(원본 판정 그대로): Fit = html.fit1(fitOn: 폭 ≥ 1700 · 가로 · 높이 ≥ 900) · Wide = fit1 아닌 2단(styles.css 1880 «min-width 1700 · landscape» --fp-split .25 · 높이 < 900) ·
///   Narrow = 1단(폭 < 1700 -- 레일 없음 · 앱바 안 고정 · 카드 최대 폭 1352 가운데 · 차트 1272 = 풋프린트 896 + 아래 1초 수급 368 · 시장 맥락 ①②④ 넓은 판 · ⑤ 아래).
///   ponytail: 1단은 폭 1200 이상만(원본 1200 미만은 맨 위 줄이 또 바뀐다 -- 그 밑은 지금처럼 Fit 을 줄여 보임)
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mode { Fit, Wide, Narrow }
impl Mode {
    /// None = 줄여 보이기(세로 창 · 폭 1200 미만)
    pub fn of(vw: f64, vh: f64) -> Option<Mode> {
        if vw <= vh || vw < 1200.0 { None } else if vw < MIN_W { Some(Mode::Narrow) } else if vh < MIN_H { Some(Mode::Wide) } else { Some(Mode::Fit) }
    }
}
/// fit1 밖 카드 높이 = 내용: Macro·⑤·①②④ 는 그린 높이(지난 장 · mt::Out::h · fc · mc::wide) · News = news::natural(폭) · Account = 원본 실측(2단 · 1단).
///   처음 장(아직 안 그림)의 Macro 본문 = 실측(두 단 · 두 단 좁은 범례 두 줄 · 한 단) -- fixture/page_js_sizes.json
///   ponytail: Account = 실측 두 값(카드 폭 < 1270 이면 «순환» 칸 덧말이 한 줄 더 꺾여 +13 · 이 캡처 내용 기준 -- acc.rs 가 제 내용 높이를 낼 때 그 값으로)
const MT_BODY2: f64 = 895.5;
const MT_BODY2N: f64 = 917.5;
const MT_BODY1: f64 = 1515.3;
const ACC_H: [f64; 2] = [1034.5, 1048.0]; // 카드 폭 ≥ 1270 · 그 밖(힌팅 없음 실측 1034.2~1034.7 · 1047.8~1048.1)
/// ①②④ 넓은 판(.mc-body 1단 · ④ 벽 포함) 높이(처음 장 -- 원본 실측 · 뒤엔 mc::wide 가 그린 높이)
pub const MC_WIDE_H: f64 = 238.5;

/// 창(점 = CSS px ÷ 확대 비율)에 따른 자리 -- 원본 html.fit1: 카드 폭 = 창 − 135(레일 96 · 오른쪽 24 · 스크롤 틈 15) · 높이 = 창 − 72 · 차트(#candleSvgSnapshot) = 카드 − 34 × 카드 − 81 ·
///   오른쪽 칸 폭 = fp.rs sub_w(차트 폭) · 1초 수급 = 원본 subSvg(«s1») viewport -- 높이 = 차트 − 542(아래 ①②·⑤ 자리 · 원본 s1Hd 는 시장 맥락 내용 높이 mcNeedH 따라 -- ponytail: 지금 맥락 줄 수 기준) ·
///   맨 위 줄 오른쪽 끝(#notifyCenterBtn) = 창 − 39 · Macro 요약 오른쪽 끝(#fpRates) = 창 − 90 · 지표 단추 오른쪽 끝(#fpLineSwitch -- 누르기 상자는 1 위) = 오른쪽 칸 − 29 · Option 사다리 = fitLadderFormula
///   fit1 밖(Wide·Narrow): 카드 머리 72(위 10 더) · 차트 위 168 · 차트 높이 = 872(2단)·1272(1단 -- styles.css 1602) · 카드 높이 = 내용 · Option 사다리 560(optLadderSvg 기본) · 처음 흐름 = 풋프린트 카드 위(scroll-margin 없음)
#[derive(Clone, Copy, Debug)]
pub struct L { pub mode: Mode, /** Macro 한 단(창 ≤ 1500 · styles.css 3009) */ pub mt_one: bool, pub x: f64, pub w: f64, pub card_h: f64, pub hs: [f64; 5], pub bdy: f64, pub dy: f64, pub lock_y: f64, pub chart: [f64; 4], pub s1: [f64; 4], pub mc: [f64; 3], pub fc: [f64; 3], pub row: [f64; 2], pub mth: [f64; 2], pub ind: [f64; 2], pub lad: f64, /** 전체화면(html.fp-wide · 2단만) = 차트 상자 폭·높이(창 − 16 × 창 − 4 · 화면 8,0) */ pub fpw: Option<[f64; 2]> }
impl L {
    pub fn new(vw: f64, vh: f64) -> Self {
        let mode = Mode::of(vw, vh).unwrap_or(Mode::Fit);
        if mode == Mode::Fit {
            // 12-06 펜 메모 «카드 테두리 제거 · 판 전체에 내용을 채워»: 판 = 레일 오른쪽 ~ 창 오른쪽 끝(원본 카드 = 96 · 창 − 135) · 차트 = 판 안쪽 12(원본 17)
            let (x, w, card_h) = (RAIL_W, vw - RAIL_W, vh - 72.0 + BAR_CUT);
            let chart = [x + 12.0, 136.0, w - 24.0, card_h - 81.0];
            let sw = ((chart[2] - 20.0) * 0.25).round() + 35.0;
            let sx = chart[0] + chart[2] - sw;
            let s1 = [sx, 140.0, sw, chart[3] - 542.0];
            let mc = [sx + 1.0, s1[1] + s1[3] + 17.0, sw - 16.0];
            let lad = ((vh - APP_H - 10.0 - 130.0) * 4.0 / 6.0 - 70.0).round().clamp(300.0, 900.0);
            return L { mode, mt_one: false, x, w, card_h, hs: [card_h; 5], bdy: BODY_DY, dy: 0.0, lock_y: LOCK_Y + BAR_CUT, chart, s1, mc, fc: [mc[0], mc[1] + 132.0, mc[2]], row: [vw - 39.0, 16.0], mth: [vw - 90.0, 88.0], ind: [sx - 29.0, 144.0], lad, fpw: None };
        }
        let bdy = BODY_DY + 17.0;
        let (x, w, chart, s1, mc, ind, fp_h, mt_b) = if mode == Mode::Wide {
            let w = vw - RAIL_W; // 12-06 카드 테 제거(fit1 과 같이)
            let chart = [RAIL_W + 12.0, 168.0, w - 24.0, 872.0];
            let sw = ((chart[2] - 20.0) * 0.25).round() + 35.0;
            let sx = chart[0] + chart[2] - sw;
            let s1 = [sx, chart[1] + 4.0, sw, chart[3] - 542.0];
            (RAIL_W, w, chart, s1, [sx + 17.0, s1[1] + s1[3] + 17.0, sw - 16.0], [sx - 29.0, chart[1] + 8.0], chart[1] + chart[3] + 33.0 - FP_Y, MT_BODY2)
        } else {
            let w = (vw - 135.0).min(1352.0);
            let x = X + ((vw - 135.0 - w) / 2.0).max(0.0);
            let chart = [x + 17.0, 168.0, w - 34.0, 1272.0];
            let s1 = [chart[0], chart[1] + chart[3] - 368.0, chart[2], 368.0]; // S1_BELOW: 풋프린트 h = 1272 − 368 − 8
            let mc = [chart[0], s1[1] + s1[3] + 28.0, chart[2]];
            (x, w, chart, s1, mc, [chart[0] + chart[2] - 8.9, chart[1] + 16.0], 0.0, if vw > 1500.0 { MT_BODY2N } else { MT_BODY1 })
        };
        let r_end = if mode == Mode::Wide { vw - 39.0 } else { x + w }; // 맨 위 줄 오른쪽 끝 = 원본 카드 오른쪽(2단은 판이 창 끝까지라 창 − 39 그대로)
        let fc = [mc[0], mc[1] + if mode == Mode::Wide { 132.0 } else { MC_WIDE_H }, mc[2]];
        let fp_h = if mode == Mode::Wide { fp_h } else { fc[1] + 378.9 + 17.0 - FP_Y }; // 1단 = ⑤ 바닥 + 17(⑤ 높이는 그린 뒤 Page 가 고친다)
        L { mode, mt_one: vw <= 1500.0, x, w, card_h: fp_h, hs: [fp_h, bdy + mt_b + 17.0, bdy + crate::news::natural(chart[2]).0 + 17.0, 0.0, ACC_H[(w < 1270.0) as usize]], bdy, dy: 10.0, lock_y: FP_Y, chart, s1, mc, fc,
            row: [r_end, if mode == Mode::Wide { 16.0 } else { 26.0 }], mth: [r_end - 51.0, 98.0], ind, lad: 560.0, fpw: None }
    }
    pub fn fit(&self) -> bool { self.mode == Mode::Fit }
}

/// 카드 위(페이지 px): [풋프린트, Macro Trend, News, Option, Account] -- Option 높이 = max(내용 opt::card, 창 높이 − 72 -- 원본 fitApplyCached minHeight)
pub fn tops(l: &L, opt_h: f64) -> [f64; 5] {
    let mt = FP_Y + l.hs[0] + GAP;
    let news = mt + l.hs[1] + GAP;
    let opt = news + l.hs[2] + GAP;
    [FP_Y, mt, news, opt, opt + opt_h + GAP]
}
/// 이름 붙은 상자(페이지 px · 흐름 0 · 1920×1080) -- 시험이 원본 실측과 맞댄다. 내용에 따라 바뀌는 상자(⑤ 높이 · Macro 요약 폭 · 단추 폭 · 전광판 x = 세션·코인 이름 글 폭)는 web page_boxes 가 그린 값으로 낸다.
pub fn boxes(opt_h: f64) -> Vec<(&'static str, [f64; 4])> { boxes_l(&L::new(1920.0, 1080.0), opt_h) }
fn boxes_l(l: &L, opt_h: f64) -> Vec<(&'static str, [f64; 4])> {
    let (t, w, h, c, x, b) = (tops(l, opt_h), l.w, l.hs, l.chart, l.x, l.bdy);
    vec![("fpCard", [x, t[0], w, h[0]]), ("mtCard", [x, t[1], w, h[1]]), ("newsCard", [x, t[2], w, h[2]]), ("optCard", [x, t[3], w, opt_h]), ("acctCard", [x, t[4], w, h[4]]),
         ("chart", c), ("s1", l.s1), ("mc", [l.mc[0], l.mc[1], l.mc[2], if l.mode == Mode::Narrow { MC_WIDE_H } else { crate::mc::H }]),
         ("mtBody", [c[0], t[1] + b, c[2], h[1] - b - 17.0]), ("newsBody", [c[0], t[2] + b, c[2], h[2] - b - 17.0]),
         ("accBody", [x, t[4] + b, w, h[4] - b])]
}
/// 창 크기별 자리(시험 layout_sizes) -- 오른쪽 끝 기준 단추는 [오른쪽 끝, 위, 0, 0]
pub fn boxes_at(vw: f64, vh: f64) -> Vec<(&'static str, [f64; 4])> {
    let l = L::new(vw, vh);
    let mut b = boxes_l(&l, l.card_h);
    b.extend([("fc", [l.fc[0], l.fc[1], l.fc[2], 0.0]), ("mth", [l.mth[0], l.mth[1], 0.0, 0.0]), ("ind", [l.ind[0], l.ind[1], 0.0, 0.0]), ("bell", [l.row[0], l.row[1], 0.0, 0.0]),
              ("lock", [LOCK[0] + l.x - X, LOCK[1] + l.dy, 40.0, 40.0]), ("tabView", [TABS[0] + l.x - X, TABS[1] + l.dy, 0.0, 0.0])]);
    b
}

pub struct Card { pub k: K, pub ch: Chart }
pub struct Page {
    pub cards: Vec<Card>,
    /// 흐름(페이지 px · 0 = 맨 위) · Option 카드 높이(지난 장) · 지금 코인(풋프린트가 바꾸면 나머지 카드를 새로)
    pub y: f64, pub opt_h: f64, pub asset: String,
    /** Option 카드를 안 보일 때 마지막으로 잰 시각(높이가 아래 Account 자리를 정한다 -- 1초마다) */ opt_at: f64,
    /// 지난 장에 그린 상자(page_boxes -- 흐름 0 기준)
    pub drawn: Vec<(&'static str, [f64; 4])>,
    /// 느린 카드 그림 다시 쓰기(카드 차례마다): 자료가 느린 카드(Macro·News·Option·Account·⑤·시장 맥락·1초 수급·머리 요약)는 매 장 다시 계산하지 않고
    ///   지난 그림(모양 + 대조 상자)을 그대로 다시 낸다 -- 주기가 지났거나 · 화면 흐름·창·테마·코인이 바뀌었거나 · 마우스가 그 위에 있으면 새로 그린다
    pub cache: Vec<Option<Shot>>,
    /// 카드 고정(html.fp-lock -- 기본 켬: 페이지 휠·키보드 막음 · 차트 줌은 그대로) · 부드러운 이동 목표(레일 railGo · 잠금 scrollIntoView)
    pub lock: bool, pub goal: Option<f64>,
    /// 차트 전체화면(fpWideSet · 기억 = localStorage fpWide -- None = 처음 장에 inp 가 읽은 값)
    pub wide: Option<bool>,
    /// 전체화면 오른쪽 칸 서랍(4092 fpSideOpen · 처음 장에 localStorage fpSide)
    pub side: Option<bool>,
    /// 지금 창의 자리(매 장 content_rect 로) · 1단 ⑤ 높이(지난 장 -- 풋프린트 카드 바닥)
    pub l: L, fc_h: Option<f64>, mc_h: Option<f64>, mt_h: Option<f64>,
    /** fit1 밖: 안 보이는 Macro·①②④·⑤ 높이를 마지막으로 잰 시각(1초마다 -- 아래 카드 자리) */ nat_at: f64,
}

/// 맨 위 줄 자리: 1단 = 카드 · 2단 = 판 안쪽 12(차트와 같은 왼쪽 -- 레일 선에 붙지 않게 · 12-06 카드 테 제거) ~ 맨 위 줄 오른쪽 끝(알림 단추)
fn head_top(l: &L) { if l.mode == Mode::Narrow { crate::head::set_top(l.x, l.w, true); } else { crate::head::set_top(l.x + 12.0, l.row[0] - l.x - 12.0, false); } }
fn urls(u: &feed::Urls) -> feed::Urls { feed::Urls { api: u.api.clone(), trade_ws: u.trade_ws.clone(), hub: u.hub.clone() } }

/// 카드 하나(web.rs start 의 ?card= 깃발과 같은 것) -- main = 풋프린트(Poll · 1주일 늘 받음 · 바이낸스 @trade 직결)
fn card(k: K, asset: &str, u: &feed::Urls, tz: i64, l: &L) -> Option<Chart> {
    let (sym, dp, unit) = crate::asset_cfg(asset)?;
    let src = if k == K::Main { feed::Source::Poll } else { feed::Source::Push };
    let mut cfg = crate::default_cfg(crate::view::FP_BARS, 0.0, 0.0, tz);
    (cfg.dp, cfg.unit) = (dp, unit.into());
    let mut ch = Chart::new(feed::Feed::new(asset, sym, src, urls(u), k == K::Main), cfg, Pos2::ZERO, Color32::TRANSPARENT);
    let f = &mut ch.feed;
    match k {
        K::Main => ch.view.bars = ch.cfg.window,
        K::Head => f.acct_only = true,
        K::Ticker => { f.acct_only = true; ch.cfg.w_all = TICKER[2]; }
        K::Mth => { let mut s = Box::<crate::mt::Store>::default(); s.head = true; f.mt = Some(s); }
        K::S1 => f.s1_only = true,
        K::Mc => f.mc_only = true,
        K::Fc => f.dirs_only = true,
        K::Mt => f.mt = Some(Box::default()),
        K::News => {}
        K::Opt => { f.opt.on = true; f.opt.ck = 1.0; } // fitOptChartK 1 -- ponytail: fitLayout 되먹임(칸 넘침 → 아래 줄 배율)은 안 옮김
        K::Acc => {}
    }
    size(k, &mut ch, l);
    Some(ch)
}
/// 카드 크기(창 따라 · 매 장)
fn size(k: K, ch: &mut Chart, l: &L) {
    let c = &mut ch.cfg;
    match k {
        K::Main => { (c.w_all, c.h_all, c.split, c.wide) = (l.chart[2], l.chart[3], if l.mode == Mode::Narrow { 0.0 } else { 0.25 }, l.mode != Mode::Narrow); // 1단 = --fp-split 없음(fp.rs 1단 갈래) · 12-03 시안 B: 2단 = 오른쪽 칸 0(정보판은 서랍)
            if let Some([w, h]) = l.fpw { (c.w_all, c.h_all, c.wide) = (w, h, true); } } // 전체화면 = 오른쪽 칸 0(fp.rs FPW)
        K::Mth => c.w_all = l.mth[0],
        K::S1 => (c.w_all, c.h_all) = (l.s1[2], l.s1[3]),
        K::Mc => c.w_all = l.mc[2],
        K::Fc => c.w_all = l.fc[2],
        K::Mt => { (c.w_all, c.h_all) = (l.chart[2], if l.fit() { l.hs[1] - l.bdy - 17.0 } else { 0.0 }); if let Some(m) = ch.feed.mt.as_mut() { m.one = l.mt_one; } } // 0 = 내용 높이(mt::body)
        K::News => (c.w_all, c.h_all) = (l.chart[2], l.hs[2] - l.bdy - 17.0),
        K::Opt => { (c.w_all, c.h_all) = (l.w, l.lad); ch.feed.opt.hd = l.bdy - BODY_DY; }
        K::Acc => (c.w_all, c.h_all) = (l.w, l.hs[4] - l.bdy),
        K::Head | K::Ticker => {}
    }
}

/// 카드 한 장 그림(다시 쓰기용) -- key = 화면 흐름·창·테마·코인 등 · ver = 카드 자료 판(Macro 만 -- mt::Store::ver) · area = 그린 모양 테두리(마우스가 들어오면 새로 그림)
pub struct Shot { at: f64, key: u64, ver: Option<u64>, layer: LayerId, shapes: Vec<egui::epaint::ClippedShape>, drawn: Vec<(&'static str, [f64; 4])>, area: Rect }
/// 카드별 다시 쓰기 주기(ms · 0 = 매 장) -- 서로 나누어떨어지지 않게 어긋난 값(한 장에 여럿이 몰려 튀지 않게)
///   ponytail: 자료 도착과 상관없이 주기마다 새로(느린 자료라 최대 이만큼 늦게 보인다 · 풋프린트·전광판은 매 장 · 1초 수급 = 1초 자료라 0.2초)
///   Macro = 주기 없음 -- 본문이 받은 시각(Store::drawn)으로 지어져 자료 판(ver)이 같으면 같은 그림(주기마다 새로 지으면 그 장에 ~20ms 튄다)
fn shot_ms(k: K) -> f64 { match k { K::Mt => f64::INFINITY, K::News => 1709.0, K::Opt => 997.0, K::Acc => 1103.0, K::Mth => 907.0, K::Fc => 503.0, K::Mc => 251.0, K::S1 => 199.0, _ => 0.0 } }
/// 흐름 최대(문서 높이 − 창)
fn y_max(l: &L, opt_h: f64, view_h: f64) -> f64 { (tops(l, opt_h)[4] + l.hs[4] + FOOT - view_h).max(0.0) }
/// 카드 제목 뒤 글 왼쪽(.opt-card-head gap 12 · 제목 자간 −.005em(17px = −0.085/글자))
/// 한 장 흐름 값(배치 · 카드 위 · 흐름 · 창 · 갈래) -- 카드 그리기가 같이 쓴다
struct Fx { l: L, t: [f64; 5], y: f64, sr: Rect, wide: bool, narrow: bool, tick: bool, remeasure: bool, bar_dy: f32, now: f64, /** 주문 선 오른쪽 끝(열린 서랍 왼쪽 -- 12-03 선이 서랍 위로 안 올라오게) */ cut: f32 }
impl Fx {
    /// 페이지 px → 화면
    fn off(&self, x: f64, yy: f64) -> Pos2 { pos2(x as f32, (yy - self.y) as f32) }
    fn vis(&self, top: f64, h: f64) -> bool { top + h > self.y && top < self.y + self.sr.height() as f64 }
}
/// 12-03 시안 B: 2단 평소 서랍 열림(전체화면 서랍과 같은 기억 fpSide)
fn side_normal(p: &Page) -> bool { p.side.unwrap_or_else(|| crate::inp::with(|s| s.fp_side)) }
/// 카드 면·레일·잠금 단추 상자(page_boxes -- 페이지 px)
#[allow(clippy::too_many_arguments)]
fn page_boxes(drawn: &mut Vec<(&'static str, [f64; 4])>, l: &L, t: &[f64; 5], y: f64, sr: Rect, wide: bool, narrow: bool, lock_x: f64) {
    for (k, n) in ["fpCard", "mtCard", "newsCard", "optCard", "acctCard"].iter().enumerate() { if k != 3 { drawn.push((n, if wide && k == 0 { [0.0, y, sr.width() as f64, sr.height() as f64] } else { [l.x, t[k], l.w, l.hs[k]] })); } }
    // 레일 단추(창에 고정 -- 페이지 px = 화면 + 흐름) · 잠금·전체화면(카드 머리)
    if !narrow && !wide { for (n, k) in ["rail0", "rail1", "rail2", "rail3", "rail4"].into_iter().enumerate() { drawn.push((k, [6.5, 18.0 + 63.0 * n as f64 + y, 58.0, 57.0])); } }
    if wide { drawn.push(("lock", [lock_x, 6.0 + y, 36.0, 34.0])); drawn.push(("wide", [lock_x + 44.0, 6.0 + y, 36.0, 34.0])); }
    else if narrow { drawn.push(("lock", [lock_x, LOCK[1] + l.dy, 40.0, 40.0])); }
    else { let by = bar_y(l); drawn.push(("lock", [lock_x, by, 36.0, 34.0])); drawn.push(("wide", [lock_x + 44.0, by, 36.0, 34.0])); }
}
/// 2단 카드 머리 납작 단추 다섯(잠금·전체화면·구간 분석·청산맵·층 계단 · 사이 44)의 위 = 주문 줄 가운데(차트 위 + ordui ROW_DY 24) − 17 · 폭 합
fn bar_y(l: &L) -> f64 { l.chart[1] + 24.0 - 17.0 }
const BAR_W: f64 = 4.0 * 44.0 + 36.0;
impl Page {
    /// 전역 모듈 켜기(head·news·acc·inp·tabs) + 카드 열하나
    pub fn new(asset: &str, u: &feed::Urls, tz: i64, now: f64) -> Option<Self> {
        let l = L::new(1920.0, 1080.0); // 첫 장에 창으로 바뀐다
        let cards = KS.iter().map(|&k| card(k, asset, u, tz, &l).map(|ch| Card { k, ch })).collect::<Option<Vec<_>>>()?;
        crate::head::start(); head_top(&l); crate::news::start(); crate::acc::start();
        crate::tabs::place((TABS[0] - l.chart[0]) as f32, (TABS[1] - l.chart[1]) as f32);
        crate::inp::enable(asset, now, &u.api);
        Some(Self { cards, y: l.lock_y, opt_h: l.card_h, asset: asset.into(), drawn: vec![], opt_at: f64::NEG_INFINITY, lock: true, goal: None, wide: None, side: None, cache: vec![], l, fc_h: None, mc_h: None, mt_h: None, nat_at: f64::NEG_INFINITY })
    }
    pub fn main(&mut self) -> &mut Chart { &mut self.cards[0].ch }
    /// 시험(page_boxes): fit1 밖 내용 높이 [Macro 본문, ①②④, ⑤](아직 못 잰 것 = null)
    pub fn nat(&self) -> [Option<f64>; 3] { [self.mt_h, self.mc_h, self.fc_h] }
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
            if c.k == K::Main && self.l.mode == Mode::Narrow { // 1단 호가 기둥·막대 계기(refreshFlowHeatmap -- 원본 2단은 그리지 않는다)
                let bar_s = if crate::fp1m::on() { 60.0 } else { 300.0 * c.ch.view.tf_k as f64 };
                crate::bookcol::tick(now, hidden, &c.ch.feed.asset, &c.ch.feed.urls.api, crate::bookcol::agg(c.ch.view.bars, bar_s), &mut c.ch.feed.out);
            }
        }
        crate::set_cur(slot::ALL);
        let rad = self.cards.iter().find(|c| c.k == K::Fc).and_then(|c| c.ch.feed.fc[3].clone()); // 원본 latestRiskRadar 하나(⑤ 줄이 30초마다 받는 것) -- 주문 꼬리표 15분 닿을 확률
        crate::ord::with(|s| { if let Some(r) = rad { s.radar = r; } s.tick(now) }); // 주문 층 타이머(미리보기 0.5초 · 상태 조회 · 무장 풀기 -- 그리기 장 사이에도)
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
            if let Some(mut n) = card(c.k, &a, &u, tz, &self.l) {
                if c.k == K::S1 { n.feed.out.push(feed::Req::WsClose); } // 옛 코인 허브 소켓(inp.rs switch 와 같은 까닭)
                c.ch = n;
            }
        }
        self.asset = a;
    }
    /// 흐름 최대(문서 높이 − 창)
    fn y_max(&self, view_h: f64) -> f64 { y_max(&self.l, self.opt_h, view_h) }
    /// 카드로 옮길 때 위 여백(fit1 만 scroll-margin-top = 앱바 · 그 밖은 카드 위 = 창 위)
    fn margin(&self) -> f64 { if self.l.fit() { APP_H } else { 0.0 } }

    /// 한 장: 창 → 자리 · 흐름 → 바탕·카드 면·제목 → 카드(풋프린트 먼저 -- 그 안의 팝업·단추가 누르기를 먼저 가져간다) · 반환 = 풋프린트 장면(하네스 scene())
    pub fn ui(&mut self, ui: &mut egui::Ui, now: f64) -> Option<(crate::fp::Scene, Option<crate::hover::Hover>)> {
        let p0 = crate::clock();
        crate::PROF.with(|p| p.borrow_mut().1 += 1);
        let ctx = ui.ctx().clone();
        // 배치 갈래(Mode::of) 밖(세로 창 · 폭 1200 미만) = Fit 배치를 줄여 다 보이게 · 확대는 이것 하나만 정한다(egui 키보드 확대 끔 -- web.rs)
        let css = ctx.content_rect().size() * ctx.zoom_factor();
        let z = if Mode::of(css.x as f64, css.y as f64).is_some() { 1.0 } else { (css.x / MIN_W as f32).min(css.y / MIN_H as f32).min(1.0) };
        if (z - ctx.zoom_factor()).abs() > 1e-3 { ctx.set_zoom_factor(z); }
        let sr = ctx.content_rect();
        let mut l = L::new(sr.width() as f64, sr.height() as f64);
        if let (false, Some(h)) = (l.fit(), self.mt_h) { l.hs[1] = l.bdy + h + 17.0; } // fit1 밖 Macro 카드 = 그린 본문 높이
        if l.mode == Mode::Narrow { // 1단: ⑤ 위 = ①②④ 판 바닥 · 풋프린트 카드 바닥 = ⑤ 바닥 + 17(지난 장에 그린 높이)
            if let Some(h) = self.mc_h { l.fc[1] = l.mc[1] + h; }
            if let Some(h) = self.fc_h { l.hs[0] = l.fc[1] + h + 17.0 - FP_Y; l.card_h = l.hs[0]; }
        }
        let (wide, side) = self.wide_side(ui, css);
        if wide { l.fpw = Some([sr.width() as f64 - 16.0, sr.height() as f64 - 4.0]); }
        // 4093 서랍(fpSidePlace): 차트 폭은 그대로 · 평소 오른쪽 칸을 차트 위 서랍에 -- 자리 = 1920×1080 실측(서랍 왼쪽 1392 · 머리 46 · 1초 수급 50 · 시장 맥락 창 아래 532)
        //   ponytail: 서랍 왼쪽 = 창 폭 × .725(1920 실측 비) -- 원본은 평소 오른쪽 칸 자리(svg sX)라 다른 폭에서 몇 px 다를 수 있다
        let (sw, sh) = (sr.width() as f64, sr.height() as f64);
        let dl = (sw * 0.725).round();
        if side { let mx = dl + 14.0; (l.mth, l.s1, l.mc, l.fc) = ([sw - 12.0, 3.5], [dl + 15.0, 50.0, sw - dl - 22.0, sh - 594.0], [mx, sh - 532.0, sw - 24.0 - mx], [mx, sh - 396.0, sw - 24.0 - mx]); }
        self.relayout(l);
        self.y = self.y.min(self.y_max(sr.height() as f64).max(l.lock_y));
        crate::help::input(ui); // «?» 설명 팝업(열림·닫힘 누르기는 아래 카드로 안 간다)
        if !wide { self.scroll(ui, sr.height() as f64); }
        if let Some(g) = self.goal { // 부드러운 이동(scrollIntoView smooth 비슷하게 -- 한 장에 남은 거리의 1/4)
            let d = g - self.y;
            if d.abs() < 0.5 { self.y = g; self.goal = None; } else { self.y += d * 0.25; ui.ctx().request_repaint(); }
        }
        let y = self.y;
        let t = tops(&l, self.opt_h);
        let lt = crate::inp::light();
        let p = ui.painter().clone();
        self.chrome(&p, &l, &t, y, sr, wide, lt);
        // 고정 앱바 층(카드 위 · 코인 탭·팝업(앞 층) 아래): 바탕 = 같은 페이지 바탕 → 그 위 세션·코인 이름·경보·전광판·주문 링크 · 왼쪽 레일
        //   1단(레일 없음): 앱바가 안 고정 -- 페이지와 같이 흐른다(바탕 띠·레일 없음 · 그림 = 흐름만큼 위로)
        let narrow = l.mode == Mode::Narrow;
        let bar_dy = if narrow { (LOCK_Y - y) as f32 } else { 0.0 };
        let top = ui.ctx().layer_painter(LayerId::new(Order::Middle, Id::unique("rtui_page_top")));
        if !narrow && !wide {
            let bar = Rect::from_min_size(pos2(l.x as f32, 0.0), vec2(l.w as f32, APP_H as f32));
            if lt { top.rect_filled(bar, 0.0, Color32::from_rgb(0xdf, 0xe4, 0xee)); } else { page_bg(&top.with_clip_rect(bar), sr); }
        }
        if !crate::ord::on() && !wide { self.order_link(ui, &top, pos2(l.row[0] as f32, bar_dy)); } // 맨 위 줄 위 빈 띠(원본 header.top 위 안쪽 10 -- 화면 0~15) · ?orders=1 이면 주문 칸이 차트 위에
        if !narrow && !wide { self.rail(ui, &top, sr, y, &t); }
        let lock_x = self.head_row(ui, &p, &l, y, sr, wide, side);
        let tick = crate::tick::on(); // 틱 보기 = svg 상자 전체(오른쪽 수급·맥락·예측 칸도 덮는다 -- fp_daily.js placeOverlay full · styles.css fp-tick-on)
        let remeasure = !l.fit() && now - self.nat_at >= 1000.0; // 안 보이는 내용 높이 카드도 1초마다 그려 잰다(화면 밖 모양은 버려진다)
        if remeasure { self.nat_at = now; ui.ctx().request_repaint_after(std::time::Duration::from_secs(1)); }
        crate::ovl::set_ext(self.ext(now)); // max pain·HL 청산가 선(옵션·시장 맥락 카드가 받은 자료)
        // 서랍·손잡이 위 누르기·휠은 뒤 차트가 안 받는다(서랍 z 3 · 손잡이 z 5)
        let tab_r = Rect::from_min_size(pos2((if side { dl - 29.0 } else { sw - 29.0 }) as f32, (sh / 2.0 - 56.4).round() as f32), vec2(29.0, 112.8));
        if wide {
            let on_side = |q: Pos2| tab_r.contains(q) || (side && q.x as f64 >= dl);
            let hov = ui.input(|i| i.pointer.hover_pos());
            if hov.is_some_and(on_side) { crate::shield(ui.ctx()); }
            ui.ctx().input_mut(|i| i.events.retain(|e| match e { Event::PointerButton { pos, .. } => !on_side(*pos), Event::MouseWheel { .. } => !hov.is_some_and(on_side), _ => true }));
        }
        // 12-03 시안 B(펜 메모 «차트 정중앙»): 2단 평소에도 오른쪽 칸 = 카드 오른쪽 끝 손잡이로 여는 서랍(전체화면 서랍과 같은 꼴 · 열림 기억 fpSide 공유)
        let drawer = (!wide && !narrow).then(|| self.drawer_rects(&l, y, side_normal(self)));
        if let Some((tab, panel)) = drawer {
            let on = |q: Pos2| tab.contains(q) || panel.is_some_and(|r| r.contains(q));
            let hov = ui.input(|i| i.pointer.hover_pos());
            if hov.is_some_and(on) { crate::shield(ui.ctx()); }
            ui.ctx().input_mut(|i| i.events.retain(|e| match e { Event::PointerButton { pos, .. } => !on(*pos), Event::MouseWheel { .. } => !hov.is_some_and(on), _ => true }));
        }
        let pt = crate::clock(); crate::prof_add(11, pt - p0);
        let pkey = { use std::hash::{Hash, Hasher}; let mut h = std::collections::hash_map::DefaultHasher::new();
            for v in [y, sr.width() as f64, sr.height() as f64, self.opt_h] { v.to_bits().hash(&mut h); }
            (lt, wide, side, tick, narrow, &self.asset).hash(&mut h); h.finish() };
        let cut = if wide && side { dl as f32 } else { drawer.and_then(|d| d.1).map_or(sr.max.x, |r| r.min.x) };
        let fx = Fx { l, t, y, sr, wide, narrow, tick, remeasure, bar_dy, now, cut };
        let mut drawn: Vec<(&'static str, [f64; 4])> = vec![];
        let (sc, want, pt) = self.cards(ui, &fx, &p, &top, pkey, pt, &mut drawn);
        if wide { self.side_ui(ui, now, &l, tab_r, side, dl, lt); }
        if let Some((tab, panel)) = drawer { self.drawer_ui(ui, now, &l, y, tab, panel, lt, &mut drawn); }
        crate::set_cur(slot::ALL);
        page_boxes(&mut drawn, &l, &t, y, sr, wide, narrow, lock_x);
        self.drawn = drawn;
        crate::prof_add(12, crate::clock() - pt);
        crate::help::paint(ui.ctx());
        if let Some(a) = want.filter(|a| crate::inp::with(|s| s.active != *a && s.pins.iter().any(|p| p == a))) {
            if crate::inp::with(|s| s.pick(&a)) { crate::inp::switch(&mut self.cards[0].ch, &a); }
        }
        self.follow_asset();
        let a = self.asset.clone();
        crate::ord::with(|s| s.switch(&a, now)); // 1861 setActiveSnapshotAsset → manualWaitPoll(같은 코인이면 아무것도 안 함)
        sc
    }
    /// 전체화면(4069 fpWideSet · FPW_MQ = 2단 배치에서만)·서랍(fpSide) 켬 → (전체화면, 서랍): 풋프린트 카드가 창을 덮고(차트 = 화면 8,0 · 창 − 16 × 창 − 4) 오른쪽 칸·다른 카드·앱바·레일은 안 그린다 · 페이지 휠 없음
    ///   Esc = 나가기(4082 -- 관리 팝업·선 초안·선 확인·지표 팝업·코인 고르기·펼친 목록이 열려 있으면 그것만 닫힌다: 그 처리기들보다 먼저 본다)
    fn wide_side(&mut self, ui: &egui::Ui, css: egui::Vec2) -> (bool, bool) {
        let can_wide = matches!(Mode::of(css.x as f64, css.y as f64), Some(Mode::Fit | Mode::Wide));
        let mut wide = can_wide && *self.wide.get_or_insert_with(|| crate::inp::with(|s| s.fp_wide));
        if wide && ui.input(|i| i.key_pressed(egui::Key::Escape))
            && !crate::ord::with(|s| s.pop.is_some() || s.draft.is_some() || s.edit.as_ref().is_some_and(|e| e.cfm)).unwrap_or(false)
            && !crate::inp::with(|s| s.pop || s.ind || s.nc_open) && !crate::tabs::pop_open() {
            if self.side == Some(true) { self.set_side(false); } else { self.set_wide(false); wide = false; } } // 4085 열린 서랍부터
        let side = wide && *self.side.get_or_insert_with(|| crate::inp::with(|s| s.fp_side));
        (wide, side)
    }
    /// 배치가 바뀌었으면 카드 크기·높이 재기·다른 모듈의 배치 값을 새로
    fn relayout(&mut self, l: L) {
        if !((l.w - self.l.w).abs() > 0.1 || (l.card_h - self.l.card_h).abs() > 0.1 || l.x != self.l.x || l.mode != self.l.mode || l.hs != self.l.hs || l.chart != self.l.chart || l.fpw != self.l.fpw || l.s1 != self.l.s1 || l.mc != self.l.mc || l.fc != self.l.fc || l.mth != self.l.mth) { return; }
        if l.mode != self.l.mode && self.lock { self.y = l.lock_y; self.goal = None; }
        if l.mode != self.l.mode || l.mt_one != self.l.mt_one { (self.mt_h, self.mc_h, self.fc_h) = (None, None, None); } // 다른 갈래에서 잰 높이
        self.l = l;
        for c in &mut self.cards { size(c.k, &mut c.ch, &l); c.ch.feed.dirty = true; }
        self.opt_at = f64::NEG_INFINITY; // Option 높이 다시 재기
        head_top(&l);
        crate::news::set_natural(!l.fit());
        crate::fc::set_wide(l.mode == Mode::Narrow);
        crate::ordui::set_one(l.mode == Mode::Narrow);
    }
    /// 바탕 · 카드 면 · 카드 제목(전체화면 = 카드 = 창 전체 · 제목 없음)
    #[allow(clippy::too_many_arguments)]
    fn chrome(&self, p: &Painter, l: &L, t: &[f64; 5], y: f64, sr: Rect, wide: bool, lt: bool) {
        let off = |x: f64, yy: f64| pos2(x as f32, (yy - y) as f32);
        if lt { p.rect_filled(sr, 0.0, Color32::from_rgb(0xdf, 0xe4, 0xee)); } else { page_bg(p, sr); }
        if wide { p.rect_filled(sr, 0.0, crate::draw::rgba(crate::fp::Col::ChartBg, 1.0)); return; } // 카드 = 창 전체(테·둥근 모서리·그림자 없음 · 바탕 --chart-bg)
        // 12-06 펜 메모 «실제 카드처럼 테두리를 두는 걸 제거»(2단 -- fit1 · 높이 < 900): 카드 면·테·그림자 없이 판 하나 -- 구역 사이는 가는 선 하나(카드 사이 틈 가운데) · 1단은 원본 카드 그대로
        if l.mode != Mode::Narrow {
            for top in &t[1..] { p.line_segment([off(l.x, top - GAP / 2.0), off(l.x + l.w, top - GAP / 2.0)], Stroke::new(1.0, crate::draw::rgba(crate::fp::Col::Line, 1.0))); }
        } else {
            for (k, top) in t.iter().enumerate() {
                let r = Rect::from_min_size(off(l.x, *top), vec2(l.w as f32, (if k == 3 { self.opt_h } else { l.hs[k] }) as f32));
                if lt { p.rect(r, 18.0, Color32::from_rgba_unmultiplied(255, 255, 255, 107), Stroke::new(1.0, crate::draw::rgba(crate::fp::Col::Line, 1.0)), egui::StrokeKind::Inside); } else { panel_dark(p, r); }
            }
        }
        // 12-07 펜 메모 «5개 카드에서 제목 모두 제거» · 같은 날 둘째 «남은 덧말도 제거»: Macro·News 머리 덧말(«…신호 아님») 글도 뺐다 -- 어느 카드인지는 왼쪽 레일이 말한다
    }
    /// 머리 줄 = 원본 flex: 제목(.card-title 500 17px · 자간 −.005em · 오른쪽 14) → 사이 18 → 보기·봉 단추 줄 → 사이 18 → 잠금 · 전체화면(+58) -- 글 폭이 정한다(상수였을 때 리눅스 힌팅 폭에 맞춰 3px 어긋남)
    ///   코인 탭 줄 자리도 여기서(inp) · 반환 = 잠금 단추 왼쪽
    #[allow(clippy::too_many_arguments)]
    fn head_row(&mut self, ui: &egui::Ui, p: &Painter, l: &L, y: f64, sr: Rect, wide: bool, side: bool) -> f64 {
        let off = |x: f64, yy: f64| pos2(x as f32, (yy - y) as f32);
        let narrow = l.mode == Mode::Narrow;
        crate::brk::set_btn(!narrow);
        let tabs_x = l.x + TITLE_X - X - 8.0; // 12-07 제목 뺌 = 보기 단추 줄이 제목 자리(단추 안쪽 여백 8 만큼 앞으로 -- 글이 덧말과 같은 줄에 선다)
        let lock_x = if wide { // 전체화면 머리 = 화면 왼쪽 위 떠 있는 도구 줄(.ops-health-head top 6 · left 18 · 안쪽 6 · 높이 34 · 바닥 실선): 보기·봉 단추 줄 → 사이 16 → 잠금 · 전체화면(+44 · 납작 36×34)
            // 시안 B(11-20): 맨 앞 코인 이름(#fpCoinBtn 24 · 폭 41 + 글 · 오른쪽 4 + 사이 8) → «보기 ▾»·«봉 ▾»(tabs.rs) → 사이 8 + 잠금 왼쪽 8 · 머리 오른쪽 끝 = 전체화면 단추 + 22(실측 433.2)
            let sym = crate::inp::with(|s| { s.coin_at = Some([24.0, 6.0]); s.active.to_uppercase() });
            let cw = 41.0 + p.layout_no_wrap(sym.clone(), crate::draw::mono(15.0, 800), egui::Color32::WHITE).size().x as f64 + 2.1 * sym.chars().count() as f64;
            let dx = 24.0 + cw + 12.0;
            crate::tabs::set_wide(true);
            crate::ovl::set_wide(true);
            crate::tabs::place((dx - 8.0) as f32, 6.0); // 차트 상자 왼쪽 위 = (8, 0)
            let lx = dx + crate::tabs::row_w().max(0.0) + 16.0;
            p.rect_filled(Rect::from_min_size(pos2(18.0, 40.0), vec2((lx + BAR_W + 22.0 - 18.0) as f32, 1.0)), 0.0, crate::draw::rgba(crate::fp::Col::Line, 1.0));
            self.lock_btns(ui, p, pos2(lx as f32, 6.0), Some(pos2(lx as f32 + 44.0, 6.0)), true);
            lx
        } else {
            crate::inp::with(|s| s.coin_at = None);
            crate::tabs::set_wide(false);
            crate::ovl::set_wide(false);
            crate::tabs::place((tabs_x - l.chart[0]) as f32, (TABS[1] + l.dy - l.chart[1]) as f32);
            let lx = match crate::tabs::row_w() { w if w > 0.0 => tabs_x + w + 18.0, _ => LOCK[0] + l.x - X };
            if narrow {
                crate::head::set_min_x(0.0);
                self.lock_btns(ui, p, off(lx, LOCK[1] + l.dy), None, false);
                lx
            } else {
                // 12-09 펜 메모 «박스 안 단추들을 줄여 아래 박스로 옮기고 주변 크기·컨셉에 맞게»: 잠금·전체화면·구간 분석·청산맵 = 주문 줄(LONG·SHORT·MANAGE) 왼쪽 같은 높이 ·
                //   그 줄과 같은 꼴 = 전체화면 도구 줄의 납작 단추(36×34 · 바탕 없음 · 바닥 실선) -- 머리 포지션 덩이는 보기·봉 줄 바로 오른쪽부터 놓일 수 있다
                let (bx, by) = (lx - 152.0, bar_y(l)); // 12-11 단추 다섯 -- 포지션이 있으면 가운데 LONG·SHORT·MANAGE 줄이 왼쪽으로 길어져 넷째 단추와 겹쳤다 → 왼쪽으로
                crate::head::set_min_x(lx + 12.0);
                p.rect_filled(Rect::from_min_size(off(bx - 8.0, by + 34.0), vec2(BAR_W as f32 + 12.0, 1.0)), 0.0, crate::draw::rgba(crate::fp::Col::Line, 1.0));
                self.lock_btns(ui, p, off(bx, by), Some(off(bx + 44.0, by)), true);
                bx
            }
        };
        let row_y = if narrow { l.row[1] - l.chart[1] } else { l.row[1] - LOCK_Y - l.chart[1] + y };
        // 코인 탭 줄 = 앱바(화면 16 고정 · 1단은 흐름) · 지표 단추 = 카드 -- 전체화면: 앱바는 카드에 덮인다(코인 탭 줄은 화면 밖으로) · 지표 단추 = 화면 오른쪽 끝 − 36 · 위 6(실측 #fpLineSwitch)
        crate::inp::with(|s| { s.at = Some(if wide { [l.row[0] - 8.0, -10_000.0, sr.width() as f64 - 44.0, if side { -10_000.0 } else { 6.0 }] } else { [l.row[0] - l.chart[0], row_y, l.ind[0] - l.chart[0], l.ind[1] - l.chart[1]] }); s.mid = narrow.then(|| l.x + l.w / 2.0 - l.chart[0]); });
        lock_x
    }
    /// 카드들(차례대로 · 느린 카드는 지난 그림 다시 쓰기 -- Shot) → (풋프린트 장면, 전광판 칸이 고른 코인, 재기 시각)
    #[allow(clippy::too_many_arguments)]
    fn cards(&mut self, ui: &mut egui::Ui, fx: &Fx, p: &Painter, top: &Painter, pkey: u64, mut pt: f64, drawn: &mut Vec<(&'static str, [f64; 4])>) -> (Option<(crate::fp::Scene, Option<crate::hover::Hover>)>, Option<String>, f64) {
        let (l, t, y, sr, wide, narrow, tick, remeasure, bar_dy, now) = (fx.l, fx.t, fx.y, fx.sr, fx.wide, fx.narrow, fx.tick, fx.remeasure, fx.bar_dy, fx.now);
        let off = |x: f64, yy: f64| fx.off(x, yy);
        let vis = |top: f64, h: f64| fx.vis(top, h);
        let mut sc = None;
        let mut want: Option<String> = None; // 전광판 칸이 고른 코인
        let (opt_top, acc_top) = (t[3], t[4]);
        if self.cache.len() != self.cards.len() { self.cache = self.cards.iter().map(|_| None).collect(); }
        let hov = ui.input(|i| i.pointer.hover_pos());
        let base_layer = ui.painter().layer_id();
        // 12-14 펜 메모: 머리 줄 오른쪽 끝 = 수급 묶음(mc::strip) · Macro 요약은 그 왼쪽으로
        let flow = if narrow || wide { None } else { let a = &self.asset; self.cards.iter().find(|c| c.k == K::Mc).and_then(|c| crate::mc::strip(c.ch.feed.mc.as_ref(), a, &|s, z, w| crate::draw::measure(p, s, z, w))) };
        let shift = flow.as_ref().map_or(0.0, |f| f.1 + 28.0);
        let plen = |ui: &egui::Ui| ui.ctx().graphics_mut(|g| g.entry(base_layer).next_idx());
        for i in 0..self.cards.len() {
            let t1 = crate::clock(); crate::prof_add(if i == 0 { 11 } else { i - 1 }, t1 - pt); pt = t1; // 앞 카드 몫(첫 바퀴 = 앞)
            let k = self.cards[i].k;
            if wide && k != K::Main { continue; } // 전체화면 = 풋프린트 카드만(1초 수급·시장 맥락 = FPW 가 안 그림 · #mcBody 숨김)
            if !narrow && matches!(k, K::S1 | K::Mc | K::Fc) { continue; } // 12-03 시안 B: 2단 평소 = 서랍(drawer_ui)이 그린다
            let per = shot_ms(k);
            let ver = (k == K::Mt).then(|| self.cards[i].ch.feed.mt.as_ref().map_or(0, |m| m.ver));
            if per > 0.0 {
                if let Some(c) = self.cache[i].as_ref().filter(|c| c.key == pkey && c.ver == ver && now - c.at < per && !hov.is_some_and(|q| c.area.expand(6.0).contains(q))) {
                    ui.ctx().graphics_mut(|g| { let pl = g.entry(c.layer); for s in &c.shapes { pl.add(s.clip_rect, s.shape.clone()); } });
                    drawn.extend(c.drawn.iter().copied());
                    continue;
                }
            }
            let (s0, d0) = (if per > 0.0 { plen(ui) } else { egui::layers::ShapeIdx(0) }, drawn.len());
            crate::set_cur(k.slot());
            let ch = &mut self.cards[i].ch;
            match k {
                K::Main => {
                    ch.origin = if wide { pos2(8.0, 0.0) } else { off(l.chart[0], l.chart[1]) };
                    if wide || vis(t[0], l.hs[0]) {
                        crate::ordui::input(ui, now); // ?orders=1 주문 층(ordui.rs) -- 그 단추 위 누르기는 차트가 안 받는다
                        // «지표 방향» 판 접기 단추(지난 장 자리 · 7750 flip -- 누르기는 차트로 안 간다)
                        if let Some(b) = crate::dirb::fold_btn() {
                            let r = Rect::from_min_size(ch.origin + vec2(b[0] as f32, b[1] as f32), vec2(b[2] as f32, b[3] as f32));
                            if press(ui, r).is_some() { crate::dirb::fold_flip(); ch.feed.dirty = true; }
                            if ui.input(|i| i.pointer.hover_pos()).is_some_and(|q| r.contains(q)) { crate::shield(ui.ctx()); ui.ctx().input_mut(|i| i.events.retain(|e| !matches!(e, Event::PointerButton { .. }))); }
                        }
                        crate::dirb::fold_clear();
                        sc = ch.ui(ui, now);
                        crate::ordui::paint(ui, ch.origin, ch.geo, l.fpw.map_or(l.chart[2], |f| f[0]) as f32, Rect::from_min_max(pos2(0.0, if narrow || wide { 0.0 } else { APP_H as f32 }), pos2(fx.cut, sr.max.y)), now);
                    }
                    let cb = l.fpw.map_or(l.chart, |f| [8.0, y, f[0], f[1]]); // 전체화면 = 화면 8,0(페이지 px = 흐름 더함)
                    drawn.push(("chart", cb));
                    if let Some(g) = ch.geo { drawn.push(("plot", [cb[0], cb[1], g.side_x, cb[3]])); }
                }
                K::Head => { ch.origin = off(0.0, l.dy); crate::head::ui_at(ch, ui, now, (top, pos2(0.0, bar_dy)), (p, ch.origin)); }
                K::Ticker if narrow => {} // 1단: 전광판 없음(.pnl-tk 는 넓은 화면 앱바만)
                K::Ticker => { // 앱바 층 · 자리 = 세션 칸 ~ 코인 이름 틈 가운데(renderPnlTicker) -- 세션 전이면 잰 자리
                    let m = |s: &str, z: f64, wt: u16, mono: bool| if mono { p.layout_no_wrap(s.to_owned(), crate::draw::mono(z as f32, wt), Color32::WHITE).size().x as f64 } else { crate::draw::measure(p, s, z, wt) };
                    let (tx, tw) = crate::head::ticker_x(&ch.feed.asset, &m).unwrap_or((TICKER[0], TICKER[2]));
                    (ch.origin, ch.cfg.w_all) = (pos2(tx as f32, (TICKER[1] - LOCK_Y) as f32), tw);
                    ui.scope_builder(UiBuilder::new().layer_id(top.layer_id()), |ui| ch.ui_acct(ui, now));
                    drawn.push(("ticker", [tx, TICKER[1], tw, crate::acct::H]));
                    // 칸 누르기 = 그 코인 탭 누르기(3936 · 탭 줄에 있는 코인만 -- 고정 + 지금)
                    let cs = crate::acct::chips(ch.feed.acct.as_ref(), &ch.feed.prices);
                    let q = ui.input(|i| i.pointer.hover_pos()).filter(|q| q.y >= ch.origin.y && q.y < ch.origin.y + crate::acct::H as f32);
                    if let Some(i) = q.and_then(|q| crate::acct::at(cs.len(), tx, tw, q.x as f64)) {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        if ui.input(|i| i.pointer.primary_clicked()) { want = Some(cs[i].a.clone()); }
                    }
                }
                K::Mth if narrow => {} // 1단: 머리 Macro 요약 없음(#fpRates 는 2단만 · mcPlace)
                K::Mth => { // 누르기 = Macro Trend 카드로(3541 data-mt-go · scrollIntoView -- 잠금은 그대로)
                    ch.origin = off(0.0, l.mth[1]);
                    if let Some((v, fw, fh)) = flow.as_ref().filter(|_| vis(l.mth[1], 40.0)) {
                        let all = [0.0, 0.0, *fw, *fh];
                        crate::draw::paint(p, v, off(l.mth[0] - fw, l.mth[1]), all, all, 1.0);
                        p.line_segment([off(l.mth[0] - fw - 14.0, l.mth[1] + 4.0), off(l.mth[0] - fw - 14.0, l.mth[1] + 34.0)], Stroke::new(1.0, crate::draw::rgba(crate::fp::Col::SoftLine, 1.0)));
                    }
                    ch.cfg.w_all = l.mth[0] - shift;
                    if vis(l.mth[1], 40.0) { if let Some((w, h)) = ch.ui_mt(ui, now) {
                        let mx = l.mth[0] - shift;
                        drawn.push(("mth", [mx - w, l.mth[1], w, h]));
                        if press(ui, Rect::from_min_size(off(mx - w, l.mth[1]), vec2(w as f32, h as f32))).is_some() { self.goal = Some((t[1] - if l.fit() { APP_H } else { 0.0 }).clamp(0.0, y_max(&l, self.opt_h, sr.height() as f64))); }
                    } }
                }
                K::S1 => { ch.origin = off(l.s1[0], l.s1[1]); if vis(l.s1[1], l.s1[3]) && !tick { ch.ui_s1(ui); } drawn.push(("s1", l.s1)); }
                K::Mc if narrow => { ch.origin = off(l.mc[0], l.mc[1]); if vis(l.mc[1], MC_WIDE_H) || remeasure { crate::help::origin(ch.origin); self.mc_h = Some(ch.ui_mc_wide(ui, now)); } drawn.push(("mc", [l.mc[0], l.mc[1], l.mc[2], self.mc_h.unwrap_or(MC_WIDE_H)])); }
                K::Mc => { ch.origin = off(l.mc[0], l.mc[1]); if vis(l.mc[1], crate::mc::H) && !tick { ch.ui_mc(ui); } drawn.push(("mc", [l.mc[0], l.mc[1], l.mc[2], crate::mc::H])); }
                K::Fc => { ch.origin = off(l.fc[0], l.fc[1]); // 1단 ⑤ = svg 상자 밖(틱 보기가 안 덮는다) · 처음엔 안 보여도 한 번 그려 높이(풋프린트 카드 바닥)
                    if (vis(l.fc[1], 400.0) && (!tick || narrow)) || (narrow && remeasure) { crate::help::origin(ch.origin); let h = ch.ui_dirs(ui, now); drawn.push(("fc", [l.fc[0], l.fc[1], l.fc[2], h])); if narrow { self.fc_h = Some(h); } }
                    else if let (true, Some(h)) = (narrow, self.fc_h) { drawn.push(("fc", [l.fc[0], l.fc[1], l.fc[2], h])); } }
                K::Mt => { ch.origin = off(l.chart[0], t[1] + l.bdy);
                    if vis(t[1], l.hs[1]) { crate::help::origin(ch.origin); ch.ui_mt(ui, now); if !l.fit() { self.mt_h = ch.feed.mt.as_ref().map(|m| m.h).filter(|h| *h > 0.0).or(self.mt_h); } }
                    else if remeasure { self.mt_h = ch.mt_natural(ui, now).or(self.mt_h); } // 화면 밖 = 높이만(누르기가 화면 밖 줄로 가지 않게)
                           drawn.push(("mtBody", [l.chart[0], t[1] + l.bdy, ch.cfg.w_all, l.hs[1] - l.bdy - 17.0])); }
                K::News => { ch.origin = off(l.chart[0], t[2] + l.bdy); if vis(t[2], l.hs[2]) { crate::help::origin(ch.origin); crate::news::ui(ch, ui, now); } drawn.push(("newsBody", [l.chart[0], t[2] + l.bdy, ch.cfg.w_all, ch.cfg.h_all])); }
                K::Opt => { // 안 보여도 1초마다 그려 높이를 잰다(화면 밖 모양은 테셀레이션에서 버려진다) -- 높이가 Account 자리
                    ch.origin = off(l.x, opt_top);
                    if vis(opt_top, self.opt_h) || now - self.opt_at >= 1000.0 { self.opt_at = now; crate::help::origin(ch.origin); self.opt_h = ch.ui_opt(ui, now).max(if l.fit() { l.card_h } else { 0.0 }); ui.ctx().request_repaint_after(std::time::Duration::from_secs(1)); }
                    drawn.push(("optCard", [l.x, opt_top, l.w, self.opt_h]));
                }
                K::Acc => { ch.origin = off(l.x, acc_top + l.bdy); if vis(acc_top, l.hs[4]) { crate::acc::ui(ch, ui, now); }
                    // 머리 순자산 줄·요약·읽기·강제 조회(acc::head_ui · 화면 밖이어도 자리는 낸다 -- 대조용) -- 왼쪽 = 제목 + 오른쪽 14 + 사이 12 · 오른쪽 끝 = 카드 − 35 · 가운데 = 머리(55 · fit1 밖 72) 실측
                    if let Some(bx) = crate::acc::head_ui(ui, p, off(l.x, acc_top), TITLE_X - X, l.w - 35.0, if l.fit() { 44.0 } else { 52.5 }, &ch.feed.asset, now) {
                        for (n, r) in ["acctBal", "acctSum", "acctRo", "acctRef"].into_iter().zip(bx) { drawn.push((n, [l.x + r[0], acc_top + r[1], r[2], r[3]])); }
                    }
                    drawn.push(("accBody", [l.x, acc_top + l.bdy, l.w, l.hs[4] - l.bdy])); }
            }
            // 화면 밖 Macro 가 높이도 안 잰 장은 담지 않는다 -- 담으면 자료 판이 바뀔 때까지 재기 장(remeasure)이 안 와 mt_h 가 비어 있다
            let mt_idle = k == K::Mt && !vis(t[1], l.hs[1]) && !remeasure;
            if per > 0.0 && !mt_idle { // 이번 장 그림을 담아 둔다(바닥 층 · s0 부터)
                let shapes: Vec<egui::epaint::ClippedShape> = ui.ctx().graphics_mut(|g| g.entry(base_layer).all_entries().skip(s0.0).cloned().collect());
                let area = shapes.iter().fold(Rect::NOTHING, |a, s| a.union(s.shape.visual_bounding_rect().intersect(s.clip_rect)));
                self.cache[i] = Some(Shot { at: now, key: pkey, ver, layer: base_layer, shapes, drawn: drawn[d0..].to_vec(), area });
            }
        }
        { let t1 = crate::clock(); crate::prof_add(self.cards.len() - 1, t1 - pt); pt = t1; }
        (sc, want, pt)
    }

    /// 휠: 차트 그림 칸(오른쪽 칸 빼고) = 차트 줌 · 기사 목록 = 목록 · 그 밖 = 페이지(쓴 휠은 지운다 -- 카드가 또 안 쓰게)
    fn scroll(&mut self, ui: &egui::Ui, view_h: f64) {
        let y = self.y;
        let at = |q: Pos2, r: [f64; 4]| { let (x, yy) = (q.x as f64, q.y as f64 + y); x >= r[0] && x < r[0] + r[2] && yy >= r[1] && yy < r[1] + r[3] };
        let side = if crate::tick::on() { self.l.chart[2] } else { self.cards[0].ch.geo.map_or(self.l.chart[2], |g| g.side_x) }; // 틱 보기 = 상자 전체(칸·호가 띠 휠 확대 -- tick.rs)
        let news = crate::news::list_rect().map(|r| [self.l.chart[0] + r[0], tops(&self.l, self.opt_h)[2] + self.l.bdy + r[1], r[2], r[3]]);
        let acc = crate::acc::list_rect().map(|r| [self.l.x + r[0], tops(&self.l, self.opt_h)[4] + self.l.bdy + r[1], r[2], r[3]]); // 12-03 고른 날 거래 목록(acc.rs)
        let Some(q) = ui.input(|i| i.pointer.hover_pos()) else { return };
        if at(q, [self.l.chart[0], self.l.chart[1], side, self.l.chart[3]]) || news.is_some_and(|r| at(q, r)) || acc.is_some_and(|r| at(q, r)) || self.lock { return; } // 카드 고정 = 페이지 휠 막음(html.fp-lock overflow hidden)
        let d: f64 = ui.input(|i| i.events.iter().filter_map(|e| match e {
            Event::MouseWheel { unit, delta, modifiers, .. } if !modifiers.ctrl => Some(-delta.y as f64 * match unit { MouseWheelUnit::Line => 40.0, MouseWheelUnit::Page => view_h, _ => 1.0 }),
            _ => None }).sum());
        if d == 0.0 { return; }
        self.goal = None;
        self.y = (self.y + d).clamp(0.0, self.y_max(view_h));
        ui.ctx().input_mut(|i| i.events.retain(|e| !matches!(e, Event::MouseWheel { .. })));
        ui.ctx().request_repaint();
    }

    /// 왼쪽 카드 레일(.card-rail · 창에 고정): 지금 카드(위가 창 높이 35% 위인 마지막 카드 -- cardRailSync) = 글 밝게 + 왼쪽 주황 막대 · 누르면 고정 풀고 그 카드 위를 앱바 아래로(railGo)
    fn rail(&mut self, ui: &egui::Ui, p: &Painter, sr: Rect, y: f64, t: &[f64; 5]) {
        use crate::fp::Col;
        let lt = crate::inp::light();
        let rr = Rect::from_min_size(pos2(0.0, 0.0), vec2(RAIL_W as f32, sr.height()));
        if lt { p.rect_filled(rr, 0.0, Color32::from_rgb(0xdf, 0xe4, 0xee)); } else { page_bg(&p.with_clip_rect(rr), sr); }
        p.rect_filled(Rect::from_min_size(pos2(RAIL_W as f32 - 1.0, 0.0), vec2(1.0, sr.height())), 0.0, crate::draw::rgba(Col::Line, 1.0));
        let cur = RAIL.iter().rposition(|&(_, k)| t[k] - y < sr.height() as f64 * 0.35).unwrap_or(0);
        let hp = ui.input(|i| i.pointer.hover_pos());
        for (n, &(name, k)) in RAIL.iter().enumerate() {
            let b = Rect::from_min_size(pos2(6.5, 18.0 + 63.0 * n as f32), vec2(58.0, 57.0));
            let hov = hp.is_some_and(|q| b.contains(q));
            if hov { p.rect_filled(b, 10.0, if lt { Color32::from_rgba_unmultiplied(255, 255, 255, 140) } else { Color32::from_rgba_unmultiplied(35, 41, 50, 209) }); ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand); } // :hover 바탕 = --panel
            let c = crate::draw::rgba(if hov || n == cur { Col::Text } else { Col::Muted }, 1.0);
            if n == cur { p.rect_filled(Rect::from_min_size(pos2(-0.5, b.top() + 10.0), vec2(3.0, 37.0)), 1.5, crate::draw::rgba(Col::Amber, 1.0)); }
            rail_icon(p, n, pos2(24.5, b.top() + 10.0), c);
            p.text(pos2(35.5, b.top() + 37.0), egui::Align2::CENTER_TOP, name, crate::draw::fid(11.0, 600), c);
            if hov && ui.input(|i| i.pointer.primary_clicked()) { self.lock = false; self.goal = Some((t[k] - self.margin()).clamp(0.0, self.y_max(sr.height() as f64))); }
        }
    }
    /// 카드 머리 잠금·전체화면(.fp-lock-btn 40 동그라미): 잠금 켬 = accent 그라디언트 + 그림자 + 잉크 자물쇠(닫힘) · 끔 = 옅은 바탕 + muted(열림) -- 누르면 바꾸고 켤 때 풋프린트 카드로(fpLockSet)
    ///   전체화면 단추 = 누르면 fpWideSet(켬 = 안쪽 모서리 아이콘 wd-off) · flat = 전체화면 도구 줄 꼴(36×34 · 바탕·테 없음 · 눌림·hover = 글 밝게 · 잠금 왼쪽 −5 세로 선 16)
    fn lock_btns(&mut self, ui: &egui::Ui, p: &Painter, lock: Pos2, wide: Option<Pos2>, flat: bool) {
        use crate::fp::Col;
        let hp = ui.input(|i| i.pointer.hover_pos());
        let wide_on = self.wide == Some(true);
        let rng = wide.map(|w| w + vec2(if flat { 44.0 } else { 50.0 }, 0.0)); // 12-05 구간 분석 단추(rng.rs) = 전체화면 단추 오른쪽
        let lq = wide.map(|w| w + vec2(if flat { 88.0 } else { 100.0 }, 0.0)); // 12-05 청산맵 켜기·끄기 단추(liqcol::shown) = 구간 분석 오른쪽
        let st = wide.map(|w| w + vec2(if flat { 132.0 } else { 150.0 }, 0.0)); // 12-11 층 계단 켜기·끄기 단추(brk::on) = 청산맵 오른쪽
        for (n, o) in [Some(lock), wide, rng, lq, st].into_iter().enumerate() {
            let Some(o) = o else { continue };
            let r = Rect::from_min_size(o, if flat { vec2(36.0, 34.0) } else { vec2(40.0, 40.0) });
            let (on, hov) = ((n == 0 && self.lock) || (n == 2 && crate::rng::on()), hp.is_some_and(|q| r.contains(q)));
            if flat {
                if n == 0 { p.rect_filled(Rect::from_min_size(pos2(r.left() - 5.0, r.top() + 9.0), vec2(1.0, 16.0)), 0.0, crate::draw::rgba(Col::Line, 1.0)); }
            } else {
                if on && n == 2 {
                    p.circle_filled(r.center(), 20.0, crate::draw::rgba(Col::Amber, 0.18));
                    p.circle_stroke(r.center(), 19.5, Stroke::new(1.0, crate::draw::rgba(Col::Amber, 0.8)));
                } else if on {
                    p.add(egui::epaint::Shadow { offset: [0, 4], blur: 14, spread: 0, color: crate::draw::rgba(Col::Accent, 0.18) }.as_shape(r, 20.0));
                    p.circle_filled(r.center(), 20.0, crate::draw::rgba(Col::Accent, 0.215)); // 135° accent 30% → 13% 의 가운데 값
                } else { p.circle_filled(r.center(), 20.0, crate::draw::rgba(Col::White, if hov { 0.07 } else { 0.035 })); }
                p.circle_stroke(r.center(), 19.5, Stroke::new(1.0, crate::draw::rgba(Col::Neutral, 0.11)));
                if on { p.line_segment([pos2(r.left() + 9.0, r.top() + 1.5), pos2(r.right() - 9.0, r.top() + 1.5)], Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 14))); }
            }
            let pressed = match n { 0 => self.lock, 1 => wide_on, 2 => crate::rng::on(), _ => false };
            let shown = if n == 4 { crate::brk::on() } else { crate::liqcol::shown() }; // 청산맵·층 계단 = 꺼짐이면 흐리게 + 빗금
            let c = if n >= 3 { crate::draw::rgba(if hov { Col::Text } else { Col::Muted }, if shown { 1.0 } else { 0.55 }) } else { crate::draw::rgba(if n == 2 && pressed { Col::Amber } else if flat { if hov || pressed { Col::Text } else { Col::Muted } } else if on { Col::Ink } else if hov { Col::Text } else { Col::Muted }, 1.0) };
            let ic = r.center() - vec2(8.0, 8.0); // 아이콘 16×16(viewBox 16) 가운데
            let q = |x: f32, yy: f32| pos2(ic.x + x, ic.y + yy);
            let sk = Stroke::new(1.6, c);
            if n == 0 {
                p.rect_filled(Rect::from_min_max(q(3.0, 7.2), q(13.0, 14.0)), 1.6, c);
                let arc: Vec<Pos2> = (0..=16).map(|k| { let a = std::f32::consts::PI * (1.0 + k as f32 / 16.0 * if self.lock { 1.0 } else { 0.8 }); q(8.0 + 2.8 * a.cos(), 5.1 + 2.8 * a.sin()) }).collect();
                let mut pts = vec![q(5.2, 7.2)]; pts.extend(arc); if self.lock { pts.push(q(10.8, 7.2)); }
                p.add(Shape::line(pts, sk));
            } else if n == 2 { // 점선 네모 + 막대 셋(구간 프로파일)
                let mut k: f32 = 0.0; while k < 14.0 { for (a, b) in [((1.0 + k, 1.0), (1.0 + (k + 2.0).min(14.0), 1.0)), ((1.0 + k, 15.0), (1.0 + (k + 2.0).min(14.0), 15.0)), ((1.0, 1.0 + k), (1.0, 1.0 + (k + 2.0).min(14.0))), ((15.0, 1.0 + k), (15.0, 1.0 + (k + 2.0).min(14.0)))] { p.line_segment([q(a.0, a.1), q(b.0, b.1)], Stroke::new(1.3, c)); } k += 3.5; }
                for (x0, h) in [(4.0, 4.0), (7.5, 8.0), (11.0, 5.5)] { p.rect_filled(Rect::from_min_max(q(x0, 12.5 - h), q(x0 + 2.2, 12.5)), 0.0, c); }
            } else if n == 3 { // 가로 막대 넷(가격별 청산 물량) + 꺼짐 = 빗금
                for (y, w) in [(2.5, 9.0), (6.2, 13.0), (9.8, 6.0), (13.5, 10.5)] { p.rect_filled(Rect::from_min_max(q(1.5, y - 1.2), q(1.5 + w, y + 1.2)), 0.6, c); }
                if !shown { p.line_segment([q(0.5, 15.5), q(15.5, 0.5)], Stroke::new(1.8, c)); }
            } else if n == 4 { // 내려가는 계단 + 꺼짐 = 빗금(반대 방향 -- 계단 선과 안 겹치게)
                p.add(Shape::line([(0.5, 2.5), (5.5, 2.5), (5.5, 7.8), (10.5, 7.8), (10.5, 13.2), (15.5, 13.2)].map(|(a, b)| q(a, b)).to_vec(), sk));
                if !shown { p.line_segment([q(0.5, 15.5), q(15.5, 0.5)], Stroke::new(1.8, c)); }
            } else {
                let v = if wide_on { [[(6.0, 2.0), (6.0, 6.0), (2.0, 6.0)], [(10.0, 2.0), (10.0, 6.0), (14.0, 6.0)], [(6.0, 14.0), (6.0, 10.0), (2.0, 10.0)], [(10.0, 14.0), (10.0, 10.0), (14.0, 10.0)]] }
                    else { [[(2.0, 6.0), (2.0, 2.0), (6.0, 2.0)], [(14.0, 6.0), (14.0, 2.0), (10.0, 2.0)], [(2.0, 10.0), (2.0, 14.0), (6.0, 14.0)], [(14.0, 10.0), (14.0, 14.0), (10.0, 14.0)]] };
                for v in v { p.add(Shape::line(v.iter().map(|&(a, b)| q(a, b)).collect(), sk)); }
            }
            if hov { ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand); crate::shield(ui.ctx()); ui.ctx().input_mut(|i| i.events.retain(|e| !matches!(e, egui::Event::PointerButton { .. }))); } // 12-09 2단 단추 = 차트 상자 위쪽 안 -- 누르기는 뒤 차트로 안 간다
            if hov && ui.input(|i| i.pointer.primary_clicked()) {
                match n { 0 => { self.lock = !self.lock; if self.lock { self.goal = Some(self.l.lock_y); } } 1 => self.set_wide(!wide_on), 2 => crate::rng::set(!crate::rng::on()), 3 => crate::liqcol::set_shown(!crate::liqcol::shown()), _ => { let v = !crate::brk::on(); crate::brk::set(v); crate::inp::with(|s| s.store("fpBrk", if v { "1" } else { "0" }.into())); } }
            }
        }
    }
    /// 4069 fpWideSet: 켜고 끄기 + 기억(localStorage fpWide) -- 자리는 다음 장(Page::ui 의 l.fpw)
    /// 풋프린트 위 다른 자료 선: max pain = 5021 optData(gex.available · currencies[코인].options) → optFront(만기가 지금 뒤인 첫 만기).pain ·
    ///   HL = latestMarketCtx(available · 같은 코인).hl_liq.below(롱)·above(숏) 금액 큰 둘
    fn ext(&self, now: f64) -> crate::ovl::Ext {
        let card = |k: K| self.cards.iter().find(|c| c.k == k).map(|c| &c.ch.feed);
        let a = self.asset.to_uppercase();
        let pain = card(K::Opt).and_then(|f| f.opt.gex.as_ref()).filter(|g| g["available"] == true)
            .and_then(|g| g["currencies"][a.as_str()]["options"]["expiries"].as_array().cloned())
            .and_then(|es| es.into_iter().find(|e| e["exp_ms"].as_f64().is_some_and(|t| t > now)))
            .and_then(|e| e["pain"].as_f64());
        let (mut hl, mut wv) = (vec![], [0.0; 3]);
        let mc = card(K::Mc).and_then(|f| f.mc.as_ref()).filter(|m| m["asset"].as_str() == Some(self.asset.as_str()));
        if let Some(pf) = mc.map(|m| &m["profile"]).filter(|p| crate::data::truthy(&p["available"])) { // 9898 주간·앵커 VWAP
            for (k, q) in ["vwap_week", "avwap_hi", "avwap_lo"].into_iter().enumerate() { wv[k] = pf[q].as_f64().unwrap_or(0.0); }
        }
        if let Some(mc) = mc.filter(|m| m["available"] == true) {
            for (side, long) in [("below", true), ("above", false)] {
                let mut v: Vec<(f64, f64)> = mc["hl_liq"][side].as_array().map(|a| a.iter().filter_map(|l| Some((l["px"].as_f64()?, l["usd"].as_f64().unwrap_or(0.0)))).collect()).unwrap_or_default();
                v.sort_by(|x, y| y.1.total_cmp(&x.1));
                hl.extend(v.into_iter().take(2).map(|(p, u)| (p, u, long)));
            }
        }
        crate::ovl::Ext { pain, hl, wv }
    }
    fn set_side(&mut self, on: bool) {
        self.side = Some(on);
        crate::inp::with(|s| { s.fp_side = on; s.store("fpSide", if on { "1" } else { "0" }.into()); });
    }
    /// 전체화면 오른쪽 끝 손잡이(.fp-side-tab · 29×112.8 · 가운데 · 왼쪽 모서리 12 · 바탕 --bg · 아이콘 14 + 세로 글 «오른쪽 칸» 12px 700 자간 .12em) + 열면 서랍(.fp-side · --chart-bg · 왼쪽 선)
    ///   서랍 안 = 평소 오른쪽 칸 카드 그대로(머리 = 발표 띠 #fpRates · 1초 수급 · 시장 맥락 · ⑤) -- 자리는 l(ui 앞에서 서랍으로 바꿔 둠)
    fn side_ui(&mut self, ui: &mut egui::Ui, now: f64, l: &L, tr: Rect, side: bool, dl: f64, lt: bool) {
        let lay = LayerId::new(Order::Middle, Id::unique("rtui_side"));
        let sp = ui.ctx().layer_painter(lay);
        let sr = ui.ctx().content_rect();
        let line = crate::draw::rgba(crate::fp::Col::Line, 1.0);
        if side {
            let r = Rect::from_min_max(pos2(dl as f32, 0.0), sr.max);
            for k in 1..=10 { let a = (0.42 * (1.0 - k as f32 / 11.0) * 0.18 * 255.0) as u8; sp.rect_filled(Rect::from_min_max(pos2(r.min.x - k as f32 * 3.0, 0.0), pos2(r.min.x, sr.max.y)), 0.0, Color32::from_black_alpha(a)); } // 그림자(−14 0 36 · 엷게)
            sp.rect_filled(r, 0.0, crate::draw::cover(1.0)); // 12-03 글래스에서도 불투명
            sp.line_segment([r.left_top(), r.left_bottom()], Stroke::new(1.0, line));
            sp.line_segment([pos2(dl as f32 + 14.0, 46.5), pos2(sr.max.x - 12.0, 46.5)], Stroke::new(1.0, crate::draw::rgba(crate::fp::Col::SoftLine, 1.0)));
            for i in 0..self.cards.len() {
                let k = self.cards[i].k;
                if !matches!(k, K::Mth | K::S1 | K::Mc | K::Fc) { continue; }
                crate::set_cur(k.slot());
                let ch = &mut self.cards[i].ch;
                ui.scope_builder(UiBuilder::new().layer_id(lay), |ui| match k {
                    K::Mth => { ch.origin = pos2(0.0, l.mth[1] as f32); ch.ui_mt(ui, now); }
                    K::S1 => { ch.origin = pos2(l.s1[0] as f32, l.s1[1] as f32); ch.ui_s1(ui); }
                    K::Mc => { ch.origin = pos2(l.mc[0] as f32, l.mc[1] as f32); ch.ui_mc(ui); }
                    _ => { ch.origin = pos2(l.fc[0] as f32, l.fc[1] as f32); crate::help::origin(ch.origin); ch.ui_dirs(ui, now); }
                });
            }
        }
        let hov = ui.input(|i| i.pointer.hover_pos()).is_some_and(|q| tr.contains(q));
        let bg = if side && lt { Color32::from_rgb(0xfa, 0xfb, 0xfd) } else if side { Color32::from_rgb(46, 52, 62) } else if lt { Color32::from_rgb(0xdf, 0xe4, 0xee) } else { Color32::from_rgb(22, 26, 34) };
        let cr = egui::CornerRadius { nw: 12, sw: 12, ne: 0, se: 0 };
        sp.rect(tr, cr, bg, Stroke::new(1.0, line), egui::StrokeKind::Inside);
        let ic = crate::draw::rgba(if side || hov { crate::fp::Col::Text } else { crate::fp::Col::Muted }, 1.0);
        let (cx, iy) = (tr.center().x, tr.min.y + 12.0); // 아이콘 14(viewBox 24: 테 3,4 18×16 둥근 2 · 세로선 x 14)
        let s = 14.0 / 24.0;
        sp.rect_stroke(Rect::from_min_size(pos2(cx - 7.0 + 3.0 * s, iy + 4.0 * s), vec2(18.0 * s, 16.0 * s)), 2.0 * s, Stroke::new(2.0 * s, ic), egui::StrokeKind::Middle);
        sp.line_segment([pos2(cx - 7.0 + 14.0 * s, iy + 4.0 * s), pos2(cx - 7.0 + 14.0 * s, iy + 20.0 * s)], Stroke::new(2.0 * s, ic));
        let mut ty = iy + 14.0 + 7.0;
        for c in "오른쪽 칸".chars() {
            if c == ' ' { ty += 5.0; continue; }
            sp.text(pos2(cx, ty as f32), egui::Align2::CENTER_TOP, c, crate::draw::fid(12.0, 800), crate::draw::rgba(crate::fp::Col::Text, 1.0));
            ty += 13.44;
        }
        if hov { ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand); }
        if hov && ui.input(|i| i.pointer.primary_clicked()) { self.set_side(!side); ui.ctx().request_repaint(); }
    }
    /// 12-03 시안 B 서랍 자리(화면 px): (손잡이, 열렸으면 판). 판 = 평소 오른쪽 칸 자리(1초 수급 왼쪽 − 14 ~ 카드 오른쪽 끝) × 차트 상자 높이 · 손잡이 = 닫힘: 카드 오른쪽 안 · 열림: 판 왼쪽 밖
    fn drawer_rects(&self, l: &L, y: f64, open: bool) -> (Rect, Option<Rect>) {
        let (top, h) = ((l.chart[1] - y) as f32, l.chart[3] as f32);
        let (x0, x1) = ((l.s1[0] - 14.0) as f32, (l.x + l.w - 1.0) as f32);
        let ty = top + (h / 2.0 - 56.4).round();
        let tab = Rect::from_min_size(pos2(if open { x0 - 29.0 } else { x1 - 29.0 }, ty), vec2(29.0, 112.8));
        (tab, open.then(|| Rect::from_min_max(pos2(x0, top), pos2(x1, top + h))))
    }
    /// 12-03 시안 B 서랍 그리기: 판(차트 바탕 · 왼쪽 선 · 그림자) 위에 1초 수급 · 시장 맥락 · ⑤ 를 평소 자리 그대로 + 손잡이(«정보판» 세로 글)
    #[allow(clippy::too_many_arguments)]
    fn drawer_ui(&mut self, ui: &mut egui::Ui, now: f64, l: &L, y: f64, tab: Rect, panel: Option<Rect>, lt: bool, drawn: &mut Vec<(&'static str, [f64; 4])>) {
        let lay = LayerId::new(Order::Middle, Id::unique("rtui_drawer"));
        let sp = ui.ctx().layer_painter(lay);
        let line = crate::draw::rgba(crate::fp::Col::Line, 1.0);
        if let Some(r) = panel {
            for k in 1..=10 { let a = (0.42 * (1.0 - k as f32 / 11.0) * 0.18 * 255.0) as u8; sp.rect_filled(Rect::from_min_max(pos2(r.min.x - k as f32 * 3.0, r.min.y), pos2(r.min.x, r.max.y)), 0.0, Color32::from_black_alpha(a)); }
            sp.rect_filled(r, 0.0, crate::draw::cover(1.0)); // 12-03 글래스에서도 불투명
            sp.line_segment([r.left_top(), r.left_bottom()], Stroke::new(1.0, line));
            let tick = crate::tick::on();
            for i in 0..self.cards.len() {
                let k = self.cards[i].k;
                if !matches!(k, K::S1 | K::Mc | K::Fc) || tick { continue; }
                crate::set_cur(k.slot());
                let ch = &mut self.cards[i].ch;
                ui.scope_builder(UiBuilder::new().layer_id(lay), |ui| match k {
                    K::S1 => { ch.origin = pos2(l.s1[0] as f32, (l.s1[1] - y) as f32); ch.ui_s1(ui); drawn.push(("s1", l.s1)); }
                    K::Mc => { ch.origin = pos2(l.mc[0] as f32, (l.mc[1] - y) as f32); ch.ui_mc(ui); drawn.push(("mc", [l.mc[0], l.mc[1], l.mc[2], crate::mc::H])); }
                    _ => { ch.origin = pos2(l.fc[0] as f32, (l.fc[1] - y) as f32); crate::help::origin(ch.origin); let h = ch.ui_dirs(ui, now); drawn.push(("fc", [l.fc[0], l.fc[1], l.fc[2], h])); }
                });
            }
        }
        let open = panel.is_some();
        let hov = ui.input(|i| i.pointer.hover_pos()).is_some_and(|q| tab.contains(q));
        let bg = if open && lt { Color32::from_rgb(0xfa, 0xfb, 0xfd) } else if open { Color32::from_rgb(46, 52, 62) } else if lt { // 12-03 글래스: 열린 손잡이도 밝게(어두운 바탕에 어두운 글이었다)
            Color32::from_rgb(0xdf, 0xe4, 0xee) } else { Color32::from_rgb(22, 26, 34) };
        sp.rect(tab, egui::CornerRadius { nw: 12, sw: 12, ne: 0, se: 0 }, bg, Stroke::new(1.0, line), egui::StrokeKind::Inside);
        let ic = crate::draw::rgba(if open || hov { crate::fp::Col::Text } else { crate::fp::Col::Muted }, 1.0);
        let (cx, mut ty) = (tab.center().x, tab.min.y + 12.0);
        sp.text(pos2(cx, ty), egui::Align2::CENTER_TOP, if open { "›" } else { "‹" }, crate::draw::fid(14.0, 800), ic);
        ty += 22.0;
        for c in "정보판".chars() { sp.text(pos2(cx, ty), egui::Align2::CENTER_TOP, c, crate::draw::fid(12.0, 800), crate::draw::rgba(crate::fp::Col::Text, 1.0)); ty += 14.5; }
        drawn.push(("drawerTab", [tab.min.x as f64, tab.min.y as f64 + y, 29.0, 112.8]));
        if hov { ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand); }
        if hov && ui.input(|i| i.pointer.primary_clicked()) { self.set_side(!open); ui.ctx().request_repaint(); }
        // 12-09 진단 DP6: Esc = 서랍 닫기 -- 다른 판(주문·보기 메뉴·코인·지표·알림)이 열려 있으면 그쪽이 먼저(이번 Esc 는 그 판만)
        //   그 판들이 같은 장에서 먼저 Esc 로 닫히므로 지난 장 상태도 본다
        thread_local! { static BUSY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
        let busy = crate::tabs::pop_open() || crate::inp::with(|s| s.pop || s.ind || s.nc_open) || crate::ord::with(|s| s.pop.is_some() || s.tool.is_some() || s.draft.is_some()).unwrap_or(false);
        let was = BUSY.with(|b| b.replace(busy));
        if open && !busy && !was && ui.ctx().memory(|m| m.focused().is_none()) && ui.input(|i| i.key_pressed(egui::Key::Escape)) { self.set_side(false); ui.ctx().request_repaint(); }
    }
    fn set_wide(&mut self, on: bool) {
        self.wide = Some(on);
        crate::inp::with(|s| { s.fp_wide = on; s.store("fpWide", if on { "1" } else { "0" }.into()); });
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

/// 이 상자를 눌렀나(눌린 자리) · 올려 두면 손가락 커서
fn press(ui: &egui::Ui, r: Rect) -> Option<Pos2> {
    let q = ui.input(|i| i.pointer.hover_pos()).filter(|q| r.contains(*q))?;
    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    ui.input(|i| i.pointer.primary_clicked()).then_some(q)
}

/// 원본 다크 --page-bg(창에 고정 · background-attachment fixed): linear 180° #1d222b 0% · #161a22(--bg) 46% · #13171f 100% 위에
///   radial ellipse 900×520 at 12% −8% · accent #dfe4ee 10% → 투명 55%. 칠할 곳 = p 의 자르기 상자 · 그림 좌표 = 화면(sr)
pub fn page_bg(p: &Painter, sr: Rect) {
    let (w, h) = (sr.width(), sr.height());
    let mut m = Mesh::default();
    let stops = [(0.0, Color32::from_rgb(0x1d, 0x22, 0x2b)), (0.46, Color32::from_rgb(0x16, 0x1a, 0x22)), (1.0, Color32::from_rgb(0x13, 0x17, 0x1f))];
    for (k, &(f, c)) in stops.iter().enumerate() {
        m.colored_vertex(pos2(sr.left(), sr.top() + f * h), c);
        m.colored_vertex(pos2(sr.right(), sr.top() + f * h), c);
        if k > 0 { let i = 2 * k as u32; m.add_triangle(i - 2, i - 1, i); m.add_triangle(i - 1, i + 1, i); }
    }
    // 원형 빛: 가운데 → 55% 둘레까지 선형으로 0(부채꼴 -- 반지름 방향으로 정확히 선형)
    let (c, rx, ry) = (pos2(sr.left() + 0.12 * w, sr.top() - 0.08 * h), 900.0 * 0.55, 520.0 * 0.55);
    let n0 = m.vertices.len() as u32;
    m.colored_vertex(c, Color32::from_rgba_unmultiplied(0xdf, 0xe4, 0xee, 26));
    const N: u32 = 96;
    for k in 0..=N {
        let a = std::f32::consts::TAU * k as f32 / N as f32;
        m.colored_vertex(pos2(c.x + rx * a.cos(), c.y + ry * a.sin()), Color32::TRANSPARENT);
        if k > 0 { m.add_triangle(n0, n0 + k, n0 + k + 1); }
    }
    p.add(Shape::mesh(m));
}

/// 원본 다크 .panel: 그림자(0 20 54 rgba(0,0,0,.28)) · --panel rgba(35,41,50,.82) · 위→아래 흰 8% → 0 · 테 1px --glass-edge rgba(203,209,227,.094) · 위 안쪽 빛 1px rgba(255,255,255,.055) · 반지름 18
fn panel_dark(p: &Painter, r: Rect) {
    p.add(egui::epaint::Shadow { offset: [0, 20], blur: 54, spread: 0, color: Color32::from_rgba_unmultiplied(0, 0, 0, 71) }.as_shape(r, 18.0));
    p.rect_filled(r, 18.0, Color32::from_rgba_unmultiplied(35, 41, 50, 209));
    // 둥근 상자 둘레(볼록) → 가운데 부채꼴 · 꼭짓점 색 = 높이에 따라 흰 8% → 0
    let (rad, mut ring) = (18.0f32, vec![]);
    for (cx, cy, a0) in [(r.right() - rad, r.top() + rad, -90.0f32), (r.right() - rad, r.bottom() - rad, 0.0), (r.left() + rad, r.bottom() - rad, 90.0), (r.left() + rad, r.top() + rad, 180.0)] {
        for k in 0..=8 { let a = (a0 + 90.0 * k as f32 / 8.0).to_radians(); ring.push(pos2(cx + rad * a.cos(), cy + rad * a.sin())); }
    }
    let col = |y: f32| Color32::from_rgba_unmultiplied(255, 255, 255, (20.4 * (1.0 - ((y - r.top()) / r.height()).clamp(0.0, 1.0))).round() as u8);
    let mut m = Mesh::default();
    m.colored_vertex(r.center(), col(r.center().y));
    for (k, q) in ring.iter().enumerate() { m.colored_vertex(*q, col(q.y)); m.add_triangle(0, k as u32 + 1, ((k + 1) % ring.len()) as u32 + 1); }
    p.add(Shape::mesh(m));
    p.line_segment([pos2(r.left() + rad, r.top() + 1.5), pos2(r.right() - rad, r.top() + 1.5)], Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 14)));
    p.rect_stroke(r, 18.0, Stroke::new(1.0, Color32::from_rgba_unmultiplied(203, 209, 227, 24)), egui::StrokeKind::Inside);
}

/// 레일 아이콘(index.html #cardRail svg · viewBox 24 → 22px · 선 1.7 · 둥근 끝): o = 아이콘 상자 왼쪽 위
fn rail_icon(p: &Painter, n: usize, o: Pos2, c: Color32) {
    let k = 22.0 / 24.0;
    let q = |x: f32, y: f32| pos2(o.x + x * k, o.y + y * k);
    let sk = Stroke::new(1.7 * k, c);
    let rect = |x: f32, y: f32, w: f32, h: f32, rx: f32| p.rect_stroke(Rect::from_min_max(q(x, y), q(x + w, y + h)), rx * k, sk, egui::StrokeKind::Middle);
    let line = |v: &[(f32, f32)]| { p.add(Shape::line(v.iter().map(|&(x, y)| q(x, y)).collect(), sk)); };
    let bez = |a: (f32, f32), b: (f32, f32), c2: (f32, f32), d: (f32, f32)| (0..=16).map(|i| { let t = i as f32 / 16.0; let u = 1.0 - t;
        q(u * u * u * a.0 + 3.0 * u * u * t * b.0 + 3.0 * u * t * t * c2.0 + t * t * t * d.0, u * u * u * a.1 + 3.0 * u * u * t * b.1 + 3.0 * u * t * t * c2.1 + t * t * t * d.1) }).collect::<Vec<_>>();
    match n {
        0 => { rect(5.0, 7.0, 4.0, 7.0, 1.0); rect(15.0, 8.0, 4.0, 7.0, 1.0); for v in [[(7.0, 4.0), (7.0, 7.0)], [(7.0, 14.0), (7.0, 18.0)], [(17.0, 5.0), (17.0, 8.0)], [(17.0, 15.0), (17.0, 19.0)]] { line(&v); } }
        1 => { p.circle_stroke(q(12.0, 12.0), 9.0 * k, sk); line(&[(3.0, 12.0), (21.0, 12.0)]);
               for s in [1.0f32, -1.0] { p.add(Shape::line(bez((12.0, 3.0), (12.0 + 3.0 * s, 6.0), (12.0 + 3.0 * s, 18.0), (12.0, 21.0)), sk)); } }
        2 => { rect(4.0, 5.0, 16.0, 14.0, 2.0); line(&[(8.0, 9.0), (16.0, 9.0)]); line(&[(8.0, 12.0), (16.0, 12.0)]); line(&[(8.0, 15.0), (13.0, 15.0)]); }
        3 => { line(&[(4.0, 19.0), (20.0, 19.0)]); line(&[(5.0, 15.0), (12.0, 15.0), (19.0, 6.0)]); }
        _ => { let mut v: Vec<Pos2> = (0..=8).map(|i| { let a = std::f32::consts::PI * (1.0 + 0.5 * i as f32 / 8.0); q(6.0 + 2.0 * a.cos(), 8.0 + 2.0 * a.sin()) }).collect();
               v.extend([q(18.0, 6.0), q(18.0, 8.0)]); p.add(Shape::line(v, sk));
               rect(4.0, 8.0, 16.0, 11.0, 2.0); p.circle_stroke(q(16.0, 13.5), 1.2 * k, sk); }
    }
}

#[cfg(test)]
mod t {
    use super::*;
    use serde_json::Value;

    /// 12-07 앱바 62 → 44(BAR_CUT): Fit 판은 원본보다 18 씩 높다 → 원본 상자에 (위 +, 높이 +) 를 더해 맞댄다
    fn cut(n: &str) -> (f64, f64) {
        let c = BAR_CUT;
        match n { "fpCard" | "chart" | "s1" => (0.0, c), "mc" | "fc" => (c, 0.0), "mtCard" | "mtBody" => (c, c), "newsCard" | "newsBody" => (2.0 * c, c),
                  "optCard" => (3.0 * c, 0.0), "acctCard" | "accBody" => (3.0 * c, c), _ => (0.0, 0.0) }
    }
    fn fx() -> Value { serde_json::from_str(&std::fs::read_to_string(format!("{}/compare/fixture/page_js.json", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap() }
    /// 어긋난 상자 목록(±1px) -- 원본 실측(js) 에 없는 이름은 실패
    /// 12-06 카드 테 제거(2단 = 판이 레일 ~ 창 끝): 가로(x·w)는 원본과 일부러 다르다 → 세로(y·h)만 맞댄다
    fn diff(rt: &[(&str, [f64; 4])], js: &Value) -> Vec<String> {
        rt.iter().filter_map(|(n, r)| {
            let Some(e) = js["boxes"][*n].as_array() else { return Some(format!("{n}: 원본 상자 없음")) };
            let mut e: Vec<f64> = e.iter().map(|v| v.as_f64().unwrap()).collect();
            let (dy, dh) = cut(n); e[1] += dy; e[3] += dh;
            ([1, 3].iter().any(|&i| (r[i] - e[i]).abs() > 1.0)).then(|| format!("{n}: rtui {r:?} vs 원본 {e:?}"))
        }).collect()
    }

    /// 원본 index.html+styles.css 를 1920×1080 에 실데이터로 띄워 잰 카드 상자(compare/page_layout.py → fixture/page_js.json)와 한 화면 상자 ±1px
    #[test]
    fn layout() {
        let js = fx();
        let rt = boxes(js["boxes"]["optCard"][3].as_f64().unwrap());
        assert!(rt.len() >= 11);
        let d = diff(&rt, &js);
        assert!(d.is_empty(), "{d:#?}");
        // 문서 높이 = 마지막 카드 바닥 + 아래 여백
        assert!((tops(&L::new(1920.0, 1080.0), js["boxes"]["optCard"][3].as_f64().unwrap())[4] + 1008.0 + BAR_CUT + FOOT - js["doc_h"].as_f64().unwrap() - 4.0 * BAR_CUT).abs() <= 1.0, "문서 높이");
        // 양성 대조 둘: 카드 하나 자리를 밀면 · 높이를 바꾸면 잡는다
        let mut a = rt.clone(); a.iter_mut().find(|b| b.0 == "s1").unwrap().1[1] += 2.0;
        assert_eq!(diff(&a, &js).len(), 1, "s1 을 2px 밀면 한 줄");
        let f = &rt.iter().find(|b| b.0 == "fpCard").unwrap().1;
        assert_eq!((f[0], f[2]), (RAIL_W, 1920.0 - RAIL_W), "판 = 레일 오른쪽 ~ 창 끝");
        let mut b = rt.clone(); b.iter_mut().find(|b| b.0 == "newsCard").unwrap().1[3] -= 16.0;
        assert_eq!(diff(&b, &js).len(), 1, "News 카드 높이를 바꾸면 한 줄");
        eprintln!("page layout: 상자 {} 개 ±1px", rt.len());
    }

    /// 창 크기 7가지(html.fit1 · 1700×900 ~ 3840×2160) 원본 실측(compare/fixture/page_js_sizes.json)과 한 화면 자리 ±1px --
    /// 카드 = x·w·h · 차트·1초 수급·①② = 네 값 · ⑤ = x·y·w · Macro 요약·지표 단추·알림 = 오른쪽 끝·위 · 잠금·보기 단추 = 왼쪽 위
    #[test]
    fn layout_sizes() {
        let fx: Value = serde_json::from_str(&std::fs::read_to_string(format!("{}/compare/fixture/page_js_sizes.json", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap();
        let (mut bad, mut n1) = (vec![], 0);
        for (name, js) in fx.as_object().unwrap().iter().filter(|(k, _)| *k != "_") {
            let (vw, vh) = name.split_once('x').map(|(a, b)| (a.parse::<f64>().unwrap(), b.parse::<f64>().unwrap())).unwrap();
            let fit = Mode::of(vw, vh) == Some(Mode::Fit);
            let e = |k: &str| -> Vec<f64> { let mut v: Vec<f64> = js[k].as_array().map_or(vec![], |a| a.iter().map(|v| v.as_f64().unwrap()).collect());
                if fit && v.len() >= 2 { let (dy, dh) = cut(k); v[1] += dy; if v.len() == 4 { v[3] += dh; } } v }; // 없는 상자(1단 머리 Macro 요약) = 안 맞댐
            let rt: std::collections::HashMap<&str, [f64; 4]> = boxes_at(vw, vh).into_iter().collect();
            // 12-06 2단 = 카드 테 제거로 가로가 원본과 다르다 -- 가로 값은 1단만 맞댄다(세로는 전부)
            let hz = Mode::of(vw, vh) == Some(Mode::Narrow);
            let mut cmp = |k: &str, got: Vec<f64>, want: Vec<f64>| if got.iter().zip(&want).any(|(a, b)| (a - b).abs() > 1.0) { bad.push(format!("{name} {k}: rtui {got:?} vs 원본 {want:?}")); };
            let has = |k: &str| js[k].is_array();
            for k in ["fpCard", "mtCard", "newsCard", "acctCard"] { let (r, j) = (rt[k], e(k)); if hz { cmp(k, vec![r[0], r[2], r[3]], vec![j[0], j[2], j[3]]); } else { cmp(k, vec![r[3]], vec![j[3]]); } }
            for k in ["chart", "s1", "mc", "mtBody", "newsBody"] { let (r, j) = (rt[k], e(k)); if hz { cmp(k, r.to_vec(), j); } else { cmp(k, vec![r[1], r[3]], vec![j[1], j[3]]); } }
            let (r, j) = (rt["fc"], e("fc")); if hz { cmp("fc", r[..3].to_vec(), j); } else { cmp("fc", vec![r[1]], vec![j[1]]); }
            for k in ["mth", "ind"].into_iter().filter(|k| has(k)) { let (r, j) = (rt[k], e(k)); if hz || k == "mth" { cmp(k, vec![r[0], r[1]], vec![j[0] + j[2], j[1]]); } else { cmp(k, vec![r[1]], vec![j[1]]); } }
            if !has("mth") { assert_eq!(Mode::of(vw, vh), Some(Mode::Narrow), "{name}: 머리 Macro 요약 없음 = 1단만"); n1 += 1; }
            let (r, j) = (rt["bell"], e("bell")); cmp("bell", vec![r[0]], vec![j[0] + j[2]]); // 위 = 앱바(sticky · 흐름 따라 1~10 흔들림 -- 오른쪽 끝만)
            // 잠금·보기 단추 = fit1 만(상수 = 힌팅 full 글 폭 -- fit1 밖 크기는 힌팅 없음으로 재서 글 폭이 다르다 · 그 자리는 살아 있는 대조 PAGE_VIEW 가 본다)
            if Mode::of(vw, vh) == Some(Mode::Fit) { for k in ["lock", "tabView"] { let (r, j) = (rt[k], e(k)); cmp(k, vec![r[0] + X - RAIL_W, r[1]], vec![j[0], j[1]]); } } // 판이 24 왼쪽으로
        }
        assert!(bad.is_empty(), "{} 어긋남:\n{}", bad.len(), bad.join("\n"));
        assert!(n1 >= 8, "1단 크기 {n1}");
    }
}
