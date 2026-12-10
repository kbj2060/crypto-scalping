//! 가공: 응답 → 그리기 목록(app.js renderCandleSvg 의 풋프린트 차트 부분, 데스크톱 넓은 화면 2단 경로 그대로).
//! 좌표는 svg viewBox 단위(= 데스크톱 dpr 1 의 css px, 상자 왼쪽 위 기준). 줄 번호 = dashboard/live/app.js(이 작업 시점).
//! 경로 고정(ponytail: 이 카드가 쓰는 한 경로만 -- 휴대폰·1단·전체화면(fp-wide)은 없다 — 그 배치를 옮길 때 같은 식으로 더한다):
//!   데스크톱(isMobileChartMode 거짓) · 흐름 코인(flowOn) · 넓은 화면 2단(--fp-split 0.25) · FP_LIN(11-23 버블 띠를 뺀 뒤에도 레인은 늘 플롯 안 LANE_IN).
//!   창·이동·세로 이동·묶기는 부르는 쪽(lib.rs · view.rs)이 넣는다(Input · Win).
use crate::data::{Candle, fmt_qty, to_fixed};
use std::collections::{BTreeMap, HashMap};

/// 한 장에 들어가는 자료(renderSnapshotChart 가 renderCandleSvg 에 넘기는 것 중 이 카드 몫)
pub struct Input<'a> {
    /// 지금 tf 의 캔들 전체(chartTfFull -- 1주일을 받았으면 그 앞에 붙은 것)
    pub full: &'a [Candle],
    /// footprint.bucket · byTime(형성 봉은 footprintMergeLive 뒤 · 30m/1h 면 tfLevels 뒤)
    pub bucket: f64,
    pub by_time: BTreeMap<i64, &'a Vec<Vec<f64>>>,
    /// 레인 입력(fpBars = tfFpBars(fpBarsNow()) -- 서버 봉 그대로, 형성 봉도 서버 값) 시각 → (칸, 봉 안 델타)
    pub lane: HashMap<i64, (&'a Vec<Vec<f64>>, Option<[f64; 3]>)>,
    /// 신규계약 Δ(oiBars = tfOi(weekJoin("oi", latestOi5m.bars)) · 8758) 시각 → ΔOI -- 없으면 리본 = OI 모름
    pub oi: HashMap<i64, [f64; 2]>, // [ΔOI, OI 수준(NaN = 모름)]
    /// 축이 쓰는 현재가(latestLivePriceByAsset || 마지막 종가) · 선·알약이 그리는 값(80ms 규칙 -- feed::Feed::shown)
    pub current: f64,
    pub shown: f64,
    /// 청산 5분봉 byTs(11248 -- tfLiq(weekJoin("liq", latestLiquidation5mHist)) 를 초 → 봉 · 같은 초면 뒤 것 · lib.rs liq_by) · 빈 것 = 청산 동그라미 없음
    pub liq: &'a HashMap<i64, crate::data::LiqBar>,
    /// 4418 pillW(글자 폭, 글자 수) -- 글자 수별로 본 가장 넓은 폭(4px 단위)을 기억하는 쪽(lib.rs Chart)
    pub pill_w: &'a dyn Fn(f64, usize) -> f64,
    /// 시장별 고래 하한(footprint.whaleMinUsd · 0 = 모름 → 고래 버블 없음) · 봉 시각 → 고래 주문 [가격, 명목 $, 매도 1/0](FpBar.big · tf 봉으로 묶음)
    pub whale_min: f64,
    pub big: &'a HashMap<i64, Vec<[f64; 3]>>,
}

/// 창(renderSnapshotChart 8266-8269): edge = chartPanEdge(소수 봉 인덱스, 배타) · panned = chartPanEnd != null · pan_y = chartPanY
pub struct Win { pub edge: f64, pub panned: bool, pub pan_y: f64 }

/// styles.css :root(다크) 의 색 이름
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Col { Good, Bad, Muted, Amber, Accent, Ink, Line, OnFill, ChartBg, Text, Turnover, SoftLine, HoverLine, Spot, Neutral, Lift, White, /** 청산맵 레버리지 쌓기(styles.css 2589 --lev10 = --book-depth · --lev25 · --lev50 -- --lev100 = --warn = Amber) */ Lev10, Lev25, Lev50, /** 칸마다 다른 색(남은 매물 히트맵 densityColor · 캔들 color-mix) */ Rgb(u8, u8, u8) }

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Anchor { Start, Middle, End }

/// 자르기: Plot = 가격 플롯(app.js 8770 plotC) · Lane = 레인(8770 laneC: 레인 윗변 ~ 상자 바닥)
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Clip { No, Plot, Lane }

/// 그리기 한 개 = app.js 의 캔버스 붓(cvRect·cvStrokeRect·cvStroke·cvText)·svg 요소 하나.
#[derive(Debug)]
pub enum Prim {
    /// rx = 둥근 모서리(캔버스 roundRect · svg rx -- 반지름은 min(rx, 폭/2, 높이/2))
    Rect { x: f64, y: f64, w: f64, h: f64, c: Col, a: f64, rx: f64, clip: Clip },
    StrokeRect { x: f64, y: f64, w: f64, h: f64, c: Col, a: f64, lw: f64, clip: Clip },
    Line { pts: Vec<[f64; 2]>, c: Col, a: f64, lw: f64, dash: Option<f64>, clip: Clip },
    /// y = 글자 바닥선(캔버스 fillText·svg <text> 와 같은 뜻) · halo = svg paint-order stroke 3px 차트 바탕색(기둥 머리 글자)
    /// wt = 굵기(400·700·800 -- 지금 화면의 font-weight · draw::fid 가 그 굵기 글꼴을 고른다)
    Text { x: f64, y: f64, s: String, size: f64, wt: u16, c: Col, a: f64, anchor: Anchor, halo: bool, clip: Clip },
    Circle { x: f64, y: f64, r: f64, c: Col, a: f64, clip: Clip },
    /// svg stroke-dasharray "칠 빔"(1초 수급 중형 "6 3"·리테일 "2 3")
    Dashed { pts: Vec<[f64; 2]>, c: Col, a: f64, lw: f64, on: f64, off: f64, clip: Clip },
    /// 곡선 pts(x 가 한쪽으로만 간다) 와 바닥선 y = base 사이를 칠한 면(svg path …L 끝x base L 첫x base Z)
    Area { pts: Vec<[f64; 2]>, base: f64, c: Col, a: f64 },
    /// Area 를 눕힌 것: 곡선 pts(y 가 한쪽으로만 간다) 와 세로 바닥선 x = base 사이(풋프린트 봉 왼쪽 거래량 면)
    AreaX { pts: Vec<[f64; 2]>, base: f64, c: Col, a: f64, clip: Clip },
    /// Text 와 같되 --font-mono(JetBrains Mono · 600 이상 Bold -- 청산 탭 축 글자 .lq-ax)
    Mono { x: f64, y: f64, s: String, size: f64, wt: u16, c: Col, a: f64, anchor: Anchor, halo: bool, clip: Clip },
    /// 칠한 마름모(svg rect 2r×2r rotate(45) · 테 1px edge -- 청산 기둥 호가 sweep 표식)
    Diamond { x: f64, y: f64, r: f64, c: Col, edge: Col },
    /// 빈 원(svg circle fill none -- 청산 기둥 HL 고래)
    Ring { x: f64, y: f64, r: f64, c: Col, lw: f64, clip: Clip },
    /// 칠한 볼록 다각형(캔버스 moveTo·lineTo…fill -- 5분 호가 ▲▼◆ ob5m.rs)
    Fill { pts: Vec<[f64; 2]>, c: Col, a: f64, clip: Clip },
}

pub struct Cfg {
    /// svg viewBox 크기(app.js 8402-8403 wAll·hAll = 부모 폭 · svg 상자 높이) -- 배치(카드 밖)가 정한다
    pub w_all: f64,
    pub h_all: f64,
    /// styles.css 2262 #candleSvgSnapshot --fp-split
    pub split: f64,
    /// 전체화면(8664 FPW -- html.fp-wide · 2단만): 오른쪽 칸 폭 0(위 한 줄·기둥·아래 띠는 2단 그대로)
    pub wide: bool,
    /// 휴대폰 앱(rtapp)만 켠다 -- 1단(split 0)에서 옆 기둥(호가 띠·체결·델타·청산·호가)을 플롯 옆이 아니라 아래 칸(PROF_PANEL · Scene::gp)에 그리고 아래 1초 수급 자리·위 범례 줄을 뺀다(원본 휴대폰 화면의 PROF 칸과 같은 구조). 웹은 늘 false = 그대로
    pub phone: bool,
    /// 창 봉 수(app.js 118 FP_BARS 36 · 버튼·휠이 바꾼다)
    pub window: f64,
    /// 브라우저 new Date().getTimezoneOffset()(분, 서울 −540)
    pub tz_off_min: i64,
    /// ASSET_CONFIG dp(pxDp) · label(coinUnit)
    pub dp: usize,
    pub unit: String,
}

/// 한 장의 기하(svg viewBox 단위) -- 레인·프로파일·표식·호버가 같은 값을 읽는다
#[derive(Clone)]
pub struct Geo {
    pub w: f64, pub h: f64, pub ml: f64, pub mr: f64, pub mt: f64, pub mb: f64, pub cw: f64, pub ch: f64, pub plot_bottom: f64,
    pub quad_y: f64, pub lane_top: f64,
    pub y_min: f64, pub y_max: f64, pub y_span: f64, pub slot: f64, pub x0b: f64, pub bw: f64,
    pub row_size: f64, pub off: f64, pub row_px: f64, pub current: f64, pub draw_cells: bool,
    /// 프로파일 칸(8584-8588): 캔들 플롯 오른쪽 끝 · 체결 칸 폭 · 델타·TPO 칸 폭 · TPO 왼쪽 끝 · 델타 왼쪽 끝 · 체결 바닥선
    pub trade_x0: f64, pub trade_w: f64, pub dt_w: f64, pub c_tpo: f64, pub c_del: f64, pub t_anc: f64,
    /// 현재가 알약·호버 가격 배지 오른쪽 끝(10354 xRR)
    pub x_rr: f64,
}
impl Geo {
    /// FP_LIN(8739 · 넓은 2단): 레인이 플롯 안 바닥 -- 1단은 레인이 플롯 아래(quad_y = 플롯 바닥 + 6)
    pub fn lin(&self) -> bool { self.quad_y < self.plot_bottom }
    /// 12-03 시안 B: 체결·델타·청산 기둥이 플롯 왼쪽(반전 블록) -- (블록 왼쪽, 오른쪽)
    pub fn cols_left(&self) -> Option<(f64, f64)> { let x0 = self.t_anc - self.trade_w; (self.trade_w > 0.0 && self.dt_w > 0.0 && x0 < self.ml).then_some((x0, self.c_tpo + self.dt_w + 6.0)) } // + 6 = 청산 막대·곡선 바닥선(colX0 + colW 너머 ~5px)
    /// 12-03 펜 메모 «레인 바탕이 투명해 뒤 차트가 비친다»: 가격 그림(자르기 Plot·겹침 선·칩)의 바닥 = 레인 바탕 윗변(LANE_IN) · 아니면 플롯 바닥
    pub fn pb_price(&self) -> f64 { if self.lin() { self.quad_y - 8.5 } else { self.plot_bottom } }
}

impl Geo {
    pub fn x_at(&self, i: usize) -> f64 { self.ml + (i as f64 + self.x0b) * self.slot }
    pub fn y_at(&self, v: f64) -> f64 { self.mt + (self.y_max - v) * self.ch / self.y_span }
    pub fn row_of(&self, p: f64) -> i64 { ((p + self.off) / self.row_size).floor() as i64 }
    pub fn row_lo(&self, k: i64) -> f64 { k as f64 * self.row_size - self.off }
}

pub struct Scene {
    pub prims: Vec<Prim>,
    /// (이름, 시작, 끝) -- prims 안 요소 묶음(좌표 대조용)
    pub groups: Vec<(&'static str, usize, usize)>,
    pub g: Geo,
    /// 휴대폰 앱: 옆 기둥(호가 띠·체결·델타·청산·호가)을 그리는 아래 칸 기하 -- 같은 가격 범위 · 세로 자리와 기둥 가로 자리만 다르다(원본 휴대폰 PROF 8613)
    pub gp: Option<Geo>,
    /// 휴대폰 앱 아래 칸 둘째 줄(체결·델타) -- 첫 줄(gp) = 호가 띠·청산·호가 기둥
    pub gp2: Option<Geo>,
    /// 보이는 봉 · 봉별 화면 행(행 → [매수, 매도]) · 봉별 POC 행 -- 호버가 읽는다
    pub candles: Vec<Candle>,
    pub bar_rows: Vec<BTreeMap<i64, [f64; 2]>>,
    pub pocs: Vec<Option<i64>>,
    pub lane: Vec<Option<crate::lane::Row>>,
    /// 보이는 봉마다 청산 봉(liqTip -- 봉 툴팁 «청산» 줄)
    pub liq: Vec<Option<crate::data::LiqBar>>,
    pub dt: Option<crate::profile::Dt>,
    /// 청산 기둥 호버(liqInfo · liqcol.rs)
    pub liqi: Option<crate::liqcol::Info>,
    /// 호가 띠 호버(book.rs)
    pub booki: Option<crate::book::Info>,
    /// 1단 호가 기둥(bookInfo) · 요약(statsGeo 툴팁) · 코인 -- bookcol.rs
    pub bcol: Option<(crate::bookcol::Info, Option<serde_json::Value>, String)>,
    /// pxDp · coinUnit (호버 글자)
    pub dp: usize,
    pub unit: String,
}

impl Scene {
    /// 옆 기둥을 그릴 기하(휴대폰 = 아래 칸 · 그 밖 = 플롯)
    pub fn cg(&self) -> &Geo { self.gp.as_ref().unwrap_or(&self.g) }
    pub(crate) fn add(&mut self, name: &'static str, mut v: Vec<Prim>) {
        let s = self.prims.len();
        self.prims.append(&mut v);
        self.groups.push((name, s, self.prims.len()));
    }
    /// 12-03 펜 메모 «레인 바탕이 투명해 뒤 차트가 비친다»: 이 묶음들의 안 자르는(Clip::No) 표식 중 윗변이 가격 그림 바닥(Geo::pb_price) 아래 = 레인 안인 것은
    /// Plot 으로 자른다(= 안 보임 · 자르기 상자는 draw.rs 가 pb_price 에서 끊는다). 레인 밖·가격 칸 안 표식은 그대로.
    pub fn hide_in_lane(&mut self, names: &[&str]) {
        let pb = self.g.pb_price();
        if !self.g.lin() { return; }
        for &(n, s, e) in &self.groups {
            if !names.contains(&n) { continue; }
            for p in &mut self.prims[s..e] {
                let (top, clip) = match p {
                    Prim::Rect { y, clip, .. } | Prim::StrokeRect { y, clip, .. } => (*y, clip),
                    Prim::Text { y, size, clip, .. } | Prim::Mono { y, size, clip, .. } => (*y - *size, clip),
                    Prim::Circle { y, r, clip, .. } | Prim::Ring { y, r, clip, .. } => (*y - *r, clip),
                    Prim::Line { pts, clip, .. } | Prim::Dashed { pts, clip, .. } | Prim::Fill { pts, clip, .. } => (pts.iter().map(|q| q[1]).fold(f64::INFINITY, f64::min), clip),
                    _ => continue,
                };
                if *clip == Clip::No && top >= pb { *clip = Clip::Plot; }
            }
        }
    }
    /// 12-03 펜 메모(시안 B «기둥 왼쪽 · 좌우 반전 · 맨 왼쪽 = 청산»): 이 묶음들 중 블록 [x0, x1] 안 요소를 블록 가운데로 좌우 반전한다.
    /// 글자는 거꾸로 쓰지 않는다 -- 차지하던 자리만 반전(시작 정렬 글은 measure 폭으로 새 시작점). 블록 밖 요소(호가 머리 글 등)는 그대로.
    pub fn mirror(&mut self, names: &[&str], x0: f64, x1: f64, measure: &dyn Fn(&str, f64, u16) -> f64) {
        let r = |x: f64| x0 + x1 - x;
        let inside = |x: f64| x >= x0 - 0.5 && x <= x1 + 0.5;
        for &(n, s, e) in &self.groups {
            if !names.contains(&n) { continue; }
            for p in &mut self.prims[s..e] {
                match p {
                    Prim::Rect { x, w, .. } | Prim::StrokeRect { x, w, .. } => if inside(*x) && inside(*x + *w) { *x = r(*x + *w); },
                    Prim::Line { pts, .. } | Prim::Dashed { pts, .. } | Prim::Fill { pts, .. } | Prim::Area { pts, .. } =>
                        if pts.iter().all(|q| inside(q[0])) { for q in pts.iter_mut() { q[0] = r(q[0]); } if matches!(p, Prim::Area { .. }) { if let Prim::Area { pts, .. } = p { pts.reverse(); } } },
                    Prim::Circle { x, .. } | Prim::Ring { x, .. } | Prim::Diamond { x, .. } => if inside(*x) { *x = r(*x); },
                    Prim::AreaX { .. } => {} // 봉 칸만 쓴다(뒤집는 기둥엔 없다)
                    Prim::Text { x, s, size, wt, anchor, .. } | Prim::Mono { x, s, size, wt, anchor, .. } => if inside(*x) {
                        let tw = measure(s, *size, *wt);
                        *x = match anchor { Anchor::Start => (r(*x) - tw).max(x0), Anchor::End => r(*x), Anchor::Middle => r(*x) };
                        *anchor = if *anchor == Anchor::Middle { Anchor::Middle } else { Anchor::Start };
                    },
                }
            }
        }
    }
    /// before 묶음 바로 앞에 끼운다(뒤 묶음 자리는 그만큼 민다) -- 없으면 끝에
    pub fn insert_before(&mut self, before: &str, name: &'static str, v: Vec<Prim>) {
        let Some(gi) = self.groups.iter().position(|g| g.0 == before) else { return self.add(name, v) };
        let (at, n) = (self.groups[gi].1, v.len());
        self.prims.splice(at..at, v);
        for g in &mut self.groups[gi..] { g.1 += n; g.2 += n; }
        self.groups.insert(gi, (name, at, at + n));
    }
}

/// app.js 2114-2130 niceStep + axisTicks (더하기를 되풀이하는 것까지 같게 -- 부동소수 끝자리)
fn axis_ticks(min: f64, max: f64, target: f64) -> Vec<f64> {
    let rough = (max - min) / target.max(1.0);
    let mag = 10f64.powf((if rough == 0.0 { 1.0 } else { rough }).log10().floor());
    let norm = rough / mag;
    let step = mag * if norm <= 1.0 { 1.0 } else if norm <= 2.0 { 2.0 } else if norm <= 5.0 { 5.0 } else { 10.0 };
    let (start, end) = ((min / step).floor() * step, (max / step).ceil() * step);
    let mut out = vec![];
    let mut v = start;
    while v <= end + step * 0.5 { out.push(v); v += step; }
    out
}

/// 1970-01-01 부터 날 수 → (월, 일) (fmtDateTick 앞 «M/D » -- 하루 넘는 창)
pub(crate) fn month_day(days: i64) -> (i64, i64) {
    let z = days + 719_468;
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    (if mp < 10 { mp + 3 } else { mp - 9 }, doy - (153 * mp + 2) / 5 + 1)
}

/// 창 자르기(renderSnapshotChart 8264-8268): 봉 len 개 · 창 window 봉 · 오른쪽 끝 edge(소수 봉 인덱스) → 보이는 [s0, s1) -- 비면 None
pub fn visible(len: usize, window: f64, edge: f64) -> Option<(usize, usize)> {
    let n = window.min(len as f64);
    let s0 = (edge - n + 1e-6).floor().max(0.0) as usize;
    let s1 = len.min((edge - 1e-6).ceil() as usize);
    (s0 < s1).then_some((s0, s1))
}

/// measure(글자, 크기px) = 글자 폭(px). app.js 는 캔버스 measureText(textW)·svg getComputedTextLength 로 잰다.
pub fn prep(inp: &Input, win: &Win, cfg: &Cfg, measure: &dyn Fn(&str, f64, u16) -> f64) -> Option<Scene> {
    let full = inp.full;
    let (s0, s1) = visible(full.len(), cfg.window, win.edge)?;
    let candles = &full[s0..s1];
    let nn = cfg.window.min(full.len() as f64);
    let x0b = s0 as f64 - (win.edge - nn); // view.n · view.off
    let by_time = &inp.by_time;
    if by_time.is_empty() { return None; }
    let g = geo(cfg, candles, inp, win, nn, x0b);
    let dense = g.slot < 8.0; // 8709
    let mut bg = grid(&g);
    // ── 현재가 선(칸 뒤 = 격자 바로 위): 8933-8937 · 10452-10462 ──
    // 8960-8965 현재가 선: 축 밖이면 가장자리 2px 안(과거 창·세로 이동). ponytail: 빠른 갱신(4424)은 가장자리 그대로라 축 밖에서 80ms 사이만 2px 다르다
    let raw_y = g.y_at(inp.shown);
    let real_y = if raw_y < g.mt { g.mt + 2.0 } else if raw_y > g.plot_bottom { g.plot_bottom - 2.0 } else { raw_y };
    bg.push(Prim::Line { pts: vec![[g.ml, real_y], [g.w - g.mr, real_y]], c: Col::Accent, a: 0.85, lw: 1.0, dash: Some(4.0), clip: Clip::No });
    let svg = time_axis(&g, candles, cfg.tz_off_min, cfg.split == 0.0, win.panned, measure);
    // 9376-9386 서버 버킷을 화면 행으로 묶기. ponytail: BTreeMap = 오름차순 -- 서버 칸이 가격 오름차순이라 JS Map 넣은 순서와 같다
    let bar_rows: Vec<BTreeMap<i64, [f64; 2]>> = candles.iter().map(|c| {
        let mut rows = BTreeMap::new();
        if let Some(lv) = by_time.get(&c.time) {
            for l in lv.iter() {
                let cell = rows.entry(g.row_of(l[0])).or_insert([0.0, 0.0]);
                cell[0] += l[1]; cell[1] += l[2];
            }
        }
        rows
    }).collect();
    let (mut fg, pocs) = bars(&g, candles, &bar_rows, cfg.window, dense, cfg.phone);
    let zz = crate::zz::cur(); // 지표 팝업 «지그재그»(zz.rs · lib.rs 가 넣음) -- 켜면 캔들·칸은 흐리게 + 가격 지그재그
    let zz_price = if let Some([pct, _, h]) = zz { crate::zz::fade(&mut fg, 0.25); price_zz(&g, full, s0, pct / 100.0, h as usize) } else { vec![] };
    let pill = pill(&g, inp.shown, real_y, cfg.dp, inp.pill_w, measure);

    // 층 순서(app.js 그대로): bg 캔버스 → fg 캔버스(칸·캔들·델타·POC 선 → 스택 9769 → 레인 11158 → 청산 동그라미 11280 · 12-03 미완 경매 꺾쇠 11332 는 사용자 요청으로 뺌) → svg(시간축 → 프로파일 9299 → 레인 글자 → 알약 post)
    let candles = candles.to_vec();
    let lane_rows = crate::lane::rows(&inp.lane, &inp.oi, &candles);
    let dt = crate::profile::build(&g, &candles, by_time);
    let zz_rows = if zz.is_some() { crate::lane::rows(&inp.lane, &inp.oi, full) } else { vec![] }; // 레인 지그재그 = 받은 봉 전체(확대·축소에 안 바뀌게)
    let (mut lane_fg, mut lane_svg) = crate::lane::draw(&g, &lane_rows, (&zz_rows, s0), measure);
    if cfg.phone { // 12-09 진단 M7·M2: 휴대폰 = 보조 선(OI 주황·거래대금 파랑)은 회색 단계(색은 가격 봉만) · 레인 글 11px 바닥
        // 범례(10px 조각 셋을 10px 폭으로 이어 놓음)는 키우면 겹친다 → 한 줄로 갈아 끼운다
        let leg = lane_svg.iter().find_map(|p| match p { Prim::Text { x, y, size, .. } if *size == 10.0 => Some((*x, *y)), _ => None });
        lane_svg.retain(|p| !matches!(p, Prim::Text { size, .. } if *size == 10.0));
        if let Some((x, y)) = leg { lane_svg.push(Prim::Text { x, y: y + 1.0, s: "CVD 봉(꽉 = OI↑ · 테두리 = OI↓) · 막대 = 거래대금 · 선 = OI".into(), size: 11.0, wt: 400, c: Col::Muted, a: 1.0, anchor: Anchor::Start, halo: false, clip: Clip::No }); }
        for p in lane_fg.iter_mut().chain(lane_svg.iter_mut()) {
            if let Prim::Line { c, .. } | Prim::Rect { c, .. } | Prim::Text { c, .. } = p { if matches!(c, Col::Amber | Col::Turnover) { *c = Col::Muted; } }
            if let Prim::Text { size, .. } = p { *size = size.max(11.0); }
        }
    }
    let liq_by: HashMap<i64, &crate::data::LiqBar> = candles.iter().filter_map(|c| inp.liq.get_key_value(&c.time)).map(|(t, b)| (*t, b)).collect(); // 보이는 봉 몫만
    let (gp, gp2) = if cfg.phone { let (a, b, _) = prof_geo(&g, cfg.h_all); (Some(a), Some(b)) } else { (None, None) };
    let mut sc = Scene { prims: vec![], groups: vec![], g, gp, gp2, candles: vec![], bar_rows: vec![], pocs, lane: vec![], liq: vec![], dt: None, liqi: None, booki: None, bcol: None, dp: cfg.dp, unit: cfg.unit.clone() };
    sc.add("bg", bg);
    sc.add("fg", fg);
    let mut stack = if sc.g.draw_cells { crate::marks::stack(&sc.g, &bar_rows) } else { vec![] };
    if zz.is_some() { crate::zz::fade(&mut stack, 0.25); }
    sc.add("stack", stack);
    sc.add("zz", zz_price);
    sc.add("whale", crate::marks::whale(&sc.g, &candles, inp.big, inp.whale_min, cfg.phone));
    sc.add("lane", lane_fg);
    sc.add("liq", crate::marks::liq(&sc.g, &candles, &inp.lane, &liq_by, dense));
    sc.add("svg", svg);
    sc.add("profile", dt.as_ref().map_or(vec![], |d| match (&sc.gp, &sc.gp2) {
        (Some(a), Some(b)) => { // 휴대폰 앱: 기둥 머리는 줄마다 prof_spine 이 쓴다(profile.rs 의 한 줄짜리 머리는 뺀다)
            let (mut v, gx) = (crate::profile::draw(b, d), b.c_del);
            v.retain(|p| !matches!(p, Prim::Text { size, wt: 700, c: Col::Muted, .. } if *size == 9.0) && !matches!(p, Prim::Line { c: Col::SoftLine, .. })); // 가운데 0 선 = 눈금 칸 두 변(prof_spine)
            // 델타 막대(가운데 오른쪽)는 눈금 칸 너머로 · 값 영역 띠(맨 앞 Accent)는 그만큼 넓힌다
            for p in &mut v { if let Prim::Rect { x, w, c, .. } = p { if *x >= gx { *x += PROF_GUT - 1.0; } else if matches!(c, Col::Accent) { *w += PROF_GUT; } } }
            v.extend(prof_spine(a, cfg.dp, gx, ["호가 흐름", "청산"]));
            v.extend(prof_spine(b, cfg.dp, gx, ["체결", "델타"]));
            v
        }
        _ => crate::profile::draw(&sc.g, d),
    }));
    sc.add("lane_text", lane_svg);
    sc.add("pill", pill);
    sc.liq = candles.iter().map(|c| inp.liq.get(&c.time).cloned()).collect();
    (sc.candles, sc.bar_rows, sc.lane, sc.dt) = (candles, bar_rows, lane_rows, dt);
    Some(sc)
}

/// 가격 지그재그(zz.rs): 문턱 = max(pct, ATR14%) -- ML 정답지(build_wave3 --zigzag-reversal-pct 0.010 · --atr-window 14 · --atr-multiplier 1.0)와 같은 식 · pct 기본 1%(지표 팝업 조절 칸).
/// 받은 캔들 전체(full)로 꼭지를 찾아 창을 옮겨도 꼭지가 그대로다 · 창 밖은 Plot 자르기. 꼭지는 지난 h 봉 평균(zz::smooth) 위에서 찾고 자리는 실제 종가 · ATR 은 원래 봉(그 봉까지).
fn price_zz(g: &Geo, full: &[Candle], s0: usize, pct: f64, h: usize) -> Vec<Prim> {
    let mut atr = 0.0;
    let atr_pct: Vec<f64> = full.iter().enumerate().map(|(i, c)| { // _atr_pct: TR 의 ewm(span 14, adjust=False) ÷ 종가
        let pc = if i == 0 { c.close } else { full[i - 1].close };
        let tr = (c.high - c.low).max((c.high - pc).abs()).max((c.low - pc).abs());
        atr = if i == 0 { tr } else { atr + (tr - atr) * 2.0 / 15.0 };
        atr / c.close.max(1e-12)
    }).collect();
    let v: Vec<Option<f64>> = full.iter().map(|c| Some(c.close)).collect();
    let s = crate::zz::smooth(&v, h);
    crate::zz::lines(&v, &s, h, |i, s| atr_pct[i].max(pct) * s, |i, y| [g.ml + (i as f64 - s0 as f64 + g.x0b) * g.slot + g.bw / 2.0, g.y_at(y)], Col::Ink, 2.0, Clip::Plot)
}

/// 기하 8420-8603(데스크톱 넓은 화면 2단 · split 0 = 1단: 창 폭 < 1700 -- --fp-split 없음 · S1_BELOW · FP_LIN 아님 · 호가 칸 BOOK_W) + 세로 범위 8646-8689 + 행 크기 9040-9056
fn geo(cfg: &Cfg, candles: &[Candle], inp: &Input, win: &Win, nn: f64, x0b: f64) -> Geo {
    let one = cfg.split == 0.0;
    let ph = one && cfg.phone;
    let (w_all, h_all) = (cfg.w_all, cfg.h_all);
    let sub_w = if one { w_all } else if cfg.wide { 0.0 } else { ((w_all - 20.0) * cfg.split).round() + 35.0 }; // 8669 SPLIT_GAP 20 · FP_LEFT_SHIFT 35 (6563)
    let w = if one { w_all } else { w_all - 20.0 - sub_w }; // 8670
    let h = if ph { h_all - PROF_PANEL } else if one { h_all - (400.0 - 14.0 - 18.0) - 8.0 } else { h_all }; // 8684-8689 1단: 바닥 = 1초 수급 칸(S1_PANEL 368) + SUB_GAP 위
    let sub_total = if ph { 10.0 } else if one { 38.0 + 14.0 + 10.0 + 8.0 } else { 38.0 + 8.0 }; // 8691 SUB_LEGEND_H (+ STATS_ROW_H + 10) + SUB_GAP
    let ml = if ph { 0.0 } else { (36.0 - 26.0) + 26.0 - if one { 0.0 } else { 35.0 } }; // 8740 풋프린트 36 − CENTER_NUDGE + CENTER_NUDGE − FP_LEFT_SHIFT(2단만)
    let mr = if ph { 0.0 } else { 34.0 - 26.0 }; // 8742 (휴대폰 앱: 좌우 여백 없음 -- 12-06 사용자)
    let mt = if one { 12.0 + sub_total } else { 4.0 + sub_total + 6.0 }; // 8743 mtTop(1단 12 · 2단 4) + SUB_TOTAL + FP_TOP_ALIGN(6561 · 2단만)
    let mb = if one { 28.0 } else { 4.0 }; // 8743 FP_LIN 이면 4(11-23 미니 버블 띠 150 을 뺐다 -- 그 몫을 플롯·레인이 나눠 가짐)
    let ps: f64 = if w >= 1000.0 { 0.75 } else { 0.76 }; // 8573
    let trade_w = if ph { 0.0 } else { (88.0 * ps).round() }; // 8577 (휴대폰 앱: 기둥은 아래 칸 prof_geo)
    let (liq_c, dt_w, dt_g) = (if ph { 0.0 } else { (72.0 * ps).round() }, if ph { 0.0 } else { (64.0 * ps).round() }, 6.0); // 8584
    // 8816 BOOK_W: 원본 1단은 오른쪽 끝 호가 기둥(84 · 플롯 폭 < 1000 이면 64) -- 그 안 호가 막대·위 막대 계기 넷 = bookcol.rs(lib.rs 가 1단만 그린다)
    let book_w = if one && !ph { if w >= 1000.0 { 84.0 } else { 64.0 } } else { 0.0 };
    // 11-30 사용자 «호가 프로파일 너비 2배»: 맨 왼쪽 호가 띠(book.rs · trade_x0 + 4 ~ 체결·델타 − 6 = liq_c + trade_w + 2·dt_g − 2)를 그 폭만큼 더 -- 캔들 칸이 그만큼 좁아진다(원본 화면엔 이 칸이 없다)
    let book2 = if ph { 0.0 } else { liq_c + trade_w + 2.0 * dt_g - 2.0 };
    let reg_w = if ph { 0.0 } else { liq_c + trade_w + 2.0 * dt_w + book_w + 4.0 * dt_g + 2.0 + book2 }; // 8826 + 호가 띠 2배 · 휴대폰 앱 = 플롯이 폭 전부(현재가 알약은 마지막 봉 위에 겹친다)
    let cw = w - ml - mr - reg_w; // 8586
    // 12-03 펜 메모(시안 B): 2단 = 체결·델타 + 청산 기둥(블록 lb)을 차트 왼쪽으로 -- 플롯이 lb + 8 만큼 오른쪽으로 가고 오른쪽엔 호가 띠만 남는다(플롯 폭 그대로).
    //   기둥 그리기 코드는 그대로 블록 [ml, ml + lb] 안에 그리고, 좌우 반전은 lib.rs(Scene::mirror)가 한다(맨 왼쪽 = 청산). 1단은 원래 배치.
    let lb = trade_w + 2.0 * dt_w + 2.0 * dt_g;
    let (ml, e_col) = if one { (ml, w - mr - book_w + 6.0) } else { (ml + lb + 8.0, ml + lb + dt_g) }; // e_col = 원본 cBook(기둥 오른쪽 끝 기준)
    // 12-07 주식·ETF 2단만: 왼쪽 기둥과 플롯 사이 «옵션 감마» 기둥(eqopt::fp ⑦) 자리 -- 플롯이 그만큼 좁아진다(코인 = 0)
    let gam = if !one && crate::eqs::on(&cfg.unit.to_ascii_lowercase()) { EQ_GAMMA_W } else { 0.0 };
    let (ml, cw) = (ml + gam, cw - gam);
    let quad_h = if one { 108.0 } else { 172.0 }; // 8791 FP_LIN 이면 172(11-23 108 → 172 -- 리본 22 + CVD 캔들 판)
    let lane_in = if one { 0.0 } else { quad_h + 24.0 }; // 8841
    let ch = if one { h - mt - mb - quad_h - 6.0 } else { h - mt - mb }; // 8842 (LANE_IN 이면 레인은 플롯 안 · 아니면 플롯 아래 LANE_GAP 6)
    let plot_bottom = mt + ch; // 8603
    let quad_y = if one { plot_bottom + 6.0 } else { plot_bottom - lane_in + 4.0 }; // 8857
    let lane_top = if one { plot_bottom } else { quad_y - 8.0 }; // 9009

    // ── 세로 범위: 8646-8689 ── 8257 currentPrice = latestLivePriceByAsset || 마지막 종가 · panned(과거 창)면 축에 안 넣는다(8649)
    let (current, panned) = (inp.current, win.panned);
    let (mut min_p, mut max_p) = (f64::INFINITY, f64::NEG_INFINITY);
    for c in candles { min_p = min_p.min(c.low); max_p = max_p.max(c.high); }
    if current > 0.0 && !panned { min_p = min_p.min(current); max_p = max_p.max(current); }
    let q = inp.bucket;
    let (y_min, y_max) = {
        let pad = { let p = (max_p - min_p) * 0.15; if p == 0.0 || p.is_nan() { 1.0 } else { p } }; // CHART_Y_PAD_FOOTPRINT(163) · `|| 1`
        let (mut lo, mut hi) = (min_p - pad, max_p + pad);
        if lane_in > 0.0 && ch > lane_in { lo -= (hi - lo) * lane_in / (ch - lane_in); } // 8916
        if q > 0.0 && !panned { lo = (lo / q).floor() * q; hi = (hi / q).ceil() * q; } // 8678 (8679 현재가 중앙 갈래는 q > 0 이라 안 닿는다)
        if win.pan_y != 0.0 { lo += win.pan_y; hi += win.pan_y; } // 8685 세로 끌기
        (lo, hi)
    };
    let y_span = (y_max - y_min).max(1e-5);
    let slot = cw / nn; // 8700
    let bw = slot * 0.86; // 8704

    // ── 행 크기: 9040-9056 ──
    let min_row = ((y_span * 11.0 / ch) / q).ceil() * q; // 9048 FOOTPRINT_MIN_ROW_PX 11 (149)
    let row_size = q.max(min_row); // 9049 -- 12-03 원본의 0.2×ATR 바닥은 뺐다(사용자 «칸 커버리지가 너무 커 스캘핑에 비효율»: 5분봉 행이 $1~2로 묶였다)
    let row_px = row_size * ch / y_span;
    let off = q / 2.0; // 9056 행 경계 = 버킷 가장자리
    let draw_cells = if ph { bw >= 11.0 } else { bw >= 14.0 && !fp_thin(bw, slot, cfg.window) }; // 9424 (mob = fpThin · 데스크톱) · 휴대폰 = 12-10 첫 화면 24봉(봉 폭 ~14)에서도 칸 막대를 그린다(사다리 칸은 원본 반쪽 칸보다 좁아도 읽힌다)
    Geo { w, h, ml, mr, mt, mb, cw, ch, plot_bottom, quad_y, lane_top, y_min, y_max, y_span, slot, x0b, bw, row_size, off, row_px, current, draw_cells,
          trade_x0: ml + cw, trade_w, dt_w, c_tpo: e_col - dt_g - dt_w, c_del: e_col - 2.0 * (dt_g + dt_w),
          t_anc: e_col - 3.0 * dt_g - 2.0 * dt_w, x_rr: w - mr - 2.0 } // 8829 cBook = w − mr − BOOK_W + 6 · 10601
}

/// 휴대폰 앱 아래 프로파일 칸 = 두 줄(12-07 사용자: 첫 줄 호가·청산 · 둘째 줄 체결·델타 · 두 줄 모두 현재가 선): 위 틈 8 + (머리 PROF_HEAD + 몸 PROF_ROW) × 2 + 바닥 6
pub const PROF_HEAD: f64 = 36.0;
pub const PROF_ROW: f64 = 156.0;
pub const PROF_PANEL: f64 = 8.0 + 2.0 * (PROF_HEAD + PROF_ROW) + 6.0;
/// 아래 칸 가운데 가격 눈금 칸 폭(위·아래 끝 가격 · 현재가 값이 여기 가운데 정렬 -- «101234.5» 9px 가 들어가는 폭)
const PROF_GUT: f64 = 52.0;
/// 아래 칸 기하 둘: 가격 범위·행 격자는 플롯 그대로 · 세로 = 줄 · 가로 = [왼 칸 | 가운데 눈금 PROF_GUT | 오른 칸] -- 두 줄이 같은 열(왼 칸 = ml + 4 부터 · 두 칸 폭 같음).
///   첫 줄 = [호가 띠 | 청산(좌우 반전 -- lib.rs 가 뒤집는다)] · 둘째 줄 = [체결 | 델타] · 반환 셋째 = 눈금 칸 왼쪽 x
fn prof_geo(g: &Geo, h_all: f64) -> (Geo, Geo, f64) {
    let row = |k: f64| { let top = g.h + 8.0 + PROF_HEAD + k * (PROF_HEAD + PROF_ROW); (top, top + PROF_ROW) };
    debug_assert!((row(1.0).1 - (h_all - 6.0)).abs() < 1.0, "h_all = 플롯 + PROF_PANEL");
    let base = |(top, bot): (f64, f64)| Geo { mt: top, ch: bot - top, plot_bottom: bot, quad_y: bot + 6.0, lane_top: bot, row_px: g.row_size * (bot - top) / g.y_span, trade_x0: g.ml, ..g.clone() };
    let cw = ((g.w - g.ml - g.mr - 8.0 - PROF_GUT) / 2.0).floor(); // 한 칸 폭
    let gx = g.ml + 4.0 + cw;
    // book::span = trade_x0 + 4 ~ (t_anc − trade_w) − 6 · liqcol::col = (c_tpo, dt_w) -- 청산 막대·바닥선은 칸 너머 ~6 까지 그려져 그만큼 좁힌다
    let a = Geo { trade_w: 0.0, dt_w: cw - 6.0, c_tpo: gx + PROF_GUT, c_del: gx, t_anc: gx + 6.0, ..base(row(0.0)) };
    // profile::cols = (t_anc − trade_w, 가운데, c_tpo) -- 체결은 가운데에서 왼쪽으로 · 델타는 scene 이 눈금 칸만큼 오른쪽으로 민다
    let b = Geo { trade_w: cw, dt_w: cw, t_anc: gx, c_del: gx, c_tpo: gx + PROF_GUT, ..base(row(1.0)) };
    (a, b, gx)
}
/// 줄 하나의 머리 글(두 칸 왼쪽 끝) · 가운데 눈금 칸(위·아래 끝 가격 · 현재가 값 = 선 높이 그대로)·현재가 선(두 칸에 실선 -- 가격이 움직이면 같이 움직인다 · 차트와 같은 범위)
fn prof_spine(p: &Geo, dp: usize, gx: f64, heads: [&str; 2]) -> Vec<Prim> {
    let (xr, mid) = (gx + PROF_GUT, gx + PROF_GUT / 2.0);
    let t = |y: f64, v: f64, c: Col, wt: u16| Prim::Mono { x: mid, y, s: crate::data::to_fixed(v, dp), size: 11.0, wt, c, a: 1.0, anchor: Anchor::Middle, halo: false, clip: Clip::No };
    let rule = |x: f64| Prim::Line { pts: vec![[x, p.mt], [x, p.plot_bottom]], c: Col::SoftLine, a: 1.0, lw: 1.0, dash: None, clip: Clip::No };
    let mut v = vec![Prim::Rect { x: p.ml, y: p.mt - 30.5, w: p.w - p.mr - p.ml, h: 1.0, c: Col::Line, a: 1.0, rx: 0.0, clip: Clip::No }, rule(gx), rule(xr)];
    for (x, s) in [p.ml + 4.0, xr].into_iter().zip(heads) { v.push(Prim::Text { x, y: p.mt - 8.0, s: s.into(), size: 12.0, wt: 700, c: Col::Muted, a: 1.0, anchor: Anchor::Start, halo: true, clip: Clip::No }); }
    let y = p.y_at(p.current);
    let on = p.current > 0.0 && y > p.mt && y < p.plot_bottom;
    for (ty, val) in [(p.mt + 9.0, p.y_max), (p.plot_bottom - 2.0, p.y_min)] { if !on || (ty - 3.0 - y).abs() > 12.0 { v.push(t(ty, val, Col::Muted, 600)); } } // 현재가 값과 겹치면 끝 눈금을 뺀다
    if on {
        for (x0, x1) in [(p.ml, gx), (xr, p.w - p.mr)] { v.push(Prim::Line { pts: vec![[x0, y], [x1, y]], c: Col::Ink, a: 0.85, lw: 1.0, dash: None, clip: Clip::No }); }
        v.push(t((y + 3.0).clamp(p.mt + 9.0, p.plot_bottom - 2.0), p.current, Col::Ink, 700));
    }
    v
}

/// 9403-9405 fpThin: 창이 12봉 넘고 칸 반쪽이 5px 밑
/// 12-05 사다리 칸 숫자가 들어가는 봉 폭(숫자 28 + 막대 -- 12-11 부터 숫자는 휴대폰만) -- view::fit_qty 도 이 값으로 창을 고른다
pub const LADDER_NUM_BW: f64 = 56.0;
/// 12-07 주식·ETF 옵션 감마 기둥 폭(시안 A ⑦)
pub const EQ_GAMMA_W: f64 = 66.0;

fn fp_thin(bw: f64, slot: f64, window: f64) -> bool {
    let fpc_wc = 3f64.max(8f64.min(slot * 0.14)); // 9403
    window > 12.0 + 1e-6 && 2f64.max((bw - fpc_wc - 2.0) / 2.0 - 0.5) < 5.0
}

/// 격자: 8983-8984 (가격 눈금 글자는 2026-09-09 에 없앴다 -- 선만)
fn grid(g: &Geo) -> Vec<Prim> {
    axis_ticks(g.y_min, g.y_max, 6.0).into_iter().map(|v| g.y_at(v)).filter(|&y| y >= g.mt && y <= g.plot_bottom)
        .map(|y| { let x0 = g.cols_left().map_or(g.ml, |b| b.0); Prim::Rect { x: x0, y: y - 0.5, w: g.w - g.mr - x0, h: 1.0, c: Col::Line, a: 0.82, rx: 0.0, clip: Clip::No } }).collect() // cvHLine 8191 · 12-03 왼쪽 기둥 밑까지
}

/// 시간축: 8993-9034 (svg 층)
fn time_axis(g: &Geo, candles: &[Candle], tz_off_min: i64, one: bool, panned: bool, measure: &dyn Fn(&str, f64, u16) -> f64) -> Vec<Prim> {
    let (ml, cw, slot, bw, h, mb) = (g.ml, g.cw, g.slot, g.bw, g.h, g.mb);
    let last = candles.len() - 1;
    let dated = last > 0 && candles[last].time - candles[0].time >= 86_400;
    let min_tick_px = 52.0 * if dated { 1.7 } else { 1.0 };
    let bar_sec = if candles.len() > 1 { candles[1].time - candles[0].time } else { 300 };
    let tz = tz_off_min * 60;
    let tick_sec = [300, 600, 900, 1800, 3600, 7200, 10800, 14400, 21600, 43200, 86400, 172_800, 345_600].into_iter()
        .find(|&qq| qq % bar_sec == 0 && (qq / bar_sec) as f64 * slot >= (cw / 7.0).max(min_tick_px)).unwrap_or(604_800); // 좁은 플롯(휴대폰 앱 · cw < 364)에서 글자가 겹치지 않게 -- 데스크톱 플롯(cw/7 ≥ 52)은 그대로
    let mut idx: Vec<usize> = vec![];
    for (i, c) in candles.iter().enumerate() {
        let x = g.x_at(i) + bw / 2.0;
        if x >= ml && x <= ml + cw && (c.time - tz) % tick_sec == 0 { idx.push(i); }
    }
    if !panned && !idx.contains(&last) { // 9004 실시간일 때만 최신 봉 시각도
        match idx.last() {
            Some(&p) if g.x_at(last) - g.x_at(p) < min_tick_px => { *idx.last_mut().unwrap() = last; }
            _ => idx.push(last),
        }
    }
    let mut svg = vec![];
    for i in idx {
        let x = g.x_at(i) + bw / 2.0;
        let (y1, y2, ty) = if one { (h - mb, h - mb + 5.0, h - mb + 21.0) } else { (h - mb - 19.0, h - mb - 16.0, h - mb - 3.0) }; // 9258-9264 플롯 안 바닥이면 글자 위 짧은 눈금
        svg.push(Prim::Line { pts: vec![[x, y1], [x, y2]], c: Col::Line, a: 1.0, lw: 1.0, dash: None, clip: Clip::No });
        let t = candles[i].time - tz;
        let mut s = format!("{:02}:{:02}", t.rem_euclid(86_400) / 3600, t.rem_euclid(3600) / 60);
        if dated { let (m, d) = month_day(t.div_euclid(86_400)); s = format!("{m}/{d} {s}"); }
        let tw = measure(&s, 13.0, 700);
        let x = if g.cw < 560.0 { x.min(g.ml + g.cw - 2.0 - tw / 2.0) } else { x }; // 좁은 플롯(폰): 마지막 글이 오른쪽 끝에서 잘리지 않게
        svg.push(Prim::Text { x: x.max(2.0 + tw / 2.0), y: ty, s, size: 13.0, wt: 700, c: Col::Muted, a: 1.0, anchor: Anchor::Middle, halo: false, clip: Clip::No });
    }
    svg
}

/// 풋프린트 봉 9040-9587: 칸(행 → [매수, 매도]) · 옆 캔들 · 델타 글자 · POC 선 → (fg 층, 봉별 POC 행)
fn bars(g: &Geo, candles: &[Candle], bar_rows: &[BTreeMap<i64, [f64; 2]>], window: f64, dense: bool, phone: bool) -> (Vec<Prim>, Vec<Option<i64>>) {
    let (mt, ch, plot_bottom, slot, bw, row_px, draw_cells) = (g.mt, g.ch, g.plot_bottom, g.slot, g.bw, g.row_px, g.draw_cells);
    let x_at = |i: usize| g.x_at(i);
    let y_at = |v: f64| g.y_at(v);
    let row_lo = |k: i64| g.row_lo(k);
    let mut fg: Vec<Prim> = vec![];
    let fpc_wc = 3f64.max(8f64.min(slot * 0.14)); // 9403
    let fp_thin = fp_thin(bw, slot, window);
    let fpc = bw >= 14.0 || fp_thin; // 9405 "C"
    let mob = fp_thin; // 9410 (데스크톱)
    let fpc_w = if fpc { if fp_thin { bw } else { fpc_wc } } else { 0.0 }; // 9412
    let fpc_gap = if fpc { 2.0 } else { 0.0 };
    let half = 2f64.max((bw - fpc_w - fpc_gap) / 2.0 - 0.5); // 9413
    struct Info { poc: Option<i64>, buy: f64, sell: f64, low: Option<i64> }
    let info = |rows: &BTreeMap<i64, [f64; 2]>| { // 9443 barInfo -- 같은 최대면 먼저 나온(낮은) 행
        let (mut poc, mut pv, mut buy, mut sell) = (None, 0.0, 0.0, 0.0);
        for (&k, c) in rows { buy += c[0]; sell += c[1]; if c[0] + c[1] > pv { pv = c[0] + c[1]; poc = Some(k); } }
        Info { poc, buy, sell, low: rows.keys().next().copied() }
    };
    let delta_font = if bw >= 34.0 { 11.0 } else { 9.0 }; // 9490
    let mut delta_boxes: Vec<(f64, f64, f64)> = vec![]; // x1, x2, y
    let mut deltas: Vec<Prim> = vec![];
    let mut bumped = 0usize;
    let mut poc_pts: Vec<[f64; 2]> = vec![];
    let mut pocs: Vec<Option<i64>> = vec![];
    // 9453 denseCandle(봉 칸 8px 밑): 심지 + 채운 몸통(폭 = fpThin 이면 봉 폭 · 4px 이상이면 60% · 아니면 80%)
    let dense_candle = |out: &mut Vec<Prim>, x: f64, o: f64, h_: f64, l: f64, c: f64, fw: f64| {
        let col = if c >= o { Col::Good } else { Col::Bad };
        let cxm = x + bw / 2.0;
        let (y_t, y_b, a, b) = (y_at(o.max(c)), y_at(o.min(c)), y_at(h_), y_at(l));
        out.push(Prim::Rect { x: cxm - 0.5, y: a.min(b), w: 1.0, h: (b - a).abs(), c: col, a: 1.0, rx: 0.0, clip: Clip::Plot }); // cvVLine
        out.push(Prim::Rect { x: cxm - fw / 2.0, y: y_t, w: fw, h: (y_b - y_t).max(1.0), c: col, a: 1.0, rx: 0.0, clip: Clip::Plot });
    };
    let dense_fw = if fp_thin { 0.6f64.max(bw) } else if slot >= 4.0 { 3f64.max(bw * 0.6) } else { 0.6f64.max(bw * 0.8) };
    // 9536 1px 밑 봉 합치기: 같은 픽셀 열(round(x + bw/2))의 봉 = 첫 시가·고저·끝 종가 한 캔들(넣은 순서)
    let mut dense_col: Vec<(i64, [f64; 4])> = vec![];
    for (i, rows) in bar_rows.iter().enumerate() {
        let (c, x, inf) = (&candles[i], x_at(i), info(rows));
        pocs.push(inf.poc);
        if let Some(k) = inf.poc { // 9531 pocPt
            let py = y_at(row_lo(k + 1));
            if !(py + row_px < mt || py > mt + ch) { poc_pts.push([x + bw / 2.0, py + row_px / 2.0]); }
        }
        if dense && slot < 1.0 { // 9545
            let k = (x + bw / 2.0 + 0.5).floor() as i64;
            match dense_col.iter_mut().find(|e| e.0 == k) {
                Some(e) => { e.1[1] = e.1[1].max(c.high); e.1[2] = e.1[2].min(c.low); e.1[3] = c.close; }
                None => dense_col.push((k, [c.open, c.high, c.low, c.close])),
            }
        } else if dense { dense_candle(&mut fg, x, c.open, c.high, c.low, c.close, dense_fw); }
        let color = if c.close >= c.open { Col::Good } else { Col::Bad };
        let (y_t, y_b) = (y_at(c.open.max(c.close)), y_at(c.open.min(c.close)));
        // 12-05 사용자 «사진 1 사다리 + 꼬리 시안 3(1d)»: 칸마다 델타(매수 − 매도) 숫자 + 델타 막대 · 노란 칸 = POC · 뒤에 몸통 실루엣 · 실제 고가·저가 T자 꼬리
        //   (원본 app.js 의 매도|캔들|매수 반쪽 칸 · 칸 수량은 이 화면에서 뺐다 -- 수량은 호버 툴팁 · 불균형 줄은 stack 이 그대로 그린다)
        if !dense && draw_cells {
            let num_w = if phone && bw >= LADDER_NUM_BW && i + 1 == bar_rows.len() { 28.0 } else { 0.0 }; // 12-09 진단 M2: 휴대폰 = 마지막 봉만 숫자(나머지는 막대만)
            // 12-11 펜 메모(시안 D): 데스크톱 왼쪽 = 숫자 대신 칸 거래량(매수 + 매도) 면 그래프 · 봉 안 최대 칸(POC) = 끝 + 노란 점 · 오른쪽 델타 막대와 자가 다르다
            let vol_w = if !phone && bw >= 24.0 { (bw * 0.46).floor() } else { 0.0 };
            let left_w = num_w + vol_w; // 둘 중 하나만 > 0
            let bar_x = x + left_w + if left_w > 0.0 { 5.0 } else { 3.0 };
            let bar_w = (x + bw - bar_x).max(2.0);
            let (poc_w, tee) = if vol_w > 0.0 { (0.0, 5.0) } else if phone && bw < 20.0 { (3.0, 3.0) } else { (6.0, 5.0) }; // 좁은 봉(휴대폰 24봉): POC 칸·꼬리 T 를 줄여 델타 막대에 폭을 준다
            fg.push(Prim::Rect { x: x - 3.0, y: y_t, w: bw + 6.0, h: (y_b - y_t).max(2.0), c: color, a: 0.10, rx: 0.0, clip: Clip::Plot });
            fg.push(Prim::StrokeRect { x: x - 2.5, y: y_t + 0.5, w: bw + 5.0, h: (y_b - y_t).max(2.0) - 1.0, c: color, a: 0.55, lw: 1.0, clip: Clip::Plot });
            let dmax = rows.values().map(|v| (v[0] - v[1]).abs()).fold(1e-9, f64::max);
            let nf = 9f64.min(row_px - 1.5);
            for (&key, cell) in rows {
                let y_top = y_at(row_lo(key + 1));
                if y_top + row_px < mt || y_top > mt + ch { continue; }
                let d = cell[0] - cell[1];
                let col = if d > 0.0 { Col::Good } else if d < 0.0 { Col::Bad } else { Col::Muted };
                let h = (row_px - 1.0).max(1.0);
                fg.push(Prim::Rect { x: bar_x, y: y_top + 0.5, w: (d.abs() / dmax * (bar_w - poc_w - 1.0)).max(1.5), h, c: col, a: 0.9, rx: 0.0, clip: Clip::Plot });
                if num_w > 0.0 && row_px >= 8.0 {
                    let s = format!("{}{}", if d < 0.0 { "−" } else { "" }, fmt_qty(d.abs()));
                    fg.push(Prim::Text { x: x + num_w, y: y_top + row_px / 2.0 + nf * 0.36, s, size: nf, wt: 400, c: Col::Text, a: 0.82, anchor: Anchor::End, halo: false, clip: Clip::Plot });
                }
                if poc_w > 0.0 && Some(key) == inf.poc { fg.push(Prim::Rect { x: bar_x + bar_w - poc_w, y: y_top + 1.5, w: poc_w, h: (h - 2.0).max(1.0), c: Col::Rgb(230, 211, 110), a: 1.0, rx: 0.0, clip: Clip::Plot }); }
            }
            if vol_w > 0.0 { vol_area(&mut fg, &|k| y_at(row_lo(k + 1)), rows, inf.poc, bar_x - 5.0, vol_w); }
            let cx = bar_x - 2.5;
            for (lw, cc) in [(4.0, Col::ChartBg), (2.0, color)] {
                for (p, q) in [(c.high, y_t), (c.low, y_b)] {
                    let yp = y_at(p);
                    fg.push(Prim::Line { pts: vec![[cx, yp], [cx, q]], c: cc, a: 1.0, lw, dash: None, clip: Clip::Plot });
                    fg.push(Prim::Line { pts: vec![[cx - tee, yp], [cx + tee, yp]], c: cc, a: 1.0, lw, dash: None, clip: Clip::Plot });
                }
            }
        } else if dense {
        } else if fpc {
            let cx0 = if mob { x + (bw - fpc_w) / 2.0 } else { x + half + 1.0 + fpc_gap / 2.0 };
            let cxm = cx0 + fpc_w / 2.0;
            let (a, b) = (y_at(c.high), y_at(c.low));
            fg.push(Prim::Rect { x: cxm - 0.5, y: a.min(b), w: 1.0, h: (b - a).abs(), c: color, a: 1.0, rx: 0.0, clip: Clip::Plot }); // cvVLine 8190
            fg.push(Prim::Rect { x: cx0, y: y_t, w: fpc_w, h: (y_b - y_t).max(1.0), c: color, a: 1.0, rx: if fpc_w >= 5.0 { 1.0 } else { 0.0 }, clip: Clip::Plot });
        } else {
            let (a, b) = (y_at(c.high), y_at(c.low));
            fg.push(Prim::Rect { x: x + bw / 2.0 - 0.5, y: a.min(b), w: 1.0, h: (b - a).abs(), c: color, a: 0.5, rx: 0.0, clip: Clip::Plot });
            fg.push(Prim::StrokeRect { x, y: y_t, w: bw, h: (y_b - y_t).max(1.0), c: color, a: 0.6, lw: 1.0, clip: Clip::Plot });
        }
        // 9746-9768 델타 글자 자리(겹치면 두 줄씩 내림 -- 사슬) · 11-23 둘째 줄 = 델타 ÷ (매수 + 매도) %
        if inf.buy + inf.sell > 0.0 && !dense {
            let delta = inf.buy - inf.sell;
            let (pf, dh) = (delta_font - 1.0, 2.0 * delta_font + 1.0); // DH = deltaFont + 2 + pf
            let cells_bottom = inf.low.map_or(y_at(c.low), |k| y_at(row_lo(k)));
            let mut dy = (plot_bottom - 3.0 - pf - 2.0).min(cells_bottom.max(y_at(c.low)) + 13.0);
            let label = format!("{}{}", if delta >= 0.0 { "+" } else { "−" }, fmt_qty(delta.abs()));
            let pct = 100.0 * delta / (inf.buy + inf.sell);
            let label2 = format!("{}{}%", if pct >= 0.0 { "+" } else { "−" }, to_fixed(pct.abs(), if pct.abs() >= 10.0 { 0 } else { 1 }));
            let half_w = label.encode_utf16().count().max(label2.encode_utf16().count()) as f64 * delta_font * 0.34 + 2.0; // JS .length = UTF-16 단위
            let (cxd, dy0) = (x + bw / 2.0, dy);
            for _ in 0..6 {
                let mut hit = false;
                for b in delta_boxes.iter().rev() {
                    if hit || b.1 + 26.0 < cxd - half_w { break; }
                    hit = (b.2 - dy).abs() < dh + 1.0 && cxd + half_w > b.0 && cxd - half_w < b.1;
                }
                if !hit || dy + dh + 2.0 > plot_bottom - 3.0 { break; }
                dy += dh + 2.0;
            }
            delta_boxes.push((cxd - half_w, cxd + half_w, dy));
            if dy != dy0 { bumped += 1; }
            let col = if delta >= 0.0 { Col::Good } else { Col::Bad };
            deltas.push(Prim::Text { x: cxd, y: dy, s: label, size: delta_font, wt: 700, c: col, a: 1.0, anchor: Anchor::Middle, halo: false, clip: Clip::Plot });
            deltas.push(Prim::Text { x: cxd, y: dy + pf + 2.0, s: label2, size: pf, wt: 400, c: col, a: 0.8, anchor: Anchor::Middle, halo: false, clip: Clip::Plot });
        }
    }
    for (k, [o, h_, l, c]) in dense_col { dense_candle(&mut fg, k as f64 - bw / 2.0, o, h_, l, c, 1.0); } // 9554 합친 캔들 = 그 픽셀 열 한 칸
    // 9567 전부 아니면 전무(밀려난 글자가 30% 넘으면 안 그린다)
    if !deltas.is_empty() && bumped as f64 / (deltas.len() / 2) as f64 <= 0.3 { fg.append(&mut deltas); }
    // 9578-9587 봉별 POC 선(한 봉 넘게 벌어지면 끊는다) · lineSt("poc") = 1.5 · 실선 · amber · 불투명 0.75 · 둥근 이음
    let mut seg: Vec<[f64; 2]> = vec![];
    let poc_line = |pts: Vec<[f64; 2]>| Prim::Line { pts, c: Col::Amber, a: 0.75, lw: 1.5, dash: None, clip: Clip::Plot };
    let poc_pts = if crate::inp::line_on("poc") { poc_pts } else { vec![] }; // 지표 팝업 «POC 선»(inp.rs mcLine)
    for (i, p) in poc_pts.iter().enumerate() {
        if i > 0 && p[0] - poc_pts[i - 1][0] > bw * 1.8 {
            if seg.len() > 1 { fg.push(poc_line(std::mem::take(&mut seg))); }
            seg.clear();
        }
        seg.push(*p);
    }
    if seg.len() > 1 { fg.push(poc_line(seg)); }
    (fg, pocs)
}

/// 봉 왼쪽 거래량 면(12-11 시안 D · top(k) = 행 k 의 윗변): 행 가운데마다 점 하나(빈 행 = 0) · 위·아래 끝 행 가장자리에서 0 · 바닥선 x = lx 에서 왼쪽으로 · 가장 큰 칸 = w
fn vol_area(out: &mut Vec<Prim>, top: &dyn Fn(i64) -> f64, rows: &BTreeMap<i64, [f64; 2]>, poc: Option<i64>, lx: f64, w: f64) {
    let (Some(&k0), Some(&k1), Some(poc)) = (rows.keys().next(), rows.keys().next_back(), poc) else { return };
    let mid = |k: i64| (top(k) + top(k - 1)) / 2.0;
    let vmax = rows[&poc][0] + rows[&poc][1];
    let mut p = vec![[lx, top(k1)]];
    p.extend((k0..=k1).rev().map(|k| [lx - rows.get(&k).map_or(0.0, |c| (c[0] + c[1]) / vmax * w), mid(k)]));
    p.push([lx, top(k0 - 1)]);
    let mut pts = vec![p[0]];
    for q in p.windows(2) {
        for i in 1..=4 { // 완만한 이음(코사인 -- 두 점의 값을 넘지 않는다)
            let t = i as f64 / 4.0;
            pts.push([q[0][0] + (q[1][0] - q[0][0]) * (1.0 - (t * std::f64::consts::PI).cos()) / 2.0, q[0][1] + (q[1][1] - q[0][1]) * t]);
        }
    }
    out.push(Prim::AreaX { pts: pts.clone(), base: lx, c: Col::Muted, a: 0.34, clip: Clip::Plot });
    out.push(Prim::Line { pts, c: Col::Muted, a: 0.95, lw: 1.3, dash: None, clip: Clip::Plot });
    out.push(Prim::Circle { x: lx - w, y: mid(poc), r: 2.6, c: Col::Rgb(230, 211, 110), a: 1.0, clip: Clip::Plot });
}

/// 현재가 알약: 10476-10528 (데스크톱 풋프린트 = 프로파일 오른쪽 끝에 오른쪽 정렬 · 채운 알약 · 14px 800 · 고정폭 숫자)
fn pill(g: &Geo, shown: f64, real_y: f64, dp: usize, pill_w: &dyn Fn(f64, usize) -> f64, measure: &dyn Fn(&str, f64, u16) -> f64) -> Vec<Prim> {
    let (mt, plot_bottom) = (g.mt, g.plot_bottom);
    let label_y = (mt + 9.0).max((plot_bottom - 9.0).min(real_y.max(mt + 9.0).min(plot_bottom - 9.0))); // declutterTagY 10351 + 10408
    let s0 = to_fixed(shown, dp); // fmtNum(v, pxDp()) · 10499 font-variant-numeric: tabular-nums
    let s = tnum(&s0);
    let tw = measure(&s, 14.0, 800);
    let bw0 = pill_w(tw, s0.len()); // pillW 4418
    // 12-03 사용자 «현재가 라벨이 호가 프로파일을 가린다 → 왼쪽 청산 프로파일로»: 기둥이 왼쪽(시안 B)이면 알약 = 왼쪽 블록 왼쪽 끝(청산 기둥 위)
    let x0 = g.cols_left().map_or(g.x_rr - bw0, |b| b.0);
    let mut pill = vec![
        Prim::Rect { x: x0, y: label_y - 9.0, w: bw0, h: 18.0, c: Col::Ink, a: 1.0, rx: 9.0, clip: Clip::No },
        Prim::Text { x: x0 + bw0 - 9.0, y: label_y + 4.5, s, size: 14.0, wt: 800, c: Col::OnFill, a: 1.0, anchor: Anchor::End, halo: false, clip: Clip::No },
    ];
    // 2026-11-29 마이크로 = 알약 테두리색(사용자 시안 B · book.rs qi_now · bookTicker |QI| ≥ 문턱 · 1~15초 앞 방향): 초록 = 매수 호가가 두껍다 · 진하기 = 세기
    if let Some(qi) = crate::book::qi_now() {
        pill.insert(0, Prim::Rect { x: x0 - 2.5, y: label_y - 11.5, w: bw0 + 5.0, h: 23.0, c: if qi > 0.0 { Col::Good } else { Col::Bad }, a: 0.4 + 0.6 * qi.abs().min(1.0), rx: 11.5, clip: Clip::No });
    }
    pill
}

/// font-variant-numeric: tabular-nums -- Pretendard 는 고정폭 숫자(tnum)를 U+E071~E07A 로도 싣는다(cmap 확인) · egui 는 오픈타입 기능을 못 켜서 글자를 바꾼다
pub fn tnum(s: &str) -> String {
    s.chars().map(|c| match c.to_digit(10) { Some(d) => char::from_u32(0xE071 + d).unwrap(), None => c }).collect()
}

#[cfg(test)]
mod t {
    use super::*;
    #[test]
    fn vol_area_stays_inside() { // POC 칸만 왼쪽 끝(lx − w)에 닿고 · 빈 행·양 끝 = 바닥선 · y 는 내려가기만
        let rows = BTreeMap::from([(1, [1.0, 1.0]), (2, [6.0, 2.0]), (4, [1.0, 3.0])]);
        let mut out = vec![];
        vol_area(&mut out, &|k| 100.0 - 10.0 * k as f64, &rows, Some(2), 50.0, 20.0);
        let Prim::AreaX { pts, .. } = &out[0] else { panic!() };
        assert!(pts.iter().all(|q| (30.0 - 1e-9..=50.0 + 1e-9).contains(&q[0])) && pts.windows(2).all(|w| w[1][1] >= w[0][1]));
        let at = |y: f64| pts.iter().find(|q| (q[1] - y).abs() < 1e-9).unwrap()[0];
        assert_eq!((pts[0], pts[pts.len() - 1]), ([50.0, 60.0], [50.0, 100.0]));
        assert!((at(85.0) - 30.0).abs() < 1e-9 && (at(75.0) - 50.0).abs() < 1e-9 && (at(65.0) - 40.0).abs() < 1e-9);
        assert!(matches!(out[2], Prim::Circle { x, y, .. } if x == 30.0 && y == 85.0));
    }
    #[test]
    fn ticks_and_dates() {
        assert_eq!(axis_ticks(0.0, 10.0, 4.0), vec![0.0, 5.0, 10.0]);
        assert_eq!(month_day(0), (1, 1));
        assert_eq!(month_day(1_795_156_500 / 86_400), (11, 20)); // 2026-11-20 (UTC)
    }
}
