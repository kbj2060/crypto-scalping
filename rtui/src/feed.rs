//! 자료가 들어오는 자리 하나: 캔들 이력 · 풋프린트(묻기/밀기) · 1주일 · 바이낸스 @trade(형성 봉 칸·현재가). 순수 상태 기계 -- 입출력은 부르는 쪽(웹: index.html 의 얇은 접착 · 시험: examples/feed_replay.rs).
//! 줄 번호 = dashboard/live/app.js(이 작업 시점). 시각은 전부 부르는 쪽이 넣는다(now_ms = Date.now()).
//! 옮기지 않은 것: SSE(/api/events) 시세 -- 지금 화면은 1초마다 서버 시세로 latestLivePrice 를 덮는다(2263). WS 가 살아 있으면 다음 체결이 곧 다시 덮어 쓰는 값이라 뺐다.
//!   formingVwap·lvol(형성 봉 VWAP -- 이 카드는 VWAP 선을 안 그린다) · 코인 바꾸기(이 페이지는 ?asset= 하나).
use crate::data::{Candle, Footprint, FpBar, LiqBar, LiqHist, MarketHistory, Week, iso_sec};
use crate::view::CHART_PAN_BARS;
use std::collections::BTreeMap;

/// 풋프린트가 들어오는 길. Poll = 지금 서버 /api/footprint?since= (FOOTPRINT_POLL_MS) + 바이낸스 @trade 직결
/// · Push = rtcore 허브(urls.hub · 구독 → 스냅숏 + 증분) 하나: 풋프린트 밀기(apply_push) + 체결(Trade 사건)이 같은 소켓으로 온다. 캔들 이력·1주일은 둘 다 묻기.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Source { Poll, Push }

/// 주소 한 곳. api = 같은 출처 앞붙이("" = 지금 페이지 출처) · trade_ws = {sym} 자리에 소문자 심볼 · hub = rtcore 허브("/" 로 시작하면 접착이 지금 페이지 출처의 ws(s):// 로 바꾼다)
pub struct Urls { pub api: String, pub trade_ws: String, pub hub: String }
impl Default for Urls {
    fn default() -> Self { Self { api: String::new(), trade_ws: "wss://fstream.binance.com/public/ws/{sym}@trade".into(), hub: "/rt".into() } }
}

/// 부르는 쪽이 할 일(웹 접착이 fetch·WebSocket 으로 바꾼다 · 응답은 on_* 로 되돌려 준다)
#[derive(Debug, PartialEq, serde::Serialize)]
pub enum Req { Get { kind: Kind, url: String }, WsOpen(String), WsClose, /** 열린(또는 열리는 중인) 소켓에 보낼 글 -- 허브 구독 */ WsSend(String) }
#[derive(Debug, PartialEq, Clone, Copy, serde::Serialize)]
pub enum Kind { Footprint, History, Week, LiqSig, Liq, LiqTail, /** 5529 /api/oi-5m(레인 리본 신규·정리) */ Oi, Mc, Acct, LiqTab, LiqMap, DirShort, PredRec, /** ⑤ 나머지 칸(fc.rs) -- Feed::fc 차례 */ Trend, Dir4h, Band, Radar, /** /api/trend-tex(하락의 결 행 · 12-03) */ Tex, /** /api/mfe4h(4h 최대 이익 행 · 12-09) */ Mfe, LiqAll, LiqBars, /** /api/acct-seq 긴 대기(체결 번호 · 12-10) */ AcctSeq,
    /** News 카드 + ⑤ 다음 24시간(news.rs): /api/news · market-context · gex · macro-calendar */ News, NewsMc, NewsGex, NewsCal,
    /** 왼쪽 위 «지표 방향» 판(dirb.rs): /api/situation */ Situation,
    /** 풋프린트 머리 작은 칸(head.rs): /api/state · session-alerts · macro-spikes */ HeadState, HeadAlert, HeadSpk,
    /** Account 카드(acc.rs): /api/binance-account · /api/cycle-path */ AccAcct, AccPath,
    /** 일봉·4시간봉 풋프린트(fpd.rs): /api/footprint-{daily|4h} · /cells · /heat · /api/footprint-daily/xcvd */ FpdDays, FpdCells, FpdHeat, FpdX,
    /** 일봉 오른쪽 벽 «청산 대기»(fpd.rs): /api/position-profile */ FpdPp,
    /** 호가 띠 «지금» 저울(book.rs · 2026-11-29): /api/tilt */ Tilt, /** 연구 S 등급 칩(sg.rs · 12-14): /api/bookdepth · /api/tilt?asset=btc */ SgBook, SgTilt,
    /** 1분봉 풋프린트(fp1m.rs): /api/footprint?tf=1m */ Fp1m,
    /** 5분 호가 요약 덧그림(ob5m.rs): /api/ob5m */ Ob5m,
    /** 차트 겹침(ovl.rs): /api/trend · /api/swing-lines · /api/situation · /api/trend-tex(하락의 결) */ OvlTrend, OvlSwing, OvlSit, OvlTex,
    /** 체결 버블(bbm.rs): /api/bubble-tape · /api/flow/heatmap 1초판·2초판 */ BbmTape, BbmHeatF, BbmHeatC,
    /** 틱 보기(tick.rs): /api/tick-bars */ TickBars,
    /** 알림 센터 아이스버그 칩(ice.rs): /api/iceberg */ Ice,
    /** Macro Trend(mt.rs): /api/macro-trend · macro-today · treasury-futures?h=24 · xyz100 · macro-calendar */ MtTrend, MtToday, MtTreas, MtXyz, MtCal, /** Option 카드(opt.rs) */ Gex, Smile,
    /** 풋프린트 오른쪽 기둥(liqcol.rs · book.rs): 청산 지도 1·7·30일 · 호가 히트맵 */ FplMap1, FplMap7, FplMap30, Book, /** 틱 보기 바닥 긴 호가 띠(book.rs · 12-01 시안): cols 900 × agg 8 */ BookLong, /** 그 띠를 확대했을 때 보이는 창만 촘촘히(book::tick_fine) */ BookFine, /** 1단 호가 기둥·막대 계기(bookcol.rs): /api/flow/heatmap mode=rows */ BookCol }

/// 145 FOOTPRINT_POLL_MS · 148 FOOTPRINT_STALE_BARS · 38 CANDLE_HISTORY_POLL_MS · 1680 CHART_MAX_CANDLES · 4400 FAST_PRICE_MIN_INTERVAL_MS · 2224 FOOTPRINT_RENDER_MIN_INTERVAL_MS · 6638 FP_WEEK_REFRESH_MS
const FP_POLL_MS: f64 = 400.0;
const FP_STALE_BARS: f64 = 2.0;
const HIST_POLL_MS: f64 = 300_000.0;
const CHART_MAX_CANDLES: usize = 200;
const FAST_PRICE_MS: f64 = 80.0;
const RENDER_GATE_MS: f64 = 400.0;
const WEEK_REFRESH_MS: f64 = 6.0 * 3600e3;
const LIQ_POLL_MS: f64 = 60_000.0; // 1653 LIQUIDATION_5M_POLL_MS
const MARKET_CTX_POLL_MS: f64 = 1000.0; // 6116
const LIQ_TAIL_MS: f64 = 2000.0;   // 3204 LIQ_5M_TAIL_POLL_MS
const ACCT_POLL_MS: f64 = 10_000.0; // 1649 BINANCE_ACCOUNT_POLL_MS

/// 12-10 체결 밀기: rtserve /api/acct-seq?after=N 은 체결 번호(rtorder 가 체결 뒤 계좌를 새로 읽고 올린다)가 N 과 달라지는 순간 답한다(아니면 15초).
/// 답 → 번호가 바뀌었으면 계좌를 바로 다시 묻고 · 또 건다. 손익절 체결 뒤 선·손익이 10초 조회를 기다리며 남던 것. 웹 feed(계좌 칸)와 앱(rtapp)이 같이 쓴다.
#[derive(Default)]
pub struct SeqWait { seq: Option<i64>, busy: bool, retry_at: f64 }
impl SeqWait {
    /// 걸 차례면 경로(답 기다리는 중·실패 5초 쉼이면 None)
    pub fn due(&mut self, now: f64) -> Option<String> {
        if self.busy || now < self.retry_at { return None; }
        self.busy = true;
        Some(self.seq.map_or("/api/acct-seq".into(), |s| format!("/api/acct-seq?after={s}")))
    }
    /// 답 · true = 번호가 바뀜(계좌를 지금 다시 물을 것) -- 첫 답은 기준만
    pub fn on(&mut self, body: Option<&str>, now: f64) -> bool {
        self.busy = false;
        let Some(s) = body.and_then(|b| serde_json::from_str::<serde_json::Value>(b).ok()).and_then(|v| v["seq"].as_i64()) else { self.retry_at = now + 5000.0; return false };
        self.seq.replace(s).is_some_and(|p| p != s)
    }
}
const DIR_SHORT_POLL_MS: f64 = 60_000.0; // 5718 · 5915 PRED_RECORD_POLL_MS 도 같다
const LIQ_TAB_MS: f64 = 600_000.0; // liq_tab.js 9 DATA_POLL_MS
const LIQ_MAP1_MS: f64 = 30_000.0; // 1672 LIQUIDATION_MAP_POLL_MS
const LIQ_TIERS_MS: f64 = 60_000.0; // liq_profile.js 13 fetchExt
const BAR: i64 = 300; // CHART_CANDLE_MIN 5 × 60

/// 4471 footprintLive -- 브라우저가 쌓는 형성 봉 칸. cells: 키 = roundHalfEven(가격/칸 폭) → [매수, 매도, 고래매수, 고래매도, 리테일매수, 리테일매도]
pub struct Live {
    pub bar_start: i64, pub since: f64, pub bucket: f64, pub cells: BTreeMap<i64, [f64; 6]>,
    order_qty: f64, order_at: Option<(f64, bool, f64)>, order_last_ms: f64, order_last_tid: i64,
}
impl Default for Live {
    fn default() -> Self { Self { bar_start: 0, since: f64::INFINITY, bucket: 0.5, cells: BTreeMap::new(), order_qty: 0.0, order_at: None, order_last_ms: 0.0, order_last_tid: -1 } }
}

pub struct Feed {
    pub source: Source,
    pub urls: Urls,
    pub asset: String,
    pub symbol: String,
    /// obWant()·dirWant() -- 지표 스위치(오더블록·ORB·CCI·RSI2 · 기본 켜짐)가 1주일을 늘 부른다. ponytail: 그 지표들을 옮길 때 스위치에서 읽는다
    pub week_always: bool,
    pub candles: Vec<Candle>,           // candleHistoryByAsset[asset]
    pub fp_bars: BTreeMap<i64, FpBar>,  // footprintBars
    pub fp: Option<Footprint>,          // latestFootprint 의 머리(bars 는 fp_bars) · None = 아직 없음
    pub week: Option<(Vec<Candle>, BTreeMap<i64, FpBar>)>,
    /// 1607 latestLiquidation5mHist(창 144봉 · 꼬리 2봉이 2초마다 합쳐진다) · liq_gen = 전량이 바뀐 횟수(꼬리 응답이 그 사이 전량을 덮지 않게 -- 3222)
    pub liq: Vec<LiqBar>,
    liq_gen: u64, liq_tail_gen: u64, liq_at: f64, liq_tail_at: f64,
    /// 6651 fpWeek.liq
    pub week_liq: Vec<LiqBar>,
    /// fpWeek.pre(volPre -- VWMA 100 앞 100시간)
    pub week_pre: Vec<[f64; 3]>,
    /// 신규계약 5분 Δ(app.js latestOi5m.bars → [시각, ΔOI] · 실패 = None) · 1주일 몫(fpWeek.oi) · 물은 시각
    pub oi: Option<Vec<[f64; 3]>>, pub week_oi: Vec<[f64; 3]>, oi_at: f64,
    pub live: Live,
    pub price: f64,                     // latestLivePriceByAsset
    pub price_ts_ms: Option<f64>,       // latestLivePriceTsByAsset
    /// 현재가 선·알약이 그리는 값: 체결마다 80ms 최소 간격(updateLivePriceFast) + 전체 그리기 때 최신(renderCandleSvg currentPrice)
    pub shown: f64,
    pub last_fast: f64, pub last_full: f64,
    fp_last_fetch: f64, fp_in_flight: bool,
    hist_last_fetch: f64, hist_retry_at: f64,
    week_at: f64, week_tried_at: f64, week_in_flight: bool,
    ws: bool, ws_retry_at: f64, /** 소켓이 마지막으로 말한(또는 연) 때 -- 조용한 멈춤 감지 */ ws_last: f64,
    /// 허브: 지금 연결에서 마지막으로 받은 seq(None = 스냅숏 전) -- 빈 번호면 끊고 다시 붙어 새 스냅숏을 받는다(proto.rs Stamped.seq)
    hub_seq: Option<u64>,
    /// 허브 Footprint.holes(복원이 못 메운 봉 시작 시각 · 메시지마다 전체 목록). 들고만 있다 -- 그리지 않는다(지금 화면에 없는 표시)
    pub holes: Vec<i64>,
    /// 그릴 것이 바뀌었다(부르는 쪽이 다시 그리기를 요청하고 끈다)
    pub dirty: bool,
    pub out: Vec<Req>,
    /// 1초 수급(허브 밀기만)
    pub s1: crate::s1::State,
    /// 1초 수급 카드만 띄운다 -- 허브만 붙고 풋프린트·캔들·청산 응답은 묻지 않는다
    pub s1_only: bool,
    /// 시장 맥락 응답(mc.rs · /api/market-context) · 마지막으로 물은 시각 · 이 카드만 띄운다(허브·풋프린트 없이 이 응답만 1초마다)
    pub mc: Option<serde_json::Value>,
    mc_at: f64,
    pub mc_only: bool,
    /// 계좌 칩(acct.rs): /api/binance-account 응답(ok 인 것만 -- 2972) · 마지막으로 물은 시각 · 허브 «모든 종목» 가격(코인 → 가격 · 4916) · 그 번호 · 이 카드만
    pub acct: Option<serde_json::Value>,
    acct_at: f64,
    seqw: SeqWait,
    pub prices: std::collections::HashMap<String, f64>,
    prices_seq: Option<u64>,
    pub acct_only: bool,
    /// ⑤ «15분·1시간 예측»(dirs.rs): /api/dir-short 응답(5705 latestDirShort) · /api/pred-record 응답(5916 latestPredRecord) · 마지막으로 물은 시각 둘 · 이 카드만
    pub dirs: Option<serde_json::Value>,
    pub pred: Option<serde_json::Value>,
    dirs_at: f64,
    pred_at: f64,
    pub dirs_only: bool,
    /// ⑤ 나머지 칸(fc.rs): [/api/trend · /api/dir4h · /api/regime-band · /api/risk-radar · /api/trend-tex · /api/mfe4h] 응답 · 마지막으로 물은 시각
    pub fc: [Option<serde_json::Value>; 6],
    fc_at: [f64; 6],
    /// «청산» 탭 청산맵(liq.rs): 지도 기간(1·7·30·60·90·180·365) · /api/liq-tab(ok 만) · 지도 응답 · 이 지도에서 가격이 지나간 [저, 고] · 이 카드만
    pub liq_days: u32,
    pub liq_tab: Option<serde_json::Value>,
    pub liq_map: Option<serde_json::Value>,
    pub liq_sw: Option<[f64; 2]>,
    liq_tab_at: f64,
    liq_map_at: f64,
    pub liq_only: bool,
    /// «남은 매물» 카드만(rem.rs · /api/liq-tab 만 묻는다)
    pub rem_only: bool,
    /// «청산» 탭 아랫줄 세 칸(liqx.rs) -- Some 이면 이 카드만(rem_only 도 켠다: 허브 «모든 종목» 가격만 · /api/liq-tab 묻기를 같이 쓴다)
    pub liqx: Option<crate::liqx::State>,
    /// 풋프린트 페이지 «청산» 보기(liqv.rs) -- 켜져 있으면 판 다섯 자료(liq-tab · 지도 · 아랫줄)만 묻는다
    pub liq_view: bool,
    /// Macro Trend 카드(?card=mt · 머리 요약 ?card=mth) -- 있으면 이 카드만(mt.rs 가 묻고 받는다)
    pub mt: Option<Box<crate::mt::Store>>,
    /// Option 카드(opt.rs): 이 카드만 · /api/gex · 스마일 · 그린 시각·가격
    pub opt: crate::opt::Io,
    /// 풋프린트 청산 기둥(liqcol.rs): 지도 1·7·30일 응답 · 지도마다 지나간 [저, 고] · 마지막으로 물은 시각 -- 시장 맥락은 mc · liq-tab 은 liq_tab 을 같이 쓴다
    pub fpl_maps: [Option<serde_json::Value>; 3],
    pub fpl_sw: [Option<[f64; 2]>; 3],
    fpl_at: [f64; 3],
}

/// 4477 roundHalfEven(파이썬 round 와 같은 격자)
pub fn round_half_even(x: f64) -> i64 {
    let f = x.floor();
    let d = x - f;
    if d > 0.5 { f as i64 + 1 } else if d < 0.5 { f as i64 } else if (f as i64) % 2 == 0 { f as i64 } else { f as i64 + 1 }
}

/// 2135 mergeFormingCandle(prev, next, nowS)
pub fn merge_forming_candle(prev: &[Candle], mut next: Vec<Candle>, now_s: f64) -> Vec<Candle> {
    let Some(b) = next.last().copied() else { return next };
    if let Some(a) = prev.iter().find(|c| c.time == b.time) {
        if b.partial() || now_s < (b.time + BAR) as f64 {
            let l = next.last_mut().unwrap();
            l.high = b.high.max(a.high); l.low = b.low.min(a.low);
            if b.partial() { l.close = a.close; }
        }
    }
    next.extend(prev.iter().filter(|c| c.time > b.time).copied());
    next
}

/// 2190 historyRetryDue -- 마감 봉에 서버 sma 가 아직 없으면 마감 뒤 60초~2봉 사이 15초마다 다시 묻는다
pub fn history_retry_due(closed_time: i64, closed_sma: Option<f64>, now_ms: f64, last_retry_ms: f64) -> bool {
    let since_close = now_ms / 1000.0 - (closed_time + BAR) as f64;
    closed_time > 0 && !closed_sma.is_some_and(f64::is_finite) && since_close >= 60.0 && since_close < 2.0 * BAR as f64 && now_ms - last_retry_ms >= 15000.0
}

impl Feed {
    pub fn new(asset: &str, symbol: &str, source: Source, urls: Urls, week_always: bool) -> Self {
        Self { source, urls, asset: asset.into(), symbol: symbol.into(), week_always, candles: vec![], fp_bars: BTreeMap::new(), fp: None, week: None,
               live: Live::default(), price: 0.0, price_ts_ms: None, shown: 0.0, last_fast: 0.0, last_full: 0.0, fp_last_fetch: 0.0, fp_in_flight: false,
               hist_last_fetch: 0.0, hist_retry_at: 0.0, week_at: 0.0, week_tried_at: 0.0, week_in_flight: false, ws: false, ws_retry_at: 0.0, ws_last: 0.0, hub_seq: None, holes: vec![], liq: vec![], liq_gen: 0, liq_tail_gen: 0, liq_at: 0.0, liq_tail_at: 0.0, week_liq: vec![], week_pre: vec![], oi: None, week_oi: vec![], oi_at: f64::NEG_INFINITY, dirty: false, out: vec![], s1: Default::default(), s1_only: false, mc: None, mc_at: 0.0, mc_only: false, acct: None, acct_at: 0.0, seqw: SeqWait::default(), prices: Default::default(), prices_seq: None, acct_only: false, dirs: None, pred: None, dirs_at: 0.0, pred_at: 0.0, dirs_only: false, fc: Default::default(), fc_at: [0.0; 6],
               liq_days: 7, liq_tab: None, liq_map: None, liq_sw: None, liq_tab_at: f64::NEG_INFINITY, liq_map_at: f64::NEG_INFINITY, liq_only: false, rem_only: false, liqx: None, liq_view: false, mt: None, opt: Default::default(),
               fpl_maps: Default::default(), fpl_sw: [None; 3], fpl_at: [f64::NEG_INFINITY; 3] }
    }
    fn get(&mut self, kind: Kind, path: String) { let url = format!("{}{}", self.urls.api, path); self.out.push(Req::Get { kind, url }); }

    /// 11553 tick()(500ms · 숨으면 아무것도 안 한다)의 이 카드 몫 + 4556 ensurePriceWs
    pub fn tick(&mut self, now: f64, hidden: bool, want_week: bool) {
        if crate::cur(crate::slot::MAIN) { crate::fp1m::tick(now, &self.asset, &self.urls.api, &mut self.out); } // 11830 refreshFootprint1m(1m 을 골랐을 때만)
        if crate::dirb::on() { crate::dirb::tick(now, hidden, &self.asset, &self.urls.api, &mut self.out); return; }
        if let Some(m) = self.mt.as_mut() { m.tick(now, hidden, &self.urls.api, &mut self.out); return; }
        if crate::news::tick(now, hidden, &self.urls.api, &self.asset, &mut self.out) { return; }
        if crate::acc::tick(now, hidden, &self.urls.api, &mut self.out) { return; }
        if crate::ice::tick(now, hidden, &self.urls.api, &self.asset, &mut self.out) { return; } // 아이스버그 칩(ice.rs · 30초 · ETH·XRP)
        if self.mc_only { // 6259 refreshMarketCtx(1초 · 숨으면 안 묻는다)
            if !hidden && now - self.mc_at >= MARKET_CTX_POLL_MS { self.mc_at = now; let path = format!("/api/market-context?asset={}", self.asset); self.get(Kind::Mc, path); }
            return;
        }
        if self.dirs_only { // ⑤ 예측 줄: 5715 refreshDirShort(1분 · 네 코인만) · 5917 refreshPredRecord(1분) · 5578 refreshTrend(1분) · 5694 refreshDir4h(2분 · ETH·SOL·XRP) ·
            //   5798 refreshRegimeBand(5분) · 5898 refreshRiskRadar(30초) -- 숨으면 안 묻는다 · 가격(15분 폭 $)은 허브가 민다
            self.ensure_ws(now, hidden);
            if hidden { return; }
            let a = self.asset.clone();
            for (k, (kind, gap, on, path)) in [(Kind::Trend, 60e3, true, format!("/api/trend?asset={a}")), (Kind::Dir4h, 120e3, crate::fc::DIR4H.contains(&a.as_str()), format!("/api/dir4h?asset={a}")),
                    (Kind::Band, 300e3, true, "/api/regime-band".into()), (Kind::Radar, 30e3, true, "/api/risk-radar".into()),
                    (Kind::Tex, 60e3, crate::dirb::TEX_ASSETS.contains(&a.as_str()), format!("/api/trend-tex?asset={a}")),
                    (Kind::Mfe, 120e3, crate::fc::MFE.contains(&a.as_str()), "/api/mfe4h".into())].into_iter().enumerate() {
                if on && now - self.fc_at[k] >= gap { self.fc_at[k] = now; self.get(kind, path); }
            }
            if crate::dirs::ASSETS.contains(&self.asset.as_str()) && now - self.dirs_at >= DIR_SHORT_POLL_MS { self.dirs_at = now; let path = format!("/api/dir-short?asset={}", self.asset); self.get(Kind::DirShort, path); }
            if now - self.pred_at >= DIR_SHORT_POLL_MS { self.pred_at = now; self.get(Kind::PredRec, "/api/pred-record".into()); }
            return;
        }
        if self.opt.on { // 5457 refreshGex(60초 · 숨으면 안 묻는다 -- 스마일은 on_gex 가) · 실현 감마 5분봉 · 가격은 허브가 민다
            self.ensure_ws(now, hidden);
            if hidden { return; }
            if self.opt.due(now) { self.get(Kind::Gex, "/api/gex".into()); }
            if !hidden { if let Some(u) = self.seqw.due(now) { self.get(Kind::AcctSeq, u); } }
            if now - self.acct_at >= ACCT_POLL_MS { self.acct_at = now; self.get(Kind::Acct, "/api/binance-account".into()); } // 사다리 «내 선»(5124 optMyLevels · 2991 10초)
            self.maybe_history(now);
            return;
        }
        self.ensure_ws(now, hidden);
        if crate::head::on() { crate::head::tick(now, hidden, &self.urls.api, &mut self.out); } // 풋프린트 머리 작은 칸 -- 계좌 10초·허브 가격은 바로 아래 acct_only 몫
        if self.acct_only { // 2991 refreshBinanceAccount(tick 에서 · 10초 게이트) -- 가격은 허브가 민다
            if !hidden { if let Some(u) = self.seqw.due(now) { self.get(Kind::AcctSeq, u); } }
            if !hidden && now - self.acct_at >= ACCT_POLL_MS { self.acct_at = now; self.get(Kind::Acct, "/api/binance-account".into()); }
            return;
        }
        if self.liq_only || self.rem_only || self.liq_view { // liq_tab.js tick(5초 · 숨으면 안 한다) fetchData 10분 · 지도 = 1일 app.js refreshLiquidationMap 30초 · 7일+ fetchExt 60초 · 지나간 칸용 5분봉
            if hidden { return; }
            if now - self.liq_tab_at >= LIQ_TAB_MS { self.liq_tab_at = now; let path = format!("/api/liq-tab?asset={}", self.asset); self.get(Kind::LiqTab, path); }
            if let Some(x) = self.liqx.as_mut() { let q = x.due(now, &self.asset); for (k, p) in q { self.get(k, p); } if !self.liq_view { self.maybe_history(now); return; } }
            if self.rem_only { return; }
            let gap = if self.liq_days == 1 { LIQ_MAP1_MS } else { LIQ_TIERS_MS };
            if now - self.liq_map_at >= gap {
                self.liq_map_at = now;
                let path = if self.liq_days == 1 { format!("/api/liquidation-map?asset={}", self.asset) } else { format!("/api/liquidation-map/tiers?asset={}&days={}", self.asset, self.liq_days) };
                self.get(Kind::LiqMap, path);
            }
            self.maybe_history(now);
            return;
        }
        if hidden || self.s1_only { return; }
        if self.source == Source::Poll { self.refresh_footprint(now); }
        self.maybe_week(now, want_week);
        self.maybe_history(now);
        self.maybe_liq(now);
        self.maybe_oi(now);
        self.maybe_fpl(now);
        crate::book::tick(now, hidden, &self.asset, &self.urls.api, &mut self.out);
        crate::sg::tick(now, hidden, &self.asset, &self.urls.api, &mut self.out); // 연구 S 등급 칩(12-14)
        crate::ovl::tick(now, hidden, &self.asset, &self.urls.api, &mut self.out); // 차트 겹침(SMA50·스윙·지표 방향 판)
        crate::ob5m::tick(now, &self.asset, &self.urls.api, &mut self.out); // 11832 refreshOb5m(호가벽 점선 · ▲▼◆)
    }
    /// 풋프린트 청산 기둥 입력: 1일 지도 30초(3269 refreshLiquidationMap) · 7·30일 60초(liq_profile.js fetchExt -- 곡선이 셋을 다 부른다) ·
    /// liq-tab 10분(liq_tab.js tick fetchData -- 탭이 꺼져도 beta 때문에) · 시장 맥락 1초(6259 refreshMarketCtx)
    pub fn maybe_fpl(&mut self, now: f64) {
        for (ix, (kind, d)) in [(Kind::FplMap1, 1), (Kind::FplMap7, 7), (Kind::FplMap30, 30)].into_iter().enumerate() {
            if now - self.fpl_at[ix] < if d == 1 { LIQ_MAP1_MS } else { LIQ_TIERS_MS } { continue; }
            self.fpl_at[ix] = now;
            let path = if d == 1 { format!("/api/liquidation-map?asset={}", self.asset) } else { format!("/api/liquidation-map/tiers?asset={}&days={d}", self.asset) };
            self.get(kind, path);
        }
        if now - self.liq_tab_at >= LIQ_TAB_MS { self.liq_tab_at = now; let path = format!("/api/liq-tab?asset={}", self.asset); self.get(Kind::LiqTab, path); }
        if now - self.mc_at >= MARKET_CTX_POLL_MS { self.mc_at = now; let path = format!("/api/market-context?asset={}", self.asset); self.get(Kind::Mc, path); }
    }
    /// 1일: 실패 = 지도 없음 · 7·30일: tier_profile 없는 응답·실패 = 옛 지도 · 새 지도 = 지나간 범위 처음부터(on_liq_map 과 같은 규칙)
    pub fn on_fpl_map(&mut self, ix: usize, body: Option<&str>) {
        let v = body.and_then(|b| serde_json::from_str::<serde_json::Value>(b).ok());
        if ix == 0 { self.fpl_maps[0] = v; } else {
            let Some(v) = v.filter(|v| v["tier_profile"].is_object()) else { return };
            self.fpl_maps[ix] = Some(v);
        }
        self.fpl_sw[ix] = None;
        self.dirty = true;
    }
    /// 5529 refreshOi5m: 15초(OI_5M_POLL_MS) · bars = CHART_PAN_BARS 144 + 4 · 풋프린트 카드(흐름 코인)만
    fn maybe_oi(&mut self, now: f64) {
        if self.source != Source::Poll || now - self.oi_at < 15_000.0 { return; }
        self.oi_at = now;
        let path = format!("/api/oi-5m?asset={}&bars=148", self.asset);
        self.get(Kind::Oi, path);
    }
    /// 5543-5550 ok 아니거나 못 읽으면 null · bars 가 배열일 때만(8758) · [Number(b[0]), Number(b[1]) || 0]
    pub fn on_oi(&mut self, body: Option<&str>) {
        self.oi = body.and_then(|b| serde_json::from_str::<serde_json::Value>(b).ok()).and_then(|v| v["bars"].as_array().map(|a| a.iter().map(|b| [b[0].as_f64().unwrap_or(f64::NAN), b[1].as_f64().unwrap_or(0.0), b[2].as_f64().unwrap_or(f64::NAN)]).collect()));
        self.dirty = true;
    }
    /// 8758 weekJoin("oi", latestOi5m.bars) -- 응답이 없으면 빈 목록(리본 = OI 모름)
    pub fn oi_full(&self) -> Vec<[f64; 3]> {
        let Some(live) = &self.oi else { return vec![] };
        let t0 = live.first().map_or(f64::INFINITY, |b| b[0]);
        self.week_oi.iter().filter(|b| b[0] < t0).chain(live.iter()).copied().collect()
    }
    /// 3240 refreshLiquidation5mSignal(60초 · 신호 응답이 성공해야 이력을 묻는다) + 3206 refreshLiquidation5mTail(2초 · 전량이 먼저 있어야)
    pub fn maybe_liq(&mut self, now: f64) {
        if now - self.liq_at >= LIQ_POLL_MS {
            self.liq_at = now;
            let path = format!("/api/liquidation-5m-signal?asset={}", self.asset);
            self.get(Kind::LiqSig, path);
        }
        if !self.liq.is_empty() && now - self.liq_tail_at >= LIQ_TAIL_MS {
            self.liq_tail_at = now; self.liq_tail_gen = self.liq_gen;
            let path = format!("/api/liquidation-5m-history?asset={}&bars=2", self.asset);
            self.get(Kind::LiqTail, path);
        }
    }
    /// 6267 실패(접착은 HTTP 오류도 null 로 준다) = {available: false, error: "fetch_failed"}(asset 없음 → 화면은 «불러오는 중…» -- 지금 화면도 같다)
    pub fn on_mc(&mut self, body: Option<&str>) {
        self.mc = Some(body.and_then(|b| serde_json::from_str(b).ok()).unwrap_or_else(|| serde_json::json!({"available": false, "error": "fetch_failed"})));
        self.dirty = true;
    }
    /// /api/acct-seq 답: 체결이면 계좌를 바로(다음 10초 박자도 거기서부터)
    pub fn on_acct_seq(&mut self, body: Option<&str>, now: f64) { if self.seqw.on(body, now) { self.acct_at = now; self.get(Kind::Acct, "/api/binance-account".into()); } }
    /// 2972 실패·ok 아님 = null(숨김)
    pub fn on_acct(&mut self, body: Option<&str>) {
        self.acct = body.and_then(|b| serde_json::from_str::<serde_json::Value>(b).ok()).filter(|v| v["ok"] == true);
        self.dirty = true;
    }
    /// 5722 · 5924 res.ok 면 받은 것(ok 아님도) · 실패·못 읽음 = 받아 둔 값 그대로
    pub fn on_dirs(&mut self, body: Option<&str>) { if let Some(v) = body.and_then(|b| serde_json::from_str(b).ok()) { self.dirs = Some(v); self.dirty = true; } }
    pub fn on_pred(&mut self, body: Option<&str>) { if let Some(v) = body.and_then(|b| serde_json::from_str(b).ok()) { self.pred = Some(v); self.dirty = true; } }
    /// ⑤ 나머지 칸 응답: res.ok 면 받은 것 · 실패·못 읽음 = 받아 둔 값 그대로 -- 지금 추세만 실패도 ok 아님으로 덮는다(5586)
    pub fn on_fc(&mut self, kind: Kind, body: Option<&str>) {
        let k = [Kind::Trend, Kind::Dir4h, Kind::Band, Kind::Radar, Kind::Tex, Kind::Mfe].iter().position(|q| *q == kind).unwrap();
        match body.and_then(|b| serde_json::from_str(b).ok()) {
            Some(v) => self.fc[k] = Some(v),
            None if kind == Kind::Trend => self.fc[k] = Some(serde_json::json!({ "ok": false })),
            None => return,
        }
        self.dirty = true;
    }
    /// liq_tab.js fetchData: ok 면 받고 · ok 아님 = 없음 · 실패·못 읽음 = 옛 값 그대로(접착이 HTTP 오류도 None 으로 줘서 «오류 = null» 갈래는 옛 값 쪽으로 감)
    pub fn on_liq_tab(&mut self, body: Option<&str>) {
        let Some(v) = body.and_then(|b| serde_json::from_str::<serde_json::Value>(b).ok()) else { return };
        self.liq_tab = Some(v).filter(|v| v["ok"] == true);
        self.dirty = true;
    }
    /// 1일(app.js 3275-3283): 실패 = 지도 없음 · 7일+(liq_profile.js 17-19): tier_profile 없는 응답·실패 = 옛 지도. 새 지도 = 지나간 범위를 그 기준가부터 다시(sweep WeakMap)
    pub fn on_liq_map(&mut self, body: Option<&str>) {
        let v = body.and_then(|b| serde_json::from_str::<serde_json::Value>(b).ok());
        if self.liq_days == 1 { self.liq_map = v; } else {
            let Some(v) = v.filter(|v| v["tier_profile"].is_object() && v["days"].as_u64().is_none_or(|d| d == self.liq_days as u64)) else { return }; // 기간을 바꾼 사이 온 옛 기간 응답은 버림
            self.liq_map = Some(v);
        }
        self.liq_sw = None;
        self.dirty = true;
    }
    /// «청산» 보기 지도 기간 단추(liq_tab.js data-lad) -- 옛 지도를 버리고 바로 다시 묻는다
    /// ponytail: 기간별 지도를 따로 두지 않는다(원본 fetchExt 는 기간마다 기억) -- 바꿀 때마다 «지도를 받는 중»을 잠깐 본다
    pub fn set_liq_days(&mut self, d: u32) {
        if d == self.liq_days { return; }
        (self.liq_days, self.liq_map, self.liq_sw, self.liq_map_at) = (d, None, None, f64::NEG_INFINITY);
        self.dirty = true;
    }
    /// 5827 srLeanNowS(초)
    /// 신호 응답(내용은 이 카드가 안 쓴다 -- 성공했을 때만 이력 전량을 묻는다)
    pub fn on_liq_sig(&mut self, body: Option<&str>) {
        if body.is_none() { return; }
        let path = format!("/api/liquidation-5m-history?asset={}&bars={}", self.asset, CHART_PAN_BARS);
        self.get(Kind::Liq, path);
    }
    /// 3261 전량: warmed_up 이 아니거나 실패면 빈 목록
    pub fn on_liq(&mut self, body: Option<&str>) {
        let h = body.and_then(|b| serde_json::from_str::<LiqHist>(b).ok()).unwrap_or_default();
        let next = if h.warmed_up { h.bars } else { vec![] };
        if next != self.liq { self.dirty = true; }
        self.liq = next; self.liq_gen += 1;
    }
    /// 3215-3236 꼬리 2봉: 같은 ts 는 바뀌었으면 갈아 끼우고, 더 새 봉은 붙이고 맨 앞을 버린다(창 길이 그대로)
    pub fn on_liq_tail(&mut self, body: Option<&str>) {
        if self.liq_tail_gen != self.liq_gen || self.liq.is_empty() { return; }
        let Some(h) = body.and_then(|b| serde_json::from_str::<LiqHist>(b).ok()) else { return };
        if !h.warmed_up { return; }
        let ms = |b: &LiqBar| iso_sec(&b.ts).map_or(f64::NAN, |s| s as f64);
        for nb in h.bars {
            if let Some(i) = self.liq.iter().position(|b| b.ts == nb.ts) {
                let o = &self.liq[i];
                let same = o.long_usd == nb.long_usd && o.short_usd == nb.short_usd && o.events == nb.events && o.partial == nb.partial && o.okx == nb.okx && o.hl == nb.hl && o.bybit == nb.bybit;
                if !same { self.liq[i] = nb; self.dirty = true; }
            } else if ms(&nb) > ms(self.liq.last().unwrap()) {
                self.liq.push(nb); self.liq.remove(0); self.dirty = true;
            }
        }
    }
    /// 6709 weekJoin("liq") -- 1주일 몫(라이브 첫 시각보다 앞)을 앞에
    pub fn liq_full(&self) -> Vec<LiqBar> {
        let t0 = self.liq.first().and_then(|b| iso_sec(&b.ts)).map_or(f64::INFINITY, |s| s as f64);
        if self.week_liq.is_empty() { return self.liq.clone(); }
        self.week_liq.iter().filter(|b| iso_sec(&b.ts).is_some_and(|s| (s as f64) < t0)).chain(self.liq.iter()).cloned().collect()
    }
    /// 1964 setChartWindow 가 폴링 간격을 기다리지 않고 바로 묻는다(footprintLastFetchAt = 0)
    pub fn kick_footprint(&mut self, now: f64, want_week: bool) {
        self.fp_last_fetch = 0.0;
        if self.source == Source::Poll { self.refresh_footprint(now); }
        self.maybe_week(now, want_week);
    }

    /// 6577 refreshFootprint 의 묻기 몫(since 규칙: 최신 봉 − 한 봉 · 두 봉 넘게 묵으면 전량)
    pub fn refresh_footprint(&mut self, now: f64) {
        if self.fp_in_flight || now - self.fp_last_fetch < FP_POLL_MS { return; }
        self.fp_last_fetch = now;
        let bar_sec = self.fp.as_ref().map(|f| f.bar_seconds).filter(|&b| b > 0.0).unwrap_or(300.0);
        let mut newest = self.fp_bars.keys().next_back().copied().unwrap_or(0);
        if newest != 0 && (now / 1000.0 - newest as f64) > bar_sec * FP_STALE_BARS { self.fp_bars.clear(); newest = 0; } // 6592 자가복구(숨은 탭은 tick 이 안 온다)
        let since = if newest != 0 { newest as f64 - bar_sec } else { 0.0 };
        self.fp_in_flight = true;
        let path = format!("/api/footprint?asset={}&bars={}&since={}", self.asset, CHART_PAN_BARS, since);
        self.get(Kind::Footprint, path);
    }
    /// 6600-6626 응답(실패면 캐시를 그대로 둔다)
    pub fn on_footprint(&mut self, body: Option<&str>) {
        self.fp_in_flight = false;
        let Some(p) = body.and_then(|b| serde_json::from_str::<Footprint>(b).ok()) else { return };
        let Footprint { bars, .. } = p.clone();
        // 다시 그리기는 값이 바뀌었을 때만(지금 화면은 응답마다 전체를 다시 그린다 6626 -- 같은 그림)
        let old = if p.full { Some(std::mem::take(&mut self.fp_bars)) } else { None };
        let mut changed = false;
        for b in bars { if self.fp_bars.get(&b.time) != Some(&b) { changed = true; self.fp_bars.insert(b.time, b); } }
        if self.fp_bars.len() > CHART_PAN_BARS { changed = true; }
        self.trim_bars(CHART_PAN_BARS);
        if let Some(old) = old { changed = old != self.fp_bars; }
        let meta = Footprint { bars: vec![], ..p };
        self.dirty |= changed || self.fp.as_ref() != Some(&meta);
        self.fp = Some(meta);
        self.shown = self.price; // 응답마다 전체 그리기(scheduleSnapshotChartRender) -- 선·알약이 최신가로
    }
    /// 6609 창 밖으로 밀려난 봉 = 1주일로 옮긴다(받아 뒀으면)
    fn trim_bars(&mut self, keep: usize) {
        while self.fp_bars.len() > keep {
            let (t, b) = self.fp_bars.pop_first().unwrap();
            if let Some(w) = self.week.as_mut() { w.1.insert(t, b); }
        }
    }

    /// rtcore 밀기(rtcore/src/proto.rs Footprint 의 받는 규칙): full = 통째로 · 아니면 봉마다 칸을 가격으로 덮어쓰고 dhl 은 갈아 끼움 → drop 봉 지움 → barsExpected 넘으면 오래된 쪽부터.
    pub fn apply_push(&mut self, p: Push) {
        self.holes = p.holes;
        if p.full { self.fp_bars.clear(); }
        for b in p.bars {
            let e = self.fp_bars.entry(b.time).or_insert_with(|| FpBar { time: b.time, levels: vec![], dhl: None, big: vec![] });
            for l in b.levels {
                match e.levels.iter_mut().find(|x| x[0] == l[0]) { Some(x) => *x = l, None => e.levels.push(l) }
            }
            e.levels.sort_by(|a, b| a[0].total_cmp(&b[0]));
            e.dhl = b.dhl;
        }
        for t in p.drop { self.fp_bars.remove(&t); }
        self.trim_bars(p.bars_expected.max(1));
        self.fp = Some(Footprint { bucket: p.bucket, bars: vec![], bar_seconds: p.bar_seconds, whale_min_usd: p.whale_min_usd, retail_max_usd: p.retail_max_usd, full: p.full });
        self.shown = self.price;
        self.dirty = true;
    }

    /// 6640 maybeFetchFpWeek
    pub fn maybe_week(&mut self, now: f64, want: bool) {
        if self.week_in_flight || !(want || self.week_always) { return; }
        if (self.week.is_some() && now - self.week_at < WEEK_REFRESH_MS) || now - self.week_tried_at < 30000.0 { return; }
        self.week_in_flight = true; self.week_tried_at = now;
        let path = format!("/api/footprint-week?asset={}", self.asset);
        self.get(Kind::Week, path);
    }
    pub fn on_week(&mut self, body: Option<&str>, now: f64) {
        self.week_in_flight = false;
        let Some(w) = body.and_then(|b| serde_json::from_str::<Week>(b).ok()) else { return };
        if w.candles.is_empty() { self.week_tried_at = now + 270e3; return; } // 6652 빈 몸 = 300초 뒤 다시
        self.week = Some((w.candles, w.bars.into_iter().map(|b| (b.time, b)).collect()));
        self.week_liq = w.liq;
        self.week_pre = w.vol_pre;
        self.week_oi = w.oi.iter().filter(|b| !b.is_empty()).map(|b| [b[0], b.get(1).copied().unwrap_or(0.0), b.get(2).copied().unwrap_or(f64::NAN)]).collect();
        self.week_at = now;
        self.dirty = true;
    }

    /// 2200 maybeFetchSnapshotChartHistory(5분 · 마감 봉 sma 증상 재시도)
    fn maybe_history(&mut self, now: f64) {
        let n = self.candles.len();
        let closed = if n >= 2 { Some(self.candles[n - 2]) } else { None };
        let due = history_retry_due(closed.map_or(0, |c| c.time), closed.and_then(|c| c.sma), now, self.hist_retry_at);
        if !due && n > 0 && now - self.hist_last_fetch < HIST_POLL_MS { return; }
        if due { self.hist_retry_at = now; }
        self.hist_last_fetch = now;
        let path = format!("/api/market-history?asset={}", self.asset);
        self.get(Kind::History, path);
    }
    /// 2155 fetchBinanceHistory 응답
    pub fn on_history(&mut self, body: Option<&str>, now: f64) {
        let Some(h) = body.and_then(|b| serde_json::from_str::<MarketHistory>(b).ok()) else { return };
        let next = merge_forming_candle(&self.candles, h.candles, now / 1000.0);
        let before = std::mem::replace(&mut self.candles, next);
        self.update_candle_live(now);
        self.dirty |= before != self.candles;
        self.shown = self.price;
    }
    /// 4362 updateSnapshotCandleLive -- 형성 봉 고저·종가를 최신 체결가로(경계 넘으면 새 봉 · 두 봉 넘게 벌어지면 이력을 바로 다시 묻는다)
    fn update_candle_live(&mut self, now: f64) {
        if self.candles.is_empty() || !(self.price > 0.0) { return; }
        let ts = (self.price_ts_ms.unwrap_or(now) / 1000.0).floor() as i64;
        let candle_ts = ts.div_euclid(BAR) * BAR;
        let last = self.candles.last_mut().unwrap();
        let p = self.price;
        if last.time < candle_ts {
            if candle_ts - last.time > BAR { self.hist_last_fetch = 0.0; }
            self.candles.push(Candle { time: candle_ts, open: p, high: p, low: p, close: p, partial: None, volume: 0.0, sma: None, ..Default::default() });
            if self.candles.len() > CHART_MAX_CANDLES { self.candles.remove(0); }
        } else {
            last.high = last.high.max(p); last.low = last.low.min(p); last.close = p;
        }
    }

    /// 4556 ensurePriceWs(숨으면 닫는다 · 끊겼으면 5초 간격으로 다시 · 붙을 때마다 since 를 비운다)
    pub fn ensure_ws(&mut self, now: f64, hidden: bool) {
        if hidden {
            if self.ws { self.ws = false; self.out.push(Req::WsClose); }
            return;
        }
        // 12-01 «오래 켜 두면 캔들과 체결 박스가 안 맞는다»: 닫히지 않은 채 조용해진 소켓(절전 복귀·망 끊김)은 체결·칸 증분만 멈추고 캔들(주기 묻기)은 계속 가 어긋난다 →
        //   허브는 초마다 «모든 종목» 가격을 보내니 20초 · 직결 체결 소켓은 조용한 코인을 감안해 60초 말이 없으면 끊고 다시 붙는다
        if self.ws && now - self.ws_last > if self.source == Source::Push { 20_000.0 } else { 60_000.0 } {
            self.out.push(Req::WsClose); self.ws = false; self.ws_retry_at = 0.0; self.hub_seq = None; self.prices_seq = None;
        }
        if self.ws || now < self.ws_retry_at { return; }
        self.ws_retry_at = now + 5000.0;
        self.ws_last = now;
        self.live.since = f64::INFINITY;
        self.ws = true;
        let sym = self.symbol.to_lowercase();
        if self.source == Source::Push {
            (self.hub_seq, self.prices_seq) = (None, None);
            self.out.push(Req::WsOpen(self.urls.hub.clone()));
            let subs: Vec<&str> = if self.acct_only || self.liq_only || self.rem_only || self.dirs_only || self.opt.on { vec![] } else { vec![&sym] }; // 계좌 칩은 «모든 종목» 가격만(구독과 상관없이 온다)
            self.out.push(Req::WsSend(serde_json::json!({ "subscribe": subs }).to_string()));
        } else {
            self.out.push(Req::WsOpen(self.urls.trade_ws.replace("{sym}", &sym)));
        }
    }
    /// 4636 ws.onclose
    pub fn on_ws_close(&mut self) { self.ws = false; }
    /// 4591 ws.onmessage -- 한 체결(Poll) · 허브 메시지 하나(Push)
    pub fn on_ws(&mut self, text: &str, now: f64) {
        self.ws_last = now;
        if self.source == Source::Push { return self.on_hub(text, now); }
        let Ok(d) = serde_json::from_str::<serde_json::Value>(text) else { return };
        if d["e"] != "trade" { return; }
        let num = |k: &str| match &d[k] { serde_json::Value::String(s) => s.trim().parse::<f64>().unwrap_or(f64::NAN), v => v.as_f64().unwrap_or(f64::NAN) };
        let (price, t_ms, q) = (num("p"), num("T"), num("q"));
        let tid = d.get("t").filter(|v| !v.is_null()).map(|v| v.as_f64().unwrap_or(f64::NAN) as i64);
        self.trade(price, t_ms, q, d["m"].as_bool().unwrap_or(false), tid, now);
    }
    /// 허브(rtcore/src/proto.rs Stamped): snapshot = 풋프린트 전체 · footprint = 바뀐 칸 · trade = 체결. 그 밖 사건(book·mark·supply_1s·liq·flow·oi·모르는 것)은 seq 만 센다.
    /// 스냅숏 안 trades(코어 링 · 접속 전 체결)는 칸에 넣지 않는다 -- 직결 소켓이 접속 뒤 체결만 보는 것과 같게(그래야 «봉 중간에 붙었다» 규칙 since 가 같다).
    fn on_hub(&mut self, text: &str, now: f64) {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(text) else { return };
        let (seq, ty) = (v["seq"].as_u64(), v["type"].as_str().unwrap_or(""));
        // «모든 종목»(s = "*" · Prices)은 번호가 따로다(hub.rs: 붙을 때 지금 번호로 한 벌 · 그 뒤 +1씩) -- 심볼 번호와 섞으면 빈 번호로 보고 끊는다
        if v["s"] == "*" {
            match (self.prices_seq, seq) {
                (None, Some(s)) => self.prices_seq = Some(s),
                (Some(p), Some(s)) if s == p + 1 => self.prices_seq = Some(s),
                (Some(p), Some(s)) if s <= p => return,
                _ => { self.out.push(Req::WsClose); self.ws = false; self.ws_retry_at = 0.0; self.prices_seq = None; return; }
            }
            if ty == "prices" { // 4916 RT_SYM_ASSET(ASSET_CONFIG 심볼만)
                for r in v["rows"].as_array().into_iter().flatten() {
                    let (Some(s), Some(px)) = (r[0].as_str(), r[1].as_f64()) else { continue };
                    if let Some(a) = s.strip_suffix("usdt").filter(|a| crate::asset_cfg(a).is_some()).filter(|_| px > 0.0) { self.prices.insert(a.into(), px); self.dirty = true; }
                }
            }
            return;
        }
        if ty == "snapshot" {
            self.hub_seq = seq;
        } else {
            match (self.hub_seq, seq) {
                (Some(p), Some(s)) if s == p + 1 => self.hub_seq = Some(s),
                (Some(p), Some(s)) if s <= p => return, // 겹침(허브는 안 보낸다 -- 지켜만 둔다)
                _ => { // 스냅숏 전 메시지 · 빈 번호: 다시 붙는다(다음 tick 이 연다)
                    self.out.push(Req::WsClose); self.ws = false; self.ws_retry_at = 0.0; self.hub_seq = None;
                    return;
                }
            }
        }
        // 1초 수급(s1.rs) -- 스냅숏 supply 와 supply1s 본문이 같은 모양(app.js 4911 이 같은 applySupply1s 로 넣는다)
        match ty {
            "snapshot" => { self.s1.apply(&v["supply"]); self.dirty = true; }
            "supply1s" => { self.s1.apply(&v); self.dirty = true; }
            _ => {}
        }
        match ty {
            "snapshot" | "footprint" => {
                let fp = if ty == "snapshot" { v.get("footprint") } else { Some(&v) };
                if let Some(p) = fp.filter(|f| !f.is_null()).and_then(|f| serde_json::from_value::<Push>(f.clone()).ok()) { self.apply_push(p); }
            }
            "trade" => {
                let f = |k: &str| v[k].as_f64().unwrap_or(f64::NAN);
                self.trade(f("px"), f("ex_ms"), f("qty"), v["sell"].as_bool().unwrap_or(false), v["id"].as_u64().map(|x| x as i64), now);
            }
            _ => {}
        }
    }
    /// 체결 하나(직결 @trade · 허브 Trade 같은 길)
    fn trade(&mut self, price: f64, t_ms: f64, q: f64, sell: bool, tid: Option<i64>, now: f64) {
        if !(price > 0.0) { return; } // 바이낸스가 p:"0" 을 섞어 보낸다
        // 4342 noteLiveTrade
        self.price = price; self.price_ts_ms = Some(t_ms);
        self.update_candle_live(now);
        // 4419 updateLivePriceFast(80ms)
        if now - self.last_fast >= FAST_PRICE_MS { self.last_fast = now; self.shown = price; }
        if q > 0.0 {
            self.live_add(price, q, t_ms, sell, tid);
            // 2229 maybeRenderSnapshotChartNow(400ms): 전체 그리기 -- 선·알약도 최신가로
            if now - self.last_full >= RENDER_GATE_MS { self.last_full = now; self.update_candle_live(now); self.shown = self.price; }
        }
        self.dirty = true;
    }

    /// 4484 footprintLiveAdd
    pub fn live_add(&mut self, price: f64, qty: f64, ts_ms: f64, sell: bool, tid: Option<i64>) {
        if !(self.live.bucket > 0.0) { return; }
        let bar_sec = (ts_ms / 1000.0 / 300.0).floor() as i64 * BAR;
        if bar_sec != self.live.bar_start { self.close_order(); self.live.bar_start = bar_sec; self.live.cells.clear(); }
        let l = &mut self.live;
        if l.since == f64::INFINITY { l.since = ts_ms; }
        let key = round_half_even(price / l.bucket);
        l.cells.entry(key).or_insert([0.0; 6])[if sell { 1 } else { 0 }] += qty;
        let same = l.order_at.is_some_and(|(p, s, _)| p == price && s == sell)
            && ts_ms - l.order_last_ms <= 100.0
            && (ts_ms / 1000.0).floor() == (l.order_last_ms / 1000.0).floor()
            && (tid.is_none() || l.order_last_tid < 0 || tid == Some(l.order_last_tid + 1));
        if !same { self.close_order(); self.live.order_qty = 0.0; self.live.order_at = Some((price, sell, ts_ms)); }
        let l = &mut self.live;
        l.order_qty += qty; l.order_last_ms = ts_ms; l.order_last_tid = tid.unwrap_or(-1);
    }
    /// 4525 footprintLiveCloseOrder -- 테이커 주문 크기(고래 ≥ whaleMinUsd · 리테일 < retailMaxUsd · 중형은 칸 없음)
    fn close_order(&mut self) {
        let (at, q) = (self.live.order_at.take(), self.live.order_qty);
        self.live.order_qty = 0.0; self.live.order_last_tid = -1;
        let Some((price, sell, ts)) = at else { return };
        if !(q > 0.0) { return; }
        let (whale, retail) = self.fp.as_ref().map_or((0.0, 0.0), |f| (f.whale_min_usd, f.retail_max_usd));
        let notional = price * q;
        let slot = if whale > 0.0 && notional >= whale { 2 } else if retail > 0.0 && notional < retail { 4 } else { return };
        if (ts / 1000.0 / 300.0).floor() as i64 * BAR != self.live.bar_start { return; }
        let key = round_half_even(price / self.live.bucket);
        if let Some(c) = self.live.cells.get_mut(&key) { c[slot + sell as usize] += q; }
    }

    /// 6698 fpBarsNow: 라이브 144봉(+ 1주일이 필요한 보기면 앞에 1주일 몫) -- 시각순
    pub fn bars_now(&self, want_week: bool) -> Vec<&FpBar> {
        let mut v: Vec<&FpBar> = self.fp_bars.values().collect();
        if let (true, Some(w)) = (want_week, self.week.as_ref()) {
            v.extend(w.1.values().filter(|b| !self.fp_bars.contains_key(&b.time)));
            v.sort_by_key(|b| b.time);
        }
        v
    }
    /// 6723 footprintForChart + 4539 footprintMergeLive: 칸 있는 봉만 시각 → 칸, 형성 봉은 조건이 맞으면 브라우저 값. None = 풋프린트 없음(아직 안 옴)
    /// merged = 형성 봉을 바꿔 끼울 칸(부르는 쪽이 들고 있다가 by_time 에 꽂는다 -- 빌림 때문에 둘로 나눴다)
    pub fn for_chart(&mut self, want_week: bool) -> Option<(f64, Option<(i64, Vec<Vec<f64>>)>)> {
        let fp = self.fp.as_ref()?;
        if !self.bars_now(want_week).iter().any(|b| !b.levels.is_empty()) { return None; }
        let bucket = if fp.bucket != 0.0 && !fp.bucket.is_nan() { fp.bucket } else { 0.5 };
        self.live.bucket = bucket; // 서버가 정한 격자를 따른다
        let bar = self.live.bar_start;
        let has = |t: i64| self.bars_now(want_week).iter().any(|b| b.time == t && !b.levels.is_empty());
        let merged = (bar != 0 && has(bar) && !(self.live.since > bar as f64 * 1000.0) && !self.live.cells.is_empty())
            .then(|| (bar, self.live.cells.iter().map(|(&k, c)| vec![k as f64 * bucket, c[0], c[1], c[2], c[3], c[4], c[5]]).collect()));
        Some((bucket, merged))
    }
    /// 6713 chartFull: 라이브 캔들 앞에 1주일 몫(라이브 첫 시각보다 앞)
    pub fn chart_full(&self) -> Vec<Candle> {
        if let Some(c) = crate::fp1m::candles_if_on() { return c; } // 6958 chart1m ? fp1mCandles()
        match self.week.as_ref().filter(|w| !w.0.is_empty()) {
            None => self.candles.clone(),
            Some(w) => {
                let t0 = self.candles.first().map_or(i64::MAX, |c| c.time);
                w.0.iter().filter(|c| c.time < t0).chain(self.candles.iter()).copied().collect()
            }
        }
    }
    /// 그릴 것이 바뀌었나(부르는 쪽이 다시 그리기를 요청)
    pub fn take_dirty(&mut self) -> bool { std::mem::take(&mut self.dirty) }
}

/// rtcore/src/proto.rs `Footprint`(밀기 메시지)와 같은 모양 -- 그 크레이트는 tokio 를 끌어와 웹어셈블리에 못 넣어 형만 거울로 둔다
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Push {
    pub full: bool,
    pub bucket: f64,
    pub bar_seconds: f64,
    pub bars_expected: usize,
    #[serde(default)]
    pub ready: bool,
    pub retail_max_usd: f64,
    pub whale_min_usd: f64,
    pub bars: Vec<FpBar>,
    #[serde(default)]
    pub drop: Vec<i64>,
    #[serde(default)]
    pub holes: Vec<i64>,
}

#[cfg(test)]
mod t {
    use super::*;
    #[test]
    fn rounding_and_merge_rules() {
        assert_eq!((round_half_even(3490.5), round_half_even(3491.5), round_half_even(3490.25)), (3490, 3492, 3490));
        let mut f = Feed::new("eth", "ETHUSDT", Source::Poll, Urls::default(), false);
        f.fp = Some(Footprint { bucket: 0.5, ..Default::default() });
        f.fp_bars.insert(600, FpBar { time: 600, levels: vec![vec![1.0, 9.0, 9.0, 0.0, 0.0, 0.0, 0.0]], dhl: None, big: vec![] });
        // 봉 중간에 붙음(since > 봉 시작) → 서버 값 유지
        f.live_add(1.0, 1.0, 650_000.0, false, Some(1));
        assert_eq!(f.for_chart(false).unwrap().1, None);
        // 봉이 열리기 전부터 붙어 있었다 → 브라우저 값으로 바꿔 낀다 · 가격 0 은 on_ws 가 버린다
        f.live = Live { since: 599_000.0, ..Live::default() };
        f.on_ws(r#"{"e":"trade","p":"0","q":"5","T":600100,"m":false,"t":2}"#, 0.0);
        f.on_ws(r#"{"e":"trade","p":"1.0","q":"2","T":600100,"m":true,"t":3}"#, 0.0);
        assert_eq!(f.for_chart(false).unwrap().1, Some((600, vec![vec![1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0]])));
        // 밀기: 칸 단위로 덮어쓰고 안 실린 칸은 그대로
        f.apply_push(Push { full: false, bucket: 0.5, bar_seconds: 300.0, bars_expected: 144, ready: true, retail_max_usd: 0.0, whale_min_usd: 0.0,
                            bars: vec![FpBar { time: 600, levels: vec![vec![1.5, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]], dhl: None, big: vec![] }], drop: vec![], holes: vec![] });
        assert_eq!(f.fp_bars[&600].levels.len(), 2);
    }
    #[test]
    fn hub_messages() {
        let mut f = Feed::new("eth", "ETHUSDT", Source::Push, Urls::default(), false);
        f.ensure_ws(0.0, false);
        assert_eq!(f.out.drain(..).collect::<Vec<_>>(), vec![Req::WsOpen("/rt".into()), Req::WsSend(r#"{"subscribe":["ethusdt"]}"#.into())]);
        let fp = r#"{"full":true,"bucket":0.5,"barSeconds":300,"barsExpected":144,"ready":false,"retailMaxUsd":1,"whaleMinUsd":2,"bars":[{"time":600,"levels":[[1.0,1,2,0,0,0,0]]}],"holes":[600],"새칸":1}"#;
        f.on_ws(&format!(r#"{{"s":"ethusdt","seq":5,"ex_ms":0,"rx_us":0,"tx_us":1,"type":"snapshot","book":null,"mark":null,"trades":[],"footprint":{fp}}}"#), 0.0);
        assert_eq!((f.fp_bars.len(), f.holes.clone(), f.hub_seq), (1, vec![600], Some(5)));
        // 모르는 사건 종류 = seq 만 센다 · 체결 = 직결과 같은 길
        f.on_ws(r#"{"s":"ethusdt","seq":6,"ex_ms":1,"rx_us":0,"tx_us":1,"type":"뭔가_새것","x":1}"#, 0.0);
        f.on_ws(r#"{"s":"ethusdt","seq":7,"ex_ms":600100,"rx_us":0,"tx_us":1,"type":"trade","id":9,"px":1.0,"qty":2.0,"sell":true}"#, 0.0);
        assert_eq!((f.price, f.live.cells.len(), f.hub_seq), (1.0, 1, Some(7)));
        // 증분에 holes 가 없으면 = 구멍 없음
        f.on_ws(r#"{"s":"ethusdt","seq":8,"ex_ms":0,"rx_us":0,"tx_us":1,"type":"footprint","full":false,"bucket":0.5,"barSeconds":300,"barsExpected":144,"ready":true,"retailMaxUsd":1,"whaleMinUsd":2,"bars":[]}"#, 0.0);
        assert!(f.holes.is_empty());
        // 1초 수급 증분 = s1 칸(초마다 덮어쓰기)
        f.on_ws(r#"{"s":"ethusdt","seq":9,"ex_ms":0,"rx_us":0,"tx_us":1,"type":"supply1s","now":601,"seconds":[[600,1,0,0,0,2,0,9.5]],"partial":{"bn":[601,0,0,0,0,0,1,9.6],"okx":null,"spot":null}}"#, 0.0);
        assert_eq!((f.s1.now, f.s1.bn.len(), f.s1.bn[&600][4], f.hub_seq), (601, 2, 2.0, Some(9)));
        // 빈 번호 → 끊고 다시(다음 tick 이 연다) · 그 메시지는 안 먹는다
        f.on_ws(r#"{"s":"ethusdt","seq":11,"ex_ms":600200,"rx_us":0,"tx_us":1,"type":"trade","id":10,"px":3.0,"qty":2.0,"sell":true}"#, 0.0);
        assert_eq!((f.price, f.out.drain(..).collect::<Vec<_>>()), (1.0, vec![Req::WsClose]));
        f.tick(1.0, false, false);
        assert!(f.out.contains(&Req::WsOpen("/rt".into())));
    }
    /// 12-01: 닫히지 않고 조용해진 소켓 = 끊고 다시(허브 20초 · 직결 60초) · 말이 오는 동안은 그대로
    #[test]
    fn silent_socket_reconnects() {
        for (src, quiet, msg) in [(Source::Push, 20_000.0, r#"{"s":"*","seq":1,"type":"prices"}"#), (Source::Poll, 60_000.0, "{}")] {
            let mut f = Feed::new("eth", "ETHUSDT", src, Urls::default(), false);
            f.ensure_ws(1000.0, false);
            f.out.clear();
            f.on_ws(msg, 1000.0 + quiet - 1.0);
            f.ensure_ws(1000.0 + quiet * 1.5, false);
            assert!(f.out.is_empty(), "말이 왔으면 그대로");
            f.ensure_ws(1000.0 + quiet * 2.0 + 1.0, false);
            let o: Vec<_> = f.out.drain(..).collect();
            assert_eq!(o.first(), Some(&Req::WsClose), "{o:?}");
            assert!(o.iter().any(|r| matches!(r, Req::WsOpen(_))), "같은 장에 다시 연다 {o:?}");
        }
    }
}
