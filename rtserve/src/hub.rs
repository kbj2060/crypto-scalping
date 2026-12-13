//! rtcore 허브(`/rt` · rtcore/src/proto.rs) 구독 → 메모리 상태 엔드포인트(/api/supply-1s · /api/footprint)와 SSE 둘(/api/stream · /api/events).
//! 원본은 이 상태를 자기 프로세스의 수집 루프(coin_flow · collect_force_orders)가 채웠다 -- 여기서는 rtcore 가 민 값을 받아 쌓기만 한다.
//! 받는 규칙은 proto.rs 주석 그대로: 스냅숏 = 통째로 · Supply1s = Supply1s::merge(초마다 덮어쓰기) · Footprint = 칸마다 덮어쓰기 + drop + 창 자르기.
//! 응답 모양·창(최근 660초)·커서(since*)는 server.py supply_1s_payload(4181)·api_footprint(3971)·api_stream(3130)·api_events(3651) 그대로.

use std::collections::{BTreeMap, HashMap};
use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use rtcore::proto::{Event, Footprint, Level, Stamped, Supply1s};
use serde_json::{json, Map, Value};

use crate::py::{self, f};
use crate::{http_exc, Config, Req, Resp, MARKET_ASSETS};

/// 원본 SUPPLY_1S_SECONDS(coin_flow.py:94) · FOOTPRINT_BARS(51) · FOOTPRINT_KEEP_BARS(86) · FOOTPRINT_BAR_SECONDS(50)
const SUPPLY_S: i64 = 660;
const FP_BARS: i64 = 12;
const FP_KEEP: i64 = 288;
const BAR_S: i64 = 300;

#[derive(Default)]
pub struct Sym {
    pub supply: Option<Supply1s>,
    /// 풋프린트 머리(마지막 메시지의 칸 폭·ready·경계) + 봉(시각 → (가격 비트 → 칸, dhl))
    pub fp_head: Option<Footprint>,
    pub fp_bars: BTreeMap<i64, (BTreeMap<u64, Level>, Option<[f64; 3]>)>,
    /// 코어 Micro 의 OKX OI 5분 Δ(봉 → (ΔOI, 봉 끝 OI) · 원본 api_oi_5m okx_d · 반올림 전)와 OKX first_bar
    pub okx_oi5m: BTreeMap<i64, (f64, f64)>,
    pub okx_from: Option<i64>,
    /// 코어 Liq5m(바이낸스 봉 · OKX·Bybit 몫) -- 원본 liq_5m[asset]·liq_5m_state·okx_liq_events·bybit_liq_events 자리
    pub liq: Option<rtcore::proto::Liq5m>,
    /// 2026-11-24 -- 코어 틱 봉(Snapshot.tick 통째로 · TickBars 밀기 = TickBars::merge) · 풋프린트 1분봉(Fp1mView)
    pub ticks: Option<rtcore::proto::TickBars>,
    pub fp1m: rtcore::proto::Fp1mView,
    /// 2026-11-29 호가 기울기 링(/api/tilt) -- (센 초, OBI-10, OBI-25, QI) · 최근 TILT_KEEP 개
    pub tilt: std::collections::VecDeque<(i64, f64, f64, Option<f64>)>,
    /// 2026-12-10 풋프린트 «고래 주문 버블»: 코어 고래 주문(TickBars.big · 주문 하나 = 같은 가격 되묶음 · 명목 ≥ 고래 하한)을 첫 체결 봉별로 --
    /// 봉 → [(가격, 수량, 매도)] · fp_big_next = 다음에 받을 번호. 코어 목록은 BIG_KEEP(2000 ≈ 6시간)뿐이라 여기서 FP_KEEP 봉(24시간)까지 든다.
    pub fp_big: BTreeMap<i64, Vec<(f64, f64, bool)>>,
    pub fp_big_next: i64,
}

/// 상황 카드 재료(코인마다 · 코어가 민 것) + 마지막 계산 결과. CTX.md «붙이는 쪽 사용법» 그대로.
#[derive(Default)]
pub struct SitLive {
    /// 코어 Situation(직렬화 값) · 마지막 호가(매수가·수량·매도가·수량) · Micro 의 vol60·liq60·streams · flow 를 쌓은 nets
    pub core: HashMap<String, Value>,
    pub book: HashMap<String, (f64, f64, f64, f64)>,
    pub vol60: HashMap<String, f64>,
    pub liq60: HashMap<String, Value>,
    pub streams: HashMap<String, rtcore::proto::Streams>,
    pub nets: HashMap<String, rtcore::situation::FlowNets>,
    /// 마지막 /api/situation 본문 · SSE 한 줄 · computed_at
    pub out: Option<(Value, String, f64)>,
    /// 마지막 situation_tick 의 x(원본 situation_state["ctx"] · 시장 맥락 재료 -- mc_live.rs)
    pub x: Map<String, Value>,
    /// ETH 밖 코인(RTSERVE_MICRO_ALL=1): 코인 → (x, evidence) -- 원본 compute_situation 이 코인마다 남기는 ctx · now.evidence
    pub x_by: HashMap<String, (Map<String, Value>, Value)>,
}

#[derive(Default)]
pub struct Live {
    pub sit: Mutex<SitLive>,
    pub syms: Mutex<HashMap<String, Sym>>,
    /// 종목(대문자) → (가격, 거래소 ms) -- 원본 /api/events tickers 의 원천(REST ticker/price 대신 허브 Prices)
    pub prices: Mutex<BTreeMap<String, (f64, i64)>>,
    pub connected: Mutex<bool>,
    /// 시장 맥락 재료(mc_live.rs) · 상황 틱 상태(ETH · 시장 맥락이 미시 링을 읽는다)
    pub mc: Mutex<crate::mc_live::McLive>,
    pub run: Mutex<SitRun>,
    /// ETH 밖 코인의 미시 틱 상태(RTSERVE_MICRO_ALL=1 일 때만 찬다 · 코인마다 잠금 하나)
    pub runs: Mutex<HashMap<String, Arc<Mutex<SitRun>>>>,
}

impl Live {
    /// 코인의 미시 상태 잠금(ETH = run) 안에서 f
    pub fn with_run<T>(&self, asset: &str, f: impl FnOnce(&SitRun) -> T) -> Option<T> {
        if asset == "eth" {
            return Some(f(&self.run.lock().unwrap()));
        }
        let r = self.runs.lock().unwrap().get(asset).cloned()?;
        let g = r.lock().unwrap();
        Some(f(&g))
    }
}

impl Live {
    fn put_sit_micro(&self, s: &str, mc: &rtcore::proto::Micro) {
        let mut st = self.sit.lock().unwrap();
        st.vol60.insert(s.into(), mc.vol60);
        st.liq60.insert(s.into(), serde_json::to_value(&mc.liq60).unwrap_or(Value::Null));
        if let Some(x) = &mc.streams {
            st.streams.insert(s.into(), x.clone());
        }
        if let Some(f) = &mc.flow {
            crate::ctx_x::apply_flow(st.nets.entry(s.into()).or_default(), f);
        }
    }

    /// 허브 메시지 한 건(모르는 type·칸은 건너뛴다)
    pub fn apply(&self, v: &str) {
        let Ok(m) = serde_json::from_str::<Stamped>(v) else { return };
        match m.ev {
            Event::Snapshot { supply, footprint, micro, liq5m, situation, book, tick, fp1m, mark, .. } => {
                if let Some(mk) = mark {
                    self.mc.lock().unwrap().put_mark(&mk);
                }
                {
                    let mut st = self.sit.lock().unwrap();
                    if let Some(v) = situation.and_then(|s| serde_json::to_value(&s).ok()) {
                        st.core.insert(m.s.clone(), v);
                    }
                    if let Some(Event::Book { bid, bid_qty, ask, ask_qty, .. }) = book.map(|b| b.ev) {
                        st.book.insert(m.s.clone(), (bid, bid_qty, ask, ask_qty));
                    }
                }
                if let Some(mc) = &micro {
                    self.put_sit_micro(&m.s, mc);
                }
                let mut g = self.syms.lock().unwrap();
                let s = g.entry(m.s.clone()).or_default();
                s.liq = liq5m;
                s.okx_oi5m.clear();
                if let Some(mc) = micro {
                    put_micro(s, mc);
                }
                s.supply = Some(supply);
                if let Some(t) = &tick {
                    put_big(s, &t.big);
                }
                s.ticks = tick;
                s.fp1m = Default::default();
                if let Some(m) = fp1m {
                    s.fp1m.apply(m);
                }
                s.fp_bars.clear();
                if let Some(fp) = footprint {
                    put_fp(s, fp);
                } else {
                    s.fp_head = None;
                }
            }
            Event::Supply1s(n) => {
                let mut g = self.syms.lock().unwrap();
                let s = g.entry(m.s.clone()).or_default();
                match &mut s.supply {
                    Some(old) => old.merge(n),
                    None => s.supply = Some(n),
                }
                prune(s.supply.as_mut().unwrap());
            }
            Event::Footprint(fp) => {
                let mut g = self.syms.lock().unwrap();
                put_fp(g.entry(m.s.clone()).or_default(), fp);
            }
            Event::TickBars(t) => {
                let mut g = self.syms.lock().unwrap();
                let s = g.entry(m.s.clone()).or_default();
                put_big(s, &t.big);
                match &mut s.ticks {
                    Some(o) => o.merge(t),
                    None => s.ticks = Some(t),
                }
            }
            Event::Footprint1m(f) => {
                self.syms.lock().unwrap().entry(m.s.clone()).or_default().fp1m.apply(f);
            }
            Event::Liq5m(l) => {
                let mut g = self.syms.lock().unwrap();
                put_liq(g.entry(m.s.clone()).or_default(), l);
            }
            Event::Micro(mc) => {
                self.put_sit_micro(&m.s, &mc);
                let mut g = self.syms.lock().unwrap();
                put_micro(g.entry(m.s.clone()).or_default(), mc);
            }
            Event::Situation(s) => {
                if let Ok(v) = serde_json::to_value(&s) {
                    self.sit.lock().unwrap().core.insert(m.s.clone(), v);
                }
            }
            Event::Book { bid, bid_qty, ask, ask_qty, .. } => {
                self.sit.lock().unwrap().book.insert(m.s.clone(), (bid, bid_qty, ask, ask_qty));
            }
            Event::Mark { .. } => self.mc.lock().unwrap().put_mark(&m),
            Event::Prices { rows } => {
                let mut p = self.prices.lock().unwrap();
                for (s, px, ms) in rows {
                    p.insert(s.to_uppercase(), (px, ms));
                }
            }
            _ => {}
        }
    }
}

/// Micro 의 okx_oi5m = 바뀐 봉부터 끝까지(받는 쪽은 봉마다 덮어쓴다 · proto.rs) · okx_from = 마지막 값
/// /api/tilt 가 들고 있는 기울기 개수(Micro 는 바뀐 초만 오므로 «초»가 아니라 «건» -- 화면 호가 띠 5분 선을 칠한다)
const TILT_KEEP: usize = 330;

fn put_micro(s: &mut Sym, mc: rtcore::proto::Micro) {
    if let (Some(o10), Some(o25)) = (mc.obi10, mc.obi25) {
        s.tilt.push_back((mc.ts, o10, o25, mc.qi));
        while s.tilt.len() > TILT_KEEP { s.tilt.pop_front(); }
    }
    for (b, d, c) in mc.okx_oi5m {
        s.okx_oi5m.insert(b, (d, c));
    }
    while s.okx_oi5m.len() > 600 {
        s.okx_oi5m.pop_first(); // ponytail: 원본 okx_oi_5m 링보다 넉넉히(288봉 창) -- 원본 보관 길이와 맞출 필요가 생기면 그 상수로
    }
    if mc.okx_from.is_some() {
        s.okx_from = mc.okx_from;
    }
}

/// Liq5m 밀기 = 바뀐 봉만(봉마다 덮어쓰기) · okx·bybit 는 실리면 통째로 갈아 끼운다(proto.rs) · 288봉 밖은 버린다(원본 liq_5m_add 청소)
fn put_liq(s: &mut Sym, l: rtcore::proto::Liq5m) {
    let Some(old) = &mut s.liq else {
        s.liq = Some(l);
        return;
    };
    old.from_s = l.from_s;
    let mut m: BTreeMap<i64, rtcore::proto::Liq5mRow> = old.bars.drain(..).map(|r| (r.0, r)).collect();
    m.extend(l.bars.into_iter().map(|r| (r.0, r)));
    if let Some(top) = m.keys().next_back().copied() {
        m.retain(|b, _| *b >= top - FP_KEEP * BAR_S);
    }
    old.bars = m.into_values().collect();
    if l.okx.is_some() {
        old.okx = l.okx;
    }
    if l.bybit.is_some() {
        old.bybit = l.bybit;
    }
}

/// 받아 쌓는 칸이 끝없이 자라지 않게: 원본 창(660초)보다 오래된 초를 버린다(원본 링도 그만큼만 든다)
fn prune(s: &mut Supply1s) {
    let keep = |now: i64| move |t: i64| t > now - SUPPLY_S - 5;
    let (bn, okx, spot) = (keep(s.now), keep(s.okx_now), keep(s.spot_now));
    s.seconds.retain(|r| bn(r.0));
    s.liq.retain(|r| bn(r.0));
    s.okx.retain(|r| okx(r.0));
    s.okx_liq.retain(|r| okx(r.0));
    s.spot.retain(|r| spot(r.0));
    let last_oi = s.okx_oi.last().map_or(0, |r| r.0);
    s.okx_oi.retain(|r| r.0 > last_oi - SUPPLY_S - 5);
    let b = s.bybit_liq.last().map_or(0, |r| r.0);
    s.bybit_liq.retain(|r| r.0 > b - SUPPLY_S - 5);
}

/// 고래 주문을 봉별로 쌓는다(번호가 지난번보다 큰 것만 · 번호가 거꾸로 = 코어가 번호를 새로 시작 → 처음부터 받는다) · FP_KEEP 봉 앞은 버린다.
/// rtserve 를 다시 띄우면 코어 스냅숏(최근 24시간 · rtcore proto BIG_KEEP_MS)에서 다시 채운다.
fn put_big(s: &mut Sym, rows: &[rtcore::proto::BigRow]) {
    if rows.last().is_some_and(|r| r.0 + 1 < s.fp_big_next) {
        s.fp_big_next = 0;
    }
    for r in rows {
        if r.0 < s.fp_big_next {
            continue;
        }
        s.fp_big.entry(r.1.div_euclid(1000).div_euclid(BAR_S) * BAR_S).or_default().push((r.2, r.3, r.4));
        s.fp_big_next = r.0 + 1;
    }
    if let Some(&last) = s.fp_big.keys().next_back() {
        s.fp_big = s.fp_big.split_off(&(last - (FP_KEEP - 1) * BAR_S));
    }
}

/// proto.rs Footprint 받는 규칙: full 이면 통째로 · 칸은 가격으로 덮어쓰고 · dhl 통째로 · drop · barsExpected 넘으면 오래된 쪽부터
fn put_fp(s: &mut Sym, fp: Footprint) {
    if fp.full {
        s.fp_bars.clear();
    }
    for b in &fp.bars {
        let e = s.fp_bars.entry(b.time).or_default();
        for l in &b.levels {
            e.0.insert(l.0.to_bits(), *l);
        }
        e.1 = b.dhl;
    }
    for t in &fp.drop {
        s.fp_bars.remove(t);
    }
    while s.fp_bars.len() > fp.bars_expected {
        s.fp_bars.pop_first();
    }
    s.fp_head = Some(Footprint { bars: Vec::new(), drop: Vec::new(), ..fp });
}

/// 구독 루프: 붙고 → `{"subscribe":[…]}` → 받는 대로 Live 에. 끊기면 1·2·4…30초 뒤 다시(rtorder coreval::subscribe 와 같은 꼴).
pub async fn subscribe(url: String, symbols: Vec<String>, live: Arc<Live>) {
    let mut wait = 1.0f64;
    loop {
        if let Ok((mut ws, _)) = tokio_tungstenite::connect_async(url.as_str()).await {
            let sub = json!({"subscribe": symbols}).to_string();
            if ws.send(tokio_tungstenite::tungstenite::Message::Text(sub.into())).await.is_ok() {
                *live.connected.lock().unwrap() = true;
                wait = 1.0;
                while let Some(Ok(m)) = ws.next().await {
                    if let tokio_tungstenite::tungstenite::Message::Text(t) = m {
                        live.apply(t.as_str());
                    }
                }
            }
            *live.connected.lock().unwrap() = false;
        }
        tokio::time::sleep(Duration::from_secs_f64(wait)).await;
        wait = (wait * 2.0).min(30.0);
    }
}

// ───────────────────────── /api/supply-1s (server.py:4181 supply_1s_payload) ─────────────────────────

fn q_int(q: &HashMap<String, String>, k: &str) -> i64 {
    q.get(k).and_then(|v| crate::api::py_int_str(v)).map_or(0, |v| v.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
}

fn rows8(rows: &[rtcore::proto::SecRow], lo: i64, hi: i64) -> Vec<Value> {
    rows.iter().filter(|r| lo < r.0 && r.0 < hi).map(|r| json!([r.0, f(r.1), f(r.2), f(r.3), f(r.4), f(r.5), f(r.6), f(r.7)])).collect()
}

fn liq5(rows: &[rtcore::proto::LiqRow], ok: impl Fn(i64) -> bool) -> Vec<Value> {
    rows.iter().filter(|r| ok(r.0)).map(|r| json!([r.0, f(r.1), f(r.2), r.3, r.4])).collect()
}

/// 원본 oi_1s 링(coin_flow.py collect_oi_1s 641~665: 수집기 hot oi_1s 꼬리를 0.5초마다 읽어 초 → 마지막 값 · 지금−660초 앞은 버림) +
/// supply_1s_payload 4299~4301(oi_floor = max(sinceOi, 가장 늦은 초 − 660) 뒤 초만). 2026-11-22 병행 대조에서 rtserve 가 늘 [] 를 내던 결함을 고침
/// (전엔 «REST 폴링 = 코어 범위 밖»으로 잘못 알았다 -- 원본도 hot 을 읽는다).
/// ponytail: 부를 때마다 hot 을 읽는다(SSE 0.25초 틱 포함 · 읽기 ~1ms) -- 무거우면 0.5초 메모로
fn oi_rows(cfg: &Config, symbol: &str, since: i64) -> Vec<Value> {
    let wall = (cfg.now)();
    let lo = ((wall - SUPPLY_S as f64) * 1000.0) as i64 - 30_000;
    let Ok(rows) = crate::api::rows(&cfg.root.join("data/hot/binance_ctx.sqlite"), "SELECT ts_ms, open_interest FROM oi_1s WHERE symbol = ? AND ts_ms > ? ORDER BY ts_ms",
        &[rusqlite::types::Value::Text(symbol.into()), rusqlite::types::Value::Integer(lo)]) else { return vec![] };
    let mut ring: BTreeMap<i64, f64> = BTreeMap::new();
    for r in rows {
        if let (Some(t), Some(v)) = (r[0].as_i64(), r[1].as_f64()) {
            ring.insert(t.div_euclid(1000), v);
        }
    }
    let cut = wall.trunc() as i64 - SUPPLY_S;
    ring.retain(|k, _| *k >= cut);
    let floor = since.max(ring.keys().next_back().copied().unwrap_or(0) - SUPPLY_S);
    ring.range(floor + 1..).map(|(k, v)| json!([k, f(*v)])).collect()
}

/// 원본 supply_1s_payload 의 모양과 창·커서.
pub fn supply_payload(cfg: &Config, live: &Live, symbol: &str, q: &HashMap<String, String>) -> V {
    let g = live.syms.lock().unwrap();
    let empty = Supply1s {
        now: 0, retail_max_usd: 0.0, whale_min_usd: 0.0, seconds: vec![], partial: rtcore::proto::Partial { bn: None, okx: None, spot: None },
        liq: vec![], spot: vec![], spot_now: 0, spot_meta: rtcore::proto::SpotMeta { connected: false, trade_age: None, errors: 0 },
        okx: vec![], okx_now: 0, okx_meta: rtcore::proto::OkxMeta { connected: false, trade_age: None, oi_age: None, inst: String::new(), errors: 0 },
        okx_liq: vec![], okx_oi: vec![], bybit_liq: vec![], oi: vec![],
    };
    let s = g.get(symbol).and_then(|x| x.supply.as_ref()).unwrap_or(&empty);
    let (sm, sw) = band(symbol);
    let (retail, whale) = if s.now == 0 && s.seconds.is_empty() { (sm, sw) } else { (s.retail_max_usd, s.whale_min_usd) };
    let wall = (cfg.now)().trunc() as i64;
    let bnow = wall - 3;
    let bfloor = q_int(q, "sinceBybitLiq").max(bnow - SUPPLY_S);
    let bybit = liq5(&s.bybit_liq, |x| bfloor < x && x <= bnow);
    let spot_floor = q_int(q, "sinceSpot").max(s.spot_now - SUPPLY_S);
    let okx_floor = q_int(q, "sinceOkx").max(s.okx_now - SUPPLY_S);
    let okx_oi_floor = q_int(q, "sinceOkxOi").max(s.okx_oi.last().map_or(0, |r| r.0) - SUPPLY_S);
    let okx_liq_floor = q_int(q, "sinceOkxLiq").max(s.okx_now - SUPPLY_S);
    let part = |p: &Option<rtcore::proto::SecRow>| p.map_or(Value::Null, |r| json!([r.0, f(r.1), f(r.2), f(r.3), f(r.4), f(r.5), f(r.6), f(r.7)]));
    let partial = json!({"okx": part(&s.partial.okx), "spot": part(&s.partial.spot), "bn": part(&s.partial.bn)});
    let okx_meta = json!({"connected": s.okx_meta.connected, "tradeAge": s.okx_meta.trade_age.map_or(Value::Null, f), "oiAge": s.okx_meta.oi_age.map_or(Value::Null, f),
                          "inst": s.okx_meta.inst, "errors": s.okx_meta.errors});
    let spot_meta = json!({"connected": s.spot_meta.connected, "tradeAge": s.spot_meta.trade_age.map_or(Value::Null, f), "errors": s.spot_meta.errors});
    let okx = rows8(&s.okx, okx_floor, s.okx_now);
    let okx_oi: Vec<Value> = s.okx_oi.iter().filter(|r| r.0 > okx_oi_floor).map(|r| json!([r.0, f(r.1)])).collect();
    let okx_liq = liq5(&s.okx_liq, |x| okx_liq_floor < x && x < s.okx_now);
    let spot = rows8(&s.spot, spot_floor, s.spot_now);
    let o = |pairs: Vec<(&str, V)>| Value::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect::<Map<String, V>>());
    if s.now == 0 && s.partial.bn.is_none() && s.seconds.is_empty() {
        return o(vec![("symbol", json!(symbol.to_uppercase())), ("seconds", json!([])), ("now", json!(0)), ("oi", json!(oi_rows(cfg, symbol, q_int(q, "sinceOi")))), ("liq", json!([])), ("okx", json!(okx)),
            ("okxOi", json!(okx_oi)), ("okxLiq", json!(okx_liq)), ("okxNow", json!(s.okx_now)), ("bybitLiq", json!(bybit)), ("okxMeta", okx_meta),
            ("spot", json!(spot)), ("spotNow", json!(s.spot_now)), ("spotMeta", spot_meta), ("partial", partial), ("retailMaxUsd", f(retail)), ("whaleMinUsd", f(whale))]);
    }
    let newest = s.now;
    let liq_floor = q_int(q, "sinceLiq").max(newest - SUPPLY_S);
    let floor = q_int(q, "since").max(newest - SUPPLY_S);
    o(vec![("symbol", json!(symbol.to_uppercase())), ("now", json!(newest)), ("retailMaxUsd", f(retail)), ("whaleMinUsd", f(whale)), ("oi", json!(oi_rows(cfg, symbol, q_int(q, "sinceOi")))),
        ("liq", json!(liq5(&s.liq, |x| liq_floor < x && x < newest))), ("okx", json!(okx)), ("okxOi", json!(okx_oi)), ("okxLiq", json!(okx_liq)),
        ("okxNow", json!(s.okx_now)), ("bybitLiq", json!(bybit)), ("okxMeta", okx_meta), ("spot", json!(spot)), ("spotNow", json!(s.spot_now)),
        ("spotMeta", spot_meta), ("partial", partial), ("seconds", json!(rows8(&s.seconds, floor, newest)))])
}

type V = Value;

/// 코인별 (리테일 상한, 고래 하한) -- scripts/live_trade_tape_collector size_bands(SIZE_BANDS_USD · 없으면 ETH 1만/10만)
pub(crate) fn band(symbol: &str) -> (f64, f64) {
    const B: [(&str, f64, f64); 10] = [("solusdt", 7_500.0, 55_000.0), ("xrpusdt", 3_400.0, 23_000.0), ("btcusdt", 13_000.0, 160_000.0), ("zecusdt", 1_000.0, 6_000.0),
        ("sndkusdt", 1_000.0, 6_700.0), ("soxlusdt", 3_900.0, 36_000.0), ("skhynixusdt", 700.0, 4_300.0), ("muusdt", 700.0, 5_400.0), ("qqqusdt", 7_700.0, 51_000.0), ("spyusdt", 3_800.0, 26_000.0)];
    B.iter().find(|x| x.0 == symbol).map_or((10_000.0, 100_000.0), |x| (x.1, x.2))
}

/// 원본 flow_for(1725): `?asset=` 소문자 · 흐름 엔진이 꺼진 코인이면 404 flow_off
fn flow_symbol(cfg: &Config, req_asset: Option<&str>) -> Result<String, Resp> {
    let a = req_asset.filter(|a| !a.is_empty()).unwrap_or("eth").to_lowercase();
    if cfg.flows().contains(&a.as_str()) { Ok(format!("{a}usdt")) } else { Err(http_exc(404, Some("flow_off"), &[])) }
}

fn qmap(req: &Req) -> HashMap<String, String> {
    let mut m = HashMap::new();
    for (k, v) in &req.query {
        m.entry(k.clone()).or_insert_with(|| v.clone()); // request.query.get = 첫 값
    }
    m
}

/// GET /api/supply-1s (server.py:4341)
pub fn api_supply(cfg: &Config, live: &Live, req: &Req) -> Resp {
    match flow_symbol(cfg, req.q("asset")) {
        Ok(sym) => Resp::json(&supply_payload(cfg, live, &sym, &qmap(req))),
        Err(r) => r,
    }
}

// ───────────────────────── /api/footprint (server.py:3971) ─────────────────────────

/// GET /api/footprint -- ?bars(1~288 · 기본 12)·?since(봉 시각 · ready 일 때만 증분)
/// 다른 곳(문서 §의도한 차이): `agg`(aggTrades 로 메운 봉) 는 코어가 싣지 않아 늘 false · 코어 스냅숏은 최근 144봉까지 · dhl 은 코어 판(rtcore footprint.rs 머리 주석).
pub fn api_footprint(cfg: &Config, live: &Live, req: &Req) -> Resp {
    let sym = match flow_symbol(cfg, req.q("asset")) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let want = match req.q("bars") {
        None => FP_BARS,
        Some(b) => crate::api::py_int_str(b).map_or(FP_BARS, |n| n.clamp(1, FP_KEEP as i128) as i64),
    };
    let since = req.q("since").map_or(Some(0), |s| crate::api::py_int_str(s).map(|v| v as i64)).unwrap_or(0);
    let g = live.syms.lock().unwrap();
    let s = g.get(&sym);
    let head = s.and_then(|s| s.fp_head.as_ref());
    let (sm, sw) = band(&sym);
    let ready = head.is_some_and(|h| h.ready);
    let full = since <= 0 || !ready;
    if req.q("tf") == Some("1m") {
        // server.py footprint_1m(3997~4016): m1_from 앞 봉·OHLC 없는 봉은 뺀다 · 칸은 가격 차례 · ?since 는 5분봉과 같은 규약
        let mut bars = Vec::new();
        if let Some(s) = s {
            for (t, (lv, ohlc)) in s.fp1m.bars.range(s.fp1m.m1_from..) {
                let Some(o) = ohlc else { continue };
                if !full && *t < since {
                    continue;
                }
                let levels: Vec<V> = lv.values().map(|l| json!([f(l.0), f(l.1), f(l.2), f(l.3), f(l.4), f(l.5), f(l.6)])).collect();
                bars.push(json!({"time": t, "ohlc": [f(o[0]), f(o[1]), f(o[2]), f(o[3])], "levels": levels}));
            }
        }
        let bucket = head.map_or_else(|| fp_bucket(&sym), |h| h.bucket);
        return Resp::json(&json!({"symbol": sym.to_uppercase(), "bucket": f(bucket), "barSeconds": 60, "barsExpected": 120, "ready": ready, "full": full,
                                  "retailMaxUsd": f(head.map_or(sm, |h| h.retail_max_usd)), "whaleMinUsd": f(head.map_or(sw, |h| h.whale_min_usd)),
                                  "venues": ["binance-perp"], "bars": bars}));
    }
    let mut bars = Vec::new();
    if let Some(s) = s {
        let n = s.fp_bars.len();
        for (t, (lv, dhl)) in s.fp_bars.iter().skip(n.saturating_sub(want as usize)) {
            if !full && *t < since {
                continue;
            }
            let levels: Vec<V> = lv.values().map(|l| json!([f(l.0), f(l.1), f(l.2), f(l.3), f(l.4), f(l.5), f(l.6)])).collect();
            let mut b = Map::new();
            b.insert("time".into(), json!(t));
            b.insert("agg".into(), json!(false));
            b.insert("levels".into(), Value::Array(levels));
            if let Some(d) = dhl {
                b.insert("dhl".into(), json!([f(d[0]), f(d[1]), f(d[2])]));
            }
            // 2026-12-10 고래 주문 [가격, 명목 $, 매도 1/0] -- 화면이 «시장 고래 하한 × N» 으로 거른다(rtui marks::whale)
            if let Some(v) = s.fp_big.get(t).filter(|v| !v.is_empty()) {
                let dp = rtcore::footprint::spec(&sym).map_or(2, |x| x.1) as i32;
                let k = 10f64.powi(dp);
                b.insert("big".into(), Value::Array(v.iter().map(|&(px, q, sell)| json!([(px * k).round() / k, (px * q).round(), sell as u8])).collect()));
            }
            bars.push(Value::Object(b));
        }
    }
    let bucket = head.map_or_else(|| fp_bucket(&sym), |h| h.bucket);
    let v = json!({"symbol": sym.to_uppercase(), "bucket": f(bucket), "barSeconds": BAR_S, "barsExpected": want, "ready": ready, "full": full,
                   "retailMaxUsd": f(head.map_or(sm, |h| h.retail_max_usd)), "whaleMinUsd": f(head.map_or(sw, |h| h.whale_min_usd)),
                   "venues": ["binance-perp"], "bars": bars}); // 원본은 바이낸스 선물만(11-02 사용자 결정 · server.py 3981~3984)
    Resp::json(&v)
}

// ───────────────────────── /api/tick-bars (2026-11-24 · rtcore tick.rs · 원본 없음) ─────────────────────────

/// GET /api/tick-bars?asset=eth[&since=k1,k2,k3,k4,k5] -- 크기 순서대로 그 번호 이상인 닫힌 봉만(없거나 못 읽는 칸 = 보관분 전부) · cur 는 늘.
/// 봉 = [번호, 첫 ms, 끝 ms, 시, 고, 저, 종, 수량, 델타, 체결 수, [[가격, 수량], ..]] · 가격 = 종목 가격 자릿수(풋프린트 칸 가격과 같은 표) · 수량·델타 = 3자리.
/// 11번째(2026-11-25) = 풋프린트 칸 폭으로 묶은 가격 칸별 수량(가격 오름차순 · 화면의 «보이는 구간 POC» 재료).
pub fn api_tick_bars(cfg: &Config, live: &Live, req: &Req) -> Resp {
    let sym = match flow_symbol(cfg, req.q("asset")) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let dp = rtcore::footprint::spec(&sym).map_or(2, |s| s.1);
    let since: Vec<Option<i64>> = req.q("since").map(|s| s.split(',').map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
    let (lanes, big) = live.syms.lock().unwrap().get(&sym).and_then(|s| s.ticks.as_ref()).map(|t| (t.lanes.clone(), t.big.clone())).unwrap_or_default();
    let (p, q) = (|x: f64| f(py::round_nd(x, dp)), |x: f64| f(py::round_nd(x, 3)));
    let row = |b: &rtcore::proto::TickRow| {
        let cells: Vec<V> = b.10.iter().map(|c| json!([p(c.0), q(c.1)])).collect();
        json!([b.0, b.1, b.2, p(b.3), p(b.4), p(b.5), p(b.6), q(b.7), q(b.8), b.9, cells])
    };
    // 2026-11-25 큰 거래 버블: 고래 주문 [번호, 첫 체결 ms, 가격, 수량, 매도] · ?big=번호 이상만(없거나 못 읽으면 전부)
    let blo: Option<i64> = req.q("big").and_then(|s| s.trim().parse().ok());
    // 처음 묻기(?big 없음)는 최근 2000건만 -- 틱 차트는 그만큼만 든다(rtui tick.rs) · 코어는 24시간을 들고 있다(12-10)
    let skip = if blo.is_none() { big.len().saturating_sub(2000) } else { 0 };
    let big: Vec<V> = big.iter().skip(skip).filter(|b| blo.is_none_or(|k| b.0 >= k)).map(|b| json!([b.0, b.1, p(b.2), q(b.3), b.4])).collect();
    let mut ticks = Map::new();
    for (i, n) in rtcore::tick::SIZES.iter().enumerate() {
        let l = lanes.iter().find(|l| l.n == *n);
        let lo = since.get(i).copied().flatten();
        let bars: Vec<V> = l.map(|l| l.bars.iter().filter(|b| lo.is_none_or(|k| b.0 >= k)).map(row).collect()).unwrap_or_default();
        ticks.insert(n.to_string(), json!({"k": l.map_or(0, |l| l.k), "bars": bars, "cur": l.and_then(|l| l.cur.as_ref()).map_or(V::Null, row)}));
    }
    Resp::json(&json!({"symbol": sym.to_uppercase(), "sizes": rtcore::tick::SIZES, "ticks": ticks, "big": big}))
}

// ───────────────────────── /api/tilt (2026-11-29 · rtcore tilt.rs · 원본 없음) ─────────────────────────

/// GET /api/tilt?asset=eth -- 호가 기울기(거리 가중 OBI · 호가 diff 북)와 QI(bookTicker · 마이크로−중간가 ÷ 반 스프레드).
/// {"ts": 센 초, "obi10", "obi25", "qi", "hist": [[초, OBI-25], ..]} · 아직 없으면 {"ts": null, "hist": []}. 화면 호가 띠 «지금» 저울(rtui book.rs).
pub fn api_tilt(cfg: &Config, live: &Live, req: &Req) -> Resp {
    let sym = match flow_symbol(cfg, req.q("asset")) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let t: Vec<(i64, f64, f64, Option<f64>)> = live.syms.lock().unwrap().get(&sym).map(|s| s.tilt.iter().copied().collect()).unwrap_or_default();
    let r3 = |x: f64| f(py::round_nd(x, 3));
    let hist: Vec<V> = t.iter().map(|x| json!([x.0, r3(x.2)])).collect();
    Resp::json(&match t.last() {
        Some(&(ts, o10, o25, qi)) => json!({"ts": ts, "obi10": r3(o10), "obi25": r3(o25), "qi": qi.map_or(V::Null, r3), "hist": hist}),
        None => json!({"ts": V::Null, "hist": hist}),
    })
}

/// GET /api/bookdepth -- ETH 호가 ±1·2·5% 깊이 불균형((매수−매도)÷합 · rtcollect bookdepth.rs 5분 봉 · 서버 diff 전체북) 마지막 온전한 봉.
/// {"t": 봉 시작 ms, "dimb1", "dimb2", "dimb5"} · 없으면 {"t": null}. 화면 지표 «호가 ±1~5% 깊이»(rtui ovl.rs sg_rows · 12-14 연구 S 등급).
pub fn api_bookdepth(cfg: &Config, _req: &Req) -> Resp {
    let db = cfg.live_dir().join("bookdepth/ethusdt.sqlite");
    let r4 = |x: f64| f(py::round_nd(x, 4));
    // 지난 288봉(24h · 오래된 것부터) -- 마지막 행 = 지금 값 · rtui 차트 이름표(뒤집힌 봉)
    let rows = rusqlite::Connection::open_with_flags(&db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).and_then(|c| {
        let mut st = c.prepare("SELECT t, dimb1, dimb2, dimb5 FROM bars WHERE dimb1 IS NOT NULL AND dimb5 IS NOT NULL ORDER BY t DESC LIMIT 288")?;
        let v = st.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?, r.get::<_, f64>(2)?, r.get::<_, f64>(3)?)))?.collect::<Result<Vec<_>, _>>()?;
        Ok(v)
    });
    Resp::json(&match rows.as_deref() {
        Ok([(t, a, b, c), ..]) => json!({"t": t, "dimb1": r4(*a), "dimb2": r4(*b), "dimb5": r4(*c), "hist": rows.as_ref().unwrap().iter().rev().map(|(t, a, _, c)| json!([t, r4(*a), r4(*c)])).collect::<Vec<_>>()}),
        _ => json!({"t": V::Null}),
    })
}

/// dashboard/coin_flow.py FLOW_SPECS 칸 폭(코어가 아직 아무것도 안 보냈을 때만 쓴다)
pub(crate) fn fp_bucket(sym: &str) -> f64 {
    match sym {
        "solusdt" | "soxlusdt" => 0.02,
        "xrpusdt" => 0.0003,
        "btcusdt" => 15.0,
        "sndkusdt" | "skhynixusdt" | "muusdt" => 0.2,
        "qqqusdt" | "spyusdt" => 0.05, // 2026-12-07 rtcore footprint SPECS
        _ => 0.5,
    }
}

// ───────────────────────── SSE ─────────────────────────

pub type Body = http_body_util::combinators::BoxBody<Bytes, Infallible>;

/// SSE 응답 머리(원본 StreamResponse 의 headers 그대로 · 청크 전송)
fn sse(rx: tokio::sync::mpsc::Receiver<Bytes>) -> hyper::Response<Body> {
    use http_body_util::BodyExt;
    let stream = futures_util::stream::unfold(rx, |mut rx| async move { rx.recv().await.map(|b| (Ok::<_, Infallible>(hyper::body::Frame::data(b)), rx)) });
    let mut r = hyper::Response::new(BodyExt::boxed(http_body_util::StreamBody::new(stream)));
    let h = r.headers_mut();
    for (k, v) in [("content-type", "text/event-stream"), ("cache-control", "no-cache"), ("connection", "keep-alive"), ("x-accel-buffering", "no")] {
        h.insert(k, hyper::header::HeaderValue::from_static(v));
    }
    r
}

/// GET /api/stream (server.py:3130): 0.25초마다 `event: supply`(?supply=1 · 커서는 서버가 든다).
/// `event: situation` = 일곱째 조각부터(situation_run 이 매초 센 것 · computed_at 이 바뀔 때만 -- 원본 3175~3177). 빠진 재료는 문서 §상황 카드.
pub fn api_stream(cfg: Arc<Config>, live: Arc<Live>, req: &Req) -> Result<hyper::Response<Body>, Resp> {
    let mut q = qmap(req);
    let want = q.get("supply").map(String::as_str) == Some("1");
    let sym = if want { Some(flow_symbol(&cfg, q.get("asset").map(String::as_str))?) } else { None };
    let (tx, rx) = tokio::sync::mpsc::channel::<Bytes>(4);
    tokio::spawn(async move {
        const CURSORS: [(&str, &str); 8] = [("seconds", "since"), ("oi", "sinceOi"), ("liq", "sinceLiq"), ("okx", "sinceOkx"), ("okxOi", "sinceOkxOi"),
            ("okxLiq", "sinceOkxLiq"), ("spot", "sinceSpot"), ("bybitLiq", "sinceBybitLiq")];
        let mut sent_sit: Option<f64> = None;
        loop {
            if let Some(sym) = &sym {
                let sup = supply_payload(&cfg, &live, sym, &q);
                for (key, name) in CURSORS {
                    if let Some(last) = sup[key].as_array().and_then(|a| a.last()) {
                        let cur = q.get(name).and_then(|v| crate::api::py_int_str(v)).unwrap_or(0) as i64;
                        q.insert(name.into(), cur.max(last[0].as_i64().unwrap_or(0)).to_string());
                    }
                }
                let line = format!("event: supply\ndata: {}\n\n", rtbase::dumps(&sup, (",", ":"), false, None));
                if tx.send(Bytes::from(line)).await.is_err() {
                    return; // 끊김
                }
            } else if tx.is_closed() {
                return;
            }
            // 원본 3175~3177: computed_at 이 바뀌면 event: situation (hub 시계로 매초 센다)
            let sit = live.sit.lock().unwrap().out.as_ref().map(|o| (o.1.clone(), o.2));
            if let Some((line, ca)) = sit.filter(|(_, ca)| Some(*ca) != sent_sit) {
                sent_sit = Some(ca);
                if tx.send(Bytes::from(line)).await.is_err() {
                    return;
                }
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    });
    Ok(sse(rx))
}

/// /api/events 발행기 하나(원본 publish_dashboard_events · 1초): 상태 파일이 바뀐 때만 state(세 블록) · tickers · assets · acct_seq.
pub struct Events {
    pub clients: Mutex<Vec<tokio::sync::mpsc::Sender<Bytes>>>,
    /// (마지막 state 보기 · 마지막 tickers) -- 접속 즉시 보내는 첫 프레임의 원천
    pub latest: Mutex<(Value, Value)>,
    /// rtorder /internal/acct 의 seq(마지막으로 읽은 값 · 못 읽으면 그대로) -- watch = /api/acct-seq 긴 대기가 바뀌는 순간 깨어난다(12-10)
    pub acct_seq: tokio::sync::watch::Sender<i64>,
}

/// 원본 sse_state_view(1258): 화면이 읽는 세 블록만
fn state_view(st: &Value) -> Value {
    match st.get("state") {
        Some(s) if rtbase::truthy(s) => {
            let mut m = Map::new();
            for k in ["session", "microstructure", "tail_risk"] {
                m.insert(k.into(), s.get(k).cloned().unwrap_or(Value::Null));
            }
            json!({"state": m})
        }
        _ => st.clone(),
    }
}

/// datetime.now(timezone.utc).isoformat()
fn iso_utc(t: f64) -> String {
    let us = crate::api::now_us(t);
    let secs = us.div_euclid(1_000_000);
    let frac = us.rem_euclid(1_000_000);
    let (y, m, d) = rtbase::civil_from_days(secs.div_euclid(86400));
    let s = secs.rem_euclid(86400);
    let base = format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60);
    if frac == 0 { format!("{base}+00:00") } else { format!("{base}.{frac:06}+00:00") }
}

impl Events {
    /// 한 주기(원본 루프 한 바퀴): 상태 서명이 바뀌면 state 를 싣고 · 아니면 null
    pub fn tick(&self, cfg: &Config, live: &Live, last_sig: &mut Option<Option<(i128, u64)>>) -> String {
        let p = cfg.live_dir().join("dashboard_state.json");
        let sig = std::fs::metadata(&p).ok().map(|m| {
            use std::os::unix::fs::MetadataExt;
            (m.mtime() as i128 * 1_000_000_000 + m.mtime_nsec() as i128, m.size())
        });
        let changed = last_sig.as_ref() != Some(&sig);
        let mut latest = self.latest.lock().unwrap();
        if changed {
            let st = std::fs::read_to_string(&p).ok().and_then(|s| py::loads(&s).ok()).unwrap_or(Value::Null);
            latest.0 = state_view(&json!({"state": st}));
            *last_sig = Some(sig);
        }
        let now = (cfg.now)();
        let prices = live.prices.lock().unwrap();
        let mut tick = Map::new();
        for a in &cfg.assets {
            let i = MARKET_ASSETS.iter().position(|x| x == a).unwrap();
            let sym = MARKET_SYMBOL[i];
            if let Some((px, _)) = prices.get(sym).filter(|x| x.0 > 0.0) {
                tick.insert(a.clone(), json!({"symbol": sym, "price": f(*px), "ts": iso_utc(now)}));
            }
        }
        latest.1 = Value::Object(tick);
        let payload = json!({"state": if changed { latest.0.clone() } else { Value::Null }, "tickers": latest.1, "assets": cfg.assets,
                             "acct_seq": *self.acct_seq.borrow()}); // 원본 order_api.acct_seq() = rtorder /internal/acct 의 seq
        rtbase::dumps(&payload, (",", ":"), false, None)
    }

    /// 발행 루프: 1초마다 tick → 클라마다 칸 1개 큐(차 있으면 옛 것을 버리고 새 것) · 체결 번호는 0.2초마다 읽는다(12-10 손익절 체결 뒤 화면 선이 남던 것 -- /api/acct-seq)
    pub async fn run(self: Arc<Self>, cfg: Arc<Config>, live: Arc<Live>) {
        let mut last = None;
        for n in 0u64.. {
            let c2 = cfg.clone();
            if let Ok(Some(seq)) = tokio::task::spawn_blocking(move || crate::order::acct_seq(&c2)).await {
                self.acct_seq.send_if_modified(|v| std::mem::replace(v, seq) != seq);
            }
            if n % 5 != 0 {
                tokio::time::sleep(Duration::from_millis(200)).await;
                continue;
            }
            let enc = self.tick(&cfg, &live, &mut last);
            let frame = Bytes::from(format!("data: {enc}\n\n"));
            self.clients.lock().unwrap().retain(|c| match c.try_send(frame.clone()) {
                Ok(()) => true,
                Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => true, // ponytail: 원본은 옛 것을 버리고 새 것을 넣는다 -- 여기선 새 것을 버린다(다음 초에 다시 온다)
                Err(_) => false,
            });
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    /// GET /api/acct-seq?after=N: 체결 번호가 N 과 달라지면 바로(아니면 15초에) {"seq": 지금 번호} -- 화면은 받자마자 계좌를 다시 묻고 또 건다.
    /// 15초 = 웹 접착 fetch 20초 끊기·앱 ureq 20초 안쪽. after 없음·못 읽음 = 바로.
    pub async fn acct_seq_wait(&self, after: Option<i64>) -> serde_json::Value {
        let mut rx = self.acct_seq.subscribe();
        if let Some(a) = after {
            let _ = tokio::time::timeout(Duration::from_secs(15), rx.wait_for(|v| *v != a)).await;
        }
        json!({"seq": *rx.borrow()})
    }

    /// GET /api/events: 접속 즉시 {state, tickers, assets} · 그 뒤 발행 프레임 · 20초 조용하면 `: keepalive`
    pub fn connect(self: &Arc<Self>, cfg: &Config) -> hyper::Response<Body> {
        let (tx, rx) = tokio::sync::mpsc::channel::<Bytes>(1);
        let (otx, orx) = tokio::sync::mpsc::channel::<Bytes>(4);
        let first = {
            let l = self.latest.lock().unwrap();
            json!({"state": l.0, "tickers": l.1, "assets": cfg.assets})
        };
        self.clients.lock().unwrap().push(tx);
        tokio::spawn(async move {
            let mut rx = rx;
            if otx.send(Bytes::from(format!("data: {}\n\n", rtbase::dumps(&first, (",", ":"), false, None)))).await.is_err() {
                return;
            }
            loop {
                let b = match tokio::time::timeout(Duration::from_secs(20), rx.recv()).await {
                    Ok(Some(b)) => b,
                    Ok(None) => return,
                    Err(_) => Bytes::from_static(b": keepalive\n\n"),
                };
                if otx.send(b).await.is_err() {
                    return;
                }
            }
        });
        sse(orx)
    }
}

/// orders.py:338 MARKET_SYMBOLS 값(MARKET_ASSETS 와 같은 순서)
pub const MARKET_SYMBOL: [&str; 11] = ["ETHUSDT", "SOLUSDT", "BTCUSDT", "XRPUSDT", "HYPEUSDT", "SNDKUSDT", "SOXLUSDT", "SKHYNIXUSDT", "MUUSDT", "QQQUSDT", "SPYUSDT"];

// ───────────────────────── /api/oi-5m (server.py:4363~4411 · oi_5m_buckets 983~1019) ─────────────────────────

/// 원본 oi_5m_buckets: hot SQLite oi_1s(바이낸스 OI 1초 · 수집기가 씀) → 봉별 [봉, Δ, 봉 끝 OI, 건수, 공백]
pub fn oi_5m_buckets(cfg: &Config, bars: i64, symbol: &str) -> py::R<V> {
    let db = cfg.root.join("data/hot/binance_ctx.sqlite");
    if !db.exists() {
        return Ok(json!([]));
    }
    let floor = ((cfg.now)().trunc() as i64 / 300 - (bars - 1)) * 300;
    let Ok(raw) = crate::api::rows(&db, "SELECT ts_ms, open_interest FROM oi_1s WHERE symbol = ? AND ts_ms >= ? ORDER BY ts_ms",
        &[rusqlite::types::Value::Text(symbol.into()), rusqlite::types::Value::Integer((floor - 300) * 1000)]) else {
        (cfg.log)("oi-5m read failed"); // 원본: 표가 없으면 [] (첫 가동)
        return Ok(json!([]));
    };
    let mut agg: BTreeMap<i64, (f64, f64, i64)> = BTreeMap::new();
    for r in raw {
        let bar = crate::api::int_v(&r[0])?.div_euclid(1000).div_euclid(300) * 300;
        let v = py::to_float(&r[1])?;
        agg.entry(bar).and_modify(|a| {
            a.1 = v;
            a.2 += 1;
        }).or_insert((v, v, 1));
    }
    let mut out = Vec::new();
    let (mut prev_bar, mut prev_close) = (None::<i64>, 0.0);
    for (bar, (o, c, n)) in agg {
        let gap = prev_bar.is_none_or(|p| bar - p > 300);
        let delta = if gap { c - o } else { c - prev_close };
        prev_bar = Some(bar);
        prev_close = c;
        if bar >= floor {
            out.push(json!([bar, f(py::round_nd(delta, 3)), f(py::round_nd(c, 3)), n, if gap { 1 } else { 0 }]));
        }
    }
    Ok(Value::Array(out))
}

/// GET /api/oi-5m -- ?bars(1~288 · 기본 48) · 바이낸스 = hot oi_1s(swr 5초) · OKX = 코어 Micro.okx_oi5m(first_bar «뒤» 봉만 합산)
/// 다른 곳(문서 §5): «현재 OI»(openInterest)는 원본이 수집 루프의 1초 링 마지막 값 · rtserve 는 hot oi_1s 의 마지막 행(수집기 쓰기 주기만큼 늦을 수 있다)
pub fn api_oi_5m(cfg: &Config, req: &Req) -> Resp {
    let sym = match flow_symbol(cfg, req.q("asset")) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let bars = req.q("bars").map_or(Some(48), |b| crate::api::py_int_str(b).map(|v| v.clamp(1, 288) as i64)).unwrap_or(48);
    let (c, s2) = (cfg.clone(), sym.clone());
    let buckets = match cfg.swr.get(&format!("oi_5m:{sym}:{bars}"), 5.0, 0.0, Arc::new(move || oi_5m_buckets(&c, bars, &s2))) {
        Ok(Value::Array(b)) => b,
        _ => Vec::new(),
    };
    let last_oi = crate::api::rows(&cfg.root.join("data/hot/binance_ctx.sqlite"), "SELECT open_interest FROM oi_1s WHERE symbol = ? ORDER BY ts_ms DESC LIMIT 1",
        &[rusqlite::types::Value::Text(sym.clone())]).ok().and_then(|r| r.first().and_then(|x| x[0].as_f64()));
    let now_oi = last_oi.or_else(|| buckets.last().and_then(|b| b[2].as_f64())).unwrap_or(0.0);
    let g = cfg.live.syms.lock().unwrap();
    let (okx_d, okx_from) = g.get(&sym).map_or((BTreeMap::new(), 0), |s| (s.okx_oi5m.clone(), s.okx_from.unwrap_or(0)));
    drop(g);
    let bars_out: Vec<V> = if okx_d.is_empty() {
        buckets
    } else {
        buckets.into_iter().filter_map(|b| {
            let t = b[0].as_i64()?;
            let (d, c) = okx_d.get(&t).filter(|_| t > okx_from)?;
            let mut row = vec![json!(t), f(py::round_nd(b[1].as_f64()? + d, 3)), f(py::round_nd(b[2].as_f64()? + c, 3))];
            row.extend(b.as_array()?[3..].iter().cloned());
            Some(Value::Array(row))
        }).collect()
    };
    Resp::json(&json!({"symbol": sym.to_uppercase(), "barSeconds": 300, "openInterest": f(py::round_nd(now_oi, 3)),
        "venues": if okx_d.is_empty() { json!(["binance-perp"]) } else { json!(["binance-perp", "okx-swap"]) }, "bars": bars_out}))
}

// ───────────────── /api/liquidation-5m-history (server.py:4413~4473 · liq_5m_payload 537 · merge_okx_liq 878 · okx_liq_hot_bars 856 · merge_bybit_liq 833 · merge_hl_liq 907) ─────────────────

/// datetime.fromtimestamp(b, timezone.utc).isoformat() (정수 초)
fn iso_s(b: i64) -> String {
    iso_utc(b as f64)
}

/// 원본 liq_5m_payload: 기록 시작 봉과 그 앞은 안 싣고 · 빈 봉은 0
fn liq_payload(l: Option<&rtcore::proto::Liq5m>, bars: i64, now: f64) -> Map<String, V> {
    let now_bar = (now.trunc() as i64).div_euclid(BAR_S) * BAR_S;
    let from_bar = l.map_or(now.trunc() as i64, |l| l.from_s.trunc() as i64).div_euclid(BAR_S) * BAR_S; // 코어에 없음 = 원본 «기록 시작 = 지금»
    let rows: BTreeMap<i64, &rtcore::proto::Liq5mRow> = l.map(|l| l.bars.iter().map(|r| (r.0, r)).collect()).unwrap_or_default();
    let out: Vec<V> = (0..bars).rev().map(|k| now_bar - k * BAR_S).filter(|b| *b > from_bar).map(|b| {
        let (lo, sh, n, lp, sp) = rows.get(&b).map_or((0.0, 0.0, 0, None, None), |r| (r.1, r.2, r.3, r.4, r.5));
        json!({"ts": iso_s(b), "long_usd": f(py::round_nd(lo, 2)), "short_usd": f(py::round_nd(sh, 2)), "events": n,
               "long_min_px": lp.map(f), "short_max_px": sp.map(f), "partial": b == now_bar})
    }).collect();
    let mut m = Map::new();
    m.insert("warmed_up".into(), json!(true));
    m.insert("bars".into(), Value::Array(out));
    m.insert("error".into(), Value::Null);
    m.insert("source".into(), json!("dashboard-forceorder"));
    m
}

fn bar_t(b: &V) -> i64 {
    crate::api::iso_parse(b["ts"].as_str().unwrap_or("")).map_or(0, |(us, _)| us.div_euclid(1_000_000))
}

/// 봉에 거래소 몫을 더한다(원본 {**b, "long_usd": b + a0, …, key: {...}} -- 있는 칸은 제자리, 새 칸은 끝에)
fn add_venue(b: &mut V, lo: f64, sh: f64, n: i64, extra: &[(&str, V)]) {
    let o = b.as_object_mut().unwrap();
    for (k, a) in [("long_usd", lo), ("short_usd", sh)] {
        let v = o[k].as_f64().unwrap_or(0.0) + a;
        o.insert(k.into(), f(v));
    }
    let e = o["events"].as_i64().unwrap_or(0) + n;
    o.insert("events".into(), json!(e));
    for (k, v) in extra {
        o.insert((*k).into(), v.clone());
    }
}

fn rnd(x: f64) -> V {
    json!(py::round0(x).unwrap_or(0))
}

fn detail(lo: f64, sh: f64, n: i64) -> V {
    json!({"long_usd": rnd(lo), "short_usd": rnd(sh), "n": n})
}

/// 원본 okx_liq_hot_bars: hot okx_liquidations → ({봉: [롱USD, 숏USD, 건수]}, 이 종목 기록 시작 ms) · 실패 = ({}, None)
fn okx_liq_hot_bars(cfg: &Config, inst: &str) -> (BTreeMap<i64, (f64, f64, i64)>, Option<i64>) {
    use rusqlite::types::Value as S;
    let db = cfg.root.join("data/hot/okx_ctx.sqlite");
    let since = ((cfg.now)().trunc() as i64).div_euclid(BAR_S) - FP_KEEP;
    let start = match crate::api::rows(&db, "SELECT min(ts_ms) FROM okx_liquidations WHERE inst_id = ?", &[S::Text(inst.into())]) {
        Ok(r) => r.first().and_then(|x| x[0].as_i64()),
        Err(_) => return (BTreeMap::new(), None),
    };
    let Ok(rows) = crate::api::rows(&db, "SELECT ts_ms - ts_ms % ?, pos_side, sum(sz_base * coalesce(bk_px, 0)), count(*) \
                                          FROM okx_liquidations WHERE inst_id = ? AND ts_ms >= ? AND sz_base > 0 GROUP BY 1, 2",
        &[S::Integer(BAR_S * 1000), S::Text(inst.into()), S::Integer(since * BAR_S * 1000)]) else { return (BTreeMap::new(), None) };
    let mut out: BTreeMap<i64, (f64, f64, i64)> = BTreeMap::new();
    for r in rows {
        let a = out.entry(r[0].as_i64().unwrap_or(0).div_euclid(1000)).or_insert((0.0, 0.0, 0));
        let usd = r[2].as_f64().unwrap_or(0.0);
        if r[1].as_str() == Some("long") { a.0 += usd } else { a.1 += usd }
        a.2 += r[3].as_i64().unwrap_or(0);
    }
    (out, start)
}

/// 원본 hl_whale_liq_events: [(체결 ms, USD, 롱청산?, 주소)] · 없거나 실패 = []
fn hl_whale_liq_events(cfg: &Config, since_ms: i64, db: &str, coin: &str) -> Vec<(i64, f64, bool, String)> {
    use rusqlite::types::Value as S;
    let Ok(rows) = crate::api::rows(&cfg.root.join(db), "SELECT fill_ms, px * sz, dir, side, user FROM hl_liquidations\n                                      WHERE coin = ? AND fill_ms >= ?",
        &[S::Text(coin.into()), S::Integer(since_ms)]) else { return Vec::new() };
    rows.into_iter().map(|r| {
        let long = match r[2].as_str() {
            Some(d) if !d.is_empty() => d.contains("Long"),
            _ => r[3].as_str() == Some("A"),
        };
        let user = match &r[4] {
            Value::String(s) => s.clone(),
            Value::Null => "None".into(),
            v => v.to_string(),
        };
        (r[0].as_i64().unwrap_or(0), r[1].as_f64().unwrap_or(0.0), long, user)
    }).collect()
}

/// 원본 HL_LIQ_BY_ASSET(server.py:497)
pub(crate) fn hl_db(asset: &str) -> Option<String> {
    match asset {
        "eth" => Some("data/hot/hl_positions.sqlite".into()),
        "sol" | "xrp" => Some("data/hot/hl_positions_sol_xrp.sqlite".into()),
        "btc" | "sndk" | "soxl" | "skhynix" | "mu" => Some(format!("data/hot/hl_positions_{asset}.sqlite")),
        _ => None,
    }
}

/// GET /api/liquidation-5m-history -- 바이낸스·OKX(first_bar «뒤»)·Bybit = 코어 Liq5m · OKX first_bar «앞» = hot(swr 60) · HL = hot(swr 30)
pub fn api_liquidation_5m_history(cfg: &Config, req: &Req) -> Resp {
    let asset = match crate::api::coin_asset(req) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let bars = match req.q("bars") {
        None => FP_BARS,
        Some(b) => crate::api::py_int_str(b).map_or(FP_BARS, |n| n.clamp(1, FP_KEEP as i128) as i64),
    };
    let now = (cfg.now)();
    let sym = format!("{asset}usdt");
    let l = cfg.live.syms.lock().unwrap().get(&sym).and_then(|s| s.liq.clone());
    let mut payload = liq_payload(l.as_ref(), bars, now);
    let empty = payload["bars"].as_array().is_none_or(|b| b.is_empty());
    if !cfg.flows().contains(&asset.as_str()) || empty {
        return Resp::json(&Value::Object(payload));
    }
    let (okx, bybit) = l.map_or((None, None), |l| (l.okx, l.bybit));
    let okx_from = okx.as_ref().and_then(|o| o.from).unwrap_or(0);
    let inst = if asset == "eth" { std::env::var("DASHBOARD_OKX_INST").unwrap_or_else(|_| "ETH-USDT-SWAP".into()).to_uppercase() } else { format!("{}-USDT-SWAP", asset.to_uppercase()) };
    let (c, i2) = (cfg.clone(), inst.clone());
    let hot = cfg.swr.get(&format!("okx_liq_hot:{inst}"), 60.0, 0.0, Arc::new(move || {
        let (b, s) = okx_liq_hot_bars(&c, &i2);
        Ok(json!([b.into_iter().map(|(t, a)| json!([t, f(a.0), f(a.1), a.2])).collect::<Vec<_>>(), s]))
    })).unwrap_or(json!([[], null]));
    let hot_start = hot[1].as_i64();
    let hot_bars: BTreeMap<i64, (f64, f64, i64)> = hot[0].as_array().map(|a| a.iter().map(|r| (r[0].as_i64().unwrap_or(0), (r[1].as_f64().unwrap_or(0.0), r[2].as_f64().unwrap_or(0.0), r[3].as_i64().unwrap_or(0)))).collect()).unwrap_or_default();
    let mut out: Vec<V> = match payload.get_mut("bars") {
        Some(Value::Array(b)) => std::mem::take(b), // 자리는 그대로(원본 {**payload, "bars": …} 는 키 순서를 안 바꾼다)
        _ => Vec::new(),
    };
    let mut venues = vec![json!("binance-perp")];
    if okx_from != 0 || hot_start.is_some() {
        venues.push(json!("okx-swap"));
        let live: BTreeMap<i64, (f64, f64, i64)> = okx.map(|o| o.bars.into_iter().map(|r| (r.0, (r.1, r.2, r.3))).collect()).unwrap_or_default();
        let hot_first = hot_start.map(|s| s.div_euclid(1000).div_euclid(BAR_S) * BAR_S);
        for b in &mut out {
            let t = bar_t(b);
            let a = if okx_from != 0 && t > okx_from { Some(live.get(&t).copied().unwrap_or((0.0, 0.0, 0))) } else if hot_first.is_some_and(|h| t > h) {
                Some(hot_bars.get(&t).copied().unwrap_or((0.0, 0.0, 0)))
            } else { None };
            if let Some((lo, sh, n)) = a {
                add_venue(b, lo, sh, n, &[("okx", json!(true)), ("okx_detail", detail(lo, sh, n))]);
            }
        }
    }
    if let Some(first) = bybit.as_ref().and_then(|b| b.from) {
        venues.push(json!("bybit-perp"));
        let add: BTreeMap<i64, (f64, f64, i64)> = bybit.map(|b| b.bars.into_iter().map(|r| (r.0, (r.1, r.2, r.3))).collect()).unwrap_or_default();
        for b in &mut out {
            let t = bar_t(b);
            if t > first {
                let (lo, sh, n) = add.get(&t).copied().unwrap_or((0.0, 0.0, 0));
                add_venue(b, lo, sh, n, &[("bybit", detail(lo, sh, n))]);
            }
        }
    }
    if let Some(db) = hl_db(&asset) {
        let since = ((now - (FP_KEEP * BAR_S) as f64) * 1000.0).trunc() as i64;
        let (c, a2) = (cfg.clone(), asset.clone());
        let ev = cfg.swr.get(&format!("hl_whale_liq_events:{asset}"), 30.0, 0.0, Arc::new(move || {
            Ok(json!(hl_whale_liq_events(&c, since, &db, &a2.to_uppercase()).into_iter().map(|(t, u, l, w)| json!([t, f(u), l, w])).collect::<Vec<_>>()))
        })).unwrap_or(json!([]));
        let mut add: BTreeMap<i64, (f64, f64, i64, Vec<String>)> = BTreeMap::new();
        for e in ev.as_array().into_iter().flatten() {
            let a = add.entry(e[0].as_i64().unwrap_or(0).div_euclid(1000).div_euclid(BAR_S) * BAR_S).or_insert((0.0, 0.0, 0, Vec::new()));
            if e[2].as_bool() == Some(true) { a.0 += e[1].as_f64().unwrap_or(0.0) } else { a.1 += e[1].as_f64().unwrap_or(0.0) }
            a.2 += 1;
            let u = e[3].as_str().unwrap_or("").to_string();
            if !a.3.contains(&u) {
                a.3.push(u);
            }
        }
        let mut any = false;
        for b in &mut out {
            if let Some((lo, sh, n, users)) = add.get(&bar_t(b)) {
                any = true;
                add_venue(b, *lo, *sh, *n, &[("hl", json!({"long_usd": rnd(*lo), "short_usd": rnd(*sh), "n": n, "users": users[..users.len().min(5)]}))]);
            }
        }
        if any {
            venues.push(json!("hyperliquid-whales"));
        }
    }
    payload.insert("bars".into(), Value::Array(out));
    payload.insert("venues".into(), Value::Array(venues));
    Resp::json(&Value::Object(payload))
}

// ───────────────── 상황 카드(/api/situation · SSE event: situation) -- CTX.md «붙이는 쪽 사용법» · ctx_x::situation_tick ─────────────────

/// 붙이는 쪽 상태(ETH · 원본 micro_state·flow_all_hold)
#[derive(Default)]
pub struct SitRun {
    pub micro: crate::ctx_micro::MicroRef,
    pub fs: crate::ctx_x::FlowState,
    /// micro_state["flow_scales"]·["flow_scales_all"](원본 1942~1954 · 기준선 주기와 함께 · 실패·빈 결과면 있던 값)
    pub flow_scales: crate::ctx_x::Scales,
    pub flow_scales_all: HashMap<String, crate::ctx_x::Scales>,
    /// situation_state["bybit_bars"](원본 2470~2472 swr 20초) -- (읽은 시각, 봉)
    pub bybit: (f64, BTreeMap<i64, [f64; 4]>),
    /// situation_state["candles_day"](원본 load_5m_day · 실패면 있던 값) -- ETH 만
    pub day5: Vec<crate::ctx_x::Candle>,
    /// 바이낸스 REST 를 처음 보낼 수 있는 시각(None = 첫 틱 + 90초 -- 기동 직후엔 이미 가중치 문턱 근처다)
    pub rest_at: Option<f64>,
    /// 마지막 틱 ms · 마지막 기준선 읽기 초(로그 한 줄용)
    pub tick_ms: f64,
    pub base_s: Option<f64>,
    /// REST 재료가 실패한 뒤 다시 부를 시각(5분봉 하루 · 청산맵)
    pub day5_retry: f64,
    pub liq_retry: f64,
    /// 읽는 중인 기준선(시작 시각, 받을 곳) -- 11-28: 테이프 7일 + 14일×3곳 읽기가 ETH 10초라 틱 고리 밖 스레드에서
    pub base_pending: Option<(f64, std::sync::mpsc::Receiver<BaseOut>)>,
}

/// 기준선 한 번 읽은 결과(sit_materials 가 틱 고리 안에서 넣는다)
pub struct BaseOut {
    got: Option<BTreeMap<i64, Vec<f64>>>,
    flow: Option<crate::ctx_x::Scales>,
    combos: HashMap<String, crate::ctx_x::Scales>,
    secs: f64,
    logs: Vec<String>,
}

/// 원본 collect_micro_ref 1931~1959 의 파일 읽기(무거운 몫) -- 결과 넣기는 sit_materials(원본 차례 그대로)
fn base_read(hot: &std::path::Path, asset: &str, inst: &str, now_s: i64, since: i64) -> BaseOut {
    let t0 = std::time::Instant::now();
    let (sym, mut logs) = (format!("{asset}usdt"), Vec::new());
    let symbol = sym.to_uppercase();
    let got = crate::ctx_micro::baseline_from_tape(&hot.join("binance_tape.sqlite"), &sym, now_s, 7).unwrap_or_else(|e| {
        logs.push(format!("micro-ref baseline {asset}: {e}"));
        None
    });
    let flow = match crate::ctx_x::tape_flow_rows(&hot.join("binance_tape.sqlite"), &sym, now_s, 14, since) {
        Ok(rows) => Some(crate::ctx_x::flow_hour_scales_from_bars(&rows)).filter(|sc| !sc.is_empty()), // 빈 결과면 있던 값
        Err(e) => {
            logs.push(format!("micro-ref flow_scales {asset}: {e}"));
            None
        }
    };
    let (bt, ot, yt) = (hot.join("binance_tape.sqlite"), hot.join("okx_tape.sqlite"), hot.join("bybit_tape.sqlite"));
    let srcs = [("binance", bt.as_path(), sym.as_str()), ("okx", ot.as_path(), inst), ("bybit", yt.as_path(), symbol.as_str())];
    let combos = crate::ctx_x::flow_hour_scales_combos(&srcs, now_s, 14, since);
    BaseOut { got, flow, combos, secs: t0.elapsed().as_secs_f64(), logs }
}

/// 원본 size_bands_since(479~490): 표(SOL·XRP 1790487335)에 없으면 hot 테이프 meta `size_bands_changed:<심볼>` 마지막 값 · 못 읽으면 0
fn size_bands_since(cfg: &Config, asset: &str) -> i64 {
    if matches!(asset, "sol" | "xrp") {
        return 1_790_487_335;
    }
    crate::api::rows(&cfg.root.join("data/hot/binance_tape.sqlite"), "SELECT value FROM meta WHERE key = ?",
        &[rusqlite::types::Value::Text(format!("size_bands_changed:{asset}usdt"))]).map_or(0, |rows| {
        rows.iter().filter_map(|r| r[0].as_str().and_then(|v| v.split_whitespace().next()).and_then(|x| x.parse::<i64>().ok())
            .or_else(|| r[0].as_i64())).max().unwrap_or(0)
    })
}

/// 파일만 읽는 재료(원본 collect_micro_ref 1931~1959 · compute_situation 2399~2401) -- 이 함수는 spawn_blocking 안에서 돈다(situation_run)
fn sit_materials(cfg: &Config, run: &mut SitRun, now: f64, asset: &str) {
    let hot = cfg.root.join("data/hot");
    let now_s = now.trunc() as i64;
    let sym = format!("{asset}usdt");
    let symbol = sym.to_uppercase();
    // 기준선 = 스레드에서 읽고(ETH 약 10초) 다 읽은 틱에 넣는다 -- 그동안 틱은 있던 기준선으로 돈다. 시작한 틱은 50ms 기다린다(작은 파일 = 같은 틱에 들어가 원본과 같은 차례)
    let mut started = false;
    if run.base_pending.is_none() && run.micro.baseline_due(now) {
        let (tx, rx) = std::sync::mpsc::channel();
        let (h2, a2, inst, since) = (hot.clone(), asset.to_string(), crate::mc_live::okx_inst(asset), size_bands_since(cfg, asset));
        std::thread::spawn(move || {
            let _ = tx.send(base_read(&h2, &a2, &inst, now_s, since));
        });
        run.base_pending = Some((now, rx));
        started = true;
    }
    if let Some((at, rx)) = run.base_pending.as_ref() {
        let at = *at;
        let r = if started { rx.recv_timeout(Duration::from_millis(50)).map_err(|e| e == std::sync::mpsc::RecvTimeoutError::Disconnected) } else { rx.try_recv().map_err(|e| e == std::sync::mpsc::TryRecvError::Disconnected) };
        match r {
            Ok(out) => {
                run.base_pending = None;
                out.logs.iter().for_each(|l| (cfg.log)(l));
                run.micro.baseline_set(at, out.got);
                if let Some(sc) = out.flow {
                    run.flow_scales = sc;
                }
                for (k, v) in out.combos {
                    if !v.is_empty() {
                        run.flow_scales_all.insert(k, v);
                    } else {
                        run.flow_scales_all.entry(k).or_default(); // 원본: v or 있던 값 or {}
                    }
                }
                run.base_s = Some(out.secs);
            }
            Err(true) => {
                run.base_pending = None; // 읽는 스레드가 죽었다 -- 60초 뒤 다시(baseline_set None 갈래)
                (cfg.log)(&format!("micro-ref baseline {asset}: 읽기 스레드 끝남(결과 없음)"));
                run.micro.baseline_set(at, None);
            }
            Err(false) => {}
        }
    }
    if now - run.bybit.0 >= 20.0 {
        run.bybit = (now, crate::ctx_x::bybit_bars(&symbol, now_s - 26 * 3600, (now - 10.0).trunc() as i64 / 300 * 300, &hot.join("bybit_tape.sqlite")));
    }
}

const DAY5_KEY: &str = "flow_read_5m_day_eth";
/// REST 재료가 실패하면 이만큼 다시 안 부른다(원본은 틱마다 다시 -- 묵은 값 600초가 지난 뒤 실패가 이어지면 초마다 요청이 나간다)
const REST_RETRY_S: f64 = 60.0;

/// 원본 load_5m_day(2347~2367) + compute_situation 2375~2378 -- ETH 만: klines 5m limit 300(가중치 2) · swr 60/600 · 방금 닫힌 봉이 없고 2초 지났으면 식힘 ·
/// 실패면 로그만(candles_day 는 있던 값)
fn sit_day5(cfg: &Config, run: &mut SitRun, now: f64) {
    if now < run.day5_retry {
        return;
    }
    let bar_start = (now as i64).div_euclid(BAR_S) * BAR_S;
    if crate::ctx_rest::day5_stale(&run.day5, bar_start, cfg.swr.age(DAY5_KEY).unwrap_or(0.0)) {
        cfg.swr.cool(DAY5_KEY);
    }
    let c = cfg.clone();
    let r = cfg.swr.get(DAY5_KEY, crate::ctx_rest::KLINES_TTL, crate::ctx_rest::STALE_GRACE, Arc::new(move || {
        let url = crate::ctx_rest::klines_url(&c.rest, "ETHUSDT", crate::ctx_rest::DAY5_LIMIT);
        let raw = crate::model::fetch_binance(&c, &url, Some("flow_read_5m_upstream_error")).map_err(py::PyErr)?.unwrap_or(Value::Null);
        let d = crate::ctx_rest::day5(&raw, (c.now)()).map_err(py::PyErr)?;
        Ok(json!(d.iter().map(|k| json!([k.time, k.high, k.low, k.close, k.volume, k.taker])).collect::<Vec<_>>()))
    }));
    match r {
        Ok(v) => {
            let n = |x: &Value| x.as_f64().unwrap_or(f64::NAN);
            run.day5 = v.as_array().into_iter().flatten()
                .map(|r| crate::ctx_x::Candle { time: r[0].as_i64().unwrap_or(0), high: n(&r[1]), low: n(&r[2]), close: n(&r[3]), volume: n(&r[4]), taker: r[5].as_f64() })
                .collect();
        }
        Err(py::PyErr(m)) => {
            run.day5_retry = now + REST_RETRY_S;
            (cfg.log)(&format!("flow-read 5m day: {m}"));
        }
    }
}

/// 원본 collect_micro_ref 1996 `load_liquidation_map(asset)` -- /api/liquidation-map 과 같은 swr 칸(liquidation_map:{asset} 60/600 · 1h×48 + 5m×460 = 가중치 3)
/// 원본과 다른 곳: 원본은 실패하면 그 틱 미시 payload 가 통째로 {available: false} -- 여기는 레벨만 비운다(sr = 레벨 없음) · 60초 뒤 다시
fn sit_levels(cfg: &Config, run: &mut SitRun, now: f64, asset: &str) -> Value {
    if now < run.liq_retry {
        return Value::Null;
    }
    // ponytail: swr 값 통째 복사(ETH 청산맵 ~650KB JSON)가 초마다 -- 틱이 무거워지면 levels 두 칸만 봉 시각으로 memo
    crate::liqmap::map_cached(cfg, asset).unwrap_or_else(|py::PyErr(m)| {
        run.liq_retry = now + REST_RETRY_S;
        (cfg.log)(&format!("micro-ref liquidation map {asset}: {m}"));
        Value::Null
    })
}

/// 원본 _situation_inputs(2102~2147)의 봉마다 (close, oi_delta): 닫힌 풋프린트 봉 마지막 2·WINDOW+1 개 ·
/// 종가 = 캔들(원본 ETH = 증거 프레임 klines 1500 · 여기 = 같은 거래소 5분 klines 인 candles_day -- 마감봉 값은 같고 받은 시각만 다르다) →
/// 그 봉 안 마지막 체결가(1초 링 = 코어 Supply1s) → 봉 VWAP(풋프린트 칸) · oi_delta = oi_5m_buckets(2·WINDOW+3) 공백이면 None(swr 5초/30 · 원본 2390)
fn sit_bars(cfg: &Config, sym: &str, now: f64, day5: &[crate::ctx_x::Candle]) -> Vec<(Option<f64>, Option<f64>)> {
    const W: usize = rtcore::situation::WINDOW;
    let bar_start = (now as i64).div_euclid(BAR_S) * BAR_S;
    let (c, s2) = (cfg.clone(), sym.to_string());
    let oi = cfg.swr.get(&format!("situation_oi5m_{sym}"), 5.0, 30.0, Arc::new(move || oi_5m_buckets(&c, 2 * W as i64 + 3, &s2))).unwrap_or(json!([]));
    let oi_map: HashMap<i64, Option<f64>> = oi.as_array().into_iter().flatten()
        .filter_map(|r| Some((r[0].as_i64()?, if r[4].as_i64() == Some(0) { r[1].as_f64() } else { None })))
        .collect();
    let candles: HashMap<i64, f64> = day5.iter().map(|k| (k.time, k.close)).collect();
    let g = cfg.live.syms.lock().unwrap();
    let Some(s) = g.get(sym) else { return vec![] };
    let want: Vec<i64> = s.fp_bars.range(..bar_start).map(|(t, _)| *t).collect();
    let want = &want[want.len().saturating_sub(2 * W + 1)..];
    let secs: Vec<&rtcore::proto::SecRow> = s.supply.iter().flat_map(|sp| sp.seconds.iter().chain(sp.partial.bn.iter())).collect();
    want.iter()
        .map(|b| {
            let close = candles.get(b).copied()
                .or_else(|| secs.iter().filter(|r| *b <= r.0 && r.0 < b + BAR_S && r.7 != 0.0).max_by_key(|r| r.0).map(|r| r.7))
                .or_else(|| {
                    // ponytail: 칸은 가격 차례·round(x, 3) 값(원본은 칸이 생긴 차례·원값) -- 캔들도 초 링도 없는 봉에서만 마지막 비트가 갈릴 수 있다
                    let lv = &s.fp_bars[b].0;
                    let tot: f64 = lv.values().map(|l| l.1 + l.2).sum();
                    (tot > 0.0).then(|| lv.values().map(|l| l.0 * (l.1 + l.2)).sum::<f64>() / tot)
                });
            (close, oi_map.get(b).copied().flatten())
        })
        .collect()
}

/// 코인 하나의 미시 틱 + 상황 재료(원본 collect_micro_ref 1초 + compute_situation 의 래스터 요약 2392~2397) -- (코어 Situation, obi, persist, streams, nets)
/// 호가 = 코어 @bookTicker 최신값(REST 0 · CTX.md bookTicker 결정안) · `levels` = 청산맵(ETH 만 · 다른 코인은 Null)
fn micro_step(cfg: &Config, run: &mut SitRun, asset: &str, now: f64, levels: &Value) -> (Option<Value>, Option<f64>, Option<f64>, rtcore::proto::Streams, rtcore::situation::FlowNets) {
    let sym = format!("{asset}usdt");
    let now_ms = (now * 1000.0) as i64;
    let root = crate::raster_read::default_root(&cfg.root);
    let (core, book, vol60, liq60, streams, nets) = {
        let st = cfg.live.sit.lock().unwrap();
        (st.core.get(&sym).cloned(), st.book.get(&sym).copied(), st.vol60.get(&sym).copied().unwrap_or(0.0), st.liq60.get(&sym).cloned().unwrap_or(Value::Null),
         st.streams.get(&sym).cloned().unwrap_or_default(), st.nets.get(&sym).cloned().unwrap_or_default())
    };
    sit_materials(cfg, run, now, asset);
    if let Some(b) = book {
        let w = crate::raster_read::read_window(&root, &sym, now_ms, 12, 1);
        run.micro.tick(now, b, &w, vol60, levels, &liq60);
    }
    // evidence.obi·persist = 래스터 요약(원본 _heatmap_read(sym, 300, 3, True) summary · swr 5초)
    let (c, r2, s2) = (cfg.clone(), root.clone(), sym.clone());
    let hm = cfg.swr.get(&format!("situation_heatmap_{sym}"), 5.0, 0.0, Arc::new(move || {
        crate::heatmap::heatmap_read(&r2, &s2, ((c.now)() * 1000.0) as i64, 300, 3, true, None).map_err(py::PyErr)
    })).unwrap_or(Value::Null);
    (core, hm["summary"]["obi"].as_f64(), hm["summary"]["persist_share"].as_f64(), streams, nets)
}

/// ETH 한 틱(원본 collect_micro_ref 1초 + compute_situation): REST 재료(5분봉 하루·청산맵 레벨)는 `RTSERVE_REST` 가 있고 첫 틱 90초 뒤부터 --
/// 빠진 재료(veto 0 · card30 · FusedLog)는 «없음» 모양(CTX.md «빠진 칸»).
pub fn situation_once(cfg: &Config, run: &mut SitRun) {
    let t0 = std::time::Instant::now();
    let now = (cfg.now)();
    let rest = !cfg.rest.is_empty() && now >= *run.rest_at.get_or_insert(now + 90.0);
    let levels = if rest { sit_levels(cfg, run, now, "eth") } else { Value::Null };
    if rest {
        sit_day5(cfg, run, now);
    }
    let (core, obi, persist, streams, nets) = micro_step(cfg, run, "eth", now, &levels);
    let bars = sit_bars(cfg, "ethusdt", now, &run.day5);
    let ring: Vec<f64> = run.micro.imb40_ring.iter().copied().collect();
    let xin = crate::ctx_x::XIn { now, nets: &nets, bybit: &run.bybit.1, flow_scales: &run.flow_scales, flow_scales_all: &run.flow_scales_all, bars: &bars, day5: &run.day5,
                                 card30: (None, None), micro: &run.micro.payload, imb40_ring: &ring };
    // vol_mult_by = 흐름 코인마다(원본 situation_payload · situation_by) -- ETH = 완결 candles_day(2380~2381) · 다른 코인은 5분봉 하루가 없어 빈 봉 모양
    let bar_start = (now as i64).div_euclid(BAR_S) * BAR_S;
    let closed: Vec<(i64, f64)> = run.day5.iter().filter(|c| c.time < bar_start).map(|c| (c.time, c.close)).collect();
    let vmb: Vec<(String, Value)> = cfg.flows().iter().map(|a| (a.to_string(), crate::ctx::vol_size_mult(if *a == "eth" { &closed } else { &[] }, a))).collect();
    let (payload, sse, x) = crate::ctx_x::situation_tick(core.as_ref(), 0, obi, persist, &streams, &xin, &mut run.fs, &vmb, None);
    let ca = payload["now"]["computed_at"].as_f64().unwrap_or(0.0);
    {
        let mut st = cfg.live.sit.lock().unwrap();
        st.out = Some((payload, sse, ca));
        st.x = x;
    }
    run.tick_ms = t0.elapsed().as_secs_f64() * 1e3;
}

/// ETH 밖 코인 한 틱(RTSERVE_MICRO_ALL=1): 파일만 읽는 미시(코어 호가 + 래스터 12행 + 래스터 요약 swr 5초 = REST 0) · x 는 nets·Bybit 봉·기준선까지 ·
/// evidence = 코어 Situation + obi·persist. 5분봉 하루·card30·청산맵 레벨·move60/oi60 은 REST 라 ETH 만(원본은 코인마다 받는다 -- 그 칸은 빈다).
/// 첫 기준선 읽기(테이프 7일 + 14일×3곳)는 `k`×10분 뒤 -- 코인끼리 같은 틱에 겹치지 않게(그 뒤로도 1시간마다 그 어긋남 그대로).
pub fn micro_once(cfg: &Config, run: &mut SitRun, asset: &str, k: usize) {
    let t0 = std::time::Instant::now();
    let now = (cfg.now)();
    if run.micro.baseline.is_none() && run.micro.baseline_at == 0.0 {
        run.micro.baseline_at = now + k as f64 * 600.0 - 60.0; // baseline_due = 기준선 없을 때 «60초 지남»
    }
    let (core, obi, persist, _streams, nets) = micro_step(cfg, run, asset, now, &Value::Null);
    let ring: Vec<f64> = run.micro.imb40_ring.iter().copied().collect();
    let xin = crate::ctx_x::XIn { now, nets: &nets, bybit: &run.bybit.1, flow_scales: &run.flow_scales, flow_scales_all: &run.flow_scales_all, bars: &[], day5: &[],
                                 card30: (None, None), micro: &run.micro.payload, imb40_ring: &ring };
    let x = crate::ctx_x::flow_read_ctx(&xin, &mut run.fs);
    let ev = core.as_ref().map(|c| crate::ctx::patch_now(c, 0, obi, persist)["evidence"].clone()).filter(|e| e.as_object().is_some_and(|o| !o.is_empty())).unwrap_or(json!({}));
    cfg.live.sit.lock().unwrap().x_by.insert(asset.to_string(), (x, ev));
    run.tick_ms = t0.elapsed().as_secs_f64() * 1e3;
}

/// 1초마다(원본 micro 틱) -- main 이 띄운다. RTSERVE_MICRO_ALL=1 이면 같은 spawn_blocking 안에서 ETH 다음 다른 흐름 코인을 차례로 ·
/// 60틱마다 한 줄: 코인별 마지막 틱 ms · 마지막 기준선 읽기 초
pub async fn situation_run(cfg: Arc<Config>) {
    let all = std::env::var("RTSERVE_MICRO_ALL").as_deref() == Ok("1");
    let mut n = 0u64;
    loop {
        let c = cfg.clone();
        let _ = tokio::task::spawn_blocking(move || {
            situation_once(&c, &mut c.live.run.lock().unwrap());
            if all {
                for (k, a) in c.flows().into_iter().filter(|a| *a != "eth").enumerate() {
                    let r = c.live.runs.lock().unwrap().entry(a.to_string()).or_default().clone();
                    micro_once(&c, &mut r.lock().unwrap(), a, k + 1);
                }
            }
        })
        .await;
        n += 1;
        if all && n % 60 == 0 {
            let parts: Vec<String> = cfg.flows().iter()
                .filter_map(|a| cfg.live.with_run(a, |r| format!("{a} {:.1}ms/{}", r.tick_ms, r.base_s.map_or("-".into(), |s| format!("{s:.2}s")))))
                .collect();
            (cfg.log)(&format!("[micro-all] 틱/기준선 {}", parts.join(" · ")));
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

/// GET /api/situation (원본 2740~2741) -- 아직 한 번도 안 셌으면 «계산 전» 모양
pub fn api_situation(cfg: &Config, _: &Req) -> Resp {
    let out = cfg.live.sit.lock().unwrap().out.as_ref().map(|o| o.0.clone());
    Resp::json(&out.unwrap_or_else(|| {
        let s = rtcore::proto::Streams::default();
        let fsx = crate::ctx_x::Scales::new();
        let (eb, fa) = (BTreeMap::new(), HashMap::new());
        let xin = crate::ctx_x::XIn { now: 0.0, nets: &Default::default(), bybit: &eb, flow_scales: &fsx, flow_scales_all: &fa, bars: &[], day5: &[], card30: (None, None),
                                     micro: &json!({"available": false}), imb40_ring: &[] };
        let vmb: Vec<(String, Value)> = cfg.flows().iter().map(|a| (a.to_string(), Value::Null)).collect(); // 원본 _coin_ctx 처음: vol_mult 키 없음 → None
        crate::ctx_x::situation_tick(None, 0, None, None, &s, &xin, &mut Default::default(), &vmb, None).0
    }))
}

#[cfg(test)]
mod big_tests {
    use super::*;
    use rtcore::proto::BigRow;
    #[test]
    fn put_big_bars_numbers_and_reset() {
        let mut s = Sym::default();
        put_big(&mut s, &[BigRow(0, 600_500, 10.0, 2.0, false), BigRow(1, 899_999, 11.0, 3.0, true)]);
        put_big(&mut s, &[BigRow(1, 899_999, 11.0, 3.0, true), BigRow(2, 900_000, 12.0, 1.0, false)]); // 겹친 번호는 건너뛴다
        assert_eq!(s.fp_big.get(&600).map(|v| v.len()), Some(2));
        assert_eq!(s.fp_big.get(&900), Some(&vec![(12.0, 1.0, false)]));
        put_big(&mut s, &[BigRow(0, 1_200_000, 13.0, 1.0, true)]); // 번호가 거꾸로 = 코어가 새로 시작
        assert_eq!(s.fp_big.get(&1200).map(|v| v.len()), Some(1));
        put_big(&mut s, &[BigRow(1, (1_200 + FP_KEEP * BAR_S) * 1000, 1.0, 1.0, false)]); // FP_KEEP 봉 앞은 버린다
        assert!(!s.fp_big.contains_key(&600) && s.fp_big.contains_key(&(1200 + FP_KEEP * BAR_S)));
    }
}

#[cfg(test)]
mod acct_seq_tests {
    use super::*;
    /// 다르면 바로 · 같으면 바뀌는 순간(15초 끝까지 안 기다림)
    #[tokio::test]
    async fn wait_returns_on_change() {
        let ev = Arc::new(Events { clients: Mutex::new(vec![]), latest: Mutex::new((Value::Null, json!({}))), acct_seq: tokio::sync::watch::Sender::new(3) });
        assert_eq!(ev.acct_seq_wait(None).await, json!({"seq": 3}));
        assert_eq!(ev.acct_seq_wait(Some(2)).await, json!({"seq": 3}));
        let e2 = ev.clone();
        tokio::spawn(async move { tokio::time::sleep(Duration::from_millis(300)).await; e2.acct_seq.send_replace(4); });
        let t0 = tokio::time::Instant::now();
        assert_eq!(ev.acct_seq_wait(Some(3)).await, json!({"seq": 4}));
        assert!((Duration::from_millis(300)..Duration::from_secs(2)).contains(&t0.elapsed()));
    }
}
