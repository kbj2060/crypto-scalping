//! 1분봉 풋프린트(app.js 6777 refreshFootprint1m · fp1mBuild) -- 카드 머리 봉 «1m»(tabs.rs)이 켠다. /api/footprint?asset=&tf=1m&since=(최신 봉 − 60 · 묵으면 0) 400ms ·
//!   full 이거나 2봉 넘게 묵으면 갈아 끼움 · 최근 120봉만 · 코인이 바뀌면 비움. 차트는 기존 그리기 그대로: chartFull(feed.rs chart_full) = 이 봉들의 OHLC 캔들 ·
//!   footprintForChart = 이 봉들의 칸(형성 봉 브라우저 합치기 없음 -- 서버 400ms 그대로) · 레인 = 같은 봉 · 청산 원 = 끔(lib.rs 의 덧줄).
//! 안 옮김: 5분 원천 레인(OI·호가 5분 -- rtui 에 없음). ponytail: 상태는 이 파일의 thread_local(fpd.rs 와 같은 꼴 -- 공용 Feed 에 칸을 안 더한다).
use crate::data::{Candle, FpBar};
use crate::feed::{Kind, Req};
use serde_json::Value;
use std::cell::RefCell;
use std::collections::BTreeMap;

const POLL_MS: f64 = 400.0; // 150 FOOTPRINT_POLL_MS
const STALE_BARS: f64 = 2.0; // 153 FOOTPRINT_STALE_BARS

#[derive(Default)]
pub struct M1 {
    pub on: bool, asset: Option<String>, bars: BTreeMap<i64, Value>, bucket: Option<f64>, at: f64,
    /// 받는 중(물은 코인 · 그때 묵었나)
    busy: Option<(String, bool)>,
    /// 6801 fp1mBuild 기억(받을 때마다 한 번 -- 코인을 바꿔도 다음 응답 전까지 옛 봉이 남는 것까지 원본 그대로)
    cand: Vec<Candle>, fpb: Vec<FpBar>,
}
impl M1 {
    /// 6779 -- asset = activeSnapshotAsset
    pub fn tick(&mut self, now: f64, asset: &str, api: &str, out: &mut Vec<Req>) {
        if !self.on || self.busy.is_some() || now - self.at < POLL_MS { return; }
        if self.asset.as_deref() != Some(asset) { (self.asset, self.bars, self.bucket) = (Some(asset.into()), BTreeMap::new(), None); }
        self.at = now;
        let newest = self.bars.keys().next_back().copied().unwrap_or(0);
        let stale = newest != 0 && now / 1000.0 - newest as f64 > 60.0 * STALE_BARS;
        self.busy = Some((asset.into(), stale));
        out.push(Req::Get { kind: Kind::Fp1m, url: format!("{api}/api/footprint?asset={asset}&tf=1m&since={}", if newest != 0 && !stale { newest - 60 } else { 0 }) });
    }
    /// 응답 -- 실패면 직전 값 유지 · 받는 사이 코인이 바뀌었으면 버림
    pub fn on_get(&mut self, body: Option<&str>, asset: &str) {
        let Some((a, stale)) = self.busy.take() else { return };
        let Some(j) = body.and_then(|b| serde_json::from_str::<Value>(b).ok()) else { return };
        if a != asset { return; }
        if j["full"] == true || stale { self.bars.clear(); }
        for b in j["bars"].as_array().into_iter().flatten() { if let Some(t) = b["time"].as_i64() { self.bars.insert(t, b.clone()); } }
        while self.bars.len() > 120 { self.bars.pop_first(); }
        self.bucket = Some(j["bucket"].as_f64().filter(|v| *v != 0.0).unwrap_or(0.5));
        (self.cand, self.fpb) = (self.build_candles(), self.bars.values().filter_map(|b| serde_json::from_value::<FpBar>(b.clone()).ok()).collect());
    }
    fn mine(&self, asset: &str) -> bool { self.asset.as_deref() == Some(asset) }
    pub fn candles(&self) -> Vec<Candle> { self.cand.clone() }
    pub fn bars(&self) -> Vec<FpBar> { self.fpb.clone() }
    /// 6808 fp1m.candles(ohlc 있는 봉 · 거래량 = 칸 매수 + 매도)
    fn build_candles(&self) -> Vec<Candle> {
        self.bars.values().filter_map(|b| {
            let o = b["ohlc"].as_array()?;
            let f = |i: usize| o.get(i).and_then(Value::as_f64).unwrap_or(f64::NAN);
            let vol = b["levels"].as_array().into_iter().flatten().fold(0.0, |x, l| x + l[1].as_f64().unwrap_or(0.0) + l[2].as_f64().unwrap_or(0.0));
            Some(Candle { time: b["time"].as_i64()?, open: f(0), high: f(1), low: f(2), close: f(3), volume: vol, ..Default::default() })
        }).collect()
    }
}

thread_local! { static ST: RefCell<M1> = RefCell::new(M1::default()); }
pub fn on() -> bool { ST.with(|s| s.borrow().on) }
/// 1975 setChartWindow(…, m1) -- 켜면 바로 묻는다(fp1m.at = 0)
pub fn set_on(on: bool) { ST.with(|s| { let mut s = s.borrow_mut(); s.on = on; s.at = 0.0; }); }
pub fn tick(now: f64, asset: &str, api: &str, out: &mut Vec<Req>) { ST.with(|s| s.borrow_mut().tick(now, asset, api, out)); }
pub fn on_get(body: Option<&str>, asset: &str) { ST.with(|s| s.borrow_mut().on_get(body, asset)); }
/// 켜져 있으면 chartFull 몫(feed.rs chart_full 이 부른다)
pub fn candles_if_on() -> Option<Vec<Candle>> { ST.with(|s| { let s = s.borrow(); s.on.then(|| s.candles()) }) }
/// 켜져 있으면 footprintForChart 몫: (bucket, 봉) -- payload 가 아직 없으면 None 봉(그리지 않는다)
pub fn chart_if_on(asset: &str) -> Option<Option<(f64, Vec<FpBar>)>> {
    ST.with(|s| { let s = s.borrow(); s.on.then(|| s.bucket.filter(|_| s.mine(asset)).map(|b| (b, s.bars())).filter(|q| q.1.iter().any(|b| !b.levels.is_empty()))) })
}

#[cfg(test)]
mod t {
    use super::*;
    /// 정답지 = 원본 refreshFootprint1m·fp1mBuild 를 가짜 fetch·시계에서 돌린 것(compare/fp1m_js.mjs) -- 묻는 주소 차례 · 받은 뒤 캔들·봉(시각·OHLC·거래량·칸 수)
    /// 12-07: 받는 중 코인을 갔다 오면 그 답은 web.rs 가 버린다 -- release(= on_get(None)) 뒤 다시 묻는다(전엔 busy 가 남아 영원히 멈춤)
    #[test]
    fn stale_reply_releases() {
        let mut m = M1 { on: true, ..Default::default() };
        let mut o = vec![];
        m.tick(10_000.0, "eth", "", &mut o);
        m.tick(20_000.0, "eth", "", &mut o);
        assert_eq!(o.len(), 1, "받는 중");
        m.on_get(None, "");
        m.tick(30_000.0, "eth", "", &mut o);
        assert_eq!(o.len(), 2, "버린 답 뒤 다시 묻는다");
    }
    #[test]
    fn js_parity() {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(std::env::var("FP1M_JS").unwrap_or_else(|_| format!("{}/compare/fixture/fp1m_js.json", env!("CARGO_MANIFEST_DIR")))).unwrap()).unwrap();
        let mut n = 0;
        for (k, c) in v.as_array().unwrap().iter().enumerate() {
            let mut m = M1 { on: true, ..Default::default() };
            for (j, st) in c["steps"].as_array().unwrap().iter().enumerate() {
                let (now, asset) = (st["now"].as_f64().unwrap(), st["asset"].as_str().unwrap());
                let mut out = vec![];
                m.tick(now, asset, "", &mut out);
                let urls: Vec<String> = out.into_iter().map(|r| match r { Req::Get { url, .. } => url, _ => panic!() }).collect();
                assert_eq!(serde_json::json!(urls), st["urls"], "입력 {k} 걸음 {j} 주소");
                if !st["resp"].is_null() || st["fail"] == true { m.on_get(st["resp"].as_str(), st["active"].as_str().unwrap_or(asset)); }
                let cs: Vec<Value> = m.candles().iter().map(|c| serde_json::json!([c.time, c.open, c.high, c.low, c.close, c.volume])).collect();
                let bs: Vec<Value> = m.bars().iter().map(|b| serde_json::json!([b.time, b.levels.len()])).collect();
                assert!(crate::fpd::t::near(&serde_json::json!(cs), &st["candles"]), "입력 {k} 걸음 {j} 캔들 {cs:?}");
                assert!(crate::fpd::t::near(&serde_json::json!(bs), &st["bars"]), "입력 {k} 걸음 {j} 봉");
                n += cs.len();
            }
        }
        assert!(n > 100, "{n}");
    }
}
