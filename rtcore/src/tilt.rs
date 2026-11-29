//! 호가 기울기(2026-11-29): `/public` `<sym>@depth@100ms` + REST 스냅숏으로 북을 세워 거리 가중 OBI(±10·25bp · 가중 exp(−d/5bp) · 명목 P·Q)를 낸다
//! → `State::set_tilt` → 1초 `Micro.obi10·obi25`(situation_tick) → rtserve `/api/tilt` → 화면 호가 띠 «지금» 저울(rtui book.rs).
//! 근거: docs/experiments/eth_orderflow_report_verify_20261129.md — 가격 통제 편상관 OBI-25 +0.117@1초 · +0.032@60초 · +0.021@5분(11-15~28),
//!   같은 지표를 래스터(500ms · $0.5 칸)로 내면 1초 1/5 · 1~5분 1/2 로 줄어 북을 직접 세운다(§7).
//! 북 규칙 = 바이낸스 선물 diff depth: u < lastUpdateId 버림 · 첫 프레임 U ≤ L ≤ u · 이후 pu == 직전 u. 어긋나면 다시 스냅숏(최소 간격 SNAP_GAP).
//! REST `depth?limit=1000`(가중치 20)는 접속·끊김 때만 · 공용 밴 파일을 지킨다(rtcollect::rest).
use crate::state::State;
use futures_util::StreamExt;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// 가격 열쇠 = 가격 × 1e8(정수) -- 종목마다 틱이 달라도 정확히 같은 칸
const K: f64 = 1e8;
/// 스냅숏 최소 간격(가중치 20 · 서버 IP 를 봇·대시보드·수집기가 같이 쓴다)
pub const SNAP_GAP: Duration = Duration::from_secs(60);
/// 이만큼 프레임이 없으면 다시 붙는다(100ms 스트림)
const SILENCE: Duration = Duration::from_secs(30);

pub struct Book { bid: BTreeMap<i64, f64>, ask: BTreeMap<i64, f64>, last_u: i64, synced: bool }

#[derive(Debug, PartialEq)]
pub enum Step { Ok, Resync }

fn num(v: &Value) -> Option<f64> {
    v.as_str().and_then(|s| s.parse().ok()).or_else(|| v.as_f64())
}

impl Book {
    pub fn from_snapshot(s: &Value) -> Option<Book> {
        let mut b = Book { bid: BTreeMap::new(), ask: BTreeMap::new(), last_u: s["lastUpdateId"].as_i64()?, synced: false };
        b.levels(s, "bids", "asks");
        (!b.bid.is_empty() && !b.ask.is_empty()).then_some(b)
    }
    fn levels(&mut self, m: &Value, kb: &str, ka: &str) {
        for (k, side) in [(kb, true), (ka, false)] {
            for pq in m[k].as_array().into_iter().flatten() {
                let (Some(p), Some(q)) = (num(&pq[0]), num(&pq[1])) else { continue };
                let (key, book) = ((p * K).round() as i64, if side { &mut self.bid } else { &mut self.ask });
                if q > 0.0 { book.insert(key, q); } else { book.remove(&key); }
            }
        }
    }
    /// diff 프레임 하나. 동기화 전 낡은 프레임은 조용히 버린다(Ok).
    pub fn apply(&mut self, m: &Value) -> Step {
        let g = |k: &str| m[k].as_i64().unwrap_or(-1);
        let (uu, u, pu) = (g("U"), g("u"), g("pu"));
        if !self.synced {
            if u < self.last_u { return Step::Ok; }
            if !(uu <= self.last_u && self.last_u <= u) { return Step::Resync; }
            self.synced = true;
        } else if pu != self.last_u {
            return Step::Resync;
        }
        self.last_u = u;
        self.levels(m, "b", "a");
        Step::Ok
    }
    /// (최우선 매수가, 최우선 매도가) -- 동기화 전·빈 북 = None
    pub fn best(&self) -> Option<(f64, f64)> {
        if !self.synced { return None; }
        Some((*self.bid.keys().next_back()? as f64 / K, *self.ask.keys().next()? as f64 / K))
    }
    /// (OBI-10, OBI-25). 동기화 전·교차·빈 북 = None.
    pub fn obi(&self) -> Option<(f64, f64)> {
        if !self.synced { return None; }
        let (&bb, &ba) = (self.bid.keys().next_back()?, self.ask.keys().next()?);
        if bb >= ba { return None; }
        let mid = (bb + ba) as f64 / 2.0 / K;
        let mut acc = [[0.0f64; 2]; 2]; // [10bp, 25bp] × [매수, 매도]
        let mut side = |it: &mut dyn Iterator<Item = (&i64, &f64)>, s: usize| {
            for (&k, &q) in it {
                let p = k as f64 / K;
                let d = (p - mid).abs() / mid * 1e4;
                if d > 25.0 { break; }
                let v = p * q * (-d / 5.0).exp();
                if d <= 10.0 { acc[0][s] += v; }
                acc[1][s] += v;
            }
        };
        side(&mut self.bid.iter().rev(), 0);
        side(&mut self.ask.iter(), 1);
        let r = |[b, a]: [f64; 2]| if b + a > 0.0 { (b - a) / (b + a) } else { 0.0 };
        Some((r(acc[0]), r(acc[1])))
    }
}

/// REST 스냅숏(막는 호출 -- spawn_blocking 안에서). 밴 중·실패 = None.
fn snapshot(url: &str, ban: &std::path::Path) -> Option<Value> {
    use rtcollect::rest::{ban_left, ban_note, wall_s};
    if ban_left(ban, wall_s()) > 0.0 { return None; }
    let mut r = rtcollect::rest::agent(Duration::from_secs(10)).get(url).call().map_err(|e| eprintln!("tilt 스냅숏 실패: {e}")).ok()?;
    let st = r.status().as_u16();
    let ra = r.headers().get("retry-after").and_then(|v| v.to_str().ok()).map(str::to_string);
    let body = r.body_mut().read_to_string().ok()?;
    ban_note(ban, st, &body, ra.as_deref(), wall_s());
    if !(200..300).contains(&st) { eprintln!("tilt 스냅숏 실패: HTTP {st}"); return None; }
    serde_json::from_str(&body).ok()
}

/// 한 종목 끝없이: 붙기 → 스냅숏 → 프레임마다 북 갱신·기울기 적기 → 끊기면 3초 뒤 다시. 값이 없을 때(동기화 전·끊김)는 None 을 적는다.
pub async fn run(st: Arc<State>, sym: String, ws_url: String, rest_url: String, ban: PathBuf) {
    let mut last_snap: Option<Instant> = None;
    loop {
        if let Ok((mut ws, _)) = tokio_tungstenite::connect_async(ws_url.as_str()).await {
            let mut book: Option<Book> = None;
            loop {
                let Ok(Some(Ok(msg))) = tokio::time::timeout(SILENCE, ws.next()).await else { break };
                let Ok(txt) = msg.into_text() else { continue };
                let Ok(v) = serde_json::from_str::<Value>(&txt) else { continue };
                if v["e"].as_str() != Some("depthUpdate") { continue; }
                if book.is_none() {
                    if last_snap.is_some_and(|t| t.elapsed() < SNAP_GAP) { continue; }
                    last_snap = Some(Instant::now());
                    let (u, b) = (rest_url.clone(), ban.clone());
                    book = tokio::task::spawn_blocking(move || snapshot(&u, &b)).await.ok().flatten().and_then(|s| Book::from_snapshot(&s));
                    let Some(_) = &book else { continue };
                }
                let b = book.as_mut().unwrap();
                if b.apply(&v) == Step::Resync {
                    book = None;
                    st.set_tilt(&sym, None);
                    continue;
                }
                st.set_tilt(&sym, b.obi());
            }
        }
        st.set_tilt(&sym, None);
        tokio::time::sleep(Duration::from_secs(3)).await;
    }
}

#[cfg(test)]
mod t {
    use super::*;
    use serde_json::json;

    #[test]
    fn sync_and_obi() {
        // 스냅숏 L=10 · 1700.00 매수 3 · 1700.01 매도 1
        let mut b = Book::from_snapshot(&json!({"lastUpdateId": 10, "bids": [["1700.00", "3"]], "asks": [["1700.01", "1"]]})).unwrap();
        assert_eq!(b.obi(), None, "동기화 전엔 값 없음");
        assert_eq!(b.apply(&json!({"U": 4, "u": 8, "pu": 3, "b": [["1700.00", "99"]], "a": []})), Step::Ok); // u < L 버림
        assert_eq!(b.apply(&json!({"U": 9, "u": 12, "pu": 8, "b": [], "a": []})), Step::Ok);
        let (o10, o25) = b.obi().unwrap();
        // 거리 ≈ 0.03bp 로 같아 가중이 같다 → (3·1700 − 1·1700.01)/(합) ≈ 0.5
        assert!((o10 - 0.5).abs() < 1e-4 && (o25 - o10).abs() < 1e-12, "{o10} {o25}");
        // 30bp 밖 매도벽은 안 센다 · 0 수량 = 칸 지움
        assert_eq!(b.apply(&json!({"U": 13, "u": 14, "pu": 12, "b": [], "a": [["1706.00", "500"], ["1700.01", "0"], ["1700.02", "3"]]})), Step::Ok);
        let (o10, _) = b.obi().unwrap();
        assert!(o10.abs() < 1e-3, "3 대 3 이면 0 근처: {o10}");
        // pu 끊김 = 다시 스냅숏
        assert_eq!(b.apply(&json!({"U": 16, "u": 17, "pu": 15, "b": [], "a": []})), Step::Resync);
        // 첫 프레임이 L 을 못 덮으면 다시
        let mut c = Book::from_snapshot(&json!({"lastUpdateId": 10, "bids": [["1", "1"]], "asks": [["2", "1"]]})).unwrap();
        assert_eq!(c.apply(&json!({"U": 11, "u": 12, "pu": 10, "b": [], "a": []})), Step::Resync);
    }

    #[test]
    fn weight_by_distance() {
        // 매수 1 개(최우선) vs 매도 같은 수량이 10bp 밖 → 매도 가중 e^-2 = .135 → OBI-25 ≈ (1 − .135)/(1 + .135)
        let mut b = Book::from_snapshot(&json!({"lastUpdateId": 1, "bids": [["1000.00", "1"]], "asks": [["1000.01", "0.0001"], ["1001.00", "1"]]})).unwrap();
        b.apply(&json!({"U": 1, "u": 2, "pu": 0, "b": [], "a": []}));
        let (_, o25) = b.obi().unwrap();
        let m = 1000.005f64;
        let w = |p: f64| (-((p - m).abs() / m * 1e4) / 5.0).exp();
        let (b, a) = (1000.0 * 1.0 * w(1000.0), 1000.01 * 0.0001 * w(1000.01) + 1001.0 * 1.0 * w(1001.0));
        let want = (b - a) / (b + a);
        assert!((o25 - want).abs() < 1e-9, "{o25} vs {want}");
    }
}
