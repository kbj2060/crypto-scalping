//! 연구 S 등급 지표(12-14 · docs/playbook_research_signals_20261213.md §0-1): 지표 팝업 «연구 통과» 칩 → 왼쪽 위 «지표 방향» 판 한 줄(ovl.rs sg_rows).
//!   bd5 = 호가 ±1·5% 깊이 불균형(ETH · /api/bookdepth 60초 · 5분 봉) · btcob = BTC 호가 기울기 OBI-25(ETH 차트 · /api/tilt?asset=btc 2초).
//!   wkrev(주말 4h 되돌림)는 5분봉만으로 ovl.rs 가 계산한다 -- 여기 자료 없음.
use crate::feed::{Kind, Req};
use serde_json::Value;
use std::cell::RefCell;

/// [bd5, btcob] 묻기 간격(ms) · 낡음 문턱(ms -- 봉 시작 + 5분 봉 + 쓰기 지연 / 기울기 센 초)
const GAP: [f64; 2] = [60e3, 2e3];
const STALE: [f64; 2] = [20.0 * 60e3, 10e3];
/// hist = 호가 깊이 5분 봉(시작 초, ±1%·±5% 같은 쪽이면 그 부호 아니면 0) · bars = BTC 기울기 5분 봉별 마지막 |OBI| ≥ .1 부호(이 화면이 켜진 뒤부터만 -- 서버에 역사 없음)
struct St { now: f64, at: [f64; 2], busy: [bool; 2], bd: Option<(f64, [f64; 3])>, btc: Option<(f64, f64)>, hist: Vec<(i64, i8)>, bars: std::collections::BTreeMap<i64, i8> }
thread_local! { static ST: RefCell<St> = const { RefCell::new(St { now: 0.0, at: [f64::NEG_INFINITY; 2], busy: [false; 2], bd: None, btc: None, hist: Vec::new(), bars: std::collections::BTreeMap::new() }) }; }
/// 같은 쪽이면 그 부호
fn same(a: f64, b: f64) -> i8 { if a * b > 0.0 { a.signum() as i8 } else { 0 } }

/// ETH 차트이고 칩이 켜졌을 때만 · 숨으면 안 묻는다 · 답 전엔 다시 안 묻는다
pub fn tick(now: f64, hidden: bool, asset: &str, api: &str, out: &mut Vec<Req>) {
    ST.with(|t| {
        let mut s = t.borrow_mut();
        s.now = now;
        if hidden || asset != "eth" { return; }
        for (k, key, kind, url) in [(0, "bd5", Kind::SgBook, format!("{api}/api/bookdepth")), (1, "btcob", Kind::SgTilt, format!("{api}/api/tilt?asset=btc"))] {
            if !crate::inp::line_on(key) || s.busy[k] || now - s.at[k] < GAP[k] { continue; }
            (s.busy[k], s.at[k]) = (true, now);
            out.push(Req::Get { kind, url });
        }
    });
}
/// 답(실패·못 읽음·아직 없음 = 지움 -- 낡은 값을 «지금»처럼 안 보인다)
pub fn on_get(kind: &str, body: Option<&str>) {
    let j = body.and_then(|b| serde_json::from_str::<Value>(b).ok());
    ST.with(|t| {
        let mut s = t.borrow_mut();
        match kind {
            "SgBook" => {
                s.busy[0] = false;
                s.hist = j.as_ref().and_then(|j| j["hist"].as_array()).map_or(vec![], |a| a.iter().filter_map(|r| Some((r[0].as_i64()? / 1000, same(r[1].as_f64()?, r[2].as_f64()?)))).collect());
                s.bd = j.and_then(|j| Some((j["t"].as_f64()?, [j["dimb1"].as_f64()?, j["dimb2"].as_f64()?, j["dimb5"].as_f64()?])));
            }
            _ => {
                s.busy[1] = false;
                s.btc = j.and_then(|j| Some((j["ts"].as_f64()? * 1000.0, j["obi25"].as_f64()?)));
                if let Some((ts, x)) = s.btc.filter(|b| b.1.abs() >= 0.1) {
                    s.bars.insert((ts / 1000.0) as i64 / 300 * 300, x.signum() as i8);
                    while s.bars.len() > 288 { s.bars.pop_first(); }
                }
            }
        }
    });
}
/// 버린 옛 코인 답도 기다림은 푼다(web.rs release)
pub fn release(kind: &str) { ST.with(|t| t.borrow_mut().busy[if kind == "SgBook" { 0 } else { 1 }] = false); }
/// 지금 값(낡으면 None): 호가 깊이 [±1%, ±2%, ±5%] · BTC OBI-25
pub fn book() -> Option<[f64; 3]> { ST.with(|t| { let s = t.borrow(); s.bd.filter(|b| s.now - b.0 < STALE[0]).map(|b| b.1) }) }
pub fn btc() -> Option<f64> { ST.with(|t| { let s = t.borrow(); s.btc.filter(|b| s.now - b.0 < STALE[1]).map(|b| b.1) }) }
/// 방향이 바뀐 봉(마감 초, 새 방향) -- 0(중립) 봉은 건너뛴다(앞 방향 유지)
pub fn flips(v: impl IntoIterator<Item = (i64, i8)>) -> Vec<(i64, i8)> {
    let mut last = 0;
    v.into_iter().filter(|&(_, d)| d != 0 && std::mem::replace(&mut last, d) != d).map(|(t, d)| (t + 300, d)).collect()
}
/// 호가 깊이 · BTC 기울기 뒤집힌 봉
pub fn book_flips() -> Vec<(i64, i8)> { ST.with(|t| flips(t.borrow().hist.iter().copied())) }
pub fn btc_flips() -> Vec<(i64, i8)> { ST.with(|t| flips(t.borrow().bars.iter().map(|(k, v)| (*k, *v)))) }
#[cfg(test)]
pub fn set(now: f64, bd: Option<(f64, [f64; 3])>, btc: Option<(f64, f64)>) { ST.with(|t| { let mut s = t.borrow_mut(); (s.now, s.bd, s.btc) = (now, bd, btc); }) }

#[cfg(test)]
mod t {
    /// 주말 정의 = rtresearch wkrev ok_wk(토 0시 ~ τ+4h ≤ 월 0시) · 2026-12-12 = 토
    #[test]
    fn weekend4() {
        let d = crate::data::days_from_civil(2026, 12, 12) as i64 * 86_400;
        let w = crate::ovl::weekend4;
        assert!(!w(d - 3600) && w(d) && w(d + 44 * 3600) && !w(d + 45 * 3600) && !w(d + 48 * 3600));
    }
    /// 중립은 건너뛰고 방향이 바뀐 봉만 · 마감 시각 = 시작 + 300
    #[test]
    fn flips() {
        assert_eq!(super::flips([(0, 1), (300, 1), (600, 0), (900, 1), (1200, -1), (1500, 0), (1800, -1), (2100, 1)]), vec![(300, 1), (1500, -1), (2400, 1)]);
    }
    #[test]
    fn stale() {
        super::set(1e6, Some((1e6 - 19.0 * 60e3, [0.03, 0.0, 0.02])), Some((1e6 - 11e3, 0.3)));
        assert_eq!(super::book(), Some([0.03, 0.0, 0.02]));
        assert_eq!(super::btc(), None);
    }
}
