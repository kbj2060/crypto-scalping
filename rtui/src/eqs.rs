//! 주식·ETF 탭(SOXL·QQQ·SPY) 미국장 세션 -- docs/stock_dashboard_design_20261204.md «최종 범위» ① 세션 시계(head.rs) · ⑤ 장 경계·전일 본장 종가선(차트).
//! 코인 탭은 부르지 않는다(on). 시각 = 뉴욕 지역(서머타임 mt::us_local_s) · 표시 = KST.
use crate::data::Candle;
use crate::fp::{Anchor, Clip, Col, Prim};
use std::cell::Cell;

pub fn on(asset: &str) -> bool { matches!(asset, "soxl" | "qqq" | "spy") }

/// NYSE 평일 휴장 · 13:00 조기 마감(지역 날짜). ponytail: 2026~2027 손 표 -- 2028 전에 늘린다(표 밖은 평일로 본다).
const HOLI: [(i64, i64, i64); 20] = [(2026, 1, 1), (2026, 1, 19), (2026, 2, 16), (2026, 4, 3), (2026, 5, 25), (2026, 6, 19), (2026, 7, 3), (2026, 9, 7), (2026, 11, 26), (2026, 12, 25),
    (2027, 1, 1), (2027, 1, 18), (2027, 2, 15), (2027, 3, 26), (2027, 5, 31), (2027, 6, 18), (2027, 7, 5), (2027, 9, 6), (2027, 11, 25), (2027, 12, 24)];
const EARLY: [(i64, i64, i64); 3] = [(2026, 11, 27), (2026, 12, 24), (2027, 11, 26)];

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Ph { Pre, Rth, Post, Night, Weekend, Holiday }
impl Ph {
    pub fn name(self) -> &'static str { match self { Ph::Pre => "프리장", Ph::Rth => "정규장", Ph::Post => "애프터", Ph::Night => "야간", Ph::Weekend => "주말", Ph::Holiday => "휴장" } }
    pub fn col(self) -> Col { match self { Ph::Rth => Col::Good, Ph::Pre | Ph::Post => Col::Amber, _ => Col::Muted } }
}

fn has(tab: &[(i64, i64, i64)], d: i64) -> bool { tab.iter().any(|&(y, m, dd)| crate::mt::days_civil(y, m, dd) == d) }
/// 뉴욕 지역 (일 번호, 분)
pub(crate) fn ny(t: i64) -> (i64, i64) { let l = crate::mt::us_local_s(t as f64, -5); (l.div_euclid(86400), l.rem_euclid(86400) / 60) }
/// 본장 마감(분) -- None = 주말·휴장
pub(crate) fn close_min(d: i64) -> Option<i64> {
    let w = (d + 4).rem_euclid(7);
    (w != 0 && w != 6 && !has(&HOLI, d)).then(|| if has(&EARLY, d) { 780 } else { 960 })
}
/// 지역 (일, 분) → UTC 초(뉴욕 = UTC−5 또는 −4)
pub(crate) fn utc(d: i64, m: i64) -> i64 { let u = d * 86400 + m * 60 + 5 * 3600; if ny(u) == (d, m) { u } else { u - 3600 } }

pub fn phase(t: i64) -> Ph {
    let (d, m) = ny(t);
    let w = (d + 4).rem_euclid(7);
    if w == 0 || w == 6 { return Ph::Weekend; }
    let Some(c) = close_min(d) else { return Ph::Holiday };
    if m < 240 { Ph::Night } else if m < 570 { Ph::Pre } else if m < c { Ph::Rth } else if m < c + 240 { Ph::Post } else { Ph::Night }
}
/// (지금 국면, 다음 시각 UTC 초, 개장이면 true) -- 정규장이면 오늘 마감 · 아니면 다음 개장
pub fn next(t: i64) -> (Ph, i64, bool) {
    let p = phase(t);
    let (d, _) = ny(t);
    if p == Ph::Rth { return (p, utc(d, close_min(d).unwrap()), false); }
    let open = (0..12).filter_map(|k| close_min(d + k).map(|_| utc(d + k, 570))).find(|&o| o > t).unwrap_or(t);
    (p, open, true)
}
/// 마지막으로 끝난 본장 마감(UTC 초 ≤ t)
fn last_close(t: i64) -> Option<i64> {
    let (d, _) = ny(t);
    (0..12).filter_map(|k| close_min(d - k).map(|c| utc(d - k, c))).find(|&c| c <= t)
}

thread_local! { static RTH_CLOSE: Cell<Option<f64>> = const { Cell::new(None) }; }
/// 머리 «예상 갭» 이 읽는다(차트가 그 탭에서 마지막으로 본 값)
pub fn rth_close() -> Option<f64> { RTH_CLOSE.with(|c| c.get()) }

/// ⑤ 차트: 장 경계 세로선(+ 새 국면 이름·KST) · 본장 밖 구간 옅게 어둡게 · 전일 본장 종가 가로선(봉 = 선물 자신의 마감 직전 봉 종가 --
/// ponytail: 실제 주식 종가가 아니라 무기한 선물 값 · 바이낸스 주식 API lrc 로 바꿀 수 있음)
pub fn add(mut sc: crate::fp::Scene, c5: &[Candle], now_ms: f64) -> crate::fp::Scene {
    let now = (now_ms / 1000.0) as i64;
    let close = last_close(now).and_then(|ct| c5.iter().rev().find(|c| c.time < ct && c.time >= ct - 3600).map(|c| c.close));
    RTH_CLOSE.with(|c| c.set(close));
    let (g, cs) = (&sc.g, &sc.candles);
    let (mut dim, mut v) = (vec![], vec![]);
    let (top, bot) = (g.mt, g.pb_price());
    if cs.len() >= 2 && cs[cs.len() - 1].time - cs[0].time <= 4 * 86400 { // 1d·긴 창은 선이 빽빽해 안 그린다
        let step = cs[1].time - cs[0].time;
        let (t0, t1) = (cs[0].time, cs[cs.len() - 1].time + step);
        let x_t = |t: i64| g.ml + ((t - t0) as f64 / step as f64 + g.x0b) * g.slot;
        let (mut t, mut p, mut since) = ((t0 / 300) * 300, phase(t0), t0);
        let seg = |a: i64, b: i64, p: Ph, dim: &mut Vec<Prim>| if p != Ph::Rth { let (xa, xb) = (x_t(a).max(g.ml), x_t(b).min(g.ml + g.cw)); if xb > xa { dim.push(Prim::Rect { x: xa, y: top, w: xb - xa, h: bot - top, c: Col::Rgb(0, 0, 0), a: 0.16, rx: 0.0, clip: Clip::Plot }); } };
        while t < t1 {
            t += 300;
            let q = phase(t);
            if q != p {
                seg(since, t, p, &mut dim);
                let x = x_t(t);
                v.push(Prim::Dashed { pts: vec![[x, top], [x, bot]], c: q.col(), a: 0.55, lw: 1.0, on: 3.0, off: 3.0, clip: Clip::Plot });
                v.push(Prim::Text { x: x + 4.0, y: bot - 5.0, s: format!("{} {}", q.name(), crate::mt::hm(t as f64, -540)), size: 10.0, wt: 700, c: q.col(), a: 0.9, anchor: Anchor::Start, halo: true, clip: Clip::Plot });
                (p, since) = (q, t);
            }
        }
        seg(since, t1, p, &mut dim);
    }
    if let Some(px) = close.filter(|&px| px > g.y_min && px < g.y_max) {
        let y = g.y_at(px);
        v.push(Prim::Dashed { pts: vec![[g.ml, y], [g.ml + g.cw, y]], c: Col::Amber, a: 0.85, lw: 1.0, on: 2.0, off: 3.0, clip: Clip::Plot });
        v.push(Prim::Text { x: g.ml + g.cw - 6.0, y: y - 4.0, s: format!("전일 본장 종가 {}", crate::data::to_fixed(px, sc.dp)), size: 10.0, wt: 700, c: Col::Amber, a: 1.0, anchor: Anchor::End, halo: true, clip: Clip::Plot });
    }
    sc.insert_before("bg", "eqdim", dim);
    sc.add("eqsess", v);
    sc
}

#[cfg(test)]
mod t {
    use super::*;
    fn u(y: i64, mo: i64, d: i64, h: i64, mi: i64) -> i64 { crate::mt::days_civil(y, mo, d) * 86400 + h * 3600 + mi * 60 }
    #[test]
    fn phases_and_next() {
        // 2026-12-07(월) 겨울 = UTC−5: 프리 09:00~14:30 UTC · 정규 14:30~21:00
        assert_eq!(phase(u(2026, 12, 7, 10, 0)), Ph::Pre);
        assert_eq!(next(u(2026, 12, 7, 10, 0)), (Ph::Pre, u(2026, 12, 7, 14, 30), true));
        assert_eq!(next(u(2026, 12, 7, 15, 0)), (Ph::Rth, u(2026, 12, 7, 21, 0), false));
        assert_eq!(phase(u(2026, 12, 7, 22, 0)), Ph::Post);
        assert_eq!(phase(u(2026, 12, 8, 2, 0)), Ph::Night);
        // 여름(UTC−4) · 주말 · 휴장 · 조기 마감
        assert_eq!(next(u(2026, 7, 6, 12, 0)), (Ph::Pre, u(2026, 7, 6, 13, 30), true));
        assert_eq!(next(u(2026, 12, 5, 12, 0)), (Ph::Weekend, u(2026, 12, 7, 14, 30), true));
        assert_eq!(phase(u(2026, 12, 25, 16, 0)), Ph::Holiday);
        assert_eq!(next(u(2026, 12, 24, 15, 0)), (Ph::Rth, u(2026, 12, 24, 18, 0), false));
        assert_eq!(last_close(u(2026, 12, 7, 10, 0)), Some(u(2026, 12, 4, 21, 0)), "월 프리 = 금 마감");
        assert_eq!(last_close(u(2026, 12, 7, 21, 0)), Some(u(2026, 12, 7, 21, 0)));
    }
}
