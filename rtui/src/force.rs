//! «매수 vs 매도 힘» 판(12-15 · 사용자 «이 지표들로 매수와 매도 힘을 비교할 수 있도록») -- 차트 왼쪽 위 «지표 방향» 판 바로 아래 · 5분·60분 두 창.
//!   ① 시장가 공격 = 테이커 매수량 ÷ (매수 + 매도)                     -- 1분 풋프린트(/api/footprint?tf=1m · 5초)
//!   ② 지정가 대기 = 호가 ±1% 매수 몫 (1 + dimb1) / 2                 -- /api/bookdepth(60초 · 서버 워커가 ETH 만) · 5분 = 마지막 5분 봉 · 60분 = 12봉 평균
//!   ③ 격전       = 창 수익 − λ·순공격 (λ = 최근 2시간 1분봉 무절편 회귀) ÷ (2·σ·√분) -- 음 = 매수 공격이 막힘(매도 지정가가 받아냄) · 양 = 반대
//!   격전 자리     = /api/fight(5초): 20초 넘게 버틴 1분 극값(쪽별 마지막 · 15분 안) + 지금 변동성 층에서 그 뒤 손절이 5분 안 걸린 비율
//!                  (docs/experiments/absorb_break5m_20261215.md -- «흡수» = 자주·얕게 뚫리는 싸움 자리 · 방향 정보 없음)
//!   방어        = 큰 공격(1초 순공격 ≥ 2주 99.5분위) 뒤 10초 공격받은 쪽 ±10bp(공격 직후 가격에 고정) 지정가 순변화 -- 줄면 물러남(공격 쪽 이김) · 늘면 보강
//!                  (/api/fight bursts · 10-07 정의 재구성 · 12-13 하루 대조 물러남 27% → 10초 +1.0bp · 보강 −1.9bp) -- 10초짜리 승패를 창마다 센 것
//!   ④ 연료       = ΔOI(5분 = 마지막 5분봉 · 60분 = 12봉) z → 공격 부호 × (½ + ½·tanh z) -- 신규(OI↑) = 꽉 · 정리(OI↓) = 약함
//!   종합 = 있는 줄 평균 → «매수 a : b 매도». 🔴지금 상태 묘사 -- 예측 아님(연구 통과는 ② 60분 호가 ±1% 하나: 확인 IC +.048).
//!   12-15 사용자 «시안 B 배포 · 지표 방향처럼 접기·펼치기 · 구간분석도 이런 식으로»: 문장형 하나만 · 머리 꺾쇠(접힘 = 창마다 몫 한 줄) · rng.rs 가 rows_of 로 같은 다섯 줄을 고른 구간에 낸다.
use crate::feed::{Kind, Req};
use crate::fp::{Anchor, Clip, Col, Prim};
use serde_json::Value;
use std::cell::RefCell;

pub type Measure<'a> = &'a dyn Fn(&str, f64, u16) -> f64;
pub const W: f64 = crate::dirb::W;
const WINS: [usize; 2] = [5, 60];
/// [1분 풋프린트, 호가 깊이, 격전 자리] 묻기 간격(ms)
const GAP: [f64; 3] = [5e3, 60e3, 5e3];

/// 1분 봉(구간 분석은 화면 봉): (초, 시가, 종가, 테이커 매수량, 매도량)
pub type M1 = (i64, f64, f64, f64, f64);
/// 큰 공격 하나: (초, 매수 공격?, 방어 물러남?)
pub type Burst = (i64, bool, bool);
/// 격전 자리: 손절 거리 2·5·10·20bp 걸림률 · (위 극값?, 가격, 초) · 큰 공격들
#[derive(Default, Clone)]
struct Fight { hit: [f64; 4], spots: Vec<(bool, f64, i64)>, bursts: Vec<Burst> }
#[derive(Default)]
struct St { at: [f64; 3], busy: [bool; 3], asset: String, now: f64, m1: Vec<M1>, bd: Vec<(i64, f64)>, oi: Vec<[f64; 3]>, fight: Option<Fight> }
thread_local! { static ST: RefCell<St> = RefCell::new(St { at: [f64::NEG_INFINITY; 3], ..Default::default() }); }

/// feed.tick(500ms) 몫 -- 숨으면 안 묻는다 · 답 전엔 다시 안 묻는다 · 코인이 바뀌면 비운다
pub fn tick(now: f64, hidden: bool, asset: &str, api: &str, out: &mut Vec<Req>, oi: Option<&[[f64; 3]]>) {
    ST.with(|t| {
        let mut s = t.borrow_mut();
        if s.asset != asset { *s = St { at: [f64::NEG_INFINITY; 3], asset: asset.into(), ..Default::default() }; }
        s.oi = oi.map_or(vec![], <[_]>::to_vec);
        s.now = now;
        if hidden { return; }
        for (k, kind, url) in [(0, Kind::Force1m, format!("{api}/api/footprint?asset={asset}&tf=1m&since=0")), (1, Kind::ForceBook, format!("{api}/api/bookdepth")), (2, Kind::ForceFight, format!("{api}/api/fight?asset={asset}"))] {
            if k == 1 && asset != "eth" { continue; } // 호가 깊이 워커는 ETH 만
            if s.busy[k] || now - s.at[k] < GAP[k] { continue; }
            (s.busy[k], s.at[k]) = (true, now);
            out.push(Req::Get { kind, url });
        }
    });
}
/// 답(실패 = 기다림만 풀고 받은 것은 둔다 -- 낡음은 그리기에서 안 본다: 5초·60초 주기라 한두 번 실패는 그대로)
pub fn on_get(kind: &str, body: Option<&str>) {
    let j = body.and_then(|b| serde_json::from_str::<Value>(b).ok());
    ST.with(|t| {
        let mut s = t.borrow_mut();
        if kind == "Force1m" {
            s.busy[0] = false;
            if let Some(a) = j.as_ref().and_then(|j| j["bars"].as_array()) { s.m1 = a.iter().filter_map(m1_of).collect(); }
        } else if kind == "ForceFight" {
            s.busy[2] = false;
            if let Some(j) = j { s.fight = fight_of(&j); }
        } else {
            s.busy[1] = false;
            if let Some(j) = j { s.bd = j["hist"].as_array().map_or(vec![], |a| a.iter().filter_map(|r| Some((r[0].as_i64()?, r[1].as_f64()?))).collect()); }
        }
    });
}
pub fn release(kind: &str) { ST.with(|t| t.borrow_mut().busy[match kind { "Force1m" => 0, "ForceBook" => 1, _ => 2 }] = false); }
fn fight_of(j: &Value) -> Option<Fight> {
    let h = j["hit"].as_array()?;
    let hit = [0, 1, 2, 3].map(|i| h.get(i).and_then(Value::as_f64).unwrap_or(f64::NAN));
    let spots = j["spots"].as_array()?.iter().filter_map(|x| Some((x["side"].as_str()? == "ask", x["px"].as_f64()?, x["t"].as_i64()?))).collect();
    let bursts = j["bursts"].as_array().map_or(vec![], |a| a.iter().filter_map(|x| Some((x["t"].as_i64()?, x["buy"].as_bool()?, x["retreat"].as_bool()?))).collect());
    Some(Fight { hit, spots, bursts })
}

fn m1_of(b: &Value) -> Option<M1> {
    let o = b["ohlc"].as_array()?;
    let (mut buy, mut sell) = (0.0, 0.0);
    for l in b["levels"].as_array()? { buy += l[1].as_f64().unwrap_or(0.0); sell += l[2].as_f64().unwrap_or(0.0); }
    Some((b["time"].as_i64()?, o[0].as_f64()?, o[3].as_f64()?, buy, sell))
}

/// 한 줄 값: v ∈ [−1, 1](+ = 매수 쪽) · 짧은 글(표) · 긴 글(문장)
#[derive(Clone, Debug, PartialEq)]
pub struct Cell { pub v: f64, pub short: String, pub long: String }
/// 창 하나: [공격, 호가, 격전, 방어, 연료] + 종합
#[derive(Clone, Debug, PartialEq)]
pub struct Win { pub rows: [Option<Cell>; 5], pub total: Option<f64> }

fn clamp(x: f64) -> f64 { x.clamp(-1.0, 1.0) }
fn sd(v: &[f64]) -> f64 { let n = v.len() as f64; let m = v.iter().sum::<f64>() / n; (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0)).sqrt() }
fn pct(share: f64) -> String { format!("{:.0}", share * 100.0) }

/// 다섯 줄 입력: all = λ 를 맞출 봉 전부 · win = 창(구간) 봉 · bd = 창 안 호가 ±1% dimb1 평균 · oi = (창 ΔOI, OI 수준, 같은 길이 변화들의 표준편차) · def = 창 안 큰 공격(None = 자료 없음)
pub struct In<'a> { pub all: &'a [M1], pub win: &'a [M1], pub bd: Option<f64>, pub oi: Option<(f64, f64, f64)>, pub def: Option<Vec<Burst>> }

/// 순수 계산(시험용) -- 줄 다섯 + 종합
pub fn rows_of(i: In) -> Win {
    let mut rows: [Option<Cell>; 5] = Default::default();
    let win = i.win;
    let net: f64 = win.iter().map(|b| b.3 - b.4).sum();
    if !win.is_empty() {
        let (buy, tot) = (win.iter().map(|b| b.3).sum::<f64>(), win.iter().map(|b| b.3 + b.4).sum::<f64>());
        if tot > 0.0 {
            let sh = buy / tot;
            let (side, s) = if sh >= 0.5 { ("매수", sh) } else { ("매도", 1.0 - sh) };
            rows[0] = Some(Cell { v: clamp((sh - 0.5) / 0.15), short: format!("{side} {}", pct(s)), long: format!("{side} 공격 {}%", pct(s)) });
        }
        // ③ λ = Σ r·n / Σ n² (all 봉 · bp/단위) · σ = 봉 잔차 표준편차
        let rn: Vec<(f64, f64)> = i.all.iter().filter(|b| b.1 > 0.0).map(|b| ((b.2 / b.1).ln() * 1e4, b.3 - b.4)).collect();
        let nn: f64 = rn.iter().map(|x| x.1 * x.1).sum();
        if rn.len() >= 30 && nn > 0.0 && win[0].1 > 0.0 {
            let lam = rn.iter().map(|x| x.0 * x.1).sum::<f64>() / nn;
            let sig = sd(&rn.iter().map(|x| x.0 - lam * x.1).collect::<Vec<_>>());
            let ret = (win[win.len() - 1].2 / win[0].1).ln() * 1e4;
            let z = (ret - lam * net) / (2.0 * sig * (win.len() as f64).sqrt());
            let v = clamp(z);
            let (s, l) = if v.abs() < 0.25 { ("공격만큼", "공격만큼 움직임") }
                else if v < 0.0 && net > 0.0 { ("매수 막힘", "매수 공격이 막힘") }
                else if v > 0.0 && net < 0.0 { ("매도 막힘", "매도 공격이 막힘") }
                else if v > 0.0 { ("더 오름", "공격보다 더 오름") } else { ("더 내림", "공격보다 더 내림") };
            rows[2] = Some(Cell { v, short: s.into(), long: format!("{l} {ret:+.0}bp") });
        }
    }
    if let Some(d) = i.bd {
        let sh = (1.0 + d) / 2.0;
        let (side, s) = if sh >= 0.5 { ("매수", sh) } else { ("매도", 1.0 - sh) };
        rows[1] = Some(Cell { v: clamp(d / 0.3), short: format!("{side} {}", pct(s)), long: format!("{side} 호가 {}% (±1%)", pct(s)) });
    }
    // 방어 -- 큰 공격마다 공격 쪽 이김(물러남) +1 · 막음(보강) −1, 매수 공격 기준 부호 · 없으면 v = NaN(종합 안 섞음)
    if let Some(b) = i.def {
        let (n, r) = (b.len(), b.iter().filter(|b| b.2).count());
        rows[3] = Some(if n == 0 { Cell { v: f64::NAN, short: "큰 공격 없음".into(), long: "큰 공격 없음".into() } } else {
            let v = b.iter().map(|b| if b.1 == b.2 { 1.0 } else { -1.0 }).sum::<f64>() / n as f64;
            Cell { v, short: format!("물러남 {r} · 보강 {}", n - r), long: format!("큰 공격 {n}번 → 물러남 {r} · 보강 {}", n - r) }
        });
    }
    // ④ ΔOI z · 방향 = 공격 부호
    if let (Some((d, last, sdv)), Some(_)) = (i.oi, rows[0].as_ref()) {
        let z = d / sdv;
        if z.is_finite() && last > 0.0 {
            let q = crate::lane::qname(net, Some(d));
            rows[4] = Some(Cell { v: net.signum() * (0.5 + 0.5 * z.tanh()), short: q.into(), long: format!("{q} · OI {:+.2}%", d / last * 100.0) });
        }
    }
    let have: Vec<f64> = rows.iter().flatten().map(|c| c.v).filter(|v| v.is_finite()).collect();
    Win { total: (!have.is_empty()).then(|| have.iter().sum::<f64>() / have.len() as f64), rows }
}

/// 지금 창 w 분 -- m1 = 1분 봉 · bd = (ms, dimb1) 5분 봉 · oi = [초, ΔOI, OI] 5분 봉 · def = 큰 공격(None = 자료 없음) · now = 초
pub fn compute(m1: &[M1], bd: &[(i64, f64)], oi: &[[f64; 3]], def: Option<&[Burst]>, now: i64, w: usize) -> Win {
    let win = if m1.len() >= w { &m1[m1.len() - w..] } else { &[][..] };
    let k = (w / 5).max(1);
    let bdv = (bd.len() >= k).then(|| bd[bd.len() - k..].iter().map(|x| x.1).sum::<f64>() / k as f64);
    let oiv = (oi.len() > k + 12).then(|| {
        let lv: Vec<f64> = oi.iter().map(|b| b[2]).collect();
        let ch: Vec<f64> = (k..lv.len()).map(|i| lv[i] - lv[i - k]).collect();
        (ch[ch.len() - 1], lv[lv.len() - 1], sd(&ch))
    });
    let def = def.map(|d| d.iter().copied().filter(|b| b.0 > now - w as i64 * 60 && b.0 <= now).collect());
    rows_of(In { all: m1, win, bd: bdv, oi: oiv, def })
}

/// 구간 분석(rng.rs) 몫: [t0, t1) 초 안 호가 ±1% 평균 · 큰 공격(ETH 만 · 서버가 24시간 듦 -- 그보다 앞 구간은 None)
pub fn range_extra(t0: i64, t1: i64) -> (Option<f64>, Option<Vec<Burst>>) {
    ST.with(|t| {
        let s = t.borrow();
        let b: Vec<f64> = s.bd.iter().filter(|x| x.0 / 1000 >= t0 && x.0 / 1000 < t1).map(|x| x.1).collect();
        let def = s.fight.as_ref().filter(|f| f.bursts.first().is_some_and(|b| b.0 <= t0)).map(|f| f.bursts.iter().copied().filter(|b| b.0 >= t0 && b.0 < t1).collect());
        ((!b.is_empty()).then(|| b.iter().sum::<f64>() / b.len() as f64), def)
    })
}
pub fn tone_of(v: f64) -> Col { tone(v) }
pub const ROW_NAMES: [&str; 5] = ["공격", "지정가", "격전", "방어", "연료"];

const PANEL: Col = Col::Rgb(46, 52, 62);
fn tone(v: f64) -> Col { if v >= 0.1 { Col::Good } else if v <= -0.1 { Col::Bad } else { Col::Muted } }
fn txt(v: &mut Vec<Prim>, x: f64, y: f64, s: impl Into<String>, size: f64, wt: u16, c: Col, anchor: Anchor) { v.push(Prim::Text { x, y, s: s.into(), size, wt, c, a: 1.0, anchor, halo: false, clip: Clip::No }); }
fn rect(v: &mut Vec<Prim>, x: f64, y: f64, w: f64, h: f64, c: Col, a: f64, rx: f64) { v.push(Prim::Rect { x, y, w, h, c, a, rx, clip: Clip::No }); }

thread_local! { static PEND: RefCell<Vec<Prim>> = const { RefCell::new(Vec::new()) }; }
/// ovl::add 가 그린 판을 맡겨 두고 lib.rs 가 맨 위 층으로 꺼낸다
pub fn stash(v: Vec<Prim>) { PEND.with(|p| *p.borrow_mut() = v); }
pub fn take() -> Vec<Prim> { PEND.with(|p| std::mem::take(&mut *p.borrow_mut())) }
fn wins() -> Option<Vec<Win>> {
    let w: Vec<Win> = ST.with(|t| { let s = t.borrow(); WINS.iter().map(|&w| compute(&s.m1, &s.bd, &s.oi, s.fight.as_ref().map(|f| &f.bursts[..]), (s.now / 1e3) as i64, w)).collect() });
    w.iter().any(|w| w.total.is_some()).then_some(w)
}
const B_RH: f64 = 19.0;
const B_BLOCK: f64 = 36.0 + 5.0 * B_RH + 8.0;
const FIGHT_H: f64 = 44.0;
const FOLD_H: f64 = 44.0;
fn fight() -> Option<(Fight, f64)> { ST.with(|t| { let s = t.borrow(); s.fight.clone().filter(|f| !f.spots.is_empty()).map(|f| (f, s.now)) }) }
// 접기(dirb 와 같은 틀): 머리 꺾쇠 자리(차트 상자 안 px · board 가 적는다) -- 새로 열면 접힘(지표 방향 판과 같이 · 펼치면 왼쪽 위 봉을 가린다)
thread_local! { static FOLD: std::cell::Cell<(bool, Option<[f64; 4]>)> = const { std::cell::Cell::new((true, None)) }; }
pub fn fold() -> bool { FOLD.with(|f| f.get().0) }
pub fn fold_btn() -> Option<[f64; 4]> { FOLD.with(|f| f.get().1) }
pub fn fold_clear() { FOLD.with(|f| f.set((f.get().0, None))); }
pub fn fold_flip() { FOLD.with(|f| f.set((!f.get().0, f.get().1))); }
/// 판 높이(꼬리표 피하기 상자 -- ovl.rs) · 그릴 것 없으면 None
pub fn height() -> Option<f64> {
    if fold() { return wins().map(|_| FOLD_H); }
    let fh = fight().map_or(0.0, |_| FIGHT_H);
    wins().map(|_| 30.0 + 2.0 * B_BLOCK + 16.0 + fh)
}
/// 판 그리기 -- (l, t0) = 판 왼쪽 위 · 그릴 것 없으면 None
pub fn board(l: f64, t0: f64, m: Measure) -> Option<(Vec<Prim>, f64)> { Some(sentences(&wins()?, l, t0, m)) }
/// 격전 자리 칸 -- y = 칸 위 구분선
fn fight_block(v: &mut Vec<Prim>, l: f64, y: f64) {
    let Some((f, now)) = fight() else { return };
    v.push(Prim::Line { pts: vec![[l + 10.0, y], [l + W - 10.0, y]], c: Col::SoftLine, a: 1.0, lw: 1.0, dash: None, clip: Clip::No });
    txt(v, l + 12.0, y + 17.0, "격전 자리", 11.5, 700, Col::Text, Anchor::Start);
    // 위 극값 = 빨강(매도가 막는 자리) · 아래 = 초록 -- 몇 분 전
    let mut x = l + 92.0;
    for (ask, px, t) in f.spots.iter().copied() {
        let ago = ((now / 1e3 - t as f64) / 60.0).max(0.0).round();
        txt(v, x, y + 17.0, format!("{}{px:.1} · {ago:.0}분", if ask { "▲" } else { "▼" }), 10.5, 750, if ask { Col::Bad } else { Col::Good }, Anchor::Start);
        x += 84.0;
    }
    let p = |o: usize| if f.hit[o].is_finite() { format!("{:.0}%", f.hit[o] * 100.0) } else { "—".into() };
    txt(v, l + 12.0, y + 34.0, format!("그 뒤 손절 5분 안 걸림  +2bp {} · +10bp {} · +20bp {}", p(0), p(2), p(3)), 9.5, 600, Col::Muted, Anchor::Start);
}

/// 문장형: 창마다 종합 저울(큰 막대 · 양끝 몫) + 다섯 줄 문장(점 = 방향) + 격전 자리 · 접히면 머리 + 창마다 몫 한 줄
fn sentences(wins: &[Win], l: f64, t0: f64, m: Measure) -> (Vec<Prim>, f64) {
    const RH: f64 = B_RH;
    let block = B_BLOCK;
    let h = height().unwrap_or(0.0);
    let mut v = vec![];
    rect(&mut v, l, t0, W, h, PANEL, 1.0, 10.0);
    v.push(Prim::StrokeRect { x: l + 0.5, y: t0 + 0.5, w: W - 1.0, h: h - 1.0, c: Col::Line, a: 1.0, lw: 1.0, clip: Clip::No });
    txt(&mut v, l + 12.0, t0 + 19.0, "매수 vs 매도 힘", 11.0, 700, Col::Muted, Anchor::Start);
    // 접기 단추(dirb 와 같은 자리·모양: 24×20 · 꺾쇠 1.8)
    rect(&mut v, l + W - 30.0, t0 + 5.0, 24.0, 20.0, Col::Text, 0.06, 6.0);
    FOLD.with(|f| f.set((f.get().0, Some([l + W - 30.0, t0 + 5.0, 24.0, 20.0]))));
    let (cx, cy) = (l + W - 18.0, t0 + 15.0);
    let folded = fold();
    let chev = if folded { [[cx - 4.0, cy - 2.0], [cx, cy + 2.0], [cx + 4.0, cy - 2.0]] } else { [[cx - 4.0, cy + 2.0], [cx, cy - 2.0], [cx + 4.0, cy + 2.0]] };
    v.push(Prim::Line { pts: chev.to_vec(), c: Col::Muted, a: 1.0, lw: 1.8, dash: None, clip: Clip::No });
    if folded {
        // 창마다 «5분 매수 67:33» -- 색 = 종합 쪽
        for (i, w) in wins.iter().enumerate() {
            let x = l + 12.0 + i as f64 * 118.0;
            txt(&mut v, x, t0 + 36.0, format!("{}분", WINS[i]), 11.0, 700, Col::Muted, Anchor::Start);
            let s = w.total.map_or("—".into(), |t| { let b = (50.0 + 50.0 * t).round(); if b >= 50.0 { format!("매수 {b:.0}:{:.0}", 100.0 - b) } else { format!("매도 {:.0}:{b:.0}", 100.0 - b) } }); // 앞선 쪽 먼저
            txt(&mut v, x + if i == 0 { 26.0 } else { 33.0 }, t0 + 36.0, s, 11.5, 750, w.total.map_or(Col::Muted, tone), Anchor::Start);
        }
        return (v, h);
    }
    for (i, w) in wins.iter().enumerate() {
        let y = t0 + 30.0 + i as f64 * block;
        if i > 0 { v.push(Prim::Line { pts: vec![[l + 10.0, y - 4.0], [l + W - 10.0, y - 4.0]], c: Col::SoftLine, a: 1.0, lw: 1.0, dash: None, clip: Clip::No }); }
        txt(&mut v, l + 12.0, y + 14.0, format!("{}분", WINS[i]), 12.0, 800, Col::Text, Anchor::Start);
        if let Some(t) = w.total {
            let b = (50.0 + 50.0 * t).round();
            txt(&mut v, l + 52.0, y + 14.0, format!("매수 {b:.0}"), 11.0, 750, Col::Good, Anchor::Start);
            txt(&mut v, l + W - 12.0, y + 14.0, format!("{:.0} 매도", 100.0 - b), 11.0, 750, Col::Bad, Anchor::End);
            // 몫 막대: 왼쪽 초록 b% · 오른쪽 빨강
            let (bx, bw) = (l + 12.0, W - 24.0);
            let gw = (bw * b / 100.0).round();
            rect(&mut v, bx, y + 21.0, gw - 1.0, 8.0, Col::Good, 1.0, 3.0);
            rect(&mut v, bx + gw + 1.0, y + 21.0, bw - gw - 1.0, 8.0, Col::Bad, 1.0, 3.0);
        }
        for r in 0..5 {
            let yr = y + 36.0 + r as f64 * RH;
            let c = w.rows[r].as_ref();
            let col = c.map_or(Col::Muted, |c| tone(c.v));
            v.push(Prim::Circle { x: l + 16.0, y: yr + 9.0, r: 3.0, c: col, a: 1.0, clip: Clip::No });
            let name = if r == 1 { "지정가†" } else { ROW_NAMES[r] };
            txt(&mut v, l + 26.0, yr + 13.0, name, 11.0, 600, Col::Muted, Anchor::Start);
            let s = c.map_or("자료 없음".into(), |c| c.long.clone());
            let s = if m(&s, 11.5, 700) > W - 86.0 { c.map_or(s.clone(), |c| c.short.clone()) } else { s };
            txt(&mut v, l + 74.0, yr + 13.0, s, 11.5, 700, if c.is_some() { col } else { Col::Muted }, Anchor::Start);
        }
    }
    fight_block(&mut v, l, t0 + 30.0 + 2.0 * block - 4.0);
    txt(&mut v, l + 12.0, t0 + h - 8.0, "지금 상태 · 예측 아님 · † 연구 통과(60분)", 9.5, 600, Col::Muted, Anchor::Start);
    (v, h)
}

#[cfg(test)]
mod t {
    use super::*;
    /// 매수 공격 · 가격 안 오름 · OI ↑ → 공격 +, 격전 = 매수 막힘, 연료 = 신규 롱(+)
    #[test]
    fn rows_signs() {
        let mut m1: Vec<M1> = (0..120).map(|i| { let up = if i % 2 == 0 { 1.0 } else { -1.0 }; (i * 60, 100.0, 100.0 * (1.0 + up * 4e-4), 10.0 + 5.0 * up, 10.0 - 5.0 * up) }).collect();
        for b in m1.iter_mut().skip(60) { b.3 = 20.0; b.4 = 5.0; b.2 = b.1; } // 마지막 60분: 매수 공격인데 가격 그대로
        let oi: Vec<[f64; 3]> = (0..40).map(|i| [i as f64 * 300.0, 0.0, 1000.0 + if i >= 28 { (i - 27) as f64 * 20.0 } else { (i % 3) as f64 }]).collect();
        // 큰 공격 셋: 매수 공격 막힘(보강) 둘 · 매도 공격에 매수 물러남 하나 → 방어 −1 · 창 밖 하나는 안 셈
        let def: Vec<Burst> = vec![(7000, true, false), (7100, true, false), (7150, false, true), (100, true, true)];
        let w = compute(&m1, &[(0, 0.1); 20], &oi, Some(&def), 7200, 60);
        let r = |k: usize| w.rows[k].clone().unwrap();
        assert!(r(0).v > 0.9 && r(0).short == "매수 80", "{:?}", r(0));
        assert!(r(1).v > 0.3 && r(1).short == "매수 55");
        assert!(r(2).v < -0.25 && r(2).short == "매수 막힘", "{:?}", r(2));
        assert!(r(3).v == -1.0 && r(3).short == "물러남 1 · 보강 2", "{:?}", r(3));
        assert!(r(4).v > 0.5 && r(4).short == "신규 롱", "{:?}", r(4));
        assert_eq!(compute(&m1, &[(0, 0.1); 20], &oi, Some(&def), 7600, 5).rows[3].clone().unwrap().short, "큰 공격 없음");
        assert!(w.total.unwrap() > 0.0);
        // 자료 없음 = 그 줄 None · 종합은 있는 줄만
        let w0 = compute(&m1[..3], &[], &[], None, 0, 60);
        assert_eq!((w0.rows.iter().flatten().count(), w0.total), (0, None));
    }
}
