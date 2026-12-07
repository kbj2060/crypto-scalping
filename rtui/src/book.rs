//! 풋프린트 오른쪽 기둥 맨 왼쪽 칸(옛 청산 기둥 자리 · trade_x0 + 4 부터 체결·델타 칸 6px 앞까지) = 지난 5분 호가 띠(2026-11-29 사용자가 시안 C 를 골랐다 · «1초마다 갱신»).
//! 가로 = 시간(왼쪽 = 5분 전 · 오른쪽 끝 = 지금) × 세로 = 가격(풋프린트 행 격자 -- app.js bookInfo 11192 처럼 칸 가운데로 행을 고른다).
//! 칸 = (화면 1px 열, 풋프린트 행) · 값 = 그 안 1초 호가(int8, ±127 = 창 안 |수량| 97 백분위) 평균 · 농도 4단(풋프린트 칸 FOOTPRINT_SHADE_DARK) · 매수 초록 / 매도 빨강 ·
//! 그 위 중간가 선(1px 열 평균) · 바닥 «5분 전 … 지금».
//! 원천 = rtserve 가 이미 내는 /api/flow/heatmap?cols=300&agg=1(bbm.rs 체결 버블 1초판과 같은 주소 -- 새 REST·새 수집 없음) · 1초마다(답이 오기 전엔 다시 안 묻는다).
//!   ponytail: 초마다 300열 통째(gzip ~38KB · 서버 ~1ms, 2026-11-29 실측) -- 무거워지면 서버에 «since 뒤 열만» 덧붙여 받기를 낸다.
//! 정답지 = compare/book_js.mjs(같은 규칙을 JS 로 따로 쓴 재구성 · 원본 화면엔 이 칸이 없다).
//! 2026-11-29 호가 기울기(사용자 시안 C → B 로 바꿈 · tmp/ofv/mock): 띠 안 중간가 선을 그 열의 기울기 방향색으로(초록 = 매수 우세 · 빨강 = 매도 우세 ·
//!   굵기·진하기 = |OBI-25|/0.5 네 단 · 값 없는 열은 원래 흰 선) + 색 선 아래 어두운 테두리(칸 색 위 대비) + «호가» 머리 오른쪽 = 지금 값.
//!   값 = 거리 가중 OBI-25(rtcore tilt.rs · 호가 diff 북 · /api/tilt 1초 · 이력 330건). 현재가 알약 테두리색 = QI(bookTicker · fp.rs).
//!   근거 docs/experiments/eth_orderflow_report_verify_20261129.md §7~9: OBI-25 는 1초~5분(코인마다 다름) · QI 는 1~15초 앞 방향을 가격 통제 뒤에도 맞힌다 -- 진입 규칙이 아니라 «지금 기울기».
use crate::bbm::{Ras, ras};
use crate::data::to_fixed;
use crate::feed::{Kind, Req};
use crate::fp::{Anchor, Clip, Col, Geo, Prim};
use serde_json::Value;
use std::cell::RefCell;

const POLL_MS: f64 = 1000.0;
const SHADES: [f64; 4] = [0.10, 0.22, 0.36, 0.54]; // fp.rs 칸과 같은 단

/// 기울기(/api/tilt): 센 초 · OBI-25 · QI · [(초, OBI-25)]
pub struct Tilt { pub ts: f64, pub obi25: f64, pub qi: Option<f64>, pub hist: Vec<(f64, f64)> }
/// 틱 보기 바닥 긴 띠(12-01 · 2시간): 열쇠 "코인/agg" · 지난 묻기 · 답 대기 · 래스터(cols 900 × agg 초)
struct Long { key: String, at: f64, busy: bool, ras: Option<(Ras, f64)> }
/// fine = 확대한 창만 촘촘히(12-01 사용자 «확대해보니 선명도가 너무 안 좋다» · 열쇠 "코인/agg/cols" · tick_fine)
struct St { at: f64, busy: bool, ras: Option<(Ras, f64)>, tbusy: bool, tilt: Option<Tilt>, long: Long, fine: Long }
thread_local! { static ST: RefCell<St> = const { RefCell::new(St { at: f64::NEG_INFINITY, busy: false, ras: None, tbusy: false, tilt: None,
    long: Long { key: String::new(), at: f64::NEG_INFINITY, busy: false, ras: None }, fine: Long { key: String::new(), at: f64::NEG_INFINITY, busy: false, ras: None } }) }; }
/// 선 세기 끝 = |OBI| 0.5 · 기울기가 «지금»보다 이만큼 넘게 묵으면 안 칠한다(초)
const FULL: f64 = 0.5;
const STALE_S: f64 = 5.0;
/// 꺾쇠를 그리는 |QI| 문턱(반 스프레드의 30%)
pub const QI_MIN: f64 = 0.3;

/// 묻기: 1초 · 숨으면 안 묻는다 · 답이 오기 전엔 다시 안 묻는다
pub fn tick(now: f64, hidden: bool, asset: &str, api: &str, out: &mut Vec<Req>) {
    ST.with(|t| {
        let mut s = t.borrow_mut();
        if hidden || s.busy || now - s.at < POLL_MS { return; }
        (s.busy, s.at) = (true, now);
        out.push(Req::Get { kind: Kind::Book, url: format!("{api}/api/flow/heatmap?symbol={asset}usdt&cols=300&agg=1") });
        if !s.tbusy { s.tbusy = true; out.push(Req::Get { kind: Kind::Tilt, url: format!("{api}/api/tilt?asset={asset}") }); }
    });
}
/// 긴 띠 묻기(틱 보기가 켜졌을 때만 tick.rs 가 부른다): agg 초마다(열 하나가 새로 차는 주기) · 코인·길이가 바뀌면 비우고 바로 · 답 전엔 다시 안 묻는다
pub fn tick_long(now: f64, asset: &str, api: &str, agg: u32, out: &mut Vec<Req>) {
    ST.with(|t| {
        let l = &mut t.borrow_mut().long;
        let key = format!("{asset}/{agg}");
        if key != l.key { *l = Long { key, at: f64::NEG_INFINITY, busy: false, ras: None }; }
        if l.busy || now - l.at < agg as f64 * 1000.0 { return; }
        (l.busy, l.at) = (true, now);
        out.push(Req::Get { kind: Kind::BookLong, url: format!("{api}/api/flow/heatmap?symbol={asset}usdt&cols=900&agg={agg}") });
    });
}
/// 촘촘한 띠 묻기(tick.rs 가 창이 멈춘 뒤에만 want 를 넘긴다 · None = 안 묻음): agg 초마다(1초 아래로는 안 감) · 열쇠가 바뀌면 바로 묻되 옛 래스터는 새 답까지 둔다(쓸지는 덮는 범위로 tick.rs 가 고름) · 코인이 바뀌면 비움
pub fn tick_fine(now: f64, asset: &str, api: &str, want: Option<(u32, usize)>, out: &mut Vec<Req>) {
    let Some((agg, cols)) = want else { return };
    ST.with(|t| {
        let l = &mut t.borrow_mut().fine;
        let key = format!("{asset}/{agg}/{cols}");
        if key != l.key {
            if !l.key.starts_with(&format!("{asset}/")) { l.ras = None; }
            (l.key, l.at) = (key, f64::NEG_INFINITY);
        }
        if l.busy || now - l.at < (agg as f64 * 1000.0).max(POLL_MS) { return; }
        (l.busy, l.at) = (true, now);
        out.push(Req::Get { kind: Kind::BookFine, url: format!("{api}/api/flow/heatmap?symbol={asset}usdt&cols={cols}&agg={agg}") });
    });
}
/// 긴 띠·촘촘한 띠 답: 실패 = 옛 래스터 그대로
pub fn on_long(body: Option<&str>) { on_l(body, false) }
pub fn on_fine(body: Option<&str>) { on_l(body, true) }
fn on_l(body: Option<&str>, fine: bool) {
    ST.with(|t| {
        let mut s = t.borrow_mut();
        let l = if fine { &mut s.fine } else { &mut s.long };
        l.busy = false;
        if let Some(j) = body.and_then(|b| serde_json::from_str::<Value>(b).ok()) { if let Some(r) = ras(&j) { l.ras = Some((r, j["scale"].as_f64().unwrap_or(f64::NAN))); } }
    });
}
/// 버린 옛 코인 답(web.rs inp stale)도 «답 기다림»은 푼다 -- 안 풀면 코인을 오간 뒤 그 자료를 다시 안 묻고 띠·기울기가 멈춘다(12-07 «다른 자산으로 왔다갔다할 때 호가 차트가 멈춤») · 래스터는 그대로
pub fn on_stale(kind: &str) {
    ST.with(|t| { let mut s = t.borrow_mut(); match kind { "Book" => s.busy = false, "BookLong" => s.long.busy = false, "BookFine" => s.fine.busy = false, "Tilt" => s.tbusy = false, _ => {} } });
}
fn long_of(s: &St, fine: bool) -> Option<&(Ras, f64)> { if fine { s.fine.ras.as_ref() } else { s.long.ras.as_ref() } }
/// 답: 실패·못 읽음 = 옛 래스터 그대로 · scale = 그 판의 int8 눈금(±127 에 해당하는 수량)
pub fn on_get(body: Option<&str>) {
    ST.with(|t| {
        let mut s = t.borrow_mut();
        s.busy = false;
        let Some(j) = body.and_then(|b| serde_json::from_str::<Value>(b).ok()) else { return };
        if let Some(r) = ras(&j) { s.ras = Some((r, j["scale"].as_f64().unwrap_or(f64::NAN))); }
    });
}
/// 기울기 답: 실패·못 읽음·아직 없음(ts null) = 지운다(낡은 값을 «지금»처럼 그리지 않는다)
pub fn on_tilt(body: Option<&str>) {
    ST.with(|t| {
        let mut s = t.borrow_mut();
        s.tbusy = false;
        s.tilt = body.and_then(|b| serde_json::from_str::<Value>(b).ok()).and_then(|j| {
            let hist = j["hist"].as_array().map(|a| a.iter().filter_map(|x| Some((x[0].as_f64()?, x[1].as_f64()?))).collect()).unwrap_or_default();
            Some(Tilt { ts: j["ts"].as_f64()?, obi25: j["obi25"].as_f64()?, qi: j["qi"].as_f64(), hist })
        });
    });
}
/// 래스터의 «지금»(마지막 열 끝 초)에 맞는 기울기만 -- 둘 중 하나라도 없거나 STALE_S 넘게 어긋나면 None
fn fresh<T>(f: impl FnOnce(&Tilt) -> T) -> Option<T> {
    ST.with(|t| { let s = t.borrow(); let (r, _) = s.ras.as_ref()?; let tl = s.tilt.as_ref()?; ((r.t0 + r.cols as f64 * r.dt - tl.ts).abs() <= STALE_S).then(|| f(tl)) })
}
/// 현재가 알약 테두리(fp.rs)가 읽는 QI -- 문턱 아래·낡음 = None
pub fn qi_now() -> Option<f64> { fresh(|t| t.qi).flatten().filter(|q| q.abs() >= QI_MIN) }
pub fn draw_now(g: &Geo) -> (Vec<Prim>, Option<Info>) { draw_now_in(g, span(g)) }
/// 받은 띠의 (지난 창 중간가 최저, 최고, 호가 칸) -- 틱 보기 «호가» 기둥이 제 세로 범위로 쓴다(12-01 · 없으면 None)
pub fn mid_range() -> Option<(f64, f64, f64)> { ST.with(|t| t.borrow().ras.as_ref().and_then(|(r, _)| mid_of(r))) }
/// 긴 띠의 같은 값(틱 보기 호가 띠 세로 범위) -- fine = 촘촘한 띠 · (k, skip) = 오른쪽 끝에서 skip 열 앞까지 k 열만(휠 확대·끌기 · tail)
pub fn long_range(fine: bool, k: usize, skip: usize) -> Option<(f64, f64, f64)> { ST.with(|t| long_of(&t.borrow(), fine).and_then(|(r, _)| mid_of(&tail(r, k, skip)))) }
/// 긴 띠 (첫 열 시각, 열 초, 열 수) -- 틱 보기 띠 끌기가 시각으로 창을 붙든다 · 촘촘한 띠를 쓸지 고른다
pub fn long_meta(fine: bool) -> Option<(f64, f64, usize)> { ST.with(|t| long_of(&t.borrow(), fine).map(|(r, _)| (r.t0, r.dt, r.cols))) }
/// 래스터의 열 [cols − skip − k, cols − skip)(시작 시각도 그만큼 민다 · skip 은 cols − k 까지) -- 통째면 그대로
fn tail(r: &Ras, k: usize, skip: usize) -> std::borrow::Cow<'_, Ras> {
    let k = k.max(1);
    if k >= r.cols { return std::borrow::Cow::Borrowed(r); }
    let skip = skip.min(r.cols - k);
    let (c0, c1) = (r.cols - skip - k, r.cols - skip);
    std::borrow::Cow::Owned(Ras { t0: r.t0 + c0 as f64 * r.dt, dt: r.dt, cols: k, bs: r.bs, blo: r.blo, nb: r.nb, q: r.q[c0 * r.nb..c1 * r.nb].to_vec(), mid: r.mid[c0..c1].to_vec() })
}
fn mid_of(r: &Ras) -> Option<(f64, f64, f64)> {
    let (lo, hi) = r.mid.iter().filter(|m| m.is_finite() && **m > 0.0).fold((f64::INFINITY, f64::NEG_INFINITY), |a, m| (a.0.min(*m), a.1.max(*m)));
    lo.is_finite().then_some((lo, hi, r.bs))
}
/// 같은 띠를 다른 가로 자리(x0, x1)에 -- 틱 보기 «호가» 기둥(tick.rs · 세로 = g 의 가격 축)
pub fn draw_now_in(g: &Geo, xs: (f64, f64)) -> (Vec<Prim>, Option<Info>) { draw_sel(g, xs, None) }
/// 긴 띠(틱 보기 바닥 · (k, skip) -- long_range 와 같은 뜻) -- 기울기 색은 5분 띠와 같은 이력(/api/tilt 330초)이라 오른쪽 끝 몇 px 만 칠해진다
pub fn draw_long_in(g: &Geo, xs: (f64, f64), fine: bool, k: usize, skip: usize) -> (Vec<Prim>, Option<Info>) { draw_sel(g, xs, Some((fine, k, skip))) }
fn draw_sel(g: &Geo, xs: (f64, f64), long: Option<(bool, usize, usize)>) -> (Vec<Prim>, Option<Info>) {
    let (mut v, i) = ST.with(|t| { let s = t.borrow(); match long { Some((f, ..)) => long_of(&s, f), None => s.ras.as_ref() }.map_or((vec![], None), |(r, sc)| { let (_, k, skip) = long.unwrap_or((false, usize::MAX, 0)); let (v, i) = draw_in(g, &tail(r, k, skip), *sc, xs, long.is_some()); (v, Some(i)) }) });
    if let Some(i) = &i {
        // 중간가 선(흰 Ink 선 하나)을 기울기 색 선으로 갈아 끼운다 -- 칸 위 · 글 아래 같은 자리
        if let Some(k) = v.iter().position(|p| matches!(p, Prim::Line { c: Col::Ink, .. })) {
            if let Some(tv) = fresh(|t| { let Prim::Line { pts, .. } = &v[k] else { unreachable!() }; tint(g, i, pts, t) }) { v.splice(k..=k, tv); }
        }
    }
    (v, i)
}

/// 기울기 색 중간가 선: pts = 원래 흰 선의 점(열마다 하나 · x = x0 + px + 0.5) · 열 시각의 OBI-25 평균(그 열 폭 안 이력) → 네 단으로 묶어 같은 단끼리 한 선
pub fn tint(g: &Geo, i: &Info, pts: &[[f64; 2]], t: &Tilt) -> Vec<Prim> {
    let span = i.cols as f64 * i.dt / i.w as f64;
    let obi = |x: f64| {
        let tc = i.t0 + (x - i.x0) / (i.w as f64 * i.sx) * i.cols as f64 * i.dt;
        let v: Vec<f64> = t.hist.iter().filter(|h| (h.0 + 0.5 - tc).abs() < span.max(1.0) / 2.0).map(|h| h.1).collect();
        (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
    };
    // 단: 0 = 값 없음(흰 선) · ±1..4 = 방향 × 세기
    let lvl = |o: Option<f64>| o.map_or(0i32, |o| { let k = ((o.abs() / FULL).min(1.0) * 4.0).ceil().max(1.0) as i32; if o >= 0.0 { k } else { -k } });
    let mut v = vec![Prim::Line { pts: pts.to_vec(), c: Col::ChartBg, a: 0.6, lw: 3.6, dash: None, clip: Clip::No }];
    let mut run: Vec<[f64; 2]> = vec![];
    let mut cur = i32::MIN;
    let flush = |run: &mut Vec<[f64; 2]>, l: i32, v: &mut Vec<Prim>| {
        if run.len() > 1 {
            let k = l.abs() as f64 / 4.0;
            v.push(match l { 0 => Prim::Line { pts: run.clone(), c: Col::Ink, a: 0.9, lw: 1.2, dash: None, clip: Clip::No },
                             _ => Prim::Line { pts: run.clone(), c: if l > 0 { Col::Good } else { Col::Bad }, a: 0.35 + 0.65 * k, lw: 1.0 + 1.6 * k, dash: None, clip: Clip::No } });
        }
        let last = run.last().copied();
        run.clear();
        if let Some(p) = last { run.push(p); } // 다음 선이 이 점에서 이어진다
    };
    for (j, p) in pts.iter().enumerate() {
        let l = lvl(obi(p[0]));
        if j > 0 && l != cur { flush(&mut run, cur, &mut v); }
        cur = l;
        run.push(*p);
    }
    flush(&mut run, cur, &mut v);
    // «호가» 머리 오른쪽 = 지금 값
    let o = t.obi25;
    v.push(Prim::Mono { x: i.x1, y: g.mt - 4.0, s: format!("{}{}", if o > 0.0 { "+" } else if o < 0.0 { "−" } else { "" }, to_fixed(o.abs(), 2)), size: 9.0, wt: 700,
                        c: if o >= 0.0 { Col::Good } else { Col::Bad }, a: 1.0, anchor: Anchor::End, halo: true, clip: Clip::No });
    v
}

/// 칸 자리: 왼쪽 끝 · 오른쪽 끝(체결·델타 칸 6px 앞 = 옛 청산 기둥 바닥선 anchor)
pub fn span(g: &Geo) -> (f64, f64) { (g.trade_x0 + 4.0, if g.cols_left().is_some() { g.w - g.mr - 4.0 } else { crate::profile::cols(g).0 - 6.0 }) } // 12-03 시안 B: 기둥이 왼쪽이면 호가 띠 = 오른쪽 끝까지

/// 호버가 읽는 칸 격자
/// sx = 칸 하나의 화면 폭(띠 폭이 열 수보다 넓으면 열 하나 = 칸 하나를 늘린다 · 아니면 1)
pub struct Info { pub x0: f64, pub x1: f64, w: usize, k_lo: i64, nk: usize, bs: f64, off: f64, sum: Vec<[f64; 2]>, pub t0: f64, pub dt: f64, pub cols: usize, scale: f64, sx: f64 }

fn txt(x: f64, y: f64, s: &str, anchor: Anchor) -> Prim { Prim::Mono { x, y, s: s.into(), size: 9.0, wt: 500, c: Col::Muted, a: 1.0, anchor, halo: true, clip: Clip::No } }

pub fn draw(g: &Geo, r: &Ras, scale: f64) -> (Vec<Prim>, Info) { draw_in(g, r, scale, span(g), false) }
/// stretch = 띠 폭이 열 수보다 넓으면 열을 늘린다(긴 띠만 -- 5분 띠는 정답지대로 빈 1px)
fn draw_in(g: &Geo, r: &Ras, scale: f64, (x0, x1): (f64, f64), stretch: bool) -> (Vec<Prim>, Info) {
    let (top, bot) = (g.mt, g.plot_bottom);
    let wf = (x1 - x0).floor().max(1.0) as usize;
    let (w, sx) = if stretch && wf > r.cols { (r.cols, (x1 - x0) / r.cols as f64) } else { (wf, 1.0) }; // 틱 보기 호가 띠(열보다 넓은 플롯) -- 빈 1px 줄무늬 대신 열을 늘림
    let bs = r.bs.max(g.row_size);
    let k_of = |i: usize| (((r.blo + i as f64) * r.bs + r.bs / 2.0 + g.off + 1e-9) / bs).floor() as i64;
    let k_lo = k_of(0);
    let nk = (k_of(r.nb.saturating_sub(1)) - k_lo + 1).max(1) as usize;
    let px_of = |c: usize| (c * w / r.cols).min(w - 1);
    let mut sum = vec![[0.0f64; 2]; w * nk]; // (합, 칸 수)
    let kk: Vec<usize> = (0..r.nb).map(|i| (k_of(i) - k_lo) as usize).collect();
    for c in 0..r.cols {
        let px = px_of(c);
        for i in 0..r.nb { let e = &mut sum[px * nk + kk[i]]; e[0] += r.q[c * r.nb + i] as f64; e[1] += 1.0; }
    }
    let mut cells = vec![]; // (px, 평균 int8, 위, 아래)
    for px in 0..w {
        for ki in 0..nk {
            let p = ((k_lo + ki as i64) as f64 + 0.5) * bs - g.off;
            if p + bs / 2.0 < g.y_min || p - bs / 2.0 > g.y_max { continue; }
            let [s, n] = sum[px * nk + ki];
            if n == 0.0 || s == 0.0 { continue; }
            let (y_t, y_b) = (top.max(g.y_at(p + bs / 2.0)), bot.min(g.y_at(p - bs / 2.0)));
            if y_b - y_t < 0.5 { continue; }
            cells.push((px, s / n, y_t, y_b));
        }
    }
    // 진하기: 5분 띠 = 4단(정답지) · 긴 띠 = 보이는 칸 |평균| 10~97 백분위를 0.06~0.68 로 곧게 펴 연속(12-01 «선명도» -- 창마다 대비를 끝까지 씀 ·
    //   √ 곡선은 실자료에서 칸 대부분이 진한 쪽으로 몰려 벽이 안 보였다 -- 서버 int8 가 이미 창 97 백분위로 눌러 둔 값이라)
    let (lo_q, top_q) = if stretch { let mut a: Vec<f64> = cells.iter().map(|c| c.1.abs()).collect(); a.sort_by(f64::total_cmp); let q = |p: usize| a.get((a.len() * p / 100).min(a.len().saturating_sub(1))).copied(); (q(10).unwrap_or(0.0), q(97).unwrap_or(127.0)) } else { (0.0, 127.0) };
    let mut v = vec![];
    for (px, m, y_t, y_b) in cells {
        let a = if stretch { long_shade(m, lo_q, top_q) } else { SHADES[((m.abs() / 127.0 * 4.0).floor() as usize).min(3)] };
        // 긴 띠: 칸 끝을 화면 px 에 붙인다(분수 끝끼리 겹친 반투명 테가 3px 마다 가는 줄무늬로 보였다 -- 정수 칸은 draw.rs 가 깃털 없이 칠한다) ·
        //   가격 행이 10px 이상이면 행 사이 1px 틈(확대한 좁은 가격 범위에서 0.5 달러 칸 경계가 보이게 · 더 얇은 행엔 줄무늬가 돼 안 넣음)
        let (xa, xb, y_t, y_b) = if stretch { let (t, b) = (y_t.round(), y_b.round()); ((x0 + px as f64 * sx).round(), (x0 + (px + 1) as f64 * sx).round(), t, if b - t >= 10.0 { b - 1.0 } else { b }) } else { (x0 + px as f64, x0 + px as f64 + 1.0, y_t, y_b) };
        if y_b <= y_t { continue; }
        v.push(Prim::Rect { x: xa, y: y_t, w: xb - xa, h: y_b - y_t, c: if m > 0.0 { Col::Good } else { Col::Bad }, a, rx: 0.0, clip: Clip::No });
    }
    // 중간가 = 그 1px 열에 든 초들의 평균(1초 값 그대로면 열마다 튀어 띠를 가린다)
    let mut ms = vec![[0.0f64; 2]; w];
    for c in 0..r.cols { let m = r.mid[c]; if m.is_finite() && m > 0.0 { ms[px_of(c)][0] += m; ms[px_of(c)][1] += 1.0; } }
    let pts: Vec<[f64; 2]> = (0..w).filter(|&px| ms[px][1] > 0.0).map(|px| [x0 + (px as f64 + 0.5) * sx, top.max(bot.min(g.y_at(ms[px][0] / ms[px][1])))]).collect();
    if pts.len() > 1 { v.push(Prim::Line { pts, c: Col::Ink, a: 0.9, lw: 1.2, dash: None, clip: Clip::No }); }
    let m = r.cols as f64 * r.dt / 60.0;
    v.push(txt(x0, bot - 5.0, &if m >= 90.0 { format!("{}시간 전", (m / 6.0).round() / 10.0) } else { format!("{}분 전", m.round()) }, Anchor::Start));
    v.push(txt(x1, bot - 5.0, "지금", Anchor::End));
    v.push(Prim::Line { pts: vec![[x1 + 0.5, top], [x1 + 0.5, bot]], c: Col::SoftLine, a: 1.0, lw: 1.0, dash: None, clip: Clip::No });
    (v, Info { x0, x1, w, k_lo, nk, bs, off: g.off, sum, t0: r.t0, dt: r.dt, cols: r.cols, scale, sx })
}

/// 긴 띠 칸 진하기: |m| 를 [lo, top](보이는 칸 10·97 백분위) 에서 곧게 0.06 ~ 0.68 로(밖은 끝에 붙음)
fn long_shade(m: f64, lo: f64, top: f64) -> f64 { 0.06 + 0.62 * ((m.abs() - lo) / (top - lo).max(1e-9)).clamp(0.0, 1.0) }
fn fq(q: f64) -> String { if q >= 1000.0 { format!("{}k", to_fixed(q / 1000.0, 1)) } else if q >= 10.0 { to_fixed(q, 0) } else { to_fixed(q, 1) } } // app.js 11260 fmtQ
fn hms(t: f64, tz_off_min: i64) -> String { let d = ((t.floor() as i64) - tz_off_min * 60).rem_euclid(86_400); format!("{:02}:{:02}:{:02}", d / 3600, d / 60 % 60, d % 60) }

/// 칸 위 툴팁 줄(빈 = 숨김 · 원본 툴팁 문법: 첫 줄 = 쪽 색 굵은 값 · 흰 풀이 · 끝 = 흐린 .7 주석) -- (mx, 가격) = svg 좌표·커서 가격
pub fn tip(f: &Info, mx: f64, price: f64, tz_off_min: i64, dp: usize, unit: &str) -> Vec<Vec<(String, Option<(Col, f64)>, u16)>> {
    if !(mx >= f.x0 && mx < f.x0 + f.w as f64 * f.sx) { return vec![]; }
    let px = (((mx - f.x0) / f.sx).floor() as usize).min(f.w - 1);
    let k = ((price + f.off) / f.bs).floor() as i64;
    if k < f.k_lo || k >= f.k_lo + f.nk as i64 { return vec![]; }
    let [s, n] = f.sum[px * f.nk + (k - f.k_lo) as usize];
    if n == 0.0 || s == 0.0 { return vec![]; }
    let (c0, c1) = ((0..f.cols).find(|&c| (c * f.w / f.cols).min(f.w - 1) == px).unwrap(), (0..f.cols).rfind(|&c| (c * f.w / f.cols).min(f.w - 1) == px).unwrap());
    let lo = k as f64 * f.bs - f.off;
    let d = dp.max(format!("{}", f.off).split('.').nth(1).map_or(0, str::len));
    let bid = s > 0.0;
    let q = (s / n).abs() / 127.0 * f.scale;
    let w = |s: String| (s, None, 400);
    vec![
        vec![(format!("{} 호가 ≈ {} {unit}", if bid { "매수" } else { "매도" }, fq(q)), Some((if bid { Col::Good } else { Col::Bad }, 1.0)), 700),
             w(format!(" · {}–{}", to_fixed(lo, d), to_fixed(lo + f.bs, d)))],
        vec![w(format!("{}–{} ({}초 평균 · 오른쪽 끝 = 지금)", hms(f.t0 + c0 as f64 * f.dt, tz_off_min), hms(f.t0 + (c1 + 1) as f64 * f.dt, tz_off_min), ((c1 + 1 - c0) as f64 * f.dt).round()))],
        vec![(format!("1초 호가를 ±127 눈금({} {unit} = 창 안 상위 3%)으로 받은 값 -- 그보다 큰 벽은 잘림 · 지도로만, 신호 아님", fq(f.scale)), Some((Col::White, 0.7)), 400)],
    ]
}

#[cfg(test)]
mod t {
    use super::*;
    use serde_json::json;

    /// 기울기 색 선: 열 시각의 이력 평균 → 단(방향·세기) · 값 없는 열 = 흰 선 · 머리 값 글
    #[test]
    fn tint_line() {
        let g = Geo { w: 1500.0, h: 900.0, ml: 1.0, mr: 8.0, mt: 20.0, mb: 100.0, cw: 1200.0, ch: 800.0, plot_bottom: 820.0, quad_y: 0.0, lane_top: 0.0,
                      y_min: 1600.0, y_max: 1700.0, y_span: 100.0, slot: 10.0, x0b: 0.0, bw: 8.0, row_size: 0.5, off: 0.0, row_px: 4.0, current: 1650.0, draw_cells: true,
                      trade_x0: 1201.0, trade_w: 66.0, dt_w: 48.0, c_tpo: 0.0, c_del: 0.0, t_anc: 0.0, x_rr: 1490.0 };
        // 열 4개(x0 = 100 · 열 하나 = 1초) · 초 0·1 은 이력 없음 · 2 = +0.5(세기 4) · 3 = −0.1(세기 1)
        let i = Info { x0: 100.0, x1: 104.0, w: 4, k_lo: 0, nk: 1, bs: 0.5, off: 0.0, sum: vec![], t0: 0.0, dt: 1.0, cols: 4, scale: 1.0, sx: 1.0 };
        let pts: Vec<[f64; 2]> = (0..4).map(|px| [100.0 + px as f64 + 0.5, 400.0]).collect();
        let t = Tilt { ts: 3.0, obi25: -0.1, qi: None, hist: vec![(2.0, 0.5), (3.0, -0.1)] };
        let v = tint(&g, &i, &pts, &t);
        let lines: Vec<(Col, usize, f64)> = v.iter().filter_map(|p| if let Prim::Line { c, pts, lw, .. } = p { Some((*c, pts.len(), *lw)) } else { None }).collect();
        assert_eq!(lines[0].0, Col::ChartBg, "어두운 테두리 먼저");
        assert_eq!(lines[1], (Col::Ink, 2, 1.2), "값 없는 앞 두 열 = 흰 선");
        assert_eq!(lines[2], (Col::Good, 2, 2.6), "+0.5 = 초록 끝 세기");
        assert_eq!(lines[3], (Col::Bad, 2, 1.4), "−0.1 = 빨강 1단");
        match v.last() { Some(Prim::Mono { s, c, .. }) => assert!(s == "−0.10" && *c == Col::Bad), _ => panic!() }
    }
    fn fx(f: &str) -> Value { serde_json::from_str(&std::fs::read_to_string(format!("{}/compare/fixture/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap() }
    fn geo(g: &Value) -> Geo {
        let n = |k: &str| g[k].as_f64().unwrap();
        let (y_min, y_max) = (n("ymin"), n("ymax"));
        Geo { w: 1500.0, h: 800.0, ml: 1.0, mr: 8.0, mt: n("mt"), mb: 152.0, cw: 1200.0, ch: n("ch"), plot_bottom: n("mt") + n("ch"), quad_y: 0.0, lane_top: 0.0,
              y_min, y_max, y_span: y_max - y_min, slot: 10.0, x0b: 0.0, bw: 8.0, row_size: n("row"), off: n("off"), row_px: 10.0, current: 0.0, draw_cells: true,
              trade_x0: n("tx0"), trade_w: 66.0, dt_w: 48.0, c_tpo: 0.0, c_del: 0.0, t_anc: n("tanc"), x_rr: 1490.0 }
    }
    fn raster(c: &Value) -> Ras {
        let r = &c["r"];
        Ras { t0: r["t0"].as_f64().unwrap(), dt: r["dt"].as_f64().unwrap(), cols: r["cols"].as_u64().unwrap() as usize, bs: r["bs"].as_f64().unwrap(), blo: r["blo"].as_f64().unwrap(),
              nb: r["nb"].as_u64().unwrap() as usize, q: r["q"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i8).collect(),
              mid: r["mid"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect() }
    }
    fn cname(c: Col) -> &'static str { match c { Col::Good => "good", Col::Bad => "bad", Col::Ink => "ink", Col::Muted => "muted", Col::SoftLine => "soft-line", _ => "?" } }
    /// 그리기 목록 → 정답지 모양(compare/book_js.mjs 와 같은)
    fn norm(v: &[Prim]) -> Value {
        Value::Array(v.iter().map(|p| match p {
            Prim::Rect { x, y, w, h, c, a, .. } => json!(["R", x, y, w, h, cname(*c), a]),
            Prim::Line { pts, c, a, lw, .. } => json!(["L", pts, cname(*c), a, lw]),
            Prim::Mono { x, y, s, c, anchor, .. } => json!(["T", x, y, s, cname(*c), match anchor { Anchor::Start => "start", Anchor::Middle => "middle", Anchor::End => "end" }]),
            _ => json!(["?"]),
        }).collect())
    }
    fn same(a: &Value, b: &Value, at: &str) {
        match (a, b) {
            (Value::Number(x), Value::Number(y)) => assert!((x.as_f64().unwrap() - y.as_f64().unwrap()).abs() < 1e-6, "{at}: {x} 대 {y}"),
            (Value::Array(x), Value::Array(y)) => { assert_eq!(x.len(), y.len(), "{at}: 길이"); for (i, (p, q)) in x.iter().zip(y).enumerate() { same(p, q, &format!("{at}/{i}")); } }
            _ => assert_eq!(a, b, "{at}"),
        }
    }
    fn tips(i: &Info, qs: &Value) -> Value {
        Value::Array(qs.as_array().unwrap().iter().map(|q| {
            let (mx, p) = (q[0].as_f64().unwrap(), q[1].as_f64().unwrap());
            json!([mx, p, tip(i, mx, p, -540, 2, "ETH").iter().map(|r| r.iter().map(|x| x.0.as_str()).collect::<String>()).collect::<Vec<_>>()])
        }).collect())
    }
    fn check(c: &Value, j: &Value, r: &Ras, at: &str) {
        let g = geo(&c["g"]);
        let (v, i) = draw(&g, r, c["scale"].as_f64().unwrap());
        same(&norm(&v), &j["prims"], at);
        same(&tips(&i, &j["tips"]), &j["tips"], &format!("{at} 툴팁"));
    }

    /// 지어낸 래스터 9벌: JS 재구성(compare/book_js.mjs)과 그리기 요소·툴팁 글 1e-6
    #[test]
    fn js_parity() {
        let (inp, js) = (fx("book_in.json"), fx("book_js.json"));
        let mut cells = 0;
        for (k, (c, j)) in inp.as_array().unwrap().iter().zip(js.as_array().unwrap()).enumerate() {
            check(c, j, &raster(c), &format!("입력 {k}"));
            let n = j["prims"].as_array().unwrap().iter().filter(|p| p[0] == "R").count();
            cells += n;
            assert!(n == 0 || j["tips"].as_array().unwrap().iter().any(|t| !t[2].as_array().unwrap().is_empty()), "입력 {k}: 보이는 툴팁 없음");
        }
        assert!(inp.as_array().unwrap().len() >= 9 && cells > 3000, "{cells}");
    }

    /// 양성 대조: 래스터를 한 칸 틀면 정답지와 어긋난다(시험이 실제로 무는지)
    #[test]
    fn controls() {
        let (inp, js) = (fx("book_in.json"), fx("book_js.json"));
        let (c, j) = (&inp[0], &js[0]);
        let bites = |r: Ras| std::panic::catch_unwind(|| check(c, j, &r, "")).is_err();
        let mut r = raster(c); r.blo += 1.0;
        assert!(bites(r), "① 가격 칸 한 칸 밀기(행 고르기)");
        let mut r = raster(c); r.t0 += 1.0;
        assert!(bites(r), "② 시각 1초 밀기(툴팁 시각)");
        let mut r = raster(c); let last = r.cols - 1; for i in 0..r.nb { r.q[last * r.nb + i] = -r.q[last * r.nb + i]; }
        assert!(bites(r), "③ 마지막 열(지금) 매수·매도 뒤집기");
        check(c, j, &raster(c), "④ 같은 입력은 맞는다");
    }

    /// 긴 띠 휠 확대·끌기: 오른쪽 끝에서 skip 열 앞까지 k 열 = 시작 시각·칸·중간가를 같이 자름 · skip 은 맨 왼쪽까지 · 통째 = 그대로(빌림)
    #[test]
    fn tail_crop() {
        let r = Ras { t0: 100.0, dt: 8.0, cols: 4, bs: 0.5, blo: 10.0, nb: 2, q: vec![1, 2, 3, 4, 5, 6, 7, 8], mid: vec![1.0, 2.0, 3.0, 4.0] };
        let c = tail(&r, 2, 0);
        assert_eq!((c.t0, c.cols, c.q.clone(), c.mid.clone()), (116.0, 2, vec![5, 6, 7, 8], vec![3.0, 4.0]));
        assert_eq!(mid_of(&c), Some((3.0, 4.0, 0.5)));
        let c = tail(&r, 2, 1);
        assert_eq!((c.t0, c.cols, c.q.clone(), c.mid.clone()), (108.0, 2, vec![3, 4, 5, 6], vec![2.0, 3.0]), "한 열 과거로");
        assert_eq!(tail(&r, 2, 99).mid, vec![1.0, 2.0], "맨 왼쪽까지만");
        assert!(matches!(tail(&r, 4, 0), std::borrow::Cow::Borrowed(_)) && matches!(tail(&r, 900, 5), std::borrow::Cow::Borrowed(_)));
        assert_eq!(tail(&r, 0, 0).cols, 1);
    }
    /// 긴 띠 진하기: 10~97 백분위 사이를 곧게 · 밖은 끝에 붙음 · 부호 무관
    #[test]
    fn long_shade_curve() {
        assert!((long_shade(10.0, 10.0, 50.0) - 0.06).abs() < 1e-12 && (long_shade(-50.0, 10.0, 50.0) - 0.68).abs() < 1e-12);
        assert!(long_shade(120.0, 10.0, 50.0) == long_shade(50.0, 10.0, 50.0) && long_shade(2.0, 10.0, 50.0) == 0.06);
        assert!((long_shade(30.0, 10.0, 50.0) - 0.37).abs() < 1e-12, "가운데 = 가운데");
    }
    /// 긴 띠 그림: 보이는 칸 97 백분위가 가장 진함(0.68) · 10 백분위가 가장 옅음(0.06) · 10px 넘는 가격 행 사이 1px 틈 -- 5분 띠(stretch false)는 4단·틈 없음 그대로
    #[test]
    fn long_draw_sharp() {
        let r = Ras { t0: 0.0, dt: 1.0, cols: 4, bs: 0.5, blo: 3400.0, nb: 2, q: vec![10, -20, 40, -80, 5, 0, 127, -3], mid: vec![1700.2; 4] };
        let g = Geo { w: 500.0, h: 100.0, ml: 0.0, mr: 0.0, mt: 0.0, mb: 0.0, cw: 400.0, ch: 100.0, plot_bottom: 100.0, quad_y: 0.0, lane_top: 0.0, y_min: 1699.5, y_max: 1701.5, y_span: 2.0,
                      slot: 0.0, x0b: 0.0, bw: 0.0, row_size: 0.06, off: 0.0, row_px: 3.0, current: 0.0, draw_cells: false, trade_x0: 0.0, trade_w: 0.0, dt_w: 0.0, c_tpo: 0.0, c_del: 0.0, t_anc: 0.0, x_rr: 400.0 };
        let rects = |stretch: bool| -> Vec<(f64, f64)> { draw_in(&g, &r, 50.0, (0.0, 400.0), stretch).0.iter().filter_map(|p| if let Prim::Rect { h, a, .. } = p { Some((*h, *a)) } else { None }).collect() };
        let v = rects(true);
        assert_eq!(v.len(), 7);
        assert!(v.iter().all(|x| x.0 == 24.0), "25px 행 → 1px 틈 {v:?}");
        let (lo, hi) = v.iter().fold((1.0f64, 0.0f64), |a, x| (a.0.min(x.1), a.1.max(x.1)));
        assert!((hi - 0.68).abs() < 1e-12 && (lo - 0.06).abs() < 1e-12, "{lo} {hi}");
        let v = rects(false);
        assert!(v.iter().all(|x| SHADES.contains(&x.1)), "5분 띠 = 4단 그대로");
    }
    /// 촘촘한 띠 묻기: 열쇠(코인/agg/cols) · agg 초마다(1초 아래 안 감) · 답 전 안 묻음 · 열쇠 바뀌면 바로 · 옛 래스터는 같은 코인이면 둠 · None = 안 묻음
    #[test]
    fn fine_poll() {
        let mut o = vec![];
        let n = |o: &mut Vec<Req>| { let v: Vec<String> = o.iter().filter_map(|r| match r { Req::Get { kind: Kind::BookFine, url } => Some(url.clone()), _ => None }).collect(); o.clear(); v };
        tick_fine(0.0, "eth", "", None, &mut o); assert!(n(&mut o).is_empty());
        tick_fine(0.0, "eth", "", Some((1, 660)), &mut o); assert_eq!(n(&mut o), ["/api/flow/heatmap?symbol=ethusdt&cols=660&agg=1"]);
        tick_fine(500.0, "eth", "", Some((1, 660)), &mut o); assert!(n(&mut o).is_empty(), "답 전");
        on_fine(Some(r#"{"t0_ms":100000,"dt_s":1,"cols":2,"bin_size":0.5,"bin_lo":6000,"n_bins":2,"scale":50,"qty_i8":"AX+Agw==","mid_b64":"AAC4RQAAyEU="}"#));
        tick_fine(900.0, "eth", "", Some((1, 660)), &mut o); assert!(n(&mut o).is_empty(), "1초 안");
        tick_fine(1000.0, "eth", "", Some((1, 660)), &mut o); assert_eq!(n(&mut o).len(), 1);
        on_fine(None);
        tick_fine(1100.0, "eth", "", Some((2, 480)), &mut o); assert_eq!(n(&mut o), ["/api/flow/heatmap?symbol=ethusdt&cols=480&agg=2"], "열쇠 바뀜 = 바로");
        assert_eq!(long_meta(true), Some((100.0, 1.0, 2)), "같은 코인 = 옛 래스터 둠");
        on_fine(None);
        tick_fine(1200.0, "btc", "", Some((2, 480)), &mut o); assert_eq!(n(&mut o).len(), 1);
        assert_eq!(long_meta(true), None, "코인 바뀜 = 비움");
    }
    /// 12-07 멈춤 재현: 묻는 중 코인을 갔다 오면 그 답은 web.rs 가 버린다(stale) -- on_stale 이 없으면 busy 가 남아 다시 안 묻는다
    #[test]
    fn stale_reply_releases() {
        let mut o = vec![];
        tick_long(0.0, "eth", "", 8, &mut o);
        tick_fine(0.0, "eth", "", Some((1, 300)), &mut o);
        o.clear();
        tick_long(9000.0, "eth", "", 8, &mut o);
        tick_fine(9000.0, "eth", "", Some((1, 300)), &mut o);
        assert!(o.is_empty(), "답 전(옛 답이 버려지면 여기서 영원히 멈춰 있었다)");
        on_stale("BookLong");
        on_stale("BookFine");
        tick_long(9000.0, "eth", "", 8, &mut o);
        tick_fine(9000.0, "eth", "", Some((1, 300)), &mut o);
        assert_eq!(o.len(), 2, "버린 답 뒤 다시 묻는다");
    }
    /// 1초마다 묻고 · 답 전엔 다시 안 묻고 · 숨으면 안 묻는다 · 실패 = 옛 래스터
    #[test]
    fn poll() {
        let mut o = vec![];
        let gets = |o: &mut Vec<Req>| { let n = o.iter().filter(|r| matches!(r, Req::Get { kind: Kind::Book, url } if url == "/api/flow/heatmap?symbol=ethusdt&cols=300&agg=1")).count(); o.clear(); n };
        tick(0.0, false, "eth", "", &mut o); assert_eq!(gets(&mut o), 1);
        tick(1500.0, false, "eth", "", &mut o); assert_eq!(gets(&mut o), 0, "답 전");
        on_get(Some(r#"{"t0_ms":100000,"dt_s":1,"cols":2,"bin_size":0.5,"bin_lo":6000,"n_bins":2,"scale":50,"qty_i8":"AX+Agw==","mid_b64":"AAC4RQAAyEU="}"#));
        tick(1600.0, true, "eth", "", &mut o); assert_eq!(gets(&mut o), 0, "숨음");
        tick(1600.0, false, "eth", "", &mut o); assert_eq!(gets(&mut o), 1, "1초 지남");
        on_get(None);
        assert!(ST.with(|t| t.borrow().ras.as_ref().is_some_and(|r| r.1 == 50.0)), "실패 = 옛 래스터");
    }
}
