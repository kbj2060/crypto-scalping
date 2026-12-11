//! 층 계단(12-11 사용자 «지지선이 어떻게 돌파되면서 상승/하락했는지» · 시안 3 · 카드 머리 단추로 켬/끔): 지지 ↔ 저항 사이 = 층 하나,
//!   종가가 바닥을 깨면 빨간 아래층·천장을 뚫으면 초록 위층(뚫린 선 = 다음 층의 천장·바닥) + 바뀐 자리 라벨(뚫린 값 · 깨짐/뚫음). 읽기용 -- 다음 방향 신호 아님(레벨 돌파 검정 불통과).
//! 선 = 앞뒤 K 봉 꼭지(K 봉 뒤 확정 → 다시 안 그린다 · 그 전 봉에는 안 쓴다) · 깨짐 = 닫힌 봉 종가가 0.05% 너머 · 형성 중 봉으로는 안 바꾼다.
use crate::data::{Candle, to_fixed};
use crate::fp::{Anchor, Clip, Col, Geo, Prim, Scene};

thread_local! { static ON: std::cell::Cell<bool> = const { std::cell::Cell::new(true) }; }
pub fn on() -> bool { ON.with(|s| s.get()) }
pub fn set(v: bool) { ON.with(|s| s.set(v)); }
thread_local! { static BTN: std::cell::Cell<bool> = const { std::cell::Cell::new(true) }; }
/// 끌 단추가 있는 배치인가(page.rs -- 1단은 머리 단추가 잠금뿐 → 층도 안 그린다)
pub fn set_btn(v: bool) { BTN.with(|s| s.set(v)); }
pub fn shown() -> bool { on() && BTN.with(|s| s.get()) }

const K: usize = 3;
/// 층 조각 [i0, i1): 아는 바닥·천장 · 방향(−1 아래 · 1 위 · 0 처음) · mark = 여기서 층이 바뀌었다(아니면 새 꼭지로 좁힌 것)
#[derive(Debug)]
struct Floor { i0: usize, i1: usize, lo: Option<f64>, hi: Option<f64>, dir: i32, mark: bool }

/// 닫힌 봉 → 확정된 꼭지(아는 봉, 가격) -- 아는 봉 오름차순 · 안 깨진 같은 쪽 선 0.12% 안은 하나로
fn pivots(c: &[Candle]) -> Vec<(usize, f64)> {
    let (mut act, mut out): (Vec<(bool, f64)>, Vec<(usize, f64)>) = (vec![], vec![]);
    for i in 0..c.len() {
        act.retain(|&(sup, p)| if sup { c[i].close >= p } else { c[i].close <= p });
        if i < 2 * K { continue; }
        let j = i - K;
        for sup in [true, false] {
            let s = if sup { 1.0 } else { -1.0 };
            let far = |x: &Candle| if sup { x.low } else { x.high };
            let v = far(&c[j]);
            if c[j - K..=i].iter().all(|x| s * far(x) >= s * v) && !act.iter().any(|a| a.0 == sup && (a.1 / v - 1.0).abs() < 0.0012) { act.push((sup, v)); out.push((i, v)); }
        }
    }
    out
}

fn floors(c: &[Candle]) -> Vec<Floor> {
    let pv = pivots(c);
    let around = |i: usize, px: f64| { // 봉 i 에 알던 선(지난 288봉 · 0.3% 안은 새 것 하나) 중 위·아래 가장 가까운 것
        let mut v: Vec<f64> = vec![];
        for q in pv[..pv.partition_point(|q| q.0 <= i)].iter().rev().take_while(|q| q.0 + 288 > i) { if !v.iter().any(|p| (p / q.1 - 1.0).abs() < 0.003) { v.push(q.1); } }
        (v.iter().copied().filter(|p| *p <= px).reduce(f64::max), v.iter().copied().filter(|p| *p > px).reduce(f64::min))
    };
    let mut out = vec![];
    let mut cur = Floor { i0: 0, i1: 0, lo: None, hi: None, dir: 0, mark: false };
    let mut q = 0; // pv 에서 아직 안 본 첫 꼭지
    for (i, b) in c.iter().enumerate() {
        let px = b.close;
        let dir = if cur.lo.is_some_and(|p| px < p * 0.9995) { -1 } else if cur.hi.is_some_and(|p| px > p * 1.0005) { 1 } else { 0 };
        while q < pv.len() && pv[q].0 <= i {
            let p = pv[q].1;
            q += 1;
            if dir != 0 { continue; }
            let lo = p < px * 0.9995 && cur.lo.is_none_or(|x| p > x); // 층 안에 새 꼭지가 확정되면 그만큼 좁힌다
            let hi = p > px * 1.0005 && cur.hi.is_none_or(|x| p < x);
            if lo || hi {
                let next = Floor { i0: i, i1: i, lo: if lo { Some(p) } else { cur.lo }, hi: if hi { Some(p) } else { cur.hi }, dir: cur.dir, mark: false };
                cur.i1 = i;
                out.push(std::mem::replace(&mut cur, next));
            }
        }
        if dir == 0 { continue; }
        let (lo, hi) = around(i, px);
        let next = Floor { i0: i, i1: i, lo: if dir > 0 { cur.hi } else { lo }, hi: if dir < 0 { cur.lo } else { hi }, dir, mark: true };
        cur.i1 = i;
        out.push(std::mem::replace(&mut cur, next));
    }
    cur.i1 = c.len();
    out.push(cur);
    out
}

/// 층이 바뀐 자리: 봉 · 방향 · 뚫린 선 · 이 층에서 가장 멀리 간 가격 · 다음 층(봉, 방향)
struct Step { i: usize, dir: i32, p: f64, far: f64, next: Option<(usize, i32)> }
impl Step {
    fn gone(&self) -> f64 { (self.far / self.p - 1.0).abs() }
    fn col(&self) -> Col { if self.dir < 0 { Col::Bad } else { Col::Good } }
    /// 30분 안에 반대로 돌아온 층(m = 봉 하나 분)
    fn fake(&self, m: usize) -> bool { self.next.is_some_and(|n| n.1 != self.dir && (n.0 - self.i) * m <= 30) }
    fn name(&self, dp: usize) -> String { format!("{} {}", to_fixed(self.p, dp), if self.dir < 0 { "깨짐 ↓" } else { "뚫음 ↑" }) }
}
fn steps(c: &[Candle], fl: &[Floor]) -> Vec<Step> {
    let mk: Vec<&Floor> = fl.iter().filter(|f| f.mark).collect();
    mk.iter().enumerate().filter_map(|(k, f)| {
        let next = mk.get(k + 1).map(|n| (n.i0, n.dir));
        let far = c[f.i0..next.map_or(c.len(), |n| n.0)].iter().map(|b| if f.dir < 0 { b.low } else { b.high }).reduce(if f.dir < 0 { f64::min } else { f64::max })?;
        Some(Step { i: f.i0, dir: f.dir, p: if f.dir < 0 { f.hi } else { f.lo }?, far, next })
    }).collect()
}

struct D<'a> { g: &'a Geo, c: &'a [Candle], s0: usize, n: usize, m: &'a dyn Fn(&str, f64, u16) -> f64, v: Vec<Prim>, used: Vec<[f64; 4]> }
impl D<'_> {
    fn x(&self, i: usize) -> f64 { self.g.x_at(0) + (i as f64 - self.s0 as f64) * self.g.slot + self.g.bw / 2.0 }
    fn y(&self, p: f64) -> f64 { self.g.y_at(p) }
    fn r(&self) -> f64 { self.g.ml + self.g.cw }
    fn vis(&self, i: usize) -> bool { i >= self.s0 && i < self.s0 + self.n }
    fn line(&mut self, pts: Vec<[f64; 2]>, c: Col, a: f64, lw: f64, dash: Option<f64>) { self.v.push(Prim::Line { pts, c, a, lw, dash, clip: Clip::Plot }); }
    fn rect(&mut self, [x, y, w, h]: [f64; 4], c: Col, a: f64, rx: f64) { self.v.push(Prim::Rect { x, y, w, h, c, a, rx, clip: Clip::Plot }); }
    #[allow(clippy::too_many_arguments)]
    fn text(&mut self, x: f64, y: f64, s: &str, size: f64, wt: u16, c: Col, anchor: Anchor, halo: bool) { self.v.push(Prim::Text { x, y, s: s.into(), size, wt, c, a: 1.0, anchor, halo, clip: Clip::Plot }); }
    fn tri(&mut self, x: f64, y: f64, down: bool, c: Col) { let s = if down { 1.0 } else { -1.0 }; self.v.push(Prim::Fill { pts: vec![[x - 9.0, y - s * 6.3], [x + 9.0, y - s * 6.3], [x, y + s * 7.2]], c, a: 1.0, clip: Clip::Plot }); }
    /// 상자 [x0, y0, x1, y1] 가 이미 놓은 글에 안 닿나
    fn free(&self, b: [f64; 4], gap: f64) -> bool { !self.used.iter().any(|u| b[0] < u[2] + gap && b[2] > u[0] - gap && b[1] < u[3] + gap && b[3] > u[1] - gap) }
    /// 깨진 자리(bx, y) 가까이 봉·다른 글과 안 겹치는 자리에 알약
    fn pill(&mut self, bx: f64, y: f64, s: &str, c: Col, up: bool) {
        let w = (self.m)(s, 12.0, 700) + 14.0;
        let at = |cx: f64, cy: f64| [cx - w / 2.0, cy - 10.0, cx + w / 2.0, cy + 10.0];
        let mut best: Option<(f64, f64, f64)> = None;
        for dy in [16.0, 28.0, 44.0, 64.0, 88.0, 116.0] { for sg in [if up { -1.0 } else { 1.0 }, if up { 1.0 } else { -1.0 }] { for k in -40..=40 {
            let (cx, cy) = (bx + k as f64 * 12.0, y + sg * dy);
            let (b, cost) = (at(cx, cy), (k as f64 * 12.0).abs() + dy * 2.0);
            if best.is_some_and(|q| cost >= q.0) || b[0] < self.g.ml + 4.0 || b[2] > self.r() - 4.0 || b[1] < self.g.mt + 60.0 || b[3] > self.g.pb_price() || !self.free(b, 4.0) { continue; }
            if (self.s0..self.s0 + self.n).any(|i| { let (q, x) = (&self.c[i], self.x(i)); b[0] < x + self.g.slot / 2.0 && b[2] > x - self.g.slot / 2.0 && b[1] < self.y(q.low) + 34.0 && b[3] > self.y(q.high) - 16.0 }) { continue; }
            best = Some((cost, cx, cy));
        } } }
        let Some((_, cx, cy)) = best else { return }; // 빈 자리 없음 = 세모만
        let b = at(cx, cy);
        if (cx - bx).abs() > w / 2.0 || (cy - y).abs() > 30.0 { self.line(vec![[bx, y], [bx.clamp(b[0], b[2]), cy]], c, 0.55, 1.0, None); }
        self.used.push(b);
        self.rect([b[0], b[1], w, 20.0], c, 1.0, 5.0);
        self.text(cx, cy + 4.3, s, 12.0, 700, Col::OnFill, Anchor::Middle, false);
    }
}

/// 장면에 얹는다: 층 바탕 = 캔들 뒤 · 세모·라벨 = 맨 위. full = 이 tf 봉 전체 · k = 5분 묶음 수
pub fn add(sc: &mut Scene, full: &[Candle], k: i64, m: &dyn Fn(&str, f64, u16) -> f64) {
    let Some(s0) = sc.candles.first().and_then(|a| full.iter().position(|c| c.time == a.time)) else { return };
    let n = sc.candles.len().min(full.len() - s0);
    let closed = full.len() - full.last().is_some_and(|c| c.partial == Some(true)) as usize;
    let mins = k as usize * 5;
    let fl = floors(&full[..closed]);
    let st = steps(full, &fl);
    let mk = || D { g: &sc.g, c: full, s0, n, m, v: vec![], used: vec![] };
    let (mut bg, mut top) = (mk(), mk());
    let (mut fake, end) = (false, s0 + n);
    for (j, f) in fl.iter().enumerate() {
        if f.mark { fake = st.iter().any(|q| q.i == f.i0 && q.fake(mins)); } // 좁힌 조각은 앞 층의 진짜·가짜를 잇는다
        let i1 = if j + 1 == fl.len() { full.len() } else { f.i1 };
        if i1 <= s0 || f.i0 >= end { continue; }
        let (x0, x1) = (bg.x(f.i0).max(bg.g.ml), if i1 == full.len() { bg.r() } else { bg.x(i1).min(bg.r()) });
        let seen = &full[f.i0.max(s0)..i1.max(f.i0.max(s0) + 1).min(end)]; // 아직 모르는 바닥·천장 = 봉이 지나간 데까지만 칠한다
        let yl = f.lo.map_or_else(|| bg.y(seen.iter().map(|c| c.low).fold(f64::INFINITY, f64::min)) + 6.0, |p| bg.y(p));
        let yh = f.hi.map_or_else(|| bg.y(seen.iter().map(|c| c.high).fold(f64::NEG_INFINITY, f64::max)) - 6.0, |p| bg.y(p));
        let col = match f.dir { -1 => Col::Bad, 1 => Col::Good, _ => Col::Muted };
        bg.rect([x0, yh, x1 - x0, yl - yh], col, if fake { 0.05 } else { 0.13 }, 0.0);
        let dash = fake.then_some(4.0);
        if f.lo.is_some() { bg.line(vec![[x0, yl], [x1, yl]], Col::Good, 0.9, 2.0, dash); }
        if f.hi.is_some() { bg.line(vec![[x0, yh], [x1, yh]], Col::Bad, 0.9, 2.0, dash); }
    }
    // 라벨 = 가장 최근 층 + 많이 간 층부터 여덟까지(빈 자리가 있을 때) · 나머지는 세모만
    let mut vis: Vec<&Step> = st.iter().filter(|q| top.vis(q.i)).collect();
    let (dn, up) = (vis.iter().filter(|q| q.dir < 0).count(), vis.iter().filter(|q| q.dir > 0).count());
    let newest = vis.last().map(|q| q.i);
    vis.sort_by(|a, b| (newest == Some(b.i)).cmp(&(newest == Some(a.i))).then(b.gone().total_cmp(&a.gone())));
    for (j, q) in vis.iter().enumerate() {
        top.tri(top.x(q.i), top.y(q.p), q.dir < 0, q.col());
        if j < 8 { top.pill(top.x(q.i), top.y(q.p), &q.name(sc.dp), q.col(), q.dir < 0); }
    }
    top.text(top.r() - 12.0, top.g.pb_price() - 44.0, &format!("이 화면: 아래로 {dn}층 · 위로 {up}층"), 13.0, 700, Col::Ink, Anchor::End, true);
    let (bg, top) = (bg.v, top.v);
    sc.insert_before("fg", "brk_bg", bg);
    sc.add("brk", top);
}

#[cfg(test)]
mod t {
    use super::*;
    fn bars(px: &[f64]) -> Vec<Candle> { px.iter().enumerate().map(|(i, &p)| Candle { time: i as i64 * 300, open: p, high: p + 0.2, low: p - 0.2, close: p, ..Default::default() }).collect() }
    const PX: [f64; 18] = [108.0, 106.0, 104.0, 102.0, 100.2, 102.0, 104.0, 106.0, 104.0, 102.0, 100.2, 103.0, 105.0, 102.0, 98.0, 97.0, 101.0, 103.0];
    #[test]
    fn floor_broken_then_back() { // 바닥 100(봉 4 · 봉 7 에 확정) → 봉 14 종가로 깨짐 → 봉 16 되돌아옴
        let c = bars(&PX);
        assert_eq!(pivots(&c)[0], (7, 100.0));
        let st = steps(&c, &floors(&c));
        assert_eq!(st.iter().map(|q| (q.i, q.dir, q.p)).collect::<Vec<_>>(), [(14, -1, 100.0), (16, 1, 100.0)]);
        assert!(st[0].fake(5) && !st[0].fake(30) && st[1].next.is_none());
        assert_eq!((st[0].far * 10.0).round(), 968.0);
    }
    #[test]
    fn past_floors_do_not_change_with_later_bars() { // 봉이 더 와도 이미 바뀐 층은 그대로(미래를 안 본다)
        let px: Vec<f64> = (0..400).map(|i| { let t = i as f64; 100.0 + (t * 0.21).sin() * 3.0 + (t * 0.043).sin() * 6.0 }).collect();
        let c = bars(&px);
        let all: Vec<_> = floors(&c).iter().filter(|f| f.mark).map(|f| (f.i0, f.dir, f.lo, f.hi)).collect();
        assert!(all.len() > 5);
        for cut in (20..400).step_by(7) {
            let part: Vec<_> = floors(&c[..cut]).iter().filter(|f| f.mark).map(|f| (f.i0, f.dir, f.lo, f.hi)).collect();
            assert_eq!(part, all.iter().copied().filter(|f| f.0 < cut).collect::<Vec<_>>());
        }
    }
}
