//! 측정 박스(app.js 7677-7695 measPt·measIdx · 8175-8205 renderMeasure · 8257-8303 Shift 끌기 · styles.css 2695-2705 .lt-meas).
//! Shift+끌기 = 박스 · 봉 시각·가격에 고정(이동·줌·실시간에도 따라간다) · 포지션이 있으면 그 구간의 내 손익도 한 알약.
//! 지우기 = Esc · 끌지 않은 Shift+클릭 · 옆 알약의 ×. 12-03 펜 메모 «파이썬 때 있던 Shift+클릭 박스가 사라졌다 -- rust 로 되돌려줘».
use crate::fp::{Anchor, Clip, Col, Geo, Prim};

pub struct Meas { pub asset: String, pub t0: i64, pub p0: f64, pub t1: i64, pub p1: f64 }
struct Drag { q: (i64, f64), x: f64, y: f64, moved: bool }
/// 지난 그림의 자리(입력은 그림보다 먼저 온다 -- measPt 의 chartGeo 와 같다)
struct Last { ml: f64, slot: f64, x0b: f64, mt: f64, ch: f64, ymax: f64, span: f64, times: Vec<i64> }

#[derive(Default)]
pub struct St { pub m: Option<Meas>, drag: Option<Drag>, last: Option<Last>, x_hit: Option<[f64; 4]> }

/// 봉 시각 → 봉 번호(소수) -- 화면 밖 시각은 봉 간격으로 연장(measIdx)
pub fn idx(ts: &[i64], t: i64) -> f64 {
    let n = ts.len();
    let step = if n > 1 { (ts[n - 1] - ts[n - 2]).max(1) as f64 } else { 300.0 };
    if t <= ts[0] { return (t - ts[0]) as f64 / step; }
    if t >= ts[n - 1] { return (n - 1) as f64 + (t - ts[n - 1]) as f64 / step; }
    let lo = ts.partition_point(|&x| x <= t) - 1;
    lo as f64 + (t - ts[lo]) as f64 / (ts[lo + 1] - ts[lo]) as f64
}

/// toLocaleString(en-US, maximumSignificantDigits 4) -- 5.727 · 12.35 · 1,234
fn sig4(q: f64) -> String {
    let d = (3 - q.abs().log10().floor() as i64).clamp(0, 8) as usize;
    let s = crate::ord::loc(q, d);
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').into() } else { s }
}
/// 25분 · 1시간 30분 · 2일 3시간(measDur)
pub fn dur(s: i64) -> String {
    let m = (s as f64 / 60.0).round() as i64;
    let (d, h, mi) = (m / 1440, (m % 1440) / 60, m % 60);
    if d > 0 { format!("{d}일{}", if h > 0 { format!(" {h}시간") } else { String::new() }) } else if h > 0 { format!("{h}시간{}", if mi > 0 { format!(" {mi}분") } else { String::new() }) } else { format!("{mi}분") }
}

impl St {
    fn pt(&self, x: f64, y: f64) -> Option<(i64, f64)> {
        let l = self.last.as_ref().filter(|l| !l.times.is_empty() && l.ch > 0.0)?;
        let i = ((x - l.ml) / l.slot - 0.5 - l.x0b).round().clamp(0.0, (l.times.len() - 1) as f64) as usize;
        Some((l.times[i], l.ymax - (y - l.mt) * l.span / l.ch))
    }
    /// 누르기(svg 좌표) -- Shift 면 박스를 시작하고 true(차트 이동은 시작하지 않는다) · × 위면 지우고 true
    pub fn press(&mut self, x: f64, y: f64, shift: bool, in_plot: bool) -> bool {
        if let Some(r) = self.x_hit.filter(|r| x >= r[0] && x < r[0] + r[2] && y >= r[1] && y < r[1] + r[3]) { let _ = r; self.m = None; return true; }
        if !shift { return false; }
        if in_plot { if let Some(q) = self.pt(x, y) { self.drag = Some(Drag { q, x, y, moved: false }); } }
        true
    }
    /// 움직임 -- 끄는 중이면 true(차트 이동 안 함)
    pub fn moved(&mut self, x: f64, y: f64, down: bool, asset: &str) -> bool {
        let Some(d) = self.drag.as_ref() else { return false };
        if !down { self.drag = None; return true; }
        let (q0, far) = (d.q, d.moved || (x - d.x).hypot(y - d.y) >= 5.0);
        if let (true, Some(q)) = (far, self.pt(x, y)) {
            self.drag.as_mut().unwrap().moved = true;
            self.m = Some(Meas { asset: asset.into(), t0: q0.0, p0: q0.1, t1: q.0, p1: q.1 });
        }
        true
    }
    /// 뗌 -- 끌지 않은 Shift+클릭 = 지우기
    pub fn release(&mut self) -> bool {
        let Some(d) = self.drag.take() else { return false };
        if !d.moved { self.m = None; }
        true
    }
    pub fn clear(&mut self) { self.m = None; self.drag = None; }

    /// 그림(renderMeasure) -- g = 이번 장 기하 · times = 보이는 봉 시각 · pos = (수량, 숏이면 −1) · mono = 글자 폭(11.5px 700)
    pub fn prims(&mut self, g: &Geo, times: Vec<i64>, asset: &str, pos: Option<(f64, f64)>, unit: &str, mono: &dyn Fn(&str) -> f64) -> Vec<Prim> {
        self.last = Some(Last { ml: g.ml, slot: g.slot, x0b: g.x0b, mt: g.mt, ch: g.ch, ymax: g.y_max, span: g.y_span, times });
        self.x_hit = None;
        if self.m.as_ref().is_some_and(|m| m.asset != asset) { self.m = None; } // 다른 코인 가격의 박스를 그대로 두지 않는다
        let (Some(m), Some(l)) = (self.m.as_ref(), self.last.as_ref()) else { return vec![] };
        if l.times.is_empty() || !(g.y_span > 0.0) { return vec![]; }
        let xc = |i: f64| g.ml + (i + g.x0b + 0.5) * g.slot;
        let (i0, i1) = (idx(&l.times, m.t0), idx(&l.times, m.t1));
        let (lft, rgt, top, bot) = (g.ml, g.ml + g.cw, g.mt, g.pb_price());
        let (xl, xr, yt, yb) = (xc(i0).min(xc(i1)), xc(i0).max(xc(i1)), g.y_at(m.p0.max(m.p1)), g.y_at(m.p0.min(m.p1)));
        if xr < lft || xl > rgt || yb < top || yt > bot { return vec![]; } // 보이는 창 밖(값은 들고 있다 -- 돌아오면 다시 보인다)
        let (x0, x1, y0, y1) = (lft.max(xl), rgt.min(xr), top.max(yt), bot.min(yb));
        let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
        let up = m.p1 >= m.p0;
        let t = if up { Col::Good } else { Col::Bad };
        let (dp, sg) = (m.p1 - m.p0, |v: f64| if v >= 0.0 { "+" } else { "−" });
        let pct = dp / m.p0 * 100.0;
        let dig = if dp.abs() >= 1.0 { 2 } else { 4 };
        let money = |v: f64| format!("{}${}", sg(v), crate::ord::loc(v.abs(), dig));
        let mut pills = vec![(t, format!("{}{}% · {}", sg(pct), crate::data::to_fixed(pct.abs(), 2), money(dp)))];
        if let Some((qty, s)) = pos.filter(|p| p.0 > 0.0) {
            let pnl = dp * qty * s;
            pills.push((if pnl >= 0.0 { Col::Good } else { Col::Bad }, format!("내 {} {} {} · {}", if s > 0.0 { "롱" } else { "숏" }, sig4(qty), unit.to_uppercase(), money(pnl))));
        }
        let pw = |s: &str| mono(s) + 18.0;
        let side = format!("{}봉 · {}", (i1 - i0).abs().round(), dur((m.t1 - m.t0).abs()));
        let (mut y, mut dir) = (if up { yt - 14.0 } else { yb + 14.0 }, if up { -1.0 } else { 1.0 }); // 알약은 박스 바깥 위(상승)·아래(하락) -- 모자라면 안쪽
        if y < top + 12.0 || y > bot - 12.0 { y = if up { y0 + 14.0 } else { y1 - 14.0 }; dir = -dir; }
        let mut v = vec![
            Prim::Rect { x: x0, y: y0, w: x1 - x0, h: y1 - y0, c: t, a: 0.13, rx: 2.0, clip: Clip::No },
            Prim::StrokeRect { x: x0, y: y0, w: x1 - x0, h: y1 - y0, c: t, a: 1.0, lw: 1.0, clip: Clip::No },
            Prim::Rect { x: cx - 0.5, y: y0, w: 1.0, h: y1 - y0, c: t, a: 0.85, rx: 0.0, clip: Clip::No },
            Prim::Rect { x: x0, y: cy - 0.5, w: x1 - x0, h: 1.0, c: t, a: 0.85, rx: 0.0, clip: Clip::No },
        ];
        let pill = |v: &mut Vec<Prim>, x: f64, y: f64, w: f64, bg: Col, s: &str, sub: bool| { // .ms-pill 22px 높이 · 둥근 끝 · 11.5px 700 mono
            if sub { v.push(Prim::Rect { x: x - 1.0, y: y - 12.0, w: w + 2.0, h: 24.0, c: t, a: 0.55, rx: 12.0, clip: Clip::No }); } // 테 = 둥근 바깥 칠 + 안쪽 바탕
            v.push(Prim::Rect { x, y: y - 11.0, w, h: 22.0, c: if sub { Col::ChartBg } else { bg }, a: 1.0, rx: 11.0, clip: Clip::No });
            v.push(Prim::Mono { x: x + 9.0, y: y + 4.0, s: s.into(), size: 11.5, wt: 700, c: if sub { Col::Text } else { Col::OnFill }, a: 1.0, anchor: Anchor::Start, halo: false, clip: Clip::No });
        };
        for (k, (c, s)) in pills.iter().enumerate() {
            let w = pw(s);
            let px = (lft + w / 2.0).max((rgt - w / 2.0).min(cx)) - w / 2.0;
            let py = (top + 12.0).max((bot - 12.0).min(y + dir * 24.0 * k as f64));
            pill(&mut v, px, py, w, *c, s, false);
        }
        let hw = pw(&side) + 22.0; // 옆 알약 = 봉·시간 + ×
        let hx = if x1 + 6.0 + hw > rgt { x1 - 4.0 - hw } else { x1 + 4.0 };
        pill(&mut v, hx, cy, hw, t, &side, true);
        let xx = hx + hw - 16.0;
        v.push(Prim::Mono { x: xx, y: cy + 4.5, s: "×".into(), size: 13.0, wt: 700, c: Col::Muted, a: 1.0, anchor: Anchor::Middle, halo: false, clip: Clip::No });
        self.x_hit = Some([xx - 11.0, cy - 11.0, 22.0, 22.0]);
        v
    }
}

#[cfg(test)]
mod t {
    use super::*;
    #[test]
    fn idx_dur_and_clicks() {
        let ts = [0, 300, 600, 900];
        assert_eq!(idx(&ts, 450), 1.5);
        assert_eq!(idx(&ts, -300), -1.0);
        assert_eq!(idx(&ts, 1500), 5.0);
        assert_eq!(dur(25 * 60), "25분");
        assert_eq!(dur(90 * 60), "1시간 30분");
        assert_eq!(dur(51 * 3600), "2일 3시간");
        assert_eq!((sig4(5.727), sig4(12.345), sig4(1234.5), sig4(0.5)), ("5.727".into(), "12.35".into(), "1,235".into(), "0.5".into()));
        let mut s = St { last: Some(Last { ml: 0.0, slot: 10.0, x0b: 0.0, mt: 0.0, ch: 100.0, ymax: 200.0, span: 100.0, times: ts.to_vec() }), ..Default::default() };
        assert!(!s.press(5.0, 50.0, false, true)); // Shift 없으면 차트 몫
        assert!(s.press(5.0, 50.0, true, true));
        assert!(s.moved(7.0, 52.0, true, "eth") && s.m.is_none()); // 5px 안 = 아직 박스 아님
        assert!(s.moved(35.0, 20.0, true, "eth"));
        let m = s.m.as_ref().unwrap();
        assert_eq!((m.t0, m.t1, m.p0, m.p1), (0, 900, 150.0, 180.0));
        assert!(s.release() && s.m.is_some());
        assert!(s.press(5.0, 50.0, true, true) && s.release() && s.m.is_none()); // 끌지 않은 Shift+클릭 = 지우기
    }
}
