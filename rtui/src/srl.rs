//! ⑤ 예측 줄 칸 그리기(fcRowHtml 안 cell · dirs.rs·fc.rs 가 쓴다). 12-05 «레벨 5분» 칸(srLeanCell·/api/sr-lean) 뺌 -- 실시간 화면 적중 72/164 = 44%(사용자 «제거»). 이름 srl 은 그 흔적.
//! 자리 = styles.css(이 작업 시점) 2832 · 2842~2857 · 2869~2873 · 3232~3235: 칸 = [이름 56][2][게이지 1fr][2][적중 기록 1fr] · 안쪽 여백 6/4 ·
//!   (11-29 고침: 넓은 화면 #mcBody.mc-cmp .fc-c gap 2 · .fc-t > .d4g 가로 여백 0 -- 전엔 12·4 로 잡아 게이지·막대가 4~10px 어긋났다 · 헤드리스 크로미움 실측 = 시험 layout)
//!   게이지 = 판정 글자 자리 20 + 막대 4 + 아래 6(좌우 6 안) · 판정 글자 15px 700 이 점 위(bottom 10 · 점 따라 x% 만큼 왼쪽으로) · 게이지 없으면 가운데 ·
//!   오른쪽 = 적중 막대(높이 18 · 아래 8 점선 · 막대 폭 2~8 · 사이 2 · 오른쪽 붙임) + [적중률 800][ 분모 500] 11px.
//! 안 옮긴 것: 칸 툴팁(title -- 설명·남은 초·48시간 건수) · 넓은 화면 아닌 판(지지·저항 게이지 행 srRowsHtml -- 휴대폰·세로).
//! ponytail: 굵기 500 = 400 글꼴 · 게이지 양끝 띠의 한쪽만 둥근 모서리 = 네 모서리 둥근(2px) · 점선 3/3 -- 글꼴·모서리별 반지름을 더하면 된다.
use crate::fp::{Anchor, Clip, Col, Prim};
use serde_json::Value;

/// 오른쪽 칸(.fz-r): None = 칸 없음 · Note = 글만(.pr-n) · Rec = 막대(맞음 Some(true) 초록·Some(false) 빨강·None 회색, 높이 px) + 적중률(글·색·분모) 또는 None = «쌓는 중»
pub enum Right { None, Note(String), Rec { bars: Vec<(Option<bool>, f64)>, pct: Option<(String, Option<Col>, String)> } }
/// ⑤ 예측 줄 한 칸(fcRowHtml 안 cell) -- hz = 이름 · c = 칸 색(--fc) · gauge = 점 자리 %(None = 게이지 없음 · 글자 가운데) · zone = 양끝 띠 [왼 띠 폭 %, 오른 띠 시작 %] · ago = 빈 점 자리 %
/// risk = 띠 색이 위험 레이더(.z.rq 회색 34% · .z.rl 주황 45%) -- 아니면 .z.dn 빨강 · .z.up 초록 45%
pub struct Cell { pub hz: String, pub c: Col, pub main: String, pub gauge: Option<f64>, pub zone: [f64; 2], pub risk: bool, pub ago: Option<f64>, pub right: Right }

/// JS 숫자 → 글자(정수면 소수점 없이)
pub(crate) fn js(v: &Value) -> String { match v.as_f64() { Some(x) if x.fract() == 0.0 && x.abs() < 1e15 => format!("{}", x as i64), Some(x) => format!("{x}"), None => "undefined".into() } }

/// 칸 높이 -- 게이지 있으면 30(20 + 4 + 6) · 없으면 적중 막대 줄 18 · 막대 없으면(글만 · 칸 없음) 판정 글자 15 · + 위아래 6
/// (11-29 고침: 글만(«쌓는 중») 줄도 30 으로 잡았다 -- 원본은 27 · fc::t::js_parity 실측)
pub fn height(c: &Cell) -> f64 { if c.gauge.is_some() { 42.0 } else if matches!(c.right, Right::Rec { .. }) { 30.0 } else { 27.0 } }

pub(crate) use crate::data::truthy;

/// 한 장(w = 칸 폭) -- 자리 = 넓은 화면 오른쪽 칸(#mcBody.mc-cmp) 안 칸을 헤드리스 크로미움에서 잰 값(styles.css 2832 gap 2 · 2848 .fc-t > .d4g 가로 여백 0):
///   [4][이름 56][2][게이지 칸 cw][2][적중 칸 cw][4] · 게이지 = 칸 안쪽 여백 6 안 · 점 8 · 빈 점 7(테 1px -- 1.5px 가 1 로 그려진다)
pub fn scene(c: &Cell, w: f64, measure: &dyn Fn(&str, f64, u16) -> f64) -> Vec<Prim> {
    let t = |x, y, s: String, size, wt, c, anchor| Prim::Text { x, y, s, size, wt, c, a: 1.0, anchor, halo: false, clip: Clip::No };
    let rect = |x, y, w, h, c, a, rx| Prim::Rect { x, y, w, h, c, a, rx, clip: Clip::No };
    let cy = height(c) / 2.0;
    let base = |size: f64| cy + size * 0.36; // 가운데 줄 글자 바닥선(mc.rs 와 같은 근사)
    let g = crate::fc::gap(); // .fc-c 칸 사이(넓은 화면 mc-cmp 2 · 1단 12)
    let cw = (w - 8.0 - 56.0 - 2.0 * g) / 2.0;
    let (x2, x3) = (4.0 + 56.0 + g, 4.0 + 56.0 + g + cw + g);
    let mut v = vec![t(4.0, base(11.0), c.hz.clone(), 11.0, 700, Col::Muted, Anchor::Start)];
    match c.gauge {
        Some(x) => {
            let (bx, bw, [z0, z1]) = (x2 + 6.0, cw - 12.0, c.zone.map(|z| z / 100.0));
            let ((cl, al), (cr, ar)) = if c.risk { ((Col::Muted, 0.34), (Col::Amber, 0.45)) } else { ((Col::Bad, 0.45), (Col::Good, 0.45)) };
            v.extend([rect(bx, 26.0, bw, 4.0, Col::Muted, 0.18, 2.0), rect(bx, 26.0, bw * z0, 4.0, cl, al, 2.0), rect(bx + bw * z1, 26.0, bw * (1.0 - z1), 4.0, cr, ar, 2.0)]);
            if let Some(a) = c.ago { // ponytail: 빈 점 = 꺾은선 24조각 -- 테 그리기가 생기면 그것으로
                let (ax, r) = (bx + bw * a / 100.0, 3.0);
                v.push(Prim::Line { pts: (0..=24).map(|i| { let q = i as f64 * std::f64::consts::TAU / 24.0; [ax + r * q.cos(), 28.0 + r * q.sin()] }).collect(), c: Col::Muted, a: 1.0, lw: 1.0, dash: None, clip: Clip::No });
            }
            v.push(Prim::Circle { x: bx + bw * x / 100.0, y: 28.0, r: 4.0, c: Col::Text, a: 1.0, clip: Clip::No });
            let lw = measure(&c.main, 15.0, 700);
            v.push(t(bx + (bw - lw) * x / 100.0, 5.0 + 7.5 + 15.0 * 0.36, c.main.clone(), 15.0, 700, c.c, Anchor::Start)); // 상자 5~20
        }
        None => v.push(t(x2 + cw / 2.0, base(15.0), c.main.clone(), 15.0, 700, c.c, Anchor::Middle)),
    }
    match &c.right {
        Right::None => {}
        Right::Note(s) => v.push(t(x3, base(11.0), s.clone(), 11.0, 400, Col::Muted, Anchor::Start)),
        Right::Rec { bars, pct } => {
            let (p1, p2) = match pct { Some((p, _, f)) => (crate::fp::tnum(&format!("{p}%")), crate::fp::tnum(&format!(" {f}"))), None => (String::new(), "쌓는 중".into()) };
            let (w1, w2) = (if p1.is_empty() { 0.0 } else { measure(&p1, 11.0, 800) }, measure(&p2, 11.0, 400));
            let s = (cw - 8.0 - w1 - w2).max(0.0);
            let n = bars.len() as f64;
            let bw = ((s - 2.0 * (n - 1.0)) / n).clamp(2.0, 8.0);
            v.push(Prim::Dashed { pts: vec![[x3, cy + 0.5], [x3 + s, cy + 0.5]], c: Col::Line, a: 1.0, lw: 1.0, on: 3.0, off: 3.0, clip: Clip::No });
            for (i, &(u, h)) in bars.iter().enumerate() {
                let r = x3 + s - (n - 1.0 - i as f64) * (bw + 2.0); // 오른쪽 끝 · 넘치면 왼쪽이 잘린다(overflow hidden)
                let l = (r - bw).max(x3);
                let (c, a) = match u { Some(true) => (Col::Good, 0.7), Some(false) => (Col::Bad, 0.7), None => (Col::Muted, 0.45) };
                if r > l && h > 0.0 { v.push(rect(l, cy + 9.0 - h, r - l, h, c, a, 1.0)); }
            }
            if let Some((_, pc, _)) = pct { v.push(t(x3 + s + 8.0, base(11.0), p1, 11.0, 800, pc.unwrap_or(Col::Text), Anchor::Start)); }
            v.push(t(x3 + s + 8.0 + w1, base(11.0), p2, 11.0, 400, Col::Muted, Anchor::Start));
        }
    }
    v
}

#[cfg(test)]
mod t {
    use super::*;

    /// 자리 = 지금 화면 styles.css 를 헤드리스 크로미움에 띄워 잰 값(폭 404 · #mcBody.mc-cmp 안 · 게이지 85.5% · 빈 점 40% · 막대 2개 · «▲ 상승» 34.77px · «56%»+« 9/16» 54.55px):
    /// .d4g x 68 폭 156 · 점 가운데 201.38 · 빈 점 가운데 130.39 · .gl x 171.65 · .pr-sp i x 319.45(폭 8 높이 16 y 14) · .pr-n x 345.45 · 둘째 줄(게이지·오른쪽 없음) y 42 높이 28 · 글 가운데 x 68 + 156/2
    #[test]
    fn layout() {
        let m = |_: &str, z: f64, wt: u16| if z == 15.0 { 34.77 } else if wt == 800 { 30.0 } else { 24.55 };
        let c = Cell { hz: "15분 예측".into(), c: Col::Good, main: "▲ 상승".into(), gauge: Some(85.5), zone: [20.0, 80.0], risk: false, ago: Some(40.0),
                       right: Right::Rec { bars: vec![(Some(true), 16.0), (Some(false), 6.0)], pct: Some(("56".into(), Some(Col::Good), "9/16".into())) } };
        let v = scene(&c, 404.0, &m);
        let near = |a: f64, b: f64| (a - b).abs() < 0.02; // 크로미움 배치 단위 1/64px
        assert!(v.iter().any(|p| matches!(p, Prim::Rect { x, w, y: 26.0, c: Col::Muted, .. } if near(*x, 68.0) && near(*w, 156.0))));
        assert!(v.iter().any(|p| matches!(p, Prim::Rect { x, w, c: Col::Bad, a, .. } if *a == 0.45 && near(*x, 68.0) && near(*w, 31.2))));
        assert!(v.iter().any(|p| matches!(p, Prim::Circle { x, y: 28.0, .. } if near(*x, 201.38))));
        let ring: Vec<_> = v.iter().filter_map(|p| if let Prim::Line { pts, .. } = p { Some(pts) } else { None }).collect();
        assert!(ring.len() == 1 && near(ring[0].iter().map(|q| q[0]).fold(f64::MIN, f64::max) - 3.0, 130.39));
        assert!(v.iter().any(|p| matches!(p, Prim::Text { x, s, c: Col::Good, .. } if s == "▲ 상승" && near(*x, 171.65))));
        assert!(v.iter().any(|p| matches!(p, Prim::Rect { x, w, y, h, c: Col::Good, a, .. } if *a == 0.7 && near(*x, 319.45) && *w == 8.0 && *y == 14.0 && *h == 16.0)));
        assert!(v.iter().any(|p| matches!(p, Prim::Text { x, wt: 800, .. } if near(*x, 345.45))));
        let g = Cell { hz: "1시간 예측".into(), c: Col::Muted, main: "-".into(), gauge: None, zone: [20.0, 80.0], risk: false, ago: None, right: Right::None };
        assert!(matches!(&scene(&g, 404.0, &m)[1], Prim::Text { anchor: Anchor::Middle, x, .. } if near(*x, 68.0 + 78.0)));
        // 넘치면 왼쪽이 잘린다
        let c = Cell { hz: "레벨 5분".into(), c: Col::Good, main: "x".into(), gauge: None, zone: [10.0, 90.0], risk: false, ago: None, right: Right::Rec { bars: vec![(Some(true), 16.0); 40], pct: None } };
        let bars: Vec<(f64, f64)> = scene(&c, 404.0, &m).iter().filter_map(|p| if let Prim::Rect { x, w, c: Col::Good, .. } = p { Some((*x, *w)) } else { None }).collect();
        assert!(bars.iter().all(|b| b.0 >= 232.0 - 1e-9) && bars.len() < 40 && bars[0].0 < 232.0 + 4.0, "{bars:?}");
    }
}
