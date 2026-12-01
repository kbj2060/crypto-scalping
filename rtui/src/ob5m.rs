//! 5분 호가 요약 덧그림(app.js renderCandleSvg «5분 호가 요약 덧그림(2026-10-26)» 조각 · ob5mByTf · refreshOb5m) -- 풋프린트 캔들 위아래 호가벽 점선 · ▲▼ 돌파 · ◆ 가짜벽 의심.
//! 자료 = 같은 주소·주기: /api/ob5m?asset= 코인마다 5초(실패도 · 코인을 바꾸면 곧바로) · 숨으면 안 묻는다 · 받는 사이 코인이 바뀌면 버림 · 1m 봉엔 안 그린다.
//! 벽 = 쪽별 ±50bp 깊이 5%+ 한 칸 중 그 봉에서 가장 오래 선 것(서버가 같은 가격 연속 봉을 한 구간으로) -- 초록 = 매수(bid) · 빨강 = 매도(ask) · 두께 2.5 · 점선 2 3 · .9.
//! ponytail: flowOn 은 안 본다(rtui 코인 여덟 = FLOW_ASSETS 전부) · 기울기(tilt)는 원본도 안 그린다(ob5mByTf 가 세기만) -- 안 옮김.
use crate::data::Candle;
use crate::feed::{Kind, Req};
use crate::fp::{Clip, Col, Geo, Prim};
use serde_json::Value;
use std::cell::RefCell;
use std::collections::HashMap;

/// styles.css --ob-bid · --ob-ask · --ob-fake(다크 -- 라이트는 draw.rs light_rgba)
pub const BID: Col = Col::Rgb(0x0e, 0x9f, 0x4f);
pub const ASK: Col = Col::Rgb(0xd9, 0x2d, 0x20);
pub const FAKE: Col = Col::Rgb(0xe0, 0x8a, 0x00);

/// 벽 구간(초) · 표식(봉 시각 초 · 매도 쪽 · 돌파(eat) · 임시)
#[derive(Default)]
pub struct Ob { pub walls: Vec<(bool, f64, f64, f64)>, pub marks: Vec<(f64, bool, bool, bool)> }
pub fn parse(j: &Value) -> Ob {
    let f = |v: &Value| v.as_f64().unwrap_or(f64::NAN);
    let walls = j["walls"].as_array().into_iter().flatten().map(|w| (w["side"] == "bid", f(&w["px"]), f(&w["t_start"]), f(&w["t_end"]))).collect();
    let marks = j["marks"].as_array().into_iter().flatten().map(|m| (f(&m["bar_t"]) / 1000.0, m["side"] == "ask", m["kind"] == "eat", m["live"].as_bool().unwrap_or(false))).collect();
    Ob { walls, marks }
}

/// 보이는 봉(cs) 위 그리기 -- ext(봉 시각) = 그 봉 풋프린트 칸 [맨 위, 맨 아래] 가격 · liq_top(봉 번호) = 청산 원 윗끝 y · boxes = 체결 박스(칸이 있고 박스 폭)
pub fn draw(g: &Geo, cs: &[Candle], tf_k: i64, ob: &Ob, ext: &dyn Fn(i64) -> (f64, f64), liq_top: &dyn Fn(usize) -> Option<f64>, boxes: bool) -> Vec<Prim> {
    let mut v = vec![];
    if cs.is_empty() { return v; }
    let tf = |t: f64| if tf_k > 1 { t - t.rem_euclid(300.0 * tf_k as f64) } else { t };
    let idx: HashMap<i64, usize> = cs.iter().enumerate().map(|(i, c)| (c.time, i)).collect();
    let at = |t: f64| (t.fract() == 0.0).then(|| idx.get(&(t as i64)).copied()).flatten();
    let (t0, tn, n) = (cs[0].time as f64, cs[cs.len() - 1].time as f64, cs.len());
    for &(bid, px, ts, te) in &ob.walls {
        let (ts, te) = (ts / 1000.0, te / 1000.0 - 300.0);
        if te < t0 || ts > tn { continue; }
        let (Some(i0), Some(i1)) = (if ts <= t0 { Some(0) } else { at(tf(ts)) }, if te >= tn { Some(n - 1) } else { at(tf(te)) }) else { continue };
        let y = g.y_at(px);
        v.push(Prim::Dashed { pts: vec![[g.x_at(i0) + 1.0, y], [g.x_at(i1) + g.bw - 1.0, y]], c: if bid { BID } else { ASK }, a: 0.9, lw: 2.5, on: 2.0, off: 3.0, clip: Clip::Plot });
    }
    // ob5mByTf: tf 봉마다 [up dn fu fd] 확정 · 임시 센 수
    let mut agg: HashMap<i64, [[u32; 4]; 2]> = HashMap::new();
    for &(bt, ask, eat, live) in &ob.marks {
        let k = if eat { if ask { 0 } else { 1 } } else if ask { 2 } else { 3 };
        agg.entry(tf(bt) as i64).or_default()[live as usize][k] += 1;
    }
    let s = if g.slot < 8.0 { 4.0 } else { 5.0 };
    let tri = |x: f64, y: f64, d: f64| vec![[x - s, y], [x + s, y], [x, y + d * s * 1.6]];
    let dia = |x: f64, y: f64| vec![[x, y - s], [x + s, y], [x, y + s], [x - s, y]];
    for (i, c) in cs.iter().enumerate() {
        let Some(a) = agg.get(&c.time) else { continue };
        let on = |k: usize| a[0][k] + a[1][k] > 0;
        if !(0..4).any(on) { continue; }
        let al = |k: usize| if a[0][k] > 0 { 1.0 } else { 0.45 }; // 임시 판정만 = 흐리게
        let (eh, el) = ext(c.time);
        let x = g.x_at(i) + g.bw / 2.0;
        let yt = (g.y_at(c.high.max(eh)) - if boxes { 12.0 } else { 4.0 }).min(liq_top(i).unwrap_or(f64::INFINITY) - 3.0);
        let yb = g.y_at(c.low.min(el)) + if boxes { 30.0 } else { 4.0 };
        let mut fill = |pts, c, a| v.push(Prim::Fill { pts, c, a, clip: Clip::Plot });
        if on(0) { fill(tri(x, yt, -1.0), BID, al(0)); }
        if on(1) { fill(tri(x, yb, 1.0), ASK, al(1)); }
        if on(2) { fill(dia(x, yt - if on(0) { s * 1.6 + 2.0 } else { 0.0 } - s), FAKE, al(2)); }
        if on(3) { fill(dia(x, yb + if on(1) { s * 1.6 + 2.0 } else { 0.0 } + s), FAKE, al(3)); }
    }
    v
}

/// 봉의 풋프린트 칸 [맨 위, 맨 아래] 가격(Number(l[0]) -- NaN 은 빠진다 · 칸 없으면 [−∞, ∞])
pub fn ext_of(lv: &[Vec<f64>]) -> (f64, f64) {
    lv.iter().filter_map(|l| l.first().copied().filter(|p| !p.is_nan())).fold((f64::NEG_INFINITY, f64::INFINITY), |(h, l), p| (h.max(p), l.min(p)))
}

// ── 받기(fp1m.rs 와 같은 꼴 -- 이 파일의 thread_local) ──
#[derive(Default)]
struct St { key: String, at: f64, data: Option<(String, Ob)> }
thread_local! { static ST: RefCell<St> = RefCell::new(St::default()); }
/// refreshOb5m: 코인마다 5초(실패도) · 코인이 바뀌면 곧바로 -- asset = activeSnapshotAsset
pub fn tick(now: f64, asset: &str, api: &str, out: &mut Vec<Req>) {
    ST.with(|s| {
        let mut s = s.borrow_mut();
        if s.key == asset && now - s.at < 5000.0 { return; }
        (s.key, s.at) = (asset.into(), now);
        out.push(Req::Get { kind: Kind::Ob5m, url: format!("{api}/api/ob5m?asset={asset}") });
    });
}
/// 응답 -- 받는 사이 코인이 바뀌었으면 버림 · 실패면 다른 코인 것만 지운다
pub fn on_get(body: Option<&str>, asset: &str) {
    ST.with(|s| {
        let mut s = s.borrow_mut();
        match body.and_then(|b| serde_json::from_str::<Value>(b).ok()) {
            Some(j) => if s.key == asset { s.data = Some((s.key.clone(), parse(&j))); },
            None => if s.data.as_ref().is_some_and(|d| d.0 != s.key) { s.data = None; },
        }
    });
}
/// ob5mFor: 지금 코인 것만
pub fn with<T>(asset: &str, f: impl FnOnce(&Ob) -> T) -> Option<T> { ST.with(|s| s.borrow().data.as_ref().filter(|d| d.0 == asset).map(|d| f(&d.1))) }

#[cfg(test)]
mod t {
    use super::*;
    fn fx(f: &str) -> Value { serde_json::from_str(&std::fs::read_to_string(format!("{}/compare/fixture/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap() }
    fn nm(c: Col) -> &'static str { match c { BID => "var(--ob-bid)", ASK => "var(--ob-ask)", FAKE => "var(--ob-fake)", _ => "?" } }
    /// 정답지 = 원본 조각(ob5mByTf · 덧그림 블록 · cvStroke)을 가짜 ctx 에서 돌린 그리기 명령(compare/ob5m_js.mjs) -- 차례·색·불투명·점선·꼭짓점 1e-6
    #[test]
    fn js_parity() {
        let (inp, js) = (fx("ob5m_in.json"), std::env::var("OB5M_JS").map(|p| serde_json::from_str::<Value>(&std::fs::read_to_string(p).unwrap()).unwrap()).unwrap_or_else(|_| fx("ob5m_js.json")));
        let mut n = [0; 2];
        for (k, (s, want)) in inp.as_array().unwrap().iter().zip(js.as_array().unwrap()).enumerate() {
            let f = |q: &str| s["G"][q].as_f64().unwrap();
            let (slot, ml, mt, ch, lo, hi) = (f("slot"), f("ml"), f("mt"), f("ch"), f("ymin"), f("ymax"));
            let g = Geo { w: 0.0, h: 0.0, ml, mr: 0.0, mt, mb: 0.0, cw: 0.0, ch, plot_bottom: mt + ch, quad_y: 0.0, lane_top: 0.0, y_min: lo, y_max: hi, y_span: hi - lo, slot, x0b: f("x0b"), bw: f("bw"),
                          row_size: 1.0, off: 0.0, row_px: 1.0, current: 0.0, draw_cells: false, trade_x0: 0.0, trade_w: 0.0, dt_w: 0.0, c_tpo: 0.0, c_del: 0.0, t_anc: 0.0, x_rr: 0.0 };
            let cs: Vec<Candle> = serde_json::from_value(s["candles"].clone()).unwrap();
            let fp: HashMap<i64, Vec<Vec<f64>>> = s["fpBars"].as_array().unwrap().iter().map(|b| (b["time"].as_i64().unwrap(), serde_json::from_value(b["levels"].clone()).unwrap())).collect();
            let lt: HashMap<i64, f64> = s["liqTop"].as_array().unwrap().iter().map(|e| (e[0].as_i64().unwrap(), e[1].as_f64().unwrap())).collect();
            let boxes = g.bw >= 14.0 && s["boxesOff"] != true && !fp.is_empty();
            let got = draw(&g, &cs, s["tfK"].as_i64().unwrap(), &parse(&s["ob"]), &|t| fp.get(&t).map_or((f64::NEG_INFINITY, f64::INFINITY), |l| ext_of(l)), &|i| lt.get(&cs[i].time).copied(), boxes);
            let got: Vec<Value> = got.iter().map(|p| match p {
                Prim::Dashed { pts, c, a, lw, on, off, clip: Clip::Plot } => serde_json::json!(["line", pts, nm(*c), lw, a, format!("{on} {off}")]),
                Prim::Fill { pts, c, a, clip: Clip::Plot } => serde_json::json!(["fill", pts, nm(*c), a]),
                p => panic!("{p:?}"),
            }).collect();
            let want = want.as_array().unwrap();
            assert_eq!(got.len(), want.len(), "입력 {k} 명령 수\nrtui {got:?}\n원본 {want:?}");
            for (j, (a, b)) in got.iter().zip(want).enumerate() { assert!(crate::fpd::t::near(a, b), "입력 {k} 명령 {j}\nrtui {a}\n원본 {b}"); n[(a[0] == "fill") as usize] += 1; }
        }
        assert!(n[0] > 10 && n[1] > 10, "{n:?}");
    }
    /// refreshOb5m: 코인마다 5초 · 코인 바뀌면 곧바로 · 받는 사이 바뀌면 버림 · 실패면 지금 코인 것은 둔다 · ob5mFor = 지금 코인 것만
    #[test]
    fn fetch_gate() {
        let urls = |now: f64, a: &str| { let mut o = vec![]; tick(now, a, "", &mut o); o.into_iter().map(|r| match r { Req::Get { url, .. } => url, _ => panic!() }).collect::<Vec<_>>() };
        let body = r#"{"walls":[{"side":"bid","px":1,"t_start":0,"t_end":300000}],"marks":[]}"#;
        assert_eq!(urls(0.0, "eth"), ["/api/ob5m?asset=eth"]);
        assert!(urls(4999.0, "eth").is_empty());
        on_get(Some(body), "eth");
        assert_eq!(with("eth", |o| o.walls.len()), Some(1));
        on_get(None, "eth");
        assert_eq!(with("eth", |o| o.walls.len()), Some(1), "실패 = 그대로");
        assert_eq!(urls(5000.0, "eth").len(), 1);
        assert_eq!(urls(5001.0, "xrp"), ["/api/ob5m?asset=xrp"]);
        assert_eq!(with("xrp", |o| o.walls.len()), None);
        on_get(Some(body), "btc"); // 받는 사이 코인이 바뀜
        assert_eq!(with("btc", |o| o.walls.len()), None);
        on_get(None, "xrp");
        assert!(ST.with(|s| s.borrow().data.is_none()), "실패 + 다른 코인 것 = 지움");
    }
}
