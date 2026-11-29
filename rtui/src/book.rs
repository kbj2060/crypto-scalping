//! 풋프린트 오른쪽 기둥 맨 왼쪽 칸(옛 청산 기둥 자리 · trade_x0 + 4 부터 체결·델타 칸 6px 앞까지) = 지난 5분 호가 띠(2026-11-29 사용자가 시안 C 를 골랐다 · «1초마다 갱신»).
//! 가로 = 시간(왼쪽 = 5분 전 · 오른쪽 끝 = 지금) × 세로 = 가격(풋프린트 행 격자 -- app.js bookInfo 11192 처럼 칸 가운데로 행을 고른다).
//! 칸 = (화면 1px 열, 풋프린트 행) · 값 = 그 안 1초 호가(int8, ±127 = 창 안 |수량| 97 백분위) 평균 · 농도 4단(풋프린트 칸 FOOTPRINT_SHADE_DARK) · 매수 초록 / 매도 빨강 ·
//! 그 위 중간가 선(1px 열 평균) · 바닥 «5분 전 … 지금».
//! 원천 = rtserve 가 이미 내는 /api/flow/heatmap?cols=300&agg=1(bbm.rs 체결 버블 1초판과 같은 주소 -- 새 REST·새 수집 없음) · 1초마다(답이 오기 전엔 다시 안 묻는다).
//!   ponytail: 초마다 300열 통째(gzip ~38KB · 서버 ~1ms, 2026-11-29 실측) -- 무거워지면 서버에 «since 뒤 열만» 덧붙여 받기를 낸다.
//! 정답지 = compare/book_js.mjs(같은 규칙을 JS 로 따로 쓴 재구성 · 원본 화면엔 이 칸이 없다).
use crate::bbm::{Ras, ras};
use crate::data::to_fixed;
use crate::feed::{Kind, Req};
use crate::fp::{Anchor, Clip, Col, Geo, Prim};
use serde_json::Value;
use std::cell::RefCell;

const POLL_MS: f64 = 1000.0;
const SHADES: [f64; 4] = [0.10, 0.22, 0.36, 0.54]; // fp.rs 칸과 같은 단

struct St { at: f64, busy: bool, ras: Option<(Ras, f64)> }
thread_local! { static ST: RefCell<St> = const { RefCell::new(St { at: f64::NEG_INFINITY, busy: false, ras: None }) }; }

/// 묻기: 1초 · 숨으면 안 묻는다 · 답이 오기 전엔 다시 안 묻는다
pub fn tick(now: f64, hidden: bool, asset: &str, api: &str, out: &mut Vec<Req>) {
    ST.with(|t| {
        let mut s = t.borrow_mut();
        if hidden || s.busy || now - s.at < POLL_MS { return; }
        (s.busy, s.at) = (true, now);
        out.push(Req::Get { kind: Kind::Book, url: format!("{api}/api/flow/heatmap?symbol={asset}usdt&cols=300&agg=1") });
    });
}
/// 답: 실패·못 읽음 = 옛 래스터 그대로 · scale = 그 판의 int8 눈금(±127 에 해당하는 수량)
pub fn on_get(body: Option<&str>) {
    ST.with(|t| {
        let mut s = t.borrow_mut();
        s.busy = false;
        let Some(j) = body.and_then(|b| serde_json::from_str::<Value>(b).ok()) else { return };
        if let Some(r) = ras(&j) { s.ras = Some((r, j["scale"].as_f64().unwrap_or(f64::NAN))); }
    });
}
pub fn draw_now(g: &Geo) -> (Vec<Prim>, Option<Info>) {
    ST.with(|t| t.borrow().ras.as_ref().map_or((vec![], None), |(r, sc)| { let (v, i) = draw(g, r, *sc); (v, Some(i)) }))
}

/// 칸 자리: 왼쪽 끝 · 오른쪽 끝(체결·델타 칸 6px 앞 = 옛 청산 기둥 바닥선 anchor)
pub fn span(g: &Geo) -> (f64, f64) { (g.trade_x0 + 4.0, crate::profile::cols(g).0 - 6.0) }

/// 호버가 읽는 칸 격자
pub struct Info { pub x0: f64, pub x1: f64, w: usize, k_lo: i64, nk: usize, bs: f64, off: f64, sum: Vec<[f64; 2]>, t0: f64, dt: f64, cols: usize, scale: f64 }

fn txt(x: f64, y: f64, s: &str, anchor: Anchor) -> Prim { Prim::Mono { x, y, s: s.into(), size: 9.0, wt: 500, c: Col::Muted, a: 1.0, anchor, halo: true, clip: Clip::No } }

pub fn draw(g: &Geo, r: &Ras, scale: f64) -> (Vec<Prim>, Info) {
    let (x0, x1) = span(g);
    let (top, bot) = (g.mt, g.plot_bottom);
    let w = (x1 - x0).floor().max(1.0) as usize;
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
    let mut v = vec![];
    for px in 0..w {
        for ki in 0..nk {
            let p = ((k_lo + ki as i64) as f64 + 0.5) * bs - g.off;
            if p + bs / 2.0 < g.y_min || p - bs / 2.0 > g.y_max { continue; }
            let [s, n] = sum[px * nk + ki];
            if n == 0.0 || s == 0.0 { continue; }
            let a = SHADES[(((s / n).abs() / 127.0 * 4.0).floor() as usize).min(3)];
            let (y_t, y_b) = (top.max(g.y_at(p + bs / 2.0)), bot.min(g.y_at(p - bs / 2.0)));
            if y_b - y_t < 0.5 { continue; }
            v.push(Prim::Rect { x: x0 + px as f64, y: y_t, w: 1.0, h: y_b - y_t, c: if s > 0.0 { Col::Good } else { Col::Bad }, a, rx: 0.0, clip: Clip::No });
        }
    }
    // 중간가 = 그 1px 열에 든 초들의 평균(1초 값 그대로면 열마다 튀어 띠를 가린다)
    let mut ms = vec![[0.0f64; 2]; w];
    for c in 0..r.cols { let m = r.mid[c]; if m.is_finite() && m > 0.0 { ms[px_of(c)][0] += m; ms[px_of(c)][1] += 1.0; } }
    let pts: Vec<[f64; 2]> = (0..w).filter(|&px| ms[px][1] > 0.0).map(|px| [x0 + px as f64 + 0.5, top.max(bot.min(g.y_at(ms[px][0] / ms[px][1])))]).collect();
    if pts.len() > 1 { v.push(Prim::Line { pts, c: Col::Ink, a: 0.9, lw: 1.2, dash: None, clip: Clip::No }); }
    v.push(txt(x0, bot - 5.0, &format!("{}분 전", (r.cols as f64 * r.dt / 60.0).round()), Anchor::Start));
    v.push(txt(x1, bot - 5.0, "지금", Anchor::End));
    v.push(Prim::Line { pts: vec![[x1 + 0.5, top], [x1 + 0.5, bot]], c: Col::SoftLine, a: 1.0, lw: 1.0, dash: None, clip: Clip::No });
    (v, Info { x0, x1, w, k_lo, nk, bs, off: g.off, sum, t0: r.t0, dt: r.dt, cols: r.cols, scale })
}

fn fq(q: f64) -> String { if q >= 1000.0 { format!("{}k", to_fixed(q / 1000.0, 1)) } else if q >= 10.0 { to_fixed(q, 0) } else { to_fixed(q, 1) } } // app.js 11260 fmtQ
fn hms(t: f64, tz_off_min: i64) -> String { let d = ((t.floor() as i64) - tz_off_min * 60).rem_euclid(86_400); format!("{:02}:{:02}:{:02}", d / 3600, d / 60 % 60, d % 60) }

/// 칸 위 툴팁 줄(빈 = 숨김 · 원본 툴팁 문법: 첫 줄 = 쪽 색 굵은 값 · 흰 풀이 · 끝 = 흐린 .7 주석) -- (mx, 가격) = svg 좌표·커서 가격
pub fn tip(f: &Info, mx: f64, price: f64, tz_off_min: i64, dp: usize, unit: &str) -> Vec<Vec<(String, Option<(Col, f64)>, u16)>> {
    if !(mx >= f.x0 && mx < f.x0 + f.w as f64) { return vec![]; }
    let px = ((mx - f.x0).floor() as usize).min(f.w - 1);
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
