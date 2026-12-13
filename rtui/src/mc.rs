//! 시장 맥락 ①② 게이지 묶음(지금 화면 오른쪽 칸 1초 수급 아래 맨 위 = #mcBody.mc-cmp 의 .mc-strip-wall · app.js renderMarketCtx 6420 의 넓은 화면 분기 6571~6605 ·
//! 그림 = mcGfx.pct·sig·seg4 6185~6216). 자료 = 같은 출처 /api/market-context?asset= (1초 · app.js refreshMarketCtx 6259 · rtserve ctx_mc.rs 가 응답).
//! 자리 = styles.css(이 작업 시점): 3252~3266 .mc-strip-wall(높이 128 · 위 2 · 아래 8 · 아래 줄 1 · 두 칸 사이 12 · 네 줄이 높이를 똑같이) ·
//!   3264~3266 한 줄 = [이름 44][6][게이지 gv][6][값 오른쪽 맞춤] · 4분면(seg4 2×2) = 줄 상자에 viewBox 를 맞춰 줄인다(meet).
//!   ①② 는 bare 타일(6582 · 상태 칩·«?» 없음 -- 6587·6594 의 wallTile).
//! 안 옮긴 것: 줄 툴팁(title) · ⑤ 예측 줄(fcRowHtml -- 다른 응답) · 휴대폰·좁은 화면 판(① 상태 칩 · ④ 벽) · 머리 발표 띠(#fpRates).
//! ponytail: 글자 굵기 500(이름·4분면 꺼진 칸) = 400 글꼴(Pretendard 500 을 안 묶었다 -- fonts/subset.sh 에 Medium 을 더하면 된다).
use crate::data::to_fixed;
use crate::fp::{Anchor, Clip, Col, Prim};
use serde_json::Value;

/// 6433 n(v, dp) = toLocaleString("en-US", 소수 dp 자리 고정) -- 0 이상만(sg 가 부호를 뗀다) · 반올림은 toFixed 와 같은 «반은 0 에서 먼 쪽»
pub fn n(v: f64, dp: usize) -> String {
    let s = to_fixed(v, dp);
    let (i, f) = s.split_once('.').map_or((s.as_str(), None), |(a, b)| (a, Some(b)));
    let mut g = String::new();
    for (k, c) in i.chars().enumerate() { if k > 0 && (i.len() - k) % 3 == 0 { g.push(','); } g.push(c); }
    f.map_or(g.clone(), |f| format!("{g}.{f}"))
}
/// 6434 sg -- 없으면 "-" · 부호 = "+"/"−"(U+2212)
fn sg(v: Option<f64>, dp: usize, u: &str) -> String { v.map_or("-".into(), |v| format!("{}{}{u}", if v >= 0.0 { "+" } else { "−" }, n(v.abs(), dp))) }
/// 6437 tone -- None = 색 없음(글자 기본색)
fn tone(v: Option<f64>, thr: f64) -> Option<Col> { v.filter(|v| v.abs() >= thr).map(|v| if v > 0.0 { Col::Good } else { Col::Bad }) }
/// JS Math.round(x) = floor(x + .5)
fn round(x: f64) -> f64 { (x + 0.5).floor() }
fn r1(x: f64) -> f64 { crate::data::fixed_num(x, 1) }

fn rect(x: f64, y: f64, w: f64, h: f64, c: Col, a: f64, rx: f64) -> Prim { Prim::Rect { x, y, w, h, c, a, rx, clip: Clip::No } }
fn vline(x: f64, y0: f64, y1: f64, c: Col, dash: Option<f64>) -> Prim { Prim::Line { pts: vec![[x, y0], [x, y1]], c, a: 1.0, lw: 1.0, dash, clip: Clip::No } }

/// 6186 분위 0~1 · 양끝 10% 주황 띠 · 값 없으면 점 없음(svg 좌표 w×16)
pub fn pct(p: Option<f64>, w: f64) -> Vec<Prim> {
    let x = 4.0 + (w - 8.0) * p.unwrap_or(0.0).clamp(0.0, 1.0);
    let mut v = vec![rect(4.0, 6.0, w - 8.0, 4.0, Col::White, 0.12, 2.0), rect(4.0, 6.0, (w - 8.0) * 0.1, 4.0, Col::Amber, 0.4, 2.0),
                     rect(4.0 + (w - 8.0) * 0.9, 6.0, (w - 8.0) * 0.1, 4.0, Col::Amber, 0.4, 2.0), vline(w / 2.0, 3.0, 13.0, Col::Line, None)];
    if p.is_some() { v.push(Prim::Circle { x: r1(x), y: 8.0, r: 5.0, c: Col::Text, a: 1.0, clip: Clip::No }); }
    v
}
/// 6192 σ −3~+3 · 0 가운데 · ±2σ 점선
pub fn sig(zv: Option<f64>, w: f64) -> Vec<Prim> {
    let (c, s) = (w / 2.0, (w / 2.0 - 4.0) / 3.0);
    let v = zv.unwrap_or(0.0).clamp(-3.0, 3.0);
    let x0 = if v >= 0.0 { c } else { c + v * s };
    let fill = match zv { Some(z) if z.abs() >= 0.5 => if z > 0.0 { Col::Good } else { Col::Bad }, _ => Col::Muted };
    let mut o = vec![rect(4.0, 7.0, w - 8.0, 2.0, Col::White, 0.1, 0.0), vline(c - 2.0 * s, 3.0, 13.0, Col::Line, Some(2.0)), vline(c + 2.0 * s, 3.0, 13.0, Col::Line, Some(2.0)),
                     vline(c, 2.0, 14.0, Col::Muted, None)];
    if zv.is_some() { o.push(rect(r1(x0), 4.0, r1((v.abs() * s).max(1.5)), 8.0, fill, 1.0, 2.0)); }
    o
}
/// 6206 seg4(two = true · 2×2): 신규 롱 · 숏커버 / 신규 숏 · 롱정리 -- 지금 칸만 불(w×32)
pub fn seg4(key: Option<&str>, w: f64) -> Vec<Prim> {
    let cw = (w - 2.0) / 2.0;
    let mut o = vec![];
    for (i, (k, t)) in [("up_up", "신규 롱"), ("up_dn", "숏커버"), ("dn_up", "신규 숏"), ("dn_dn", "롱정리")].into_iter().enumerate() {
        let (on, col) = (key == Some(k), if k.starts_with("up") { Col::Good } else { Col::Bad });
        let (y0, x) = ((i / 2) as f64 * 16.0, (i % 2) as f64 * (cw + 2.0));
        let dx = r1(x + 9.0);
        o.push(if on { rect(r1(x), 1.0 + y0, r1(cw), 14.0, col, 0.16, 3.0) } else { rect(r1(x), 1.0 + y0, r1(cw), 14.0, Col::White, 0.06, 3.0) });
        if on { o.push(Prim::StrokeRect { x: r1(x), y: 1.0 + y0, w: r1(cw), h: 14.0, c: col, a: 0.55, lw: 1.0, clip: Clip::No }); }
        o.push(Prim::Circle { x: dx, y: 8.0 + y0, r: 3.5, c: col, a: if on { 1.0 } else { 0.22 }, clip: Clip::No });
        if on { o.push(Prim::Circle { x: dx, y: 8.0 + y0, r: 6.0, c: col, a: 0.25, clip: Clip::No }); }
        o.push(Prim::Text { x: r1(x + 17.0), y: 11.5 + y0, s: t.into(), size: 11.0, wt: if on { 700 } else { 400 }, c: if on { Col::Text } else { Col::Muted }, a: if on { 1.0 } else { 0.7 },
                            anchor: Anchor::Start, halo: false, clip: Clip::No });
    }
    o
}

/// 줄 하나: 이름 · 값(None = 4분면 -- 값 칸 없이 타일 폭) · 값 색 · 게이지(svg 좌표) · 게이지 폭·높이
pub struct Row { pub name: &'static str, pub val: Option<String>, pub tone: Option<Col>, pub g: Vec<Prim>, pub gw: f64, pub gh: f64 }

fn f(v: &Value) -> Option<f64> { v.as_f64() }
/// `a ?? b`
fn or(a: &Value, b: &Value) -> Option<f64> { f(a).or_else(|| f(b)) }

/// 6571~6605 넓은 화면 ①②(bare) -- Err = 6427 «불러오는 중» / 지연 글. bw = #mcBody 폭(clientWidth = G.cmpW)
pub fn tiles(d: Option<&Value>, asset: &str, bw: f64) -> Result<[Vec<Row>; 2], String> {
    let d = d.filter(|d| d["asset"].as_str() == Some(asset)); // 다른 코인 응답은 «불러오는 중»
    let Some(d) = d.filter(|d| d["available"].as_bool() == Some(true)) else {
        return Err(match d.and_then(|d| d.get("error")).filter(|e| !e.is_null()) {
            Some(e) => format!("시장 맥락 지연 ({})", e.as_str().map_or(e.to_string(), str::to_string)),
            None => "불러오는 중…".into(),
        });
    };
    let (fu, b, oi, fl) = (&d["funding"], &d["basis"], &d["oi"], &d["flow"]);
    let z = [&fl["z30h_all"], &fl["z30h"]].into_iter().find(|v| v.is_object()).unwrap_or(&Value::Null); // 6443 fl.z30h_all || fl.z30h || {}
    let oia = (oi["all"].is_object() && !oi["all"]["z30m"].is_null()).then(|| &oi["all"]); // 6470
    let oz = f(&oia.unwrap_or(oi)["z30m"]);
    let gv = ((bw - 12.0) / 2.0).floor() - 96.0; // 6603 gwWall
    let gv = gv.max(40.0);
    let at_base = fu["bn_at_base"].as_bool() == Some(true);
    let pp = round(f(&fu["bn_pct180"]).unwrap_or(0.0) * 100.0);
    let row = |name, val: String, tone, g| Row { name, val: Some(val), tone, g, gw: gv, gh: 16.0 };
    let cvd = or(&fl["cvd30_all_z"], &fl["cvd30_z"]);
    let lev = vec![
        row("펀딩", if at_base { "기본".into() } else { format!("{pp}%") }, None, pct(if at_base { None } else { f(&fu["bn_pct180"]) }, gv)),
        row("베이시스", sg(f(&b["bp"]), 1, "bp"), None, pct(f(&b["pct7d"]), gv)),
        row("델타", sg(cvd, 1, "σ"), tone(cvd, 0.5), sig(cvd, gv)),
        row("OI", sg(oz, 1, "σ"), tone(oz, 1.5), sig(oz, gv)),
    ];
    let mut flow: Vec<Row> = [("고래", "whale"), ("중형", "mid"), ("리테일", "retail")].into_iter()
        .map(|(nm, k)| { let v = f(&z[k]); row(nm, sg(v, 1, "σ"), tone(v, 0.5), sig(v, gv)) }).collect();
    flow.push(Row { name: "", val: None, tone: None, g: seg4(d["quad"]["key"].as_str(), gv + 96.0), gw: gv + 96.0, gh: 32.0 });
    Ok([lev, flow])
}

/// 12-14 펜 메모(시안 C «한 줄 띠»): 머리 줄 오른쪽 끝(Macro 요약 자리) 수급 묶음 -- 델타 · OI │ 고래 · 중형 · 리테일 │ 4분면 알약.
///   값·색 = tiles 와 같은 식(정보판과 같은 수) · 값 아래 밑줄 = |σ| 크기(3σ = 글 폭 꽉).
///   (그림, 폭, 높이 38 = Macro 요약 높이) · 자료 전·다른 코인 = None(Macro 요약이 오른쪽 끝 그대로)
pub fn strip(d: Option<&Value>, asset: &str, m: &dyn Fn(&str, f64, u16) -> f64) -> Option<(Vec<Prim>, f64, f64)> {
    let d = d.filter(|d| d["asset"].as_str() == Some(asset) && d["available"].as_bool() == Some(true))?;
    let (oi, fl) = (&d["oi"], &d["flow"]);
    let z = [&fl["z30h_all"], &fl["z30h"]].into_iter().find(|v| v.is_object()).unwrap_or(&Value::Null);
    let oz = f(&(if oi["all"].is_object() && !oi["all"]["z30m"].is_null() { &oi["all"] } else { oi })["z30m"]);
    let cvd = or(&fl["cvd30_all_z"], &fl["cvd30_z"]);
    let items = [("델타", cvd, 0.5), ("OI", oz, 1.5), ("고래", f(&z["whale"]), 0.5), ("중형", f(&z["mid"]), 0.5), ("리테일", f(&z["retail"]), 0.5)];
    let txt = |x, s: &str, size, c| Prim::Text { x, y: 22.0, s: s.into(), size, wt: 700, c, a: 1.0, anchor: Anchor::Start, halo: false, clip: Clip::No };
    let (mut v, mut x) = (vec![], 0.0);
    for (i, (nm, val, thr)) in items.into_iter().enumerate() {
        if i == 2 { v.push(vline(x - 7.0, 8.0, 30.0, Col::SoftLine, None)); }
        let c = tone(val, thr);
        v.push(txt(x, nm, 10.5, Col::Muted));
        let vx = x + m(nm, 10.5, 700) + 5.0;
        let s = crate::fp::tnum(&sg(val, 1, "σ"));
        let sw = m(&s, 12.5, 700);
        v.push(txt(vx, &s, 12.5, c.unwrap_or(Col::Text)));
        v.push(rect(vx, 27.0, sw, 2.0, Col::White, 0.08, 1.0));
        if let Some(z) = val { v.push(rect(vx, 27.0, r1(sw * (z.abs() / 3.0).min(1.0)).max(1.0), 2.0, c.unwrap_or(Col::Muted), 1.0, 1.0)); }
        x = vx + sw + 14.0;
    }
    let q = d["quad"]["key"].as_str();
    let Some(name) = [("up_up", "신규 롱"), ("up_dn", "숏커버"), ("dn_up", "신규 숏"), ("dn_dn", "롱정리")].into_iter().find(|k| Some(k.0) == q).map(|k| k.1) else { return Some((v, (x - 14.0).ceil(), 38.0)) };
    v.push(vline(x - 7.0, 8.0, 30.0, Col::SoftLine, None));
    let (c, pw) = (if name == "신규 롱" || name == "숏커버" { Col::Good } else { Col::Bad }, m(name, 11.0, 700) + 26.0);
    v.push(rect(x, 11.0, pw, 16.0, c, 0.16, 8.0));
    v.push(Prim::Line { pts: crate::mt::rr_pts(x + 0.5, 11.5, pw - 1.0, 15.0, 7.5), c, a: 0.5, lw: 1.0, dash: None, clip: Clip::No });
    v.push(Prim::Circle { x: x + 10.0, y: 19.0, r: 3.5, c, a: 1.0, clip: Clip::No });
    v.push(Prim::Text { x: x + 18.0, y: 23.0, s: name.into(), size: 11.0, wt: 700, c: Col::Text, a: 1.0, anchor: Anchor::Start, halo: false, clip: Clip::No });
    Some((v, (x + pw).ceil(), 38.0))
}

/// 3263 .mc-strip-wall 높이
pub const H: f64 = 128.0;

/// 한 장(w = #mcBody 폭 · 높이 H) -- 줄 자리는 머리 주석의 CSS 계산
pub fn scene(d: Option<&Value>, asset: &str, w: f64) -> Vec<Prim> {
    let t = |x, y, s: String, size, wt, c, anchor| Prim::Text { x, y, s, size, wt, c, a: 1.0, anchor, halo: false, clip: Clip::No };
    let tiles = match tiles(d, asset, w) {
        Ok(t) => t,
        Err(s) => return vec![t(0.0, 16.0, s, 12.0, 400, Col::Muted, Anchor::Start)], // .mc-note
    };
    let (top, inner) = (2.0, H - 2.0 - 8.0 - 1.0); // border-box: 위 2 · 아래 8 · 아래 줄 1
    let col_w = (w - 12.0) / 2.0;
    let rh = inner / 4.0;
    let mut v = vec![rect(0.0, H - 1.0, w, 1.0, Col::SoftLine, 1.0, 0.0)];
    for (k, rows) in tiles.into_iter().enumerate() {
        let x0 = k as f64 * (col_w + 12.0);
        for (i, r) in rows.into_iter().enumerate() {
            let y0 = top + i as f64 * rh;
            let cy = y0 + rh / 2.0;
            // 4분면 = 줄 상자(col_w × rh)에 viewBox meet · 나머지 = 게이지(16 높이)를 가운데에
            let (s, gx, gy) = if r.val.is_none() { let s = (col_w / r.gw).min(rh / r.gh); (s, x0 + (col_w - r.gw * s) / 2.0, y0 + (rh - r.gh * s) / 2.0) } else { (1.0, x0 + 50.0, cy - 8.0) };
            v.extend(r.g.into_iter().map(|p| place(p, gx, gy, s)));
            let Some(val) = r.val else { continue };
            // 글자 바닥선 ≈ 가운데 + 0.36 em(line-height 1 상자의 가운데 정렬)
            v.push(t(x0, cy + 11.0 * 0.36, r.name.into(), 11.0, 400, Col::Muted, Anchor::Start));
            v.push(t(x0 + col_w, cy + 11.5 * 0.36, crate::fp::tnum(&val), 11.5, 700, r.tone.unwrap_or(Col::Text), Anchor::End));
        }
    }
    v
}

/// 6197 ratio(now, prev) 로그 눈금 0.5~4 · 1 가운데 · 빈 점 = 하루 전(w×16)
fn ratio(now: Option<f64>, prev: Option<f64>, w: f64) -> Vec<Prim> {
    let Some(now) = now else { return pct(None, w) };
    let x = |v: f64| 4.0 + (w - 8.0) * ((v / 0.5).ln() / (4.0f64 / 0.5).ln()).clamp(0.0, 1.0);
    let mut o = vec![rect(4.0, 7.0, w - 8.0, 2.0, Col::White, 0.1, 0.0), vline(x(1.0), 2.0, 14.0, Col::Muted, None)];
    if let Some(p) = prev.filter(|p| *p != 0.0) {
        o.push(Prim::Line { pts: vec![[x(p), 8.0], [x(now), 8.0]], c: Col::Muted, a: 1.0, lw: 1.0, dash: None, clip: Clip::No });
        o.push(Prim::Circle { x: x(p), y: 8.0, r: 4.0, c: Col::Rgb(35, 41, 50), a: 0.82, clip: Clip::No }); // fill var(--panel)
        o.push(Prim::Ring { x: x(p), y: 8.0, r: 4.0, c: Col::Muted, lw: 1.0, clip: Clip::No });
    }
    o.push(Prim::Circle { x: x(now), y: 8.0, r: 5.0, c: Col::Text, a: 1.0, clip: Clip::No });
    o
}
/// 6206 seg4(two = false · 한 줄 네 칸 · w×16) -- 칸 폭 44 이상이면 이름
fn seg4_line(key: Option<&str>, w: f64) -> Vec<Prim> {
    let cw = (w - 6.0) / 4.0;
    let txt = cw >= 44.0;
    let mut o = vec![];
    for (i, (k, t)) in [("up_up", "신규 롱"), ("up_dn", "숏커버"), ("dn_up", "신규 숏"), ("dn_dn", "롱정리")].into_iter().enumerate() {
        let (on, col) = (key == Some(k), if k.starts_with("up") { Col::Good } else { Col::Bad });
        let x = i as f64 * (cw + 2.0);
        let dx = r1(if txt { x + 9.0 } else { x + cw / 2.0 });
        o.push(if on { rect(r1(x), 1.0, r1(cw), 14.0, col, 0.16, 3.0) } else { rect(r1(x), 1.0, r1(cw), 14.0, Col::White, 0.06, 3.0) });
        if on { o.push(Prim::StrokeRect { x: r1(x), y: 1.0, w: r1(cw), h: 14.0, c: col, a: 0.55, lw: 1.0, clip: Clip::No }); }
        o.push(Prim::Circle { x: dx, y: 8.0, r: 3.5, c: col, a: if on { 1.0 } else { 0.22 }, clip: Clip::No });
        if on { o.push(Prim::Circle { x: dx, y: 8.0, r: 6.0, c: col, a: 0.25, clip: Clip::No }); }
        if txt { o.push(Prim::Text { x: r1(x + 17.0), y: 11.5, s: t.into(), size: 9.5, wt: if on { 700 } else { 400 }, c: if on { Col::Text } else { Col::Muted }, a: if on { 1.0 } else { 0.7 }, anchor: Anchor::Start, halo: false, clip: Clip::No }); }
    }
    o
}
/// 6226 book(sw, bps, w, mid, dp) -- 매수벽 | 매도벽 거울 막대(줄 21 · 글 10 · 막대 13) · 높이 4 + 줄 수 × 21
fn book(sw: &Value, bps: &[f64], w: f64, mid: f64, dp: usize) -> (Vec<Prim>, f64) {
    let arr = |k: &str| -> Vec<f64> { sw[k].as_array().map_or(vec![], |a| a.iter().map(|v| v.as_f64().unwrap_or(0.0)).collect()) };
    let (b, a) = (arr("bid"), arr("ask"));
    let mx = b.iter().chain(&a).fold(1.0f64, |m, v| m.max(*v));
    let (c, gap, p) = (w / 2.0, if mid > 0.0 { 6.0 } else { 18.0 }, if mid > 0.0 { 56.0 } else { 0.0 });
    let kq = |v: f64| if v >= 1e3 { format!("{}k", to_fixed(v / 1e3, 1)) } else { format!("{}", round(v)) };
    let t = |x: f64, y: f64, s: String, c: Col, anchor| Prim::Text { x, y, s, size: 10.0, wt: 400, c, a: 1.0, anchor, halo: false, clip: Clip::No };
    let mut o = vec![];
    for (i, bp) in bps.iter().enumerate() {
        let (bv, av) = (b.get(i).copied().unwrap_or(0.0), a.get(i).copied().unwrap_or(0.0));
        let y = 4.0 + i as f64 * 21.0;
        let ty = y + round(13.0 / 2.0 + 10.0 * 0.36);
        let room = (c - gap - 46.0 - p).max(10.0);
        let (bw, aw) = (r1(room * bv / mx), r1(room * av / mx));
        o.push(rect(r1(c - gap - bw), y, bw, 13.0, Col::Good, 0.75, 2.0));
        o.push(rect(c + gap, y, aw, 13.0, Col::Bad, 0.75, 2.0));
        o.push(t(r1(c - gap - 4.0 - bw), ty, kq(bv), Col::Text, Anchor::End));
        o.push(t(r1(c + gap + 4.0 + aw), ty, kq(av), Col::Text, Anchor::Start));
        if mid > 0.0 {
            o.push(t(0.0, ty, n(mid * (1.0 - bp / 1e4), dp), Col::Good, Anchor::Start));
            o.push(t(w - 1.0, ty, n(mid * (1.0 + bp / 1e4), dp), Col::Bad, Anchor::End));
        } else { o.push(t(c, ty, format!("±{bp}"), Col::Muted, Anchor::Middle)); }
    }
    (o, 4.0 + bps.len() as f64 * 21.0)
}

/// 1단(창 폭 < 1700 -- #mcBody 가 mc-cmp 아님) 시장 맥락 판 셋(renderMarketCtx 6458~6612 htmlB = ① · ② · ④ + .mc-body 격자 · 칸 = floor((폭 + 22) / 322) · 사이 22) →
///   (그림, 높이 = #mcBody 위 테 ~ 판 바닥 -- ⑤ 예측 줄 위). 자리 = styles.css 2137~2178(.mc-sec 위 테 · 안쪽 10/8 · h4 20.7 + 6 · .mc-state 22(위 −2 아래 6) ·
///   .mc-g 22(96 | 그림 gw | 값 오른쪽 · 사이 8) · .mc-note 11px 줄 1.4 · 위 3) -- 헤드리스 1440×900 실측(DOM 상자)과 같게.
///   now = Date.now(ms · 정산까지 남은 시간) · dp·unit = ASSET_CONFIG(호가 가격 자리 · coinUnit)
pub fn wide(d: Option<&Value>, asset: &str, bw: f64, now: f64, dp: usize, unit: &str, m: crate::mt::Measure) -> (Vec<Prim>, f64) {
    use crate::mt::It;
    let txt = |x: f64, y: f64, s: String, size: f64, wt: u16, ls: f64, c: Col, a: f64| It::T { x, y, s, size, wt, mono: false, ls, c, a, k: false };
    let mut it: Vec<It> = vec![It::B { x: 0.0, y: 0.0, w: bw, h: 1.0, c: Col::Line, a: 1.0, rad: 0.0, k: false }]; // #mcBody.mc-in-fp 위 테
    let d = d.filter(|d| d["asset"].as_str() == Some(asset));
    let Some(d) = d.filter(|d| d["available"].as_bool() == Some(true)) else {
        let s = match d.and_then(|d| d.get("error")).filter(|e| !e.is_null()) { Some(e) => format!("시장 맥락 지연 ({})", e.as_str().map_or(e.to_string(), str::to_string)), None => "불러오는 중…".into() };
        it.push(txt(0.0, 2.0, s, 11.0, 400, 0.0, Col::Muted, 0.85));
        return (crate::mt::prims(&it, m), 20.0);
    };
    let cols = ((bw + 22.0) / 322.0).floor().clamp(1.0, 3.0);
    let cw = (bw - (cols - 1.0) * 22.0) / cols; // 격자 칸(1fr)
    let col_w = cw.floor(); // 6460 colW(그림 폭 계산)
    let gw = (col_w - 96.0 - 90.0 - 16.0).clamp(110.0, 300.0);
    let (fu, b, oi, fl, bk) = (&d["funding"], &d["basis"], &d["oi"], &d["flow"], &d["book"]);
    let z = [&fl["z30h_all"], &fl["z30h"]].into_iter().find(|v| v.is_object()).unwrap_or(&Value::Null);
    let oia = (oi["all"].is_object() && !oi["all"]["z30m"].is_null()).then(|| &oi["all"]);
    let oz = f(&oia.unwrap_or(oi)["z30m"]);
    let cvd = or(&fl["cvd30_all_z"], &fl["cvd30_z"]);
    let at_base = fu["bn_at_base"].as_bool() == Some(true);
    let ls = &d["ls"];
    // 판 = (제목, 상태 칩(글, 경고), 줄들, 끝 글들) · 줄 = (이름, 그림, 값, 값 색) · ④ = 호가 막대 그림
    type Rw = (&'static str, Vec<Prim>, String, Option<Col>);
    let row = |nm: &'static str, g: Vec<Prim>, v: String, c: Option<Col>| -> Rw { (nm, g, v, c) };
    let mut lev: Vec<Rw> = vec![
        row("펀딩 분위", pct(if at_base { None } else { f(&fu["bn_pct180"]) }, gw), if at_base { "기본값".into() } else { format!("{}%", round(f(&fu["bn_pct180"]).unwrap_or(0.0) * 100.0)) }, None),
        row("베이시스 분위", pct(f(&b["pct7d"]), gw), sg(f(&b["bp"]), 1, "bp"), None),
        row("델타 30분", sig(cvd, gw), sg(cvd, 1, "σ"), tone(cvd, 0.5)),
        row("OI 30분", sig(oz, gw), sg(oz, 1, "σ"), tone(oz, 1.5)),
    ];
    if ls.is_object() {
        lev.push(row("계정 롱숏", ratio(f(&ls["global"]), f(&ls["global_24h"]), gw), n2(f(&ls["global"])), None));
        lev.push(row("탑트레이더", ratio(f(&ls["top_pos"]), f(&ls["top_pos_24h"]), gw), n2(f(&ls["top_pos"])), None));
    }
    let left = |ms: Option<f64>| ms.filter(|v| *v != 0.0).map_or("-".into(), |ms| { let s = ((ms - now) / 1000.0).max(0.0); if s >= 3600.0 { format!("{}시간 {}분", (s / 3600.0).floor(), ((s % 3600.0) / 60.0).floor()) } else { format!("{}분", (s / 60.0).ceil()) } });
    let fr = |v: Option<f64>| v.map_or("-".into(), |v| format!("{}{}%", if v >= 0.0 { "+" } else { "−" }, to_fixed((v * 100.0).abs(), 4)));
    let mm = |v: Option<f64>| n(v.unwrap_or(0.0) / 1e6, 2);
    let lev_note = format!("정산까지 {} · 펀딩 OKX {} / HL {} · OI {}M + OKX {}M + HL {} {unit}", left(f(&fu["next_ms"])), fr(f(&fu["okx"])), fr(f(&fu["hl_8h"])), mm(f(&oi["oi"])), mm(f(&oi["okx"])),
                           f(&oi["hl"]).map_or("-".into(), |h| format!("{}M", n(h / 1e6, 2))));
    let lk = d["lev"]["key"].as_str().unwrap_or("");
    let chip = (d["lev"]["label"].as_str().unwrap_or("-").split(" —").next().unwrap_or("-").to_string(), ["long_crowd", "short_crowd", "deleverage"].contains(&lk));
    let mut flow: Vec<Rw> = vec![];
    let mut flow_notes = vec![];
    if f(&z["whale"]).is_none() { flow_notes.push("크기별 기준 쌓는 중(6시간)".to_string()); } else {
        for (nm, k) in [("고래", "whale"), ("중형", "mid"), ("리테일", "retail")] { let v = f(&z[k]); flow.push(row(nm, sig(v, gw), sg(v, 1, "σ"), tone(v, 0.5))); }
    }
    if let Some(tk) = f(&fl["taker_all"]).or_else(|| f(&ls["taker"])) { flow.push(row("테이커 매수÷매도", ratio(Some(tk), None, gw), n2(Some(tk)), tone(Some(tk - 1.0), 0.1))); }
    flow.push(row("가격×OI 1h", seg4_line(d["quad"]["key"].as_str(), gw), String::new(), None));
    flow_notes.push(format!("30분 체결 · 바이낸스 {} / OKX {} {unit}", sg(f(&fl["bn30"]), 0, ""), sg(f(&fl["okx30"]), 0, "")));
    let sdp = dp.max(2);
    let (b25, a25) = (f(&bk["bid25_pct"]), f(&bk["ask25_pct"]));
    let thin = match (b25, a25) { (Some(bb), Some(aa)) if bb.min(aa) <= 0.1 => Some(if aa <= bb { "위쪽(매도호가)이 얇다" } else { "아래쪽(매수호가)이 얇다" }), _ => None };
    let spread = f(&bk["spread"]);
    let wall_note = format!("스프레드 {}{}{}", spread.map_or("-".into(), |s| format!("${}", to_fixed(s, sdp))), if spread.is_some_and(|s| s > 1.5 * 10f64.powi(-(sdp as i32))) { " — 평소(1틱)보다 넓다" } else { "" },
                            match (b25, a25) { (Some(bb), Some(aa)) => format!(" · 얇은 쪽 매수 {} · 매도 {}분위{}", round(bb * 100.0), round(aa * 100.0), thin.map_or(String::new(), |t| format!(" — {t}"))), _ => String::new() });
    let bps: Vec<f64> = bk["bps"].as_array().map_or(vec![25.0, 50.0, 100.0], |a| a.iter().filter_map(|v| v.as_f64()).collect());
    let mut wall = bk["sweep"].is_object().then(|| book(&bk["sweep"], &bps, col_w.min(560.0), d["mid"].as_f64().unwrap_or(0.0), dp));
    let has_wall = wall.is_some();
    let secs: [(&str, Option<(String, bool)>, Vec<Rw>, Vec<String>); 3] = [
        ("① 레버리지 과열?", Some(chip), lev, vec![lev_note]),
        ("② 누가 밀고 있나 · 30분", None, flow, flow_notes),
        ("④ 벽 · 교차 · 위치", None, vec![], if has_wall { vec![wall_note] } else { vec!["호가 래스터 대기".into(), wall_note] }),
    ];
    let mut gp: Vec<Prim> = vec![];
    let mut bottom = 0.0f64;
    let tw = |s: &str, z: f64, wt: u16, ls: f64| m(s, z, wt, false) + ls * s.chars().count() as f64;
    for (k, (title, chip, rows, notes)) in secs.into_iter().enumerate() {
        let (x0, y0) = (k as f64 * (cw + 22.0), 1.0); // ponytail: 판 셋 = 한 줄(칸 셋 -- 1단 하한 1200 에선 늘 셋 · 폭 < 944 의 둘째 줄은 안 옮김)
        it.push(It::B { x: x0, y: y0, w: cw, h: 1.0, c: Col::SoftLine, a: 1.0, rad: 0.0, k: false }); // .mc-sec 위 테
        // h4 = .mc-q(12px 700 · 자간 .02em) + 사이 6 + «?» 동그라미 15(테 --line · 글 10px)
        let tl = tw(title, 12.0, 700, 0.24);
        it.push(txt(x0, y0 + 15.0, title.into(), 12.0, 700, 0.24, Col::Text, 1.0));
        it.push(It::O { x: x0 + tl + 6.0, y: y0 + 14.7, w: 15.0, h: 15.0, lw: 1.0, c: Col::Line, a: 1.0, rad: 7.5, k: false });
        it.push(txt(x0 + tl + 6.0 + (15.0 - m("?", 10.0, 400, false)) / 2.0, y0 + 16.2, "?".into(), 10.0, 400, 0.0, Col::Muted, 1.0));
        crate::help::reg(x0, y0 + 12.0, tl + 21.0, 19.0, title);
        let mut y = y0 + 11.0 + 20.7 + 6.0;
        if let Some((s, warn)) = chip { // .mc-state(12px · 위 −2 · 높이 22 · 사이 6) «상태» + 칩(11px 600 · 안쪽 0 8 · 테 1 · 바탕 --glass · 반지름 7)
            y -= 2.0;
            it.push(txt(x0, y + 4.0, "상태".into(), 12.0, 400, 0.0, Col::Muted, 1.0));
            let cx = x0 + tw("상태 ", 12.0, 400, 0.0) + 6.0;
            let cwid = tw(&s, 11.0, 600, 0.0) + 18.0;
            it.push(It::B { x: cx, y, w: cwid, h: 22.0, c: Col::White, a: 0.05, rad: 7.0, k: false });
            if warn { it.push(It::O { x: cx, y, w: cwid, h: 22.0, lw: 1.0, c: Col::Amber, a: 0.5, rad: 7.0, k: false }); }
            it.push(txt(cx + 9.0, y + 4.5, s, 11.0, 600, 0.0, if warn { Col::Amber } else { Col::Muted }, 1.0));
            y += 22.0 + 6.0;
        }
        for (nm, g, v, c) in rows { // .mc-g: 위아래 3 · 이름 96(13px muted) | 그림 gw × 16 | 값(13px 700 오른쪽)
            it.push(txt(x0, y + 3.5, nm.into(), 13.0, 400, 0.0, Col::Muted, 1.0));
            gp.extend(g.into_iter().map(|p| place(p, x0 + 104.0, y + 3.0, 1.0)));
            if !v.is_empty() { let v = crate::fp::tnum(&v); it.push(txt(x0 + cw - m(&v, 13.0, 700, false), y + 3.5, v, 13.0, 700, 0.0, c.unwrap_or(Col::Text), 1.0)); }
            y += 22.0;
        }
        if k == 2 { if let Some((g, h)) = wall.take() { gp.extend(g.into_iter().map(|p| place(p, x0, y, 1.0))); y += h; } }
        for s in notes { // .mc-note 11px · 줄 15.4 · 위 3 · 흐림 .85
            y += 3.0;
            for line in wrap(&s, cw, &|q: &str| m(q, 11.0, 400, false)) { it.push(txt(x0, y + 1.0, line, 11.0, 400, 0.0, Col::Muted, 0.85)); y += 15.39; }
        }
        bottom = bottom.max(y + 8.0);
    }
    let mut v = crate::mt::prims(&it, m);
    v.extend(gp);
    (v, bottom)
}
/// n(v, 2) -- 없으면 "-"
fn n2(v: Option<f64>) -> String { v.map_or("-".into(), |v| n(v, 2)) }
/// 크로미움 줄바꿈(빈칸 · 한글 옆 -- mt::brk) 탐욕 · 줄 끝 빈칸 버림
fn wrap(s: &str, w: f64, m: &dyn Fn(&str) -> f64) -> Vec<String> {
    let cs: Vec<char> = s.chars().collect();
    let mut out = vec![];
    let mut st = 0;
    while st < cs.len() {
        let mut end = cs.len();
        let fits = |a: usize, b: usize| m(cs[a..b].iter().collect::<String>().trim_end()) <= w;
        if !fits(st, end) {
            let mut best = None;
            for q in st + 1..cs.len() { if crate::mt::brk(cs[q - 1], cs[q]) { if fits(st, q) { best = Some(q); } else { break; } } }
            end = best.unwrap_or(cs.len());
        }
        out.push(cs[st..end].iter().collect::<String>().trim_end().to_string());
        st = end;
        while st < cs.len() && cs[st] == ' ' { st += 1; }
    }
    out
}

/// svg 좌표 → 카드 좌표(옮기고 s 배)
fn place(p: Prim, ox: f64, oy: f64, s: f64) -> Prim {
    let q = |x: f64, y: f64| [ox + x * s, oy + y * s];
    match p {
        Prim::Rect { x, y, w, h, c, a, rx, clip } => { let [x, y] = q(x, y); Prim::Rect { x, y, w: w * s, h: h * s, c, a, rx: rx * s, clip } }
        Prim::StrokeRect { x, y, w, h, c, a, lw, clip } => { let [x, y] = q(x, y); Prim::StrokeRect { x, y, w: w * s, h: h * s, c, a, lw, clip } }
        Prim::Line { pts, c, a, lw, dash, clip } => Prim::Line { pts: pts.iter().map(|p| q(p[0], p[1])).collect(), c, a, lw, dash: dash.map(|d| d * s), clip },
        Prim::Dashed { pts, c, a, lw, on, off, clip } => Prim::Dashed { pts: pts.iter().map(|p| q(p[0], p[1])).collect(), c, a, lw, on: on * s, off: off * s, clip },
        Prim::Circle { x, y, r, c, a, clip } => { let [x, y] = q(x, y); Prim::Circle { x, y, r: r * s, c, a, clip } }
        Prim::Text { x, y, s: st, size, wt, c, a, anchor, halo, clip } => { let [x, y] = q(x, y); Prim::Text { x, y, s: st, size: size * s, wt, c, a, anchor, halo, clip } }
        Prim::Ring { x, y, r, c, lw, clip } => { let [x, y] = q(x, y); Prim::Ring { x, y, r: r * s, c, lw, clip } }
        p @ (Prim::Area { .. } | Prim::AreaX { .. } | Prim::Mono { .. } | Prim::Diamond { .. } | Prim::Fill { .. }) => p, // 시장 맥락은 안 쓴다
    }
}

#[cfg(test)]
mod t {
    use super::*;

    /// svg 칠 글자 → (색, 불투명) -- mcGfx 가 쓰는 것만
    fn paint(fill: &str, op: Option<&str>) -> (Col, f64) {
        let c = match fill {
            "rgb(var(--lift) / .12)" => return (Col::White, 0.12), "rgb(var(--lift) / .1)" => return (Col::White, 0.1), "rgb(var(--lift) / .06)" => return (Col::White, 0.06),
            "var(--warn)" => Col::Amber, "var(--line)" => Col::Line, "var(--text)" => Col::Text, "var(--muted)" => Col::Muted, "var(--good)" => Col::Good, "var(--bad)" => Col::Bad,
            x => panic!("모르는 칠 {x}"),
        };
        (c, op.map_or(1.0, |o| o.parse().unwrap()))
    }
    /// 그리기 하나 → 비교 꼴 [종류, 숫자..] + 색
    fn key(p: &Prim) -> (String, Vec<f64>, Col, f64) {
        match p {
            Prim::Rect { x, y, w, h, c, a, rx, .. } => ("rect".into(), vec![*x, *y, *w, *h, *rx], *c, *a),
            Prim::StrokeRect { x, y, w, h, c, a, .. } => ("stroke".into(), vec![*x, *y, *w, *h], *c, *a),
            Prim::Line { pts, c, a, dash, .. } => ("line".into(), vec![pts[0][0], pts[0][1], pts[1][0], pts[1][1], dash.unwrap_or(0.0)], *c, *a),
            Prim::Circle { x, y, r, c, a, .. } => ("circle".into(), vec![*x, *y, *r], *c, *a),
            Prim::Text { x, y, s, size, wt, c, a, .. } => (format!("text {s} {wt}"), vec![*x, *y, *size], *c, *a),
            Prim::Dashed { .. } | Prim::Area { .. } | Prim::AreaX { .. } | Prim::Mono { .. } | Prim::Diamond { .. } | Prim::Ring { .. } | Prim::Fill { .. } => unreachable!(),
        }
    }
    fn js_key(s: &Value) -> Vec<(String, Vec<f64>, Col, f64)> {
        let a = &s["a"];
        let g = |k: &str| a[k].as_str().map(|x| x.parse::<f64>().unwrap()).unwrap_or(0.0);
        let st = |k: &str| a[k].as_str();
        match s["tag"].as_str().unwrap() {
            "rect" => {
                let (c, al) = paint(st("fill").unwrap(), st("opacity").or(st("fill-opacity")));
                let mut v = vec![("rect".into(), vec![g("x"), g("y"), g("width"), g("height"), g("rx")], c, al)];
                if let Some(sc) = st("stroke") { let (c, al) = paint(sc, st("stroke-opacity")); v.push(("stroke".into(), vec![g("x"), g("y"), g("width"), g("height")], c, al)); }
                v
            }
            "line" => { let (c, al) = paint(st("stroke").unwrap(), None); vec![("line".into(), vec![g("x1"), g("y1"), g("x2"), g("y2"), st("stroke-dasharray").map_or(0.0, |_| 2.0)], c, al)] }
            "circle" => { let (c, al) = paint(st("fill").unwrap(), st("fill-opacity")); vec![("circle".into(), vec![g("cx"), g("cy"), g("r")], c, al)] }
            "text" => {
                let (c, al) = paint(st("fill").unwrap(), st("fill-opacity"));
                let wt = if g("font-weight") >= 600.0 { 700 } else { 400 }; // 500 = 400 글꼴(머리 주석)
                vec![(format!("text {} {wt}", s["text"].as_str().unwrap()), vec![g("x"), g("y"), g("font-size")], c, al)]
            }
            x => panic!("{x}"),
        }
    }

    /// 지금 화면의 실제 함수로 만든 정답지(compare/mc_js.mjs → fixture/mc_js.json · 같은 입력 mc_in.json)
    #[test]
    fn js_parity() {
        let fx = |f: &str| serde_json::from_str::<Value>(&std::fs::read_to_string(format!("{}/compare/fixture/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap();
        let (inp, js) = (fx("mc_in.json"), fx("mc_js.json"));
        let mut shapes = 0;
        for w in [404.0, 300.0] {
            for (d, j) in inp.as_array().unwrap().iter().zip(js[format!("w{w}")].as_array().unwrap()) {
                let ts = tiles(Some(d), "eth", w).unwrap();
                for (rows, jt) in ts.iter().zip(j["tiles"].as_array().unwrap()) {
                    let jr = jt["rows"].as_array().unwrap();
                    assert_eq!(rows.len(), jr.len());
                    for (r, q) in rows.iter().zip(jr) {
                        assert_eq!(r.name, q["name"].as_str().unwrap());
                        assert_eq!(r.val.as_deref(), q["val"].as_str(), "값 {} w={w}", r.name);
                        let cls = match r.tone { Some(Col::Good) => "mc-good", Some(Col::Bad) => "mc-bad", _ => "" };
                        if r.val.is_some() { assert_eq!(cls, q["cls"].as_str().unwrap(), "색 {}", r.name); }
                        assert_eq!((r.gw, r.gh), (q["w"].as_f64().unwrap(), q["h"].as_f64().unwrap()), "게이지 크기 {}", r.name);
                        let jk: Vec<_> = q["shapes"].as_array().unwrap().iter().flat_map(js_key).collect();
                        let rk: Vec<_> = r.g.iter().map(key).collect();
                        assert_eq!(rk.len(), jk.len(), "도형 수 {} w={w}", r.name);
                        for (a, b) in rk.iter().zip(&jk) {
                            assert!(a.0 == b.0 && a.2 == b.2 && (a.3 - b.3).abs() < 1e-9 && a.1.iter().zip(&b.1).all(|(x, y)| (x - y).abs() < 1e-9), "{} w={w}: {a:?} 대 {b:?}", r.name);
                        }
                        shapes += rk.len();
                    }
                }
            }
        }
        assert!(shapes > 200, "{shapes}");
        let wait: Vec<String> = js["wait"].as_array().unwrap().iter().map(|x| x["note"].as_str().unwrap().into()).collect();
        assert_eq!(tiles(None, "eth", 404.0).err().unwrap(), wait[0]);
        assert_eq!(tiles(Some(&serde_json::json!({"asset": "eth", "available": false, "error": "HTTP 502"})), "eth", 404.0).err().unwrap(), wait[1]);
    }

    #[test]
    fn layout_and_fmt() {
        assert_eq!((n(1234.5, 1), n(0.25, 1), n(7.0, 0), sg(Some(-0.04), 1, "bp")), ("1,234.5".into(), "0.3".into(), "7".into(), "−0.0bp".into()));
        let d = serde_json::json!({"asset": "eth", "available": true, "quad": {"key": "up_up"}, "flow": {"z30h": {"whale": 1.0}}});
        let v = scene(Some(&d), "eth", 404.0);
        // 줄 높이 = (128 − 11) / 4 = 29.25 · 둘째 칸 왼쪽 = (404 − 12)/2 + 12 = 208 · 고래 값 오른쪽 끝 = 404
        let tx: Vec<(f64, f64, String)> = v.iter().filter_map(|p| if let Prim::Text { x, y, s, .. } = p { Some((*x, *y, s.clone())) } else { None }).collect();
        assert!(tx.contains(&(208.0, 2.0 + 29.25 / 2.0 + 3.96, "고래".into())), "{tx:?}");
        assert!(tx.iter().any(|t| t.0 == 404.0 && t.2 == crate::fp::tnum("+1.0σ")));
        // 4분면: s = min(196/196, 29.25/32) → 높이가 정한다 · 켜진 칸 «신규 롱» 글자 굵게
        assert!(v.iter().any(|p| matches!(p, Prim::Text { s, wt: 700, size, .. } if s == "신규 롱" && (*size - 11.0 * 29.25 / 32.0).abs() < 1e-9)));
        assert_eq!(scene(Some(&serde_json::json!({"asset": "sol", "available": true})), "eth", 404.0).len(), 1, "다른 코인 응답 = 불러오는 중");
    }

    /// 1단 판 셋(mc::wide) 자리 = 원본 1440×900 실측 DOM(#mcBody 폭 1271 · 칸 409 × 3 · 사이 22): 제목 글 위 16 · «상태» 40.7 · 첫 줄 이름 68.2(상태 없는 판 42.2) · 줄 22 ·
    ///   값 오른쪽 끝 = 칸 끝 · 덧말 위 = 줄 끝 + 3 + 1(줄 15.39) · 판 높이 = 덧말 끝 + 8 · ④ 호가 막대 판(4 + 3 × 21) 아래 덧말 108.7
    #[test]
    fn wide_layout() {
        let d = serde_json::json!({"asset": "eth", "available": true, "lev": {"key": "long_crowd", "label": "롱 과밀 — x"}, "funding": {"bn_pct180": 0.86, "next_ms": 3.6e6 * 3.0},
            "basis": {"bp": -3.1, "pct7d": 0.8}, "oi": {"z30m": 0.1}, "flow": {"cvd30_z": -0.3, "z30h": {"whale": -0.5, "mid": -0.1, "retail": 0.0}, "taker_all": 0.92, "bn30": -169.0, "okx30": -1415.0},
            "ls": {"global": 2.7, "global_24h": 2.5, "top_pos": 1.85, "top_pos_24h": 1.9}, "quad": {"key": "dn_up"}, "mid": 1642.0,
            "book": {"sweep": {"bid": [12.3e3, 21.6e3, 35.2e3], "ask": [13.3e3, 21.2e3, 30.4e3]}, "bps": [25, 50, 100], "spread": 0.01, "bid25_pct": 0.24, "ask25_pct": 0.42}});
        let m = |s: &str, z: f64, _wt: u16, _mono: bool| s.chars().count() as f64 * z * 0.3; // 좁게(덧말이 한 줄에 들어가게)
        let (v, h) = wide(Some(&d), "eth", 1271.0, 0.0, 1, "ETH", &m);
        let base = |s: &str| v.iter().find_map(|p| match p { Prim::Text { x, y, s: t, .. } if t == s => Some((*x, *y)), _ => None }).unwrap_or_else(|| panic!("{s} 없음"));
        let asc = |z: f64| crate::mt::asc(z, false);
        assert_eq!(base("①"), (0.0, 16.0 + asc(12.0)), "제목(글자마다 -- 자간)");
        assert_eq!(base("상태"), (0.0, 40.7 + asc(12.0)));
        assert_eq!(base("펀딩 분위"), (0.0, 68.2 + asc(13.0)));
        assert_eq!(base("탑트레이더"), (0.0, 68.2 + 5.0 * 22.0 + asc(13.0)));
        assert_eq!(base("고래"), (431.0, 42.2 + asc(13.0)), "둘째 칸 = 409 + 22 · 상태 줄 없음");
        let v86 = crate::fp::tnum("86%");
        assert!((base(&v86).0 + m(&v86, 13.0, 700, false) - 409.0).abs() < 1e-9, "값 오른쪽 끝 = 칸 끝");
        let note = base("정산까지 3시간 0분 · 펀딩 OKX - / HL - · OI 0.00M + OKX 0.00M + HL - ETH");
        assert!((note.1 - (196.7 + 3.0 + 1.0 + asc(11.0))).abs() < 1e-9, "① 덧말 {note:?}");
        let sp = base("스프레드 $0.01 · 얇은 쪽 매수 24 · 매도 42분위");
        assert!((sp.0 - 862.0).abs() < 1e-9 && (sp.1 - (108.7 + 1.0 + asc(11.0))).abs() < 1e-9, "④ 덧말 {sp:?}");
        assert!((h - (199.7 + 15.39 + 8.0)).abs() < 1e-9, "높이 = ① 덧말 한 줄 끝 + 8: {h}");
        // 양성 대조: 칸 수 = floor((폭 + 22) / 322) -- 폭 900 이면 둘(③ 판이 둘째 줄로 가야 하지만 ponytail 로 한 줄)
        let (v2, _) = wide(Some(&d), "eth", 900.0, 0.0, 1, "ETH", &m);
        assert!(v2.iter().any(|p| matches!(p, Prim::Text { s, x, .. } if s == "고래" && (*x - 461.0).abs() < 1e-9)), "칸 (900 − 22) / 2 = 439 + 22");
        assert_eq!(wide(None, "eth", 1271.0, 0.0, 1, "ETH", &m).1, 20.0, "불러오는 중");
    }

    /// 1초마다 한 번 · 숨으면 안 묻는다 · 실패 = 불러오는 중
    #[test]
    fn strip_values() {
        let m = |s: &str, z: f64, _w: u16| s.chars().count() as f64 * z * 0.6;
        let d = serde_json::json!({"asset": "eth", "available": true, "oi": {"z30m": -3.2}, "flow": {"cvd30_z": -1.4, "z30h": {"whale": -2.8, "mid": -0.9, "retail": 0.0}}, "quad": {"key": "dn_dn"}});
        assert!(strip(Some(&d), "btc", &m).is_none(), "다른 코인 응답 = 안 그림");
        let (v, w, h) = strip(Some(&d), "eth", &m).unwrap();
        let tx: Vec<&str> = v.iter().filter_map(|p| if let Prim::Text { s, .. } = p { Some(s.as_str()) } else { None }).collect();
        for s in ["델타", "OI", "고래", "중형", "리테일", "롱정리"] { assert!(tx.contains(&s), "{s} {tx:?}"); }
        assert!(tx.contains(&crate::fp::tnum("−3.2σ").as_str()) && w > 100.0 && h == 38.0);
        // 밑줄: OI −3.2σ = 꽉(글 폭) · 중형 −0.9σ = 0.3 · 색 = OI 문턱 1.5 넘음 → Bad
        let bars: Vec<(f64, Col)> = v.iter().filter_map(|p| if let Prim::Rect { y, w, c, a, .. } = p { (*y == 27.0 && *a == 1.0).then_some((*w, *c)) } else { None }).collect();
        let full = m(&crate::fp::tnum("−3.2σ"), 12.5, 700);
        assert_eq!(bars[1], (r1(full), Col::Bad));
        assert!((bars[3].0 - r1(m(&crate::fp::tnum("−0.9σ"), 12.5, 700) * 0.3)).abs() < 1e-9 && bars[3].1 == Col::Bad, "{bars:?}");
    }
    #[test]
    fn poll() {
        use crate::feed::{Feed, Kind, Req, Source, Urls};
        let mut f = Feed::new("eth", "ETHUSDT", Source::Poll, Urls::default(), false);
        f.mc_only = true;
        for (t, hid) in [(1000.0, false), (1500.0, false), (2100.0, true), (2200.0, false), (2700.0, false)] { f.tick(t, hid, false); }
        let urls: Vec<_> = f.out.iter().map(|r| match r { Req::Get { kind: Kind::Mc, url } => url.clone(), _ => panic!("허브·풋프린트를 묻지 않는다") }).collect();
        assert_eq!(urls, vec!["/api/market-context?asset=eth"; 2]);
        f.on_mc(None);
        // 실패 응답엔 asset 이 없다 → 6426 «다른 코인 응답»과 같이 «불러오는 중…»(지금 화면도 같다 -- 지연 글은 서버가 asset 을 실은 실패만)
        assert!(matches!(&scene(f.mc.as_ref(), "eth", 404.0)[0], Prim::Text { s, .. } if s == "불러오는 중…"));
    }
}
