//! 12-07 주식·ETF 탭(eqs::on) 옵션 화면 -- 승인 시안 A(풋프린트 ⑥⑦⑧) · B2(Option 카드). 코인 탭은 부르지 않는다.
//! 12-07 원천 = Alpaca 무료 지연(rtcollect alpaca_chain → /api/gex currencies[SYM].options · src «Alpaca 지연» · eq 덧칸) → real().
//!   없거나 낡으면(그 본장 18시간 전보다 옛것) 예전처럼 «예시» 가짜 값(sample) -- 화면마다 «예시» 표시. 만기 일정(expiries)은 진짜 규칙(NYSE 달력 = eqs).
use crate::eqs;
use serde_json::Value;
use std::cell::RefCell;
use crate::fp::{Anchor, Clip, Col, Prim, Scene};

const OPT: Col = Col::Rgb(0x8f, 0xd0, 0xc8);
const YEL: Col = Col::Rgb(0xf0, 0xd0, 0x60);

/// 옵션 자료(기준가 둘레 행사가 · 감마 0~1 · 값 = 선물 가격 단위) -- 레벨이 없으면 NaN(그리지 않는다)
pub struct Ex { pub base: f64, pub step: f64, pub call_wall: f64, pub put_wall: f64, pub flip: f64, pub gp1: f64, pub gm1: f64, pub gm2: f64, pub em0: f64, pub ivs: [f64; 4],
    /// (행사가, 콜 감마, 풋 감마, 그 가격의 순 GEX −1~1) -- 높은 행사가부터
    pub ks: Vec<(f64, f64, f64, f64)>,
    /// 실제 자료(None = 예시)
    pub live: Option<Live> }
/// Alpaca 요약에서 온 것(sample 엔 없음)
pub struct Live { pub rec_ms: f64, pub ratio: f64, pub net: f64, pub long: bool, pub exps: Vec<(i64, f64)>, pub rr25: Option<f64>, pub vol_share: Option<f64>, pub gam_share: Option<f64> }

thread_local! { static GEX: RefCell<Option<Value>> = const { RefCell::new(None) }; }
/// /api/gex 를 받으면(opt::on_gex) -- 풋프린트 카드는 이 사본을 읽는다(한 화면 = 한 wasm 스레드)
pub fn set_gex(v: &Value) { GEX.with(|g| *g.borrow_mut() = Some(v.clone())); }

/// /api/gex 의 그 종목 options(Alpaca · 신선)를 Ex 로. cands = (봉 시각 초, 종가) -- 수집 시각 봉 종가 ÷ 원천 현재가 = 선물 환산 비(1% 안이면 1)
pub fn real(o: &Value, now_s: i64, cands: &[(i64, f64)], px: f64) -> Option<Ex> {
    if !o["src"].as_str().is_some_and(|s| s.starts_with("Alpaca")) { return None; }
    let rec = crate::data::iso_ms(o["recorded_at_utc"].as_str()?)?;
    if (rec / 1000.0) < session(now_s).map_or(now_s, |s| s.0) as f64 - 18.0 * 3600.0 { return None; }
    let idx = o["index"].as_f64().filter(|v| *v > 0.0)?;
    let rs = (rec / 1000.0) as i64;
    let at = cands.iter().rev().find(|c| c.0 <= rs && c.0 > rs - 900).map_or(px, |c| c.1);
    let r = at / idx;
    let r = if (r - 1.0).abs() < 0.01 { 1.0 } else { r }; // ponytail: QQQ·SPY 선물 괴리(<1%)는 무시 -- 행사가 600 이 601 로 찍히지 않게. SOXL 처럼 단위가 다르면 비례
    let n = |v: &Value| v.as_f64();
    let ks0: Vec<(f64, f64, f64)> = o["eq"]["k"].as_array()?.iter().filter_map(|k| Some((n(&k[0])?, n(&k[1])?, n(&k[2])?))).filter(|k| (k.0 / idx - 1.0).abs() <= 0.05).collect();
    let curve: Vec<(f64, f64)> = o["eq"]["curve"].as_array()?.iter().filter_map(|c| Some((n(&c[0])?, n(&c[1])?))).collect();
    if ks0.len() < 3 || curve.len() < 2 { return None; }
    let gm = ks0.iter().fold(1e-9f64, |m, k| m.max(k.1).max(k.2));
    let cm = curve.iter().fold(1e-9f64, |m, c| m.max(c.1.abs()));
    let net_at = |x: f64| { let j = curve.partition_point(|c| c.0 <= x).clamp(1, curve.len() - 1); let (a, b) = (curve[j - 1], curve[j]); a.1 + (b.1 - a.1) * ((x - a.0) / (b.0 - a.0)).clamp(0.0, 1.0) };
    let step = ks0.windows(2).map(|w| w[1].0 - w[0].0).fold(f64::MAX, f64::min) * r;
    let ks = ks0.iter().rev().map(|k| (k.0 * r, k.1 / gm, k.2 / gm, net_at(k.0) / cm)).collect();
    let lv = |side: &str, i: usize| n(&o["gex"][side][i][0]).map_or(f64::NAN, |k| k * r);
    let cmv = |d: &str| n(&o["cm"][d]["atm"]); // 고정 만기 IV(%) -- {atm, rr, bf}
    let exps: Vec<(i64, f64)> = o["expiries"].as_array()?.iter().filter_map(|e| Some(((n(&e["exp_ms"])? / 1000.0) as i64, n(&e["atm_iv"])?))).filter(|e| e.0 > now_s).collect();
    // 고정 만기 cm 은 25Δ 날개가 받은 범위(±30%) 안이어야 나온다 -- SOXL(IV ~200%)은 7일만 → 빈 칸은 만기별 ATM IV 를 남은 날로 선형 보간(양끝 = 가장 가까운 만기)
    let pts: Vec<(f64, f64)> = exps.iter().map(|e| ((e.0 - now_s) as f64 / 86400.0, e.1)).collect();
    if pts.is_empty() { return None; }
    let at_day = |d: f64| { let j = pts.partition_point(|p| p.0 <= d); if j == 0 { pts[0].1 } else if j == pts.len() { pts[j - 1].1 } else { let (a, b) = (pts[j - 1], pts[j]); a.1 + (b.1 - a.1) * (d - a.0) / (b.0 - a.0) } };
    let ivs = [("1", 1.0), ("7", 7.0), ("30", 30.0), ("60", 60.0)].map(|(k, d)| cmv(k).unwrap_or_else(|| at_day(d)));
    let rr25 = n(&o["cm"]["7"]["rr"]); // 7일 고정 만기 25Δ 콜−풋
    let g = &o["gamma"];
    Some(Ex { base: idx * r, step, call_wall: lv("pos", 0), put_wall: lv("neg", 0), flip: n(&g["flip"]).map_or(f64::NAN, |f| f * r), gp1: lv("pos", 1), gm1: lv("neg", 1), gm2: lv("neg", 2),
        em0: ivs[0] / 100.0 / 252f64.sqrt(), ivs, ks,
        live: Some(Live { rec_ms: rec, ratio: r, net: n(&g["net"]).unwrap_or(0.0), long: g["regime"] == "long", exps, rr25,
            vol_share: n(&o["eq"]["front"]["vol_share"]), gam_share: n(&o["eq"]["front"]["gamma_share"]) }) })
}
fn usd(v: f64) -> String { let a = v.abs(); format!("{}${}", if v >= 0.0 { "+" } else { "−" }, if a >= 1e9 { format!("{}B", fx(a / 1e9, 1)) } else { format!("{}M", fx(a / 1e6, 0)) }) }

/// asset = 탭(soxl = 3배 ETF -- 예상 폭·IV 를 키운다)
pub fn sample(px: f64, asset: &str) -> Ex {
    let step = [0.5, 1.0, 2.5, 5.0].into_iter().find(|s| *s >= px * 0.0012).unwrap_or(5.0);
    let base = (px / (step * 5.0)).round() * step * 5.0; // 5칸 단위 -- 가격이 조금 움직여도 레벨이 안 따라온다(실제 미결제도 장중 고정)
    let k = |n: f64| base + n * step; // 레벨 = 행사가 칸 수(가격 % 로 두면 칸이 굵은 SOXL 에서 레벨이 한 칸에 겹친다)
    let (cw, pw, fl) = (k(6.0), k(-9.0), k(-4.0));
    let lev = if asset == "soxl" { 3.0 } else { 1.0 };
    let z = |s: f64, c: f64, w: f64| (-((s - c) / (w * step)).powi(2)).exp();
    let raw: Vec<(f64, f64, f64)> = (-16..=16).rev().map(|i| { let s = base + i as f64 * step; (s, 0.12 + 0.8 * z(s, cw, 2.5) + 0.25 * z(s, base, 4.0), 0.06 + 0.9 * z(s, pw, 3.0) + 0.3 * z(s, fl, 2.0)) }).collect();
    let net: Vec<f64> = raw.iter().map(|a| raw.iter().map(|b| (b.1 - b.2) * z(a.0, b.0, 3.0)).sum()).collect();
    let nm = net.iter().fold(1e-9f64, |m, v| m.max(v.abs()));
    Ex { base, step, call_wall: cw, put_wall: pw, flip: fl, gp1: k(3.0), gm1: k(-6.0), gm2: k(-11.0), em0: 0.008 * lev, ivs: [16.8, 17.4, 18.1, 19.0].map(|v| v * lev),
         ks: raw.iter().zip(net).map(|(r, n)| (r.0, r.1, r.2, n / nm)).collect(), live: None }
}

// ── 만기 일정(진짜 규칙 · 뉴욕 16:00) ──
fn ymd(d: i64) -> (i64, i64, i64) { // 날 번호 → 연·월·일(opt.rs kst 와 같은 식)
    let z = d + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + if m <= 2 { 1 } else { 0 }, m, doy - (153 * mp + 2) / 5 + 1)
}
fn wd(d: i64) -> i64 { (d + 4).rem_euclid(7) }
fn third_fri(y: i64, m: i64) -> i64 { let d1 = crate::mt::days_civil(y, m, 1); d1 + (5 - wd(d1)).rem_euclid(7) + 14 }
fn add_m(y: i64, m: i64, k: i64) -> (i64, i64) { let n = y * 12 + m - 1 + k; (n.div_euclid(12), n.rem_euclid(12) + 1) }
/// (뉴욕 날 번호, 종류) -- 종류: 0 = 0DTE · 1 = 주간 · 2 = 월물 · 3 = 분기(3·6·9·12월 · 트리플 위칭) · 4 = VIX(다음 달 셋째 금 − 30일 · 수)
/// 같은 날은 한 줄(월물·분기가 0DTE·주간을 덮는다). ponytail: 금요일 휴장이면 목요일로 당기는 규칙은 안 넣음(2026~27 표에 해당 날 없음)
pub fn expiries(asset: &str, now: i64) -> Vec<(i64, u8)> {
    let (d, _) = eqs::ny(now);
    let after = |dd: i64| eqs::utc(dd, 960) > now;
    let (y, m, _) = ymd(d);
    let mut v: Vec<(i64, u8)> = vec![];
    if asset != "soxl" { if let Some(dd) = (0..12).map(|k| d + k).find(|&dd| eqs::close_min(dd).is_some() && after(dd)) { v.push((dd, 0)); } } // SOXL = 매일 만기 없음(주간만)
    let fri = (0..8).map(|k| d + k).find(|&dd| wd(dd) == 5 && after(dd)).unwrap();
    if !v.iter().any(|e| e.0 == fri) { v.push((fri, 1)); }
    for dd in (0..4).map(|k| { let (yy, mm) = add_m(y, m, k); third_fri(yy, mm) }).filter(|&dd| after(dd)).take(2) {
        let kd = if ymd(dd).1 % 3 == 0 { 3 } else { 2 };
        match v.iter_mut().find(|e| e.0 == dd) { Some(e) => e.1 = kd, None => v.push((dd, kd)) }
    }
    if let Some(vx) = (0..3).map(|k| { let (yy, mm) = add_m(y, m, k + 1); third_fri(yy, mm) - 30 }).find(|&dd| after(dd)) { v.push((vx, 4)); }
    v
}
const WD: [&str; 7] = ["일", "월", "화", "수", "목", "금", "토"];
fn md(d: i64) -> String { let (_, m, dd) = ymd(d); format!("{m:02}-{dd:02}({})", WD[wd(d) as usize]) }
fn kind_ko(k: u8) -> &'static str { ["0DTE", "주간", "월물", "분기", "VIX", "일간"][k as usize] }

/// 지금 본장(또는 마지막 본장)의 (개장 UTC 초, 마감 UTC 초)
fn session(now: i64) -> Option<(i64, i64)> {
    let (d, _) = eqs::ny(now);
    (0..12).filter_map(|k| eqs::close_min(d - k).map(|c| (eqs::utc(d - k, 570), eqs::utc(d - k, c)))).find(|s| s.0 <= now)
}
/// 그 본장의 실현 반폭 비율((고 − 저) / 2 / 첫 봉 시가) -- 봉 = (시각, 시가, 고가, 저가)
fn realized(cs: &[(i64, f64, f64, f64)], now: i64) -> Option<f64> {
    let (o, c) = session(now)?;
    let s: Vec<_> = cs.iter().filter(|q| q.0 >= o && q.0 < c).collect();
    let (hi, lo) = s.iter().fold((f64::MIN, f64::MAX), |a, q| (a.0.max(q.2), a.1.min(q.3)));
    (s.len() >= 2).then(|| (hi - lo) / 2.0 / s[0].1)
}

fn pctx(p: f64, base: f64) -> String { let v = (p / base - 1.0) * 100.0; format!("{}{}%", if v >= 0.0 { "+" } else { "−" }, crate::data::to_fixed(v.abs(), 1)) }
fn pxs(v: f64, step: f64) -> String { crate::data::to_fixed(v, if step < 1.0 { 1 } else { 0 }) }
fn fx(v: f64, d: usize) -> String { crate::data::to_fixed(v, d) }

// ── 그리기 도우미 ──
#[allow(clippy::too_many_arguments)]
fn tx(v: &mut Vec<Prim>, x: f64, y: f64, s: impl Into<String>, z: f64, wt: u16, c: Col, an: Anchor) { v.push(Prim::Text { x, y, s: s.into(), size: z, wt, c, a: 1.0, anchor: an, halo: false, clip: Clip::No }); }
#[allow(clippy::too_many_arguments)]
fn mo(v: &mut Vec<Prim>, x: f64, y: f64, s: impl Into<String>, z: f64, wt: u16, c: Col, an: Anchor) { v.push(Prim::Mono { x, y, s: s.into(), size: z, wt, c, a: 1.0, anchor: an, halo: false, clip: Clip::No }); }
fn rc(v: &mut Vec<Prim>, x: f64, y: f64, w: f64, h: f64, c: Col, a: f64, rx: f64) { v.push(Prim::Rect { x, y, w, h, c, a, rx, clip: Clip::No }); }
fn sr(v: &mut Vec<Prim>, x: f64, y: f64, w: f64, h: f64, c: Col, a: f64) { v.push(Prim::StrokeRect { x, y, w, h, c, a, lw: 1.0, clip: Clip::No }); }
fn hline(x0: f64, x1: f64, y: f64, c: Col, a: f64, dash: Option<(f64, f64)>, clip: Clip) -> Prim {
    let pts = vec![[x0, y], [x1, y]];
    match dash { Some((on, off)) => Prim::Dashed { pts, c, a, lw: 1.0, on, off, clip }, None => Prim::Line { pts, c, a, lw: 1.2, dash: None, clip } }
}
/// 등급 꼬리표(테 상자 · 위 y) → 폭
fn tag(v: &mut Vec<Prim>, m: crate::opt::Measure, x: f64, y: f64, s: &str, c: Col) -> f64 {
    let w = m(s, 10.0, 700, false) + 12.0;
    rc(v, x, y, w, 16.0, c, 0.12, 3.0);
    sr(v, x, y, w, 16.0, c, 0.6);
    tx(v, x + 6.0, y + 11.5, s, 10.0, 700, c, Anchor::Start);
    w
}

/// 폭 w 에 맞춰 낱말 단위로 줄바꿈해 그린다 → 줄 수
#[allow(clippy::too_many_arguments)]
fn wrap(v: &mut Vec<Prim>, m: crate::opt::Measure, x: f64, y: f64, w: f64, s: &str, z: f64, wt: u16, c: Col, lh: f64) -> f64 {
    let (mut line, mut n) = (String::new(), 0.0);
    for word in s.split_inclusive(' ') {
        if !line.is_empty() && m(&format!("{line}{word}"), z, wt, false) > w { tx(v, x, y + n * lh, line.trim_end(), z, wt, c, Anchor::Start); line.clear(); n += 1.0; }
        line += word;
    }
    tx(v, x, y + n * lh, line.trim_end(), z, wt, c, Anchor::Start);
    n + 1.0
}

/// B2 Option 카드(주식·ETF) -- opt::card 가 eqs::on 이면 여기로 온다.
/// 격자: 머리(원천 줄) · A 타일 5 · 아래 = B 행사가별 감마(왼 .58) | C 만기별 예상 폭 · D IV 기간구조·스큐 · 뺀 것(오른쪽)
pub fn card(i: &crate::opt::In, w: f64, m: crate::opt::Measure) -> crate::opt::Out {
    let mut v = vec![];
    let now_s = (i.now / 1000.0) as i64;
    let px = i.price.filter(|p| *p > 0.0).or(i.candles.last().map(|c| c.1)).unwrap_or(0.0);
    let (x1, cw) = (17.0, w - 34.0);
    let ph = crate::plain() && w <= 420.0; // 앱(폰 폭): 타일 → 감마 → 예상 폭 → 기간구조 → 뺀 것을 한 줄로 쌓는다(글은 줄이거나 줄바꿈)
    let hx = if ph { x1 } else { 35.0 };
    let y0 = 72.0 + i.hd;
    rc(&mut v, x1, y0 - 1.0, cw, 1.0, Col::SoftLine, 1.0, 0.0);
    let hy = 42.5 + i.hd / 2.0 + 4.3;
    let o = i.gex.map(|g| &g["currencies"][i.asset.to_uppercase().as_str()]["options"]).filter(|o| o.is_object());
    let ex = o.and_then(|o| real(o, now_s, i.candles, px)).unwrap_or_else(|| sample(px, i.asset));
    let hm = |ms: f64| { let s = ((ms - i.tz * 60e3) / 1000.0).floor() as i64; format!("{:02}:{:02}", s.rem_euclid(86400) / 3600, s.rem_euclid(3600) / 60) };
    let sym = i.asset.to_uppercase();
    match &ex.live {
        Some(l) => {
            let r = if l.ratio != 1.0 { format!(" · 선물 환산 ×{}", fx(l.ratio, 4)) } else { String::new() };
            tx(&mut v, hx, hy, if ph { format!("{sym} 옵션 · Alpaca 지연 · {} 기준{r}", hm(l.rec_ms)) } else { format!("{sym} 옵션 · Alpaca 지연(추정 시세) · {} 기준 · 미결제 = 전일 OCC 확정분(장중 고정 → 레벨은 하루 동안 거의 안 움직이고 가격만 움직인다){r}", hm(l.rec_ms)) }, 12.0, 400, Col::Muted, Anchor::Start);
        }
        None => {
            let last = o.filter(|o| o["src"].as_str().is_some_and(|s| s.starts_with("Alpaca"))).and_then(|o| crate::data::iso_ms(o["recorded_at_utc"].as_str()?));
            let head = match last { Some(t) => format!("{sym} 옵션 · Alpaca 끊김(마지막 {} {}) · ", md(eqs::ny((t / 1000.0) as i64).0), hm(t)), None => format!("{sym} 옵션 · 원천 기다리는 중 · ") };
            tx(&mut v, hx, hy, head.as_str(), 12.0, 400, Col::Muted, Anchor::Start);
            tag(&mut v, m, hx + m(&head, 12.0, 400, false) + 4.0, hy - 11.5, if ph { "예시 값" } else { "값은 전부 예시 — 실제 아님" }, Col::Amber);
        }
    }
    if px <= 0.0 {
        tx(&mut v, x1, y0 + 20.0, "가격 불러오는 중…", 11.0, 400, Col::Muted, Anchor::Start);
        return crate::opt::Out { html: v, svgs: vec![], h: y0 + 40.0 };
    }
    let st = ex.step;
    let cs: Vec<(i64, f64, f64, f64)> = i.candles.iter().map(|c| (c.0, c.1, c.1, c.1)).collect();
    let real = realized(&cs, now_s);
    let exps = expiries(i.asset, now_s);
    let (d_now, _) = eqs::ny(now_s);
    let day = |dd: i64| if dd == d_now { "오늘".to_string() } else { md(dd) };
    // ── A: 타일 5 ──
    let (ty, th, gap) = (y0 + 12.0, 112.0, 14.0);
    let tw = if ph { cw } else { (cw - 4.0 * gap) / 5.0 };
    let tile = |v: &mut Vec<Prim>, k: usize, title: &str| {
        let (x, ty) = if ph { (x1, ty + k as f64 * (th + gap)) } else { (x1 + k as f64 * (tw + gap), ty) };
        rc(v, x, ty, tw, th, Col::White, 0.035, 10.0);
        sr(v, x, ty, tw, th, Col::SoftLine, 1.0);
        tx(v, x + 14.0, ty + 22.0, title, 11.0, 400, Col::Muted, Anchor::Start);
        (x + 14.0, ty)
    };
    let long = ex.live.as_ref().map_or(px >= ex.flip, |l| l.long);
    let (x, ty) = tile(&mut v, 0, "감마 국면 · 순 GEX(1% 움직일 때)");
    tx(&mut v, x, ty + 52.0, if long { "롱감마" } else { "숏감마" }, 24.0, 800, if long { Col::Good } else { Col::Amber }, Anchor::Start);
    let flip = if ex.flip.is_nan() { "플립 없음(±30% 안)".to_string() } else { format!("플립 {} ({})", pxs(ex.flip, st), pctx(ex.flip, px)) };
    let net = ex.live.as_ref().map_or_else(|| format!("{}$2.1B", if long { "+" } else { "−" }), |l| usd(l.net));
    mo(&mut v, x, ty + 74.0, format!("{flip} · 순 {net}/1%"), 11.5, 700, Col::Text, Anchor::Start);
    tag(&mut v, m, x, ty + 84.0, "후보 · SPX 일봉 고저폭 근거", Col::Good);
    let near = if exps.first().is_some_and(|e| e.1 == 0) { "0DTE" } else { "가까운 만기" }; // SOXL = 매일 만기 없음
    let (x, ty) = tile(&mut v, 1, &format!("오늘 예상 폭 · {near} 등가 스트래들"));
    tx(&mut v, x, ty + 52.0, format!("±{}%", fx(ex.em0 * 100.0, 2)), 24.0, 800, OPT, Anchor::Start);
    let c0 = eqs::rth_close().unwrap_or(ex.base);
    mo(&mut v, x, ty + 74.0, format!("{} ~ {}{}", fx(c0 * (1.0 - ex.em0), 1), fx(c0 * (1.0 + ex.em0), 1),
        real.map_or(String::new(), |r| format!(" · 실현 = 예상의 {}%", (r / ex.em0 * 100.0).round()))), 11.5, 700, Col::Text, Anchor::Start);
    tag(&mut v, m, x, ty + 84.0, "검증된 축 · 크기", Col::Good);
    let (x, ty) = tile(&mut v, 2, "주요 레벨(근처) · 거리");
    let maxg = ex.ks.iter().fold((0.0, 0.0), |a, k| if k.1 + k.2 > a.1 { (k.0, k.1 + k.2) } else { a }).0;
    let lvl = |p: f64| if p.is_nan() { "-".to_string() } else { format!("{} {}", pxs(p, st), pctx(p, px)) };
    mo(&mut v, x, ty + 50.0, format!("콜벽 {} · 플립 {}", lvl(ex.call_wall), lvl(ex.flip)), 12.0, 700, Col::Good, Anchor::Start);
    mo(&mut v, x, ty + 72.0, format!("풋벽 {} · 최대 감마 {}", lvl(ex.put_wall), pxs(maxg, st)), 12.0, 700, Col::Bad, Anchor::Start);
    tag(&mut v, m, x, ty + 84.0, "미검정 · 위치 참고", Col::Muted);
    let (x, ty) = tile(&mut v, 3, if exps.first().is_some_and(|e| e.1 == 0) { "0DTE 몫" } else { "가까운 만기 몫" });
    let shp = |v: Option<f64>| v.map_or("-".into(), |v| format!("{}%", (v * 100.0).round()));
    let (vs, gs) = ex.live.as_ref().map_or(("48%".into(), "31%".into()), |l| (shp(l.vol_share), shp(l.gam_share)));
    tx(&mut v, x, ty + 52.0, vs, 24.0, 800, Col::Text, Anchor::Start);
    tx(&mut v, x, ty + 74.0, if ph { format!("가까운 만기 거래량 몫 · 감마의 {gs}가 만기에 사라짐") } else { format!("{} 거래량 중 가까운 만기 · 감마의 {gs}가 만기 16:00 에 사라짐", if ex.live.is_some() { "마지막 거래일" } else { "오늘" }) }, 11.0, 400, Col::Text, Anchor::Start);
    tag(&mut v, m, x, ty + 84.0, "서술용", Col::Muted);
    let (x, ty) = tile(&mut v, 4, "만기 일정 · 옵션 일정은 이 카드에만(뉴욕 시각)");
    for (k, (dd, kd)) in exps.iter().take(4).enumerate() {
        let s = match kd { 0 => format!("{} 16:00 0DTE 만기", day(*dd)), 3 => format!("{} 분기 만기(트리플 위칭)", day(*dd)), _ => format!("{} {} 만기", day(*dd), kind_ko(*kd)) };
        tx(&mut v, x, ty + 44.0 + k as f64 * 17.0, s, 11.5, 700, if *kd == 0 || *kd == 3 { Col::Amber } else { Col::Text }, Anchor::Start);
    }
    // ── 아래 줄 ──
    let by = ty + th + 20.0;
    let bh = if ph { 540.0 } else { i.lad.max(560.0) };
    let lw = if ph { cw } else { (cw * 0.58).floor() };
    let (rx, rw) = if ph { (x1, cw) } else { (x1 + lw + 20.0, cw - lw - 20.0) };
    let panel = |v: &mut Vec<Prim>, x: f64, y: f64, w: f64, h: f64| { rc(v, x, y, w, h, Col::White, 0.025, 10.0); sr(v, x, y, w, h, Col::SoftLine, 1.0); };
    // B 행사가별 감마
    panel(&mut v, x1, by, lw, bh);
    let (bx, bw) = (x1 + 16.0, lw - 32.0);
    tx(&mut v, bx, by + 27.0, "행사가별 감마 노출", 13.0, 700, Col::Text, Anchor::Start);
    let mut cx = bx + m("행사가별 감마 노출", 13.0, 700, false) + 14.0;
    let on = if ex.live.is_some() { 2 } else { 0 }; // 실자료 eq.k = 전 만기 합
    for (k, s) in ["오늘 0DTE", "7일 안", "전 만기"].iter().enumerate() { // ponytail: 단추 모양만(만기별 판은 아직 안 받는다) -- 필요하면 요약 eq 에 만기별 k 를 싣고 opt::scope_click 처럼 누르기
        let sw = m(s, 11.0, 700, false) + 18.0;
        rc(&mut v, cx, by + 13.0, sw, 20.0, if k == on { OPT } else { Col::White }, if k == on { 0.18 } else { 0.05 }, 10.0);
        tx(&mut v, cx + 9.0, by + 27.0, *s, 11.0, 700, if k == on { OPT } else { Col::Muted }, Anchor::Start);
        cx += sw + 6.0;
    }
    if ph { tx(&mut v, bx, by + 50.0, "채움 = 콜 · 테 = 풋 · 노란 선 = 가격별 순 GEX", 11.0, 400, Col::Muted, Anchor::Start); }
    else { tx(&mut v, cx + 8.0, by + 27.0, "채움 = 콜 · 테 = 풋 · 노란 선 = 가격별 순 GEX(가격이 거기 가면 국면이 어떻게 되나)", 11.0, 400, Col::Muted, Anchor::Start); }
    let (gy0, gy1) = if ph { (by + 86.0, by + bh - 54.0) } else { (by + 62.0, by + bh - 40.0) };
    let (ptop, pbot) = (ex.ks[0].0 + st / 2.0, ex.ks[ex.ks.len() - 1].0 - st / 2.0); // 가격 축(실제 행사가는 칸이 고르지 않을 수 있다)
    let rh = (gy1 - gy0) * st / (ptop - pbot);
    let every = (13.0 / rh).ceil().max(1.0) as i64; // 행사가 글자 솎기(실자료 SPY ±5% ≈ 70줄)
    let lab_w = 48.0;
    let ax = bx + lab_w + (bw - lab_w) * 0.30;
    let (bar_r, bar_l) = (bw * 0.30, ax - bx - lab_w - 8.0);
    let (nx0, nx1) = (bx + bw * 0.70, bx + bw * 0.92);
    let nz = (nx0 + nx1) / 2.0;
    tx(&mut v, ax - 6.0, gy0 - 10.0, "← 풋 감마", 10.0, 400, Col::Muted, Anchor::End);
    tx(&mut v, ax + 6.0, gy0 - 10.0, "콜 감마 →", 10.0, 400, Col::Muted, Anchor::Start);
    tx(&mut v, nz, gy0 - 10.0, if ph { "숏 ← 순 GEX → 롱" } else { "순 GEX: 숏감마 ← 0 → 롱감마" }, 10.0, 700, YEL, Anchor::Middle);
    let ya = |p: f64| gy0 + (ptop - p) / (ptop - pbot) * (gy1 - gy0);
    let mut curve = vec![];
    for (s, c, p, net) in &ex.ks {
        let y = ya(*s);
        if ((s / st).round() as i64).rem_euclid(every) == 0 { mo(&mut v, bx, y + 4.0, pxs(*s, st), 10.5, 400, Col::Muted, Anchor::Start); }
        let h = (rh * 0.62).clamp(3.0, 9.0);
        rc(&mut v, ax, y - h / 2.0, c * bar_r, h, Col::Good, 0.85, 0.0);
        sr(&mut v, ax - p * bar_l, y - h / 2.0, p * bar_l, h, Col::Bad, 0.9);
        curve.push([nz + net * (nx1 - nx0) / 2.0, y]);
    }
    v.push(Prim::Dashed { pts: vec![[nz, gy0 - 4.0], [nz, gy1]], c: Col::Muted, a: 0.5, lw: 1.0, on: 2.0, off: 3.0, clip: Clip::No });
    v.push(Prim::Line { pts: curve, c: YEL, a: 0.95, lw: 1.5, dash: None, clip: Clip::No });
    for (p, s, c, dash) in [(ex.call_wall, format!("콜벽 {}", pxs(ex.call_wall, st)), Col::Good, None), (ex.flip, format!("플립 {}", pxs(ex.flip, st)), YEL, Some((2.0, 3.0))),
                            (ex.put_wall, format!("풋벽 {}", pxs(ex.put_wall, st)), Col::Bad, None), (px, format!("지금 {}", fx(px, 2)), Col::Text, Some((4.0, 3.0)))] {
        if p.is_nan() { continue; }
        let y = ya(p).clamp(gy0, gy1);
        v.push(hline(bx + lab_w, bx + bw, y, c, 0.7, dash, Clip::No));
        tx(&mut v, bx + bw, y - 4.0, s, 10.5, 700, c, Anchor::End);
    }
    if ph { wrap(&mut v, m, bx, by + bh - 30.0, bw, "레벨은 반응이 커지거나 줄 수 있는 자리까지만 말한다 — 지지·저항·자석으로 읽지 않는다", 10.5, 400, Col::Muted, 14.0); }
    else { tx(&mut v, bx, by + bh - 14.0, "레벨은 «여기서 반응이 커지거나 줄 수 있는 자리»까지만 말한다 — 지지·저항·자석으로 읽지 않는다(ETH 행사가 자석 검정 표본외 동전 09-20)", 11.0, 400, Col::Muted, Anchor::Start); }
    // C 만기별 예상 폭
    let (ch, cy) = if ph { (62.0 + 4.0 * 44.0, by + bh + 14.0) } else { (204.0, by) };
    panel(&mut v, rx, cy, rw, ch);
    let (qx, qw) = (rx + 16.0, rw - 32.0);
    tx(&mut v, qx, cy + 27.0, "만기별 예상 폭", 13.0, 700, Col::Text, Anchor::Start);
    tag(&mut v, m, qx + m("만기별 예상 폭", 13.0, 700, false) + 10.0, cy + 15.0, "검증된 축 · 크기", Col::Good);
    let colx = [qx, qx + qw * 0.40, qx + qw * 0.56, qx + qw * 0.75, qx + qw];
    if !ph { for (k, h) in ["만기", "남은 시간", "등가 IV", "예상 폭 ±1σ", "가격 범위"].iter().enumerate() { tx(&mut v, colx[k], cy + 54.0, *h, 10.5, 400, Col::Muted, if k == 0 { Anchor::Start } else { Anchor::End }); }
    rc(&mut v, qx, cy + 61.0, qw, 1.0, Col::SoftLine, 1.0, 0.0); }
    let rows: Vec<(i64, u8, f64)> = match &ex.live {
        Some(l) => l.exps.iter().take(4).map(|&(t, iv)| { let dd = eqs::ny(t).0; (dd, exps.iter().find(|e| e.0 == dd && e.1 != 4).map_or(if wd(dd) == 5 { 1 } else { 5 }, |e| e.1), iv) }).collect(),
        None => exps.iter().filter(|e| e.1 != 4).take(4).enumerate().map(|(k, e)| (e.0, e.1, ex.ivs[k])).collect(),
    };
    for (k, &(dd, kd, iv)) in rows.iter().enumerate() {
        let (dd, kd) = (&dd, &kd);
        let y = cy + 84.0 + k as f64 * 29.0;
        let left = (eqs::utc(*dd, 960) - now_s) as f64 / 86400.0;
        let em = iv / 100.0 * (left.max(0.57) / 252.0).sqrt();
        let lefts = if left < 1.0 { format!("{}h", fx(left * 24.0, 1)) } else { format!("{}일", fx(left, 1)) };
        if ph { // 두 줄: 만기 · 예상 폭 / 남은 시간 · IV · 가격 범위
            let y = cy + 64.0 + k as f64 * 44.0;
            mo(&mut v, qx, y, format!("{} {}", day(*dd), kind_ko(*kd)), 12.0, 700, if *kd == 0 || *kd == 3 { Col::Amber } else { Col::Text }, Anchor::Start);
            mo(&mut v, qx + qw, y, format!("±{}%", fx(em * 100.0, 2)), 12.0, 700, OPT, Anchor::End);
            mo(&mut v, qx, y + 17.0, format!("남은 {lefts} · IV {} · {} ~ {}", fx(iv, 1), fx(px * (1.0 - em), 1), fx(px * (1.0 + em), 1)), 10.5, 400, Col::Muted, Anchor::Start);
            continue;
        }
        mo(&mut v, colx[0], y, format!("{} {}", day(*dd), kind_ko(*kd)), 11.5, 700, if *kd == 0 || *kd == 3 { Col::Amber } else { Col::Text }, Anchor::Start);
        mo(&mut v, colx[1], y, lefts, 11.5, 400, Col::Text, Anchor::End);
        mo(&mut v, colx[2], y, fx(iv, 1), 11.5, 400, Col::Text, Anchor::End);
        mo(&mut v, colx[3], y, format!("±{}%", fx(em * 100.0, 2)), 11.5, 700, OPT, Anchor::End);
        mo(&mut v, colx[4], y, format!("{} ~ {}", fx(px * (1.0 - em), 1), fx(px * (1.0 + em), 1)), 11.5, 400, Col::Text, Anchor::End);
    }
    // D IV 기간구조 · 스큐
    let (dy, dh) = (if ph { by + bh + 14.0 } else { by } + ch + 14.0, if ph { 296.0 } else { 214.0 });
    panel(&mut v, rx, dy, rw, dh);
    let dtw = m("IV 기간구조 · 스큐", 13.0, 700, false);
    tx(&mut v, qx, dy + 27.0, "IV 기간구조 · 스큐", 13.0, 700, Col::Text, Anchor::Start);
    if ph { tag(&mut v, m, qx, dy + 38.0, "기간구조 역전 = 후보(ETH 통과 · 주식 미검정)", Col::Amber); }
    else { let tw2 = tag(&mut v, m, qx + dtw + 10.0, dy + 15.0, "기간구조 역전 = 후보(ETH 통과 · 주식 미검정)", Col::Amber);
        tx(&mut v, qx + dtw + 18.0 + tw2, dy + 27.0, "Macro 에서 옮겨 옴(VIX·VIX3M 대신 이 종목 IV)", 10.5, 400, Col::Muted, Anchor::Start); }
    let (gx0, gx1, gyt, gyb) = if ph { (qx + 14.0, qx + qw - 14.0, dy + 90.0, dy + 186.0) } else { (qx + 14.0, qx + qw * 0.56, dy + 72.0, dy + dh - 40.0) };
    let tdays = [0.0, 7.0, 30.0, 60.0];
    let ivt = if ex.live.is_some() { ex.ivs } else { [ex.ivs[0], ex.ivs[1], ex.ivs[2], ex.ivs[3] * 1.03] };
    let (ilo, ihi) = ivt.iter().fold((f64::MAX, f64::MIN), |a, v| (a.0.min(*v), a.1.max(*v)));
    let (ilo, ihi) = if ex.live.is_some() { (ilo - (ihi - ilo).max(1.0) * 0.15, ihi + (ihi - ilo).max(1.0) * 0.15) } else { (ex.ivs[0] * 0.92, ex.ivs[0] * 1.22) };
    let gxa = |d: f64| gx0 + d.sqrt() / 60f64.sqrt() * (gx1 - gx0);
    let gya = |iv: f64| gyb - (iv - ilo) / (ihi - ilo) * (gyb - gyt);
    if ex.live.is_none() { v.push(Prim::Dashed { pts: tdays.iter().zip(ivt).map(|(d, iv)| [gxa(*d), gya(iv - 0.6)]).collect(), c: Col::Muted, a: 0.7, lw: 1.0, on: 3.0, off: 3.0, clip: Clip::No }); }
    v.push(Prim::Line { pts: tdays.iter().zip(ivt).map(|(d, iv)| [gxa(*d), gya(iv)]).collect(), c: OPT, a: 1.0, lw: 1.6, dash: None, clip: Clip::No });
    for (d, iv) in tdays.iter().zip(ivt) {
        v.push(Prim::Circle { x: gxa(*d), y: gya(iv), r: 2.5, c: OPT, a: 1.0, clip: Clip::No });
        mo(&mut v, gxa(*d), gya(iv) - 8.0, fx(iv, 1), 10.0, 400, OPT, Anchor::Middle);
    }
    for (d, s) in tdays.iter().zip(["0D", "7D", "30D", "60D"]) { mo(&mut v, gxa(*d), gyb + 20.0, s, 10.0, 400, Col::Muted, Anchor::Middle); }
    if ex.live.is_none() { tx(&mut v, gx1, gyb + 6.0, "점선 = 5일 전", 10.0, 400, Col::Muted, Anchor::End); }
    let (sx, dy) = if ph { (qx, dy + 158.0) } else { (qx + qw * 0.62, dy) }; // 폰: 글은 그림 아래
    let sl = ex.ivs[1] - ex.ivs[2];
    let sg = |x: f64| format!("{}{}", if x >= 0.0 { "+" } else { "−" }, fx(x.abs(), 1));
    tx(&mut v, sx, dy + 74.0, if sl <= 0.0 { "기울기 정상(콘탱고)" } else { "기울기 역전(백워데이션)" }, 12.5, 700, if sl <= 0.0 { Col::Good } else { Col::Amber }, Anchor::Start);
    mo(&mut v, sx, dy + 98.0, format!("7일−30일 {}pt", sg(sl)), 12.5, 700, Col::Text, Anchor::Start);
    let rr = match &ex.live { Some(l) => l.rr25.map_or("-".into(), |r| format!("{}pt", sg(-r))), None => "+4.2pt".into() };
    mo(&mut v, sx, dy + 122.0, format!("25Δ 풋−콜(7일) {rr}"), 12.5, 700, Col::Text, Anchor::Start);
    if !ph { tx(&mut v, sx, dy + 146.0, "역전되면 칸이 주황으로 바뀐다", 10.5, 400, Col::Muted, Anchor::Start); }
    let dy = if ph { dy - 158.0 } else { dy };
    // 뺀 것 · 이유
    let out = [("풋/콜 비율의 방향 해석", " — 옵션 순매수 → 4시간 방향 IC −0.018, 불통과(10-25)"), ("«오늘 큰 체결» 방향", " — 체결 하나로 방향 추정은 미검정 → 크기 순위만"),
                            ("국면 = 매매 신호", " — SPX 감마 국면 되돌림/추종 매매 −2.8bp/일, 불통과(10-06)"), ("낡은 값", " — 1거래일 넘은 자료는 숫자를 지우고 «원천 끊김 · 마지막 값 날짜»만")];
    if ph { // 항목마다 제목 줄 + 풀이(줄바꿈) -- 판 높이 = 내용
        let ey = dy + dh + 14.0;
        let (mut t, mut y) = (vec![], ey + 54.0);
        for (a, b) in out { tx(&mut t, qx, y, a, 11.5, 700, Col::Text, Anchor::Start); y += 16.0 + 14.0 * wrap(&mut t, m, qx, y + 16.0, qw, b.trim_start_matches(" — "), 10.5, 400, Col::Muted, 14.0) + 12.0; }
        panel(&mut v, rx, ey, rw, y - ey);
        tx(&mut v, qx, ey + 27.0, "이 카드에서 뺀 것 · 이유", 13.0, 700, Col::Text, Anchor::Start);
        v.extend(t);
        return crate::opt::Out { html: v, svgs: vec![], h: y + 17.0 };
    }
    let (ey, eh) = (dy + dh + 14.0, bh - ch - dh - 28.0);
    if eh > 60.0 {
        panel(&mut v, rx, ey, rw, eh);
        tx(&mut v, qx, ey + 27.0, "이 카드에서 뺀 것 · 이유", 13.0, 700, Col::Text, Anchor::Start);
        for (k, (a, b)) in out.iter().enumerate() {
            let y = ey + 54.0 + k as f64 * 22.0;
            if y > ey + eh - 8.0 { break; }
            tx(&mut v, qx, y, *a, 11.5, 700, Col::Text, Anchor::Start);
            tx(&mut v, qx + m(a, 11.5, 700, false), y, *b, 11.5, 400, Col::Muted, Anchor::Start);
        }
    }
    crate::opt::Out { html: v, svgs: vec![], h: by + bh + 17.0 }
}

/// A 풋프린트(⑥ 레벨 선 · ⑦ 감마 기둥 · ⑧ 오늘 예상 폭 띠) -- eqs::add 뒤에 부른다(그 프레임의 전일 본장 종가 = 띠 가운데)
pub fn fp(mut sc: Scene, c5: &[crate::data::Candle], now_ms: f64) -> Scene {
    let g = &sc.g;
    if g.current <= 0.0 { return sc; }
    let cs: Vec<(i64, f64)> = c5.iter().map(|c| (c.time, c.close)).collect();
    let unit = sc.unit.to_ascii_uppercase();
    let ex = GEX.with(|x| x.borrow().as_ref().and_then(|x| real(&x["currencies"][unit.as_str()]["options"], (now_ms / 1000.0) as i64, &cs, g.current)))
        .unwrap_or_else(|| sample(g.current, &sc.unit.to_ascii_lowercase()));
    let ye = if ex.live.is_some() { "" } else { " · 예시" };
    let st = ex.step;
    let (x0, x1, top, bot) = (g.ml, g.ml + g.cw, g.mt, g.pb_price());
    let inr = |p: f64| p > g.y_min && p < g.y_max && g.y_at(p) > top + 4.0 && g.y_at(p) < bot - 4.0;
    let (mut band, mut v) = (vec![], vec![]);
    // ⑧ 오늘 예상 폭 띠
    let c0 = eqs::rth_close().unwrap_or(ex.base);
    let (hi, lo) = (c0 * (1.0 + ex.em0), c0 * (1.0 - ex.em0));
    let (yh, yl) = (g.y_at(hi).max(top), g.y_at(lo).min(bot));
    if yl > yh {
        band.push(Prim::Rect { x: x0, y: yh, w: g.cw, h: yl - yh, c: OPT, a: 0.05, rx: 0.0, clip: Clip::Plot });
        let cs: Vec<_> = c5.iter().map(|c| (c.time, c.open, c.high, c.low)).collect();
        let real = realized(&cs, (now_ms / 1000.0) as i64);
        for (p, s) in [(hi, format!("오늘 예상 폭 위끝 {} · {} 스트래들 ±{}%{ye}", fx(hi, 1), if sc.unit == "SOXL" { "가까운 만기" } else { "0DTE" }, fx(ex.em0 * 100.0, 2))),
                       (lo, format!("오늘 예상 폭 아래끝 {}{}{ye}", fx(lo, 1), real.map_or(String::new(), |r| format!(" · 지금까지 실현 = 예상의 {}%", (r / ex.em0 * 100.0).round()))))] {
            if !inr(p) { continue; }
            let y = g.y_at(p);
            band.push(Prim::Line { pts: vec![[x0, y], [x1, y]], c: OPT, a: 0.55, lw: 1.0, dash: None, clip: Clip::Plot });
            v.push(Prim::Text { x: x0 + g.cw * 0.78, y: y + if p == hi { 13.0 } else { -5.0 }, s, size: 10.5, wt: 700, c: OPT, a: 1.0, anchor: Anchor::End, halo: true, clip: Clip::Plot });
        }
    }
    // ⑥ 옵션 레벨 선(근처만 · 밖은 위·아래 칩 한 줄)
    let lv = [(ex.call_wall, "콜벽", Col::Good, None), (ex.gp1, "GEX +1", OPT, Some((5.0, 3.0))), (ex.flip, "감마 플립", YEL, Some((2.0, 3.0))),
              (ex.gm1, "GEX −1", OPT, Some((5.0, 3.0))), (ex.put_wall, "풋벽", Col::Bad, None), (ex.gm2, "GEX −2", OPT, Some((5.0, 3.0)))];
    let (mut up, mut dn) = (vec![], vec![]);
    for (p, name, c, dash) in lv {
        if p.is_nan() { continue; }
        let s = format!("{name} {} · {}", pxs(p, st), pctx(p, g.current));
        if !inr(p) { if p > g.current { up.push(s); } else { dn.push(s); } continue; }
        let y = g.y_at(p);
        v.push(hline(x0, x1, y, c, 0.8, dash, Clip::Plot));
        let w = s.chars().count() as f64 * 6.2 + 14.0; // ponytail: 글자 폭 근사(이 층엔 measure 가 없다) -- 칩이 어긋나면 lib.rs 의 measure 를 넘긴다
        v.push(Prim::Rect { x: x1 - w - 4.0, y: y - 16.0, w, h: 15.0, c, a: 0.9, rx: 3.0, clip: Clip::Plot });
        v.push(Prim::Text { x: x1 - 11.0, y: y - 5.0, s, size: 10.5, wt: 700, c: Col::OnFill, a: 1.0, anchor: Anchor::End, halo: false, clip: Clip::Plot });
    }
    for (list, arrow, y) in [(&up, "▲", top + 16.0), (&dn, "▼", bot - 8.0)] {
        if !list.is_empty() { v.push(Prim::Text { x: x1 - 10.0, y, s: format!("{arrow} 범위 밖 · {}{ye}", list.join(" · ")), size: 10.5, wt: 700, c: Col::Bad, a: 0.95, anchor: Anchor::End, halo: true, clip: Clip::Plot }); }
    }
    // ⑦ 감마 기둥(왼쪽 기둥과 플롯 사이 · fp::geo 가 주식 탭 2단만 EQ_GAMMA_W 비워 둔다)
    if let Some((_, c1)) = g.cols_left().filter(|c| g.ml - c.1 >= 40.0) {
        let (cx0, cx1) = (c1 + 6.0, g.ml - 4.0);
        let bw = cx1 - cx0 - 24.0;
        v.push(Prim::Text { x: cx0, y: top - 5.0, s: format!("옵션 감마{ye}"), size: 10.0, wt: 700, c: OPT, a: 1.0, anchor: Anchor::Start, halo: true, clip: Clip::No });
        let rp = st / g.y_span * g.ch;
        let h = (rp * 0.4).clamp(1.5, 7.0);
        let every = (14.0 / rp).ceil().max(1.0) as i64;
        for (s, c, p, _) in &ex.ks {
            if !inr(*s) { continue; }
            let y = g.y_at(*s);
            v.push(Prim::Rect { x: cx0, y: y - h, w: c * bw, h, c: Col::Good, a: 0.85, rx: 0.0, clip: Clip::No });
            v.push(Prim::StrokeRect { x: cx0, y, w: (p * bw).max(1.0), h, c: Col::Bad, a: 0.9, lw: 1.0, clip: Clip::No });
            if ((s / st).round() as i64).rem_euclid(every) == 0 { v.push(Prim::Mono { x: cx1, y: y + 3.0, s: pxs(*s, st), size: 9.0, wt: 400, c: Col::Muted, a: 0.9, anchor: Anchor::End, halo: false, clip: Clip::No }); }
        }
    }
    sc.insert_before("bg", "eqband", band);
    sc.add("eqopt", v);
    sc
}

#[cfg(test)]
mod t {
    use super::*;
    fn u(y: i64, mo: i64, d: i64, h: i64, mi: i64) -> i64 { crate::mt::days_civil(y, mo, d) * 86400 + h * 3600 + mi * 60 }
    #[test]
    fn expiry_rules_and_sample() {
        let dc = crate::mt::days_civil;
        // 2026-12-07(월) 10:00 UTC -- 0DTE 오늘 · 주간 12-11(금) · 분기 12-18 · 월물 01-15 · VIX 12-16(수 = 01-15 − 30일)
        assert_eq!(expiries("qqq", u(2026, 12, 7, 10, 0)), vec![(dc(2026, 12, 7), 0), (dc(2026, 12, 11), 1), (dc(2026, 12, 18), 3), (dc(2027, 1, 15), 2), (dc(2026, 12, 16), 4)]);
        assert_eq!(expiries("soxl", u(2026, 12, 7, 10, 0))[0], (dc(2026, 12, 11), 1), "SOXL = 0DTE 없음");
        assert_eq!(expiries("spy", u(2026, 12, 7, 21, 30))[0], (dc(2026, 12, 8), 0), "마감 뒤 = 다음 개장일");
        let f = expiries("spy", u(2026, 12, 18, 15, 0)); // 셋째 금 당일 = 한 줄(분기)
        assert_eq!(&f[..2], &[(dc(2026, 12, 18), 3), (dc(2027, 1, 15), 2)]);
        assert_eq!(ymd(dc(2027, 3, 1)), (2027, 3, 1));
        let ex = sample(653.93, "qqq");
        assert_eq!((ex.step, ex.base, ex.call_wall, ex.flip, ex.put_wall, ex.em0), (1.0, 655.0, 661.0, 651.0, 646.0, 0.008));
        assert!(ex.ks.windows(2).all(|w| w[0].0 > w[1].0) && ex.ks.iter().all(|k| k.3.abs() <= 1.0 + 1e-9));
        let s = sample(36.73, "soxl");
        assert_eq!((s.step, s.base, s.call_wall, s.flip, s.put_wall), (0.5, 37.5, 40.5, 35.5, 33.0), "SOXL 레벨이 한 칸에 겹치지 않는다");
        assert!((s.em0 - 0.024).abs() < 1e-12);
    }
    #[test]
    fn phone_card_keeps_text_inside() {
        // 폰 폭(376)에서 왼쪽 맞춤 글이 카드 밖으로 안 나간다 -- 12-08 주식 옵션이 데스크톱 격자 그대로 눌려 글이 겹쳤다
        let fw = |s: &str, z: f64, _: u16, _: bool| s.chars().map(|c| if c.is_ascii() { 0.62 } else { 1.0 }).sum::<f64>() * z;
        let sm = std::collections::HashMap::new();
        let i = crate::opt::In { asset: "soxl", now: u(2026, 12, 7, 15, 0) as f64 * 1000.0, tz: -540.0, price: Some(36.7), gex: None, smile: &sm, candles: &[], lad: 560.0, ck: 1.0, hd: 0.0, acct: None };
        crate::set_plain(true);
        let o = card(&i, 376.0, &fw);
        crate::set_plain(false);
        for p in &o.html {
            if let Prim::Text { x, s, size, wt, anchor: Anchor::Start, .. } | Prim::Mono { x, s, size, wt, anchor: Anchor::Start, .. } = p { assert!(x + fw(s, *size, *wt, false) <= 376.0, "넘침: {s}"); }
        }
        assert!(o.h > card(&i, 1352.0, &fw).h + 800.0, "폰 = 아래로 쌓음");
    }
    #[test]
    fn real_from_alpaca_summary() {
        let now = u(2026, 12, 7, 15, 0); // 월 10:00 ET
        let o = serde_json::json!({"src": "Alpaca 지연", "recorded_at_utc": "2026-12-07T14:55:00+00:00", "index": 150.0,
            "eq": {"k": [[140.0, 1.0, 9.0], [145.0, 2.0, 4.0], [150.0, 5.0, 5.0], [155.0, 8.0, 1.0], [170.0, 9.0, 0.0]], "curve": [[138.0, -50.0], [150.0, 0.0], [162.0, 100.0]],
                   "front": {"vol_share": 0.4, "gamma_share": 0.25}},
            "gex": {"pos": [[155.0, 8.0], [150.0, 1.0]], "neg": [[140.0, -8.0]]}, "gamma": {"net": -2e8, "regime": "short", "flip": 151.0},
            "cm": {"1": {"atm": 50.4, "rr": -1.0}, "7": {"atm": 48.0, "rr": -2.5}, "30": {"atm": 45.0}, "60": null},
            "expiries": [{"exp_ms": 1.7965e12, "atm_iv": 51.0}, {"exp_ms": 1.7975e12, "atm_iv": 49.0}]});
        let e = real(&o, now, &[(now - 600, 36.0), (now - 300, 36.6)], 37.0).unwrap(); // 14:55 봉 종가 36.6 ÷ 150 = 0.244
        let l = e.live.as_ref().unwrap();
        assert!((l.ratio - 0.244).abs() < 1e-12 && !l.long && l.rr25 == Some(-2.5));
        assert_eq!(e.ks.len(), 3, "±5% 밖(140·170) 뺌");
        assert!((e.ks[0].0 - 155.0 * 0.244).abs() < 1e-9 && (e.call_wall - 155.0 * 0.244).abs() < 1e-9 && e.gm1.is_nan(), "높은 행사가부터 · 없는 레벨 = NaN");
        assert!((e.ks[0].3 - 5.0 / 12.0).abs() < 1e-9, "순 GEX = 곡선 보간(155 = 150~162 의 5/12 × 100) ÷ 최대 절댓값 100");
        assert_eq!(e.ivs, [50.4, 48.0, 45.0, 49.0], "빈 60일 = 남은 만기(9.8일 · 49.0) 하나 → 끝값");
        assert!(real(&o, now + 4 * 86400, &[], 37.0).is_none(), "낡으면 예시로");
        let mut c = o.clone();
        c["src"] = "CBOE 지연".into();
        assert!(real(&c, now, &[], 37.0).is_none());
    }
}
