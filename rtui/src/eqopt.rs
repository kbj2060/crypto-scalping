//! 12-07 주식·ETF 탭(eqs::on) 옵션 화면 -- 승인 시안 A(풋프린트 ⑥⑦⑧) · B2(Option 카드). 코인 탭은 부르지 않는다.
//! ponytail: 옵션 원천(Massive 등)이 아직 미정이라 감마·레벨·IV 는 전부 «예시» 가짜 값(sample) -- 화면마다 «예시» 표시.
//!   원천이 정해지면 sample() 자리에 /api 응답을 넣는다. 만기 일정(expiries)만 진짜 규칙(NYSE 달력 = eqs).
use crate::eqs;
use crate::fp::{Anchor, Clip, Col, Prim, Scene};

const OPT: Col = Col::Rgb(0x8f, 0xd0, 0xc8);
const YEL: Col = Col::Rgb(0xf0, 0xd0, 0x60);

/// 예시 자료(기준가 둘레 행사가 · 감마 0~1)
pub struct Ex { pub base: f64, pub step: f64, pub call_wall: f64, pub put_wall: f64, pub flip: f64, pub gp1: f64, pub gm1: f64, pub gm2: f64, pub em0: f64, pub ivs: [f64; 4],
    /// (행사가, 콜 감마, 풋 감마, 그 가격의 순 GEX −1~1) -- 높은 행사가부터
    pub ks: Vec<(f64, f64, f64, f64)> }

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
         ks: raw.iter().zip(net).map(|(r, n)| (r.0, r.1, r.2, n / nm)).collect() }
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
fn kind_ko(k: u8) -> &'static str { ["0DTE", "주간", "월물", "분기", "VIX"][k as usize] }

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

/// B2 Option 카드(주식·ETF) -- opt::card 가 eqs::on 이면 여기로 온다.
/// 격자: 머리(원천 줄) · A 타일 5 · 아래 = B 행사가별 감마(왼 .58) | C 만기별 예상 폭 · D IV 기간구조·스큐 · 뺀 것(오른쪽)
pub fn card(i: &crate::opt::In, w: f64, m: crate::opt::Measure) -> crate::opt::Out {
    let mut v = vec![];
    let now_s = (i.now / 1000.0) as i64;
    let px = i.price.filter(|p| *p > 0.0).or(i.candles.last().map(|c| c.1)).unwrap_or(0.0);
    let (x1, cw) = (17.0, w - 34.0);
    let y0 = 72.0 + i.hd;
    rc(&mut v, x1, y0 - 1.0, cw, 1.0, Col::SoftLine, 1.0, 0.0);
    let hy = 42.5 + i.hd / 2.0 + 4.3;
    let head = format!("{} 옵션 · 원천 미정 · 미결제 = 오늘 아침 OCC 확정분(장중 고정 → 레벨은 하루 동안 안 움직이고 가격만 움직인다) · ", i.asset.to_uppercase());
    tx(&mut v, 35.0, hy, head.as_str(), 12.0, 400, Col::Muted, Anchor::Start);
    tag(&mut v, m, 35.0 + m(&head, 12.0, 400, false) + 4.0, hy - 11.5, "값은 전부 예시 — 실제 아님", Col::Amber);
    if px <= 0.0 {
        tx(&mut v, x1, y0 + 20.0, "가격 불러오는 중…", 11.0, 400, Col::Muted, Anchor::Start);
        return crate::opt::Out { html: v, svgs: vec![], h: y0 + 40.0 };
    }
    let ex = sample(px, i.asset);
    let st = ex.step;
    let cs: Vec<(i64, f64, f64, f64)> = i.candles.iter().map(|c| (c.0, c.1, c.1, c.1)).collect();
    let real = realized(&cs, now_s);
    let exps = expiries(i.asset, now_s);
    let (d_now, _) = eqs::ny(now_s);
    let day = |dd: i64| if dd == d_now { "오늘".to_string() } else { md(dd) };
    // ── A: 타일 5 ──
    let (ty, th, gap) = (y0 + 12.0, 112.0, 14.0);
    let tw = (cw - 4.0 * gap) / 5.0;
    let tile = |v: &mut Vec<Prim>, k: usize, title: &str| {
        let x = x1 + k as f64 * (tw + gap);
        rc(v, x, ty, tw, th, Col::White, 0.035, 10.0);
        sr(v, x, ty, tw, th, Col::SoftLine, 1.0);
        tx(v, x + 14.0, ty + 22.0, title, 11.0, 400, Col::Muted, Anchor::Start);
        x + 14.0
    };
    let long = px >= ex.flip;
    let x = tile(&mut v, 0, "감마 국면 · 순 GEX(1% 움직일 때)");
    tx(&mut v, x, ty + 52.0, if long { "롱감마" } else { "숏감마" }, 24.0, 800, if long { Col::Good } else { Col::Amber }, Anchor::Start);
    mo(&mut v, x, ty + 74.0, format!("플립 {} ({}) · 순 {}$2.1B/1%", pxs(ex.flip, st), pctx(ex.flip, px), if long { "+" } else { "−" }), 11.5, 700, Col::Text, Anchor::Start);
    tag(&mut v, m, x, ty + 84.0, "후보 · SPX 일봉 고저폭 근거", Col::Good);
    let near = if exps.first().is_some_and(|e| e.1 == 0) { "0DTE" } else { "가까운 만기" }; // SOXL = 매일 만기 없음
    let x = tile(&mut v, 1, &format!("오늘 예상 폭 · {near} 등가 스트래들"));
    tx(&mut v, x, ty + 52.0, format!("±{}%", fx(ex.em0 * 100.0, 2)), 24.0, 800, OPT, Anchor::Start);
    let c0 = eqs::rth_close().unwrap_or(ex.base);
    mo(&mut v, x, ty + 74.0, format!("{} ~ {}{}", fx(c0 * (1.0 - ex.em0), 1), fx(c0 * (1.0 + ex.em0), 1),
        real.map_or(String::new(), |r| format!(" · 실현 = 예상의 {}%", (r / ex.em0 * 100.0).round()))), 11.5, 700, Col::Text, Anchor::Start);
    tag(&mut v, m, x, ty + 84.0, "검증된 축 · 크기", Col::Good);
    let x = tile(&mut v, 2, "주요 레벨(근처) · 거리");
    let maxg = ex.ks.iter().fold((0.0, 0.0), |a, k| if k.1 + k.2 > a.1 { (k.0, k.1 + k.2) } else { a }).0;
    mo(&mut v, x, ty + 50.0, format!("콜벽 {} {} · 플립 {} {}", pxs(ex.call_wall, st), pctx(ex.call_wall, px), pxs(ex.flip, st), pctx(ex.flip, px)), 12.0, 700, Col::Good, Anchor::Start);
    mo(&mut v, x, ty + 72.0, format!("풋벽 {} {} · 최대 감마 {}", pxs(ex.put_wall, st), pctx(ex.put_wall, px), pxs(maxg, st)), 12.0, 700, Col::Bad, Anchor::Start);
    tag(&mut v, m, x, ty + 84.0, "미검정 · 위치 참고", Col::Muted);
    let x = tile(&mut v, 3, if exps.first().is_some_and(|e| e.1 == 0) { "0DTE 몫" } else { "가까운 만기 몫" });
    tx(&mut v, x, ty + 52.0, "48%", 24.0, 800, Col::Text, Anchor::Start);
    tx(&mut v, x, ty + 74.0, "오늘 거래량 중 가까운 만기 · 감마의 31%가 만기 16:00 에 사라짐", 11.0, 400, Col::Text, Anchor::Start);
    tag(&mut v, m, x, ty + 84.0, "서술용", Col::Muted);
    let x = tile(&mut v, 4, "만기 일정 · 옵션 일정은 이 카드에만(뉴욕 시각)");
    for (k, (dd, kd)) in exps.iter().take(4).enumerate() {
        let s = match kd { 0 => format!("{} 16:00 0DTE 만기", day(*dd)), 3 => format!("{} 분기 만기(트리플 위칭)", day(*dd)), _ => format!("{} {} 만기", day(*dd), kind_ko(*kd)) };
        tx(&mut v, x, ty + 44.0 + k as f64 * 17.0, s, 11.5, 700, if *kd == 0 || *kd == 3 { Col::Amber } else { Col::Text }, Anchor::Start);
    }
    // ── 아래 줄 ──
    let by = ty + th + 20.0;
    let bh = i.lad.max(560.0);
    let lw = (cw * 0.58).floor();
    let (rx, rw) = (x1 + lw + 20.0, cw - lw - 20.0);
    let panel = |v: &mut Vec<Prim>, x: f64, y: f64, w: f64, h: f64| { rc(v, x, y, w, h, Col::White, 0.025, 10.0); sr(v, x, y, w, h, Col::SoftLine, 1.0); };
    // B 행사가별 감마
    panel(&mut v, x1, by, lw, bh);
    let (bx, bw) = (x1 + 16.0, lw - 32.0);
    tx(&mut v, bx, by + 27.0, "행사가별 감마 노출", 13.0, 700, Col::Text, Anchor::Start);
    let mut cx = bx + m("행사가별 감마 노출", 13.0, 700, false) + 14.0;
    for (k, s) in ["오늘 0DTE", "7일 안", "전 만기"].iter().enumerate() { // ponytail: 단추 모양만(예시 자료라 만기별 판이 없다) -- 원천이 오면 opt::scope_click 처럼 누르기
        let sw = m(s, 11.0, 700, false) + 18.0;
        rc(&mut v, cx, by + 13.0, sw, 20.0, if k == 0 { OPT } else { Col::White }, if k == 0 { 0.18 } else { 0.05 }, 10.0);
        tx(&mut v, cx + 9.0, by + 27.0, *s, 11.0, 700, if k == 0 { OPT } else { Col::Muted }, Anchor::Start);
        cx += sw + 6.0;
    }
    tx(&mut v, cx + 8.0, by + 27.0, "채움 = 콜 · 테 = 풋 · 노란 선 = 가격별 순 GEX(가격이 거기 가면 국면이 어떻게 되나)", 11.0, 400, Col::Muted, Anchor::Start);
    let (gy0, gy1) = (by + 62.0, by + bh - 40.0);
    let rh = (gy1 - gy0) / ex.ks.len() as f64;
    let lab_w = 48.0;
    let ax = bx + lab_w + (bw - lab_w) * 0.30;
    let (bar_r, bar_l) = (bw * 0.30, ax - bx - lab_w - 8.0);
    let (nx0, nx1) = (bx + bw * 0.70, bx + bw * 0.92);
    let nz = (nx0 + nx1) / 2.0;
    tx(&mut v, ax - 6.0, gy0 - 10.0, "← 풋 감마", 10.0, 400, Col::Muted, Anchor::End);
    tx(&mut v, ax + 6.0, gy0 - 10.0, "콜 감마 →", 10.0, 400, Col::Muted, Anchor::Start);
    tx(&mut v, nz, gy0 - 10.0, "순 GEX: 숏감마 ← 0 → 롱감마", 10.0, 700, YEL, Anchor::Middle);
    let ya = |p: f64| gy0 + (ex.ks[0].0 - p) / st * rh + rh / 2.0;
    let mut curve = vec![];
    for (s, c, p, net) in &ex.ks {
        let y = ya(*s);
        mo(&mut v, bx, y + 4.0, pxs(*s, st), 10.5, 400, Col::Muted, Anchor::Start);
        let h = (rh * 0.62).clamp(3.0, 9.0);
        rc(&mut v, ax, y - h / 2.0, c * bar_r, h, Col::Good, 0.85, 0.0);
        sr(&mut v, ax - p * bar_l, y - h / 2.0, p * bar_l, h, Col::Bad, 0.9);
        curve.push([nz + net * (nx1 - nx0) / 2.0, y]);
    }
    v.push(Prim::Dashed { pts: vec![[nz, gy0 - 4.0], [nz, gy1]], c: Col::Muted, a: 0.5, lw: 1.0, on: 2.0, off: 3.0, clip: Clip::No });
    v.push(Prim::Line { pts: curve, c: YEL, a: 0.95, lw: 1.5, dash: None, clip: Clip::No });
    for (p, s, c, dash) in [(ex.call_wall, format!("콜벽 {}", pxs(ex.call_wall, st)), Col::Good, None), (ex.flip, format!("플립 {}", pxs(ex.flip, st)), YEL, Some((2.0, 3.0))),
                            (ex.put_wall, format!("풋벽 {}", pxs(ex.put_wall, st)), Col::Bad, None), (px, format!("지금 {}", fx(px, 2)), Col::Text, Some((4.0, 3.0)))] {
        let y = ya(p).clamp(gy0, gy1);
        v.push(hline(bx + lab_w, bx + bw, y, c, 0.7, dash, Clip::No));
        tx(&mut v, bx + bw, y - 4.0, s, 10.5, 700, c, Anchor::End);
    }
    tx(&mut v, bx, by + bh - 14.0, "레벨은 «여기서 반응이 커지거나 줄 수 있는 자리»까지만 말한다 — 지지·저항·자석으로 읽지 않는다(ETH 행사가 자석 검정 표본외 동전 09-20)", 11.0, 400, Col::Muted, Anchor::Start);
    // C 만기별 예상 폭
    let ch = 204.0;
    panel(&mut v, rx, by, rw, ch);
    let (qx, qw) = (rx + 16.0, rw - 32.0);
    tx(&mut v, qx, by + 27.0, "만기별 예상 폭", 13.0, 700, Col::Text, Anchor::Start);
    tag(&mut v, m, qx + m("만기별 예상 폭", 13.0, 700, false) + 10.0, by + 15.0, "검증된 축 · 크기", Col::Good);
    let colx = [qx, qx + qw * 0.40, qx + qw * 0.56, qx + qw * 0.75, qx + qw];
    for (k, h) in ["만기", "남은 시간", "등가 IV", "예상 폭 ±1σ", "가격 범위"].iter().enumerate() { tx(&mut v, colx[k], by + 54.0, *h, 10.5, 400, Col::Muted, if k == 0 { Anchor::Start } else { Anchor::End }); }
    rc(&mut v, qx, by + 61.0, qw, 1.0, Col::SoftLine, 1.0, 0.0);
    for (k, (dd, kd)) in exps.iter().filter(|e| e.1 != 4).take(4).enumerate() {
        let y = by + 84.0 + k as f64 * 29.0;
        let left = (eqs::utc(*dd, 960) - now_s) as f64 / 86400.0;
        let iv = ex.ivs[k];
        let em = iv / 100.0 * (left.max(0.57) / 252.0).sqrt();
        mo(&mut v, colx[0], y, format!("{} {}", day(*dd), kind_ko(*kd)), 11.5, 700, if *kd == 0 || *kd == 3 { Col::Amber } else { Col::Text }, Anchor::Start);
        mo(&mut v, colx[1], y, if left < 1.0 { format!("{}h", fx(left * 24.0, 1)) } else { format!("{}일", fx(left, 1)) }, 11.5, 400, Col::Text, Anchor::End);
        mo(&mut v, colx[2], y, fx(iv, 1), 11.5, 400, Col::Text, Anchor::End);
        mo(&mut v, colx[3], y, format!("±{}%", fx(em * 100.0, 2)), 11.5, 700, OPT, Anchor::End);
        mo(&mut v, colx[4], y, format!("{} ~ {}", fx(px * (1.0 - em), 1), fx(px * (1.0 + em), 1)), 11.5, 400, Col::Text, Anchor::End);
    }
    // D IV 기간구조 · 스큐
    let (dy, dh) = (by + ch + 14.0, 214.0);
    panel(&mut v, rx, dy, rw, dh);
    let dtw = m("IV 기간구조 · 스큐", 13.0, 700, false);
    tx(&mut v, qx, dy + 27.0, "IV 기간구조 · 스큐", 13.0, 700, Col::Text, Anchor::Start);
    let tw2 = tag(&mut v, m, qx + dtw + 10.0, dy + 15.0, "기간구조 역전 = 후보(ETH 통과 · 주식 미검정)", Col::Amber);
    tx(&mut v, qx + dtw + 18.0 + tw2, dy + 27.0, "Macro 에서 옮겨 옴(VIX·VIX3M 대신 이 종목 IV)", 10.5, 400, Col::Muted, Anchor::Start);
    let (gx0, gx1, gyt, gyb) = (qx + 14.0, qx + qw * 0.56, dy + 72.0, dy + dh - 40.0);
    let tdays = [0.0, 7.0, 30.0, 60.0];
    let ivt = [ex.ivs[0], ex.ivs[1], ex.ivs[2], ex.ivs[3] * 1.03];
    let gxa = |d: f64| gx0 + d.sqrt() / 60f64.sqrt() * (gx1 - gx0);
    let gya = |iv: f64| gyb - (iv / ex.ivs[0] - 0.92) / 0.3 * (gyb - gyt);
    v.push(Prim::Dashed { pts: tdays.iter().zip(ivt).map(|(d, iv)| [gxa(*d), gya(iv - 0.6)]).collect(), c: Col::Muted, a: 0.7, lw: 1.0, on: 3.0, off: 3.0, clip: Clip::No });
    v.push(Prim::Line { pts: tdays.iter().zip(ivt).map(|(d, iv)| [gxa(*d), gya(iv)]).collect(), c: OPT, a: 1.0, lw: 1.6, dash: None, clip: Clip::No });
    for (d, iv) in tdays.iter().zip(ivt) {
        v.push(Prim::Circle { x: gxa(*d), y: gya(iv), r: 2.5, c: OPT, a: 1.0, clip: Clip::No });
        mo(&mut v, gxa(*d), gya(iv) - 8.0, fx(iv, 1), 10.0, 400, OPT, Anchor::Middle);
    }
    for (d, s) in tdays.iter().zip(["0D", "7D", "30D", "60D"]) { mo(&mut v, gxa(*d), gyb + 20.0, s, 10.0, 400, Col::Muted, Anchor::Middle); }
    tx(&mut v, gx1, gyb + 6.0, "점선 = 5일 전", 10.0, 400, Col::Muted, Anchor::End);
    let sx = qx + qw * 0.62;
    tx(&mut v, sx, dy + 74.0, "기울기 정상(콘탱고)", 12.5, 700, Col::Good, Anchor::Start);
    mo(&mut v, sx, dy + 98.0, format!("7일−30일 −{}pt", fx(ex.ivs[2] - ex.ivs[1], 1)), 12.5, 700, Col::Text, Anchor::Start);
    mo(&mut v, sx, dy + 122.0, "25Δ 풋−콜 +4.2pt", 12.5, 700, Col::Text, Anchor::Start);
    tx(&mut v, sx, dy + 146.0, "역전되면 칸이 주황으로 바뀐다", 10.5, 400, Col::Muted, Anchor::Start);
    // 뺀 것 · 이유
    let (ey, eh) = (dy + dh + 14.0, bh - ch - dh - 28.0);
    if eh > 60.0 {
        panel(&mut v, rx, ey, rw, eh);
        tx(&mut v, qx, ey + 27.0, "이 카드에서 뺀 것 · 이유", 13.0, 700, Col::Text, Anchor::Start);
        for (k, (a, b)) in [("풋/콜 비율의 방향 해석", " — 옵션 순매수 → 4시간 방향 IC −0.018, 불통과(10-25)"), ("«오늘 큰 체결» 방향", " — 체결 하나로 방향 추정은 미검정 → 크기 순위만"),
                            ("국면 = 매매 신호", " — SPX 감마 국면 되돌림/추종 매매 −2.8bp/일, 불통과(10-06)"), ("낡은 값", " — 1거래일 넘은 자료는 숫자를 지우고 «원천 끊김 · 마지막 값 날짜»만")].iter().enumerate() {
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
    let ex = sample(g.current, &sc.unit.to_ascii_lowercase());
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
        for (p, s) in [(hi, format!("오늘 예상 폭 위끝 {} · {} 스트래들 ±{}% · 예시", fx(hi, 1), if sc.unit == "SOXL" { "가까운 만기" } else { "0DTE" }, fx(ex.em0 * 100.0, 2))),
                       (lo, format!("오늘 예상 폭 아래끝 {}{} · 예시", fx(lo, 1), real.map_or(String::new(), |r| format!(" · 지금까지 실현 = 예상의 {}%", (r / ex.em0 * 100.0).round()))))] {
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
        let s = format!("{name} {} · {}", pxs(p, st), pctx(p, g.current));
        if !inr(p) { if p > g.current { up.push(s); } else { dn.push(s); } continue; }
        let y = g.y_at(p);
        v.push(hline(x0, x1, y, c, 0.8, dash, Clip::Plot));
        let w = s.chars().count() as f64 * 6.2 + 14.0; // ponytail: 글자 폭 근사(이 층엔 measure 가 없다) -- 칩이 어긋나면 lib.rs 의 measure 를 넘긴다
        v.push(Prim::Rect { x: x1 - w - 4.0, y: y - 16.0, w, h: 15.0, c, a: 0.9, rx: 3.0, clip: Clip::Plot });
        v.push(Prim::Text { x: x1 - 11.0, y: y - 5.0, s, size: 10.5, wt: 700, c: Col::OnFill, a: 1.0, anchor: Anchor::End, halo: false, clip: Clip::Plot });
    }
    for (list, arrow, y) in [(&up, "▲", top + 16.0), (&dn, "▼", bot - 8.0)] {
        if !list.is_empty() { v.push(Prim::Text { x: x1 - 10.0, y, s: format!("{arrow} 범위 밖 · {} · 예시", list.join(" · ")), size: 10.5, wt: 700, c: Col::Bad, a: 0.95, anchor: Anchor::End, halo: true, clip: Clip::Plot }); }
    }
    // ⑦ 감마 기둥(왼쪽 기둥과 플롯 사이 · fp::geo 가 주식 탭 2단만 EQ_GAMMA_W 비워 둔다)
    if let Some((_, c1)) = g.cols_left().filter(|c| g.ml - c.1 >= 40.0) {
        let (cx0, cx1) = (c1 + 6.0, g.ml - 4.0);
        let bw = cx1 - cx0 - 24.0;
        v.push(Prim::Text { x: cx0, y: top - 5.0, s: "옵션 감마 · 예시".into(), size: 10.0, wt: 700, c: OPT, a: 1.0, anchor: Anchor::Start, halo: true, clip: Clip::No });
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
}
