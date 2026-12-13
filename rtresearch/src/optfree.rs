//! QQQ·SPY 무기한 × 무료 옵션 자료 검정(2026-12-08) — 사전등록 docs/prereg/qqq_spy_options_free_20261208.md (9e6d657f)
//!   optfree <자료 폴더: raw/*.csv · kl/*USDT-1m-*.csv> → <폴더>/results.md
//! 신호(일 종가 지수·GEX·DIX)는 날 d 값을 d+1 거래일부터 쓴다. 가격 = 그 시각 직전 1분봉 종가.
use crate::Rng;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

const D0: &str = "2026-04-06";
const D1: &str = "2026-12-04";
const NB: usize = 2000;
const COST: f64 = 10.0; // 왕복 테이커 bp

// rtcollect::cboe_summary 의 미 동부 시각 변환과 같은 식(그 크레이트를 의존성으로 끌지 않으려고 복사)
fn nth_sunday(y: i64, m: i64, n: i64) -> i64 {
    let d1 = rtbase::days_from_civil(y, m, 1);
    d1 + (7 - (d1 + 4).rem_euclid(7)) % 7 + 7 * (n - 1)
}
pub(crate) fn et_ms(day: i64, h: i64, mi: i64) -> i64 {
    let (y, _, _) = rtbase::civil_from_days(day);
    let local = day * 86_400 + h * 3600 + mi * 60;
    let (a, b) = (nth_sunday(y, 3, 2) * 86_400 + 3 * 3600, nth_sunday(y, 11, 1) * 86_400 + 2 * 3600);
    (local + if local >= a && local < b { 4 } else { 5 } * 3600) * 1000
}
fn day_of(s: &str) -> Option<i64> {
    let n = |a: usize, b: usize| s.get(a..b)?.parse::<i64>().ok();
    if s.as_bytes().get(2) == Some(&b'/') { Some(rtbase::days_from_civil(n(6, 10)?, n(0, 2)?, n(3, 5)?)) } // MM/DD/YYYY
    else { Some(rtbase::days_from_civil(n(0, 4)?, n(5, 7)?, n(8, 10)?)) }
}
pub(crate) fn ymd(d: i64) -> String { let (y, m, dd) = rtbase::civil_from_days(d); format!("{y:04}-{m:02}-{dd:02}") }

/// 일별 CSV → 날 → 마지막 열(종가) 또는 지정 열.
fn daily(path: &str, col: Option<usize>) -> BTreeMap<i64, f64> {
    let s = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    s.lines().skip(1).filter_map(|l| {
        let f: Vec<&str> = l.split(',').collect();
        Some((day_of(f[0])?, f.get(col.unwrap_or(f.len() - 1))?.trim().parse::<f64>().ok()?))
    }).collect()
}

struct Px { t: Vec<i64>, c: Vec<f64>, at: HashMap<i64, f64> }
fn load_px(dir: &str, sym: &str) -> Px {
    let mut v: Vec<(i64, f64)> = vec![];
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        let n = p.file_name().unwrap().to_string_lossy().to_string();
        if !(n.starts_with(&format!("{sym}-1m-")) && n.ends_with(".csv")) { continue }
        for l in std::fs::read_to_string(&p).unwrap().lines() {
            let f: Vec<&str> = l.split(',').collect();
            if let (Some(Ok(t)), Some(Ok(c))) = (f.first().map(|x| x.parse::<i64>()), f.get(4).map(|x| x.parse::<f64>())) { v.push((t, c)) }
        }
    }
    v.sort_by_key(|x| x.0);
    v.dedup_by_key(|x| x.0);
    Px { at: v.iter().copied().collect(), t: v.iter().map(|x| x.0).collect(), c: v.iter().map(|x| x.1).collect() }
}
impl Px {
    /// 시각 t(ms) 직전 봉 종가 — 그 봉이 없으면 5분 안 앞 봉.
    fn p(&self, t: i64) -> Option<f64> { (1..=5).find_map(|k| self.at.get(&(t - 60_000 * k)).copied()) }
    /// [a, b) 사이 1분 로그수익 제곱합(시작 기준 = a 시각 가격).
    fn rv(&self, a: i64, b: i64) -> Option<f64> {
        let mut prev = self.p(a)?;
        let (i, j) = (self.t.partition_point(|&x| x < a), self.t.partition_point(|&x| x < b - 59_999));
        if j <= i + 600 { return None } // 하루 1440 봉 중 600 봉도 없으면 버림
        Some(self.c[i..j].iter().map(|&c| { let r = (c / prev).ln(); prev = c; r * r }).sum())
    }
}

// ── 통계 ──────────────────────────────────────────────────────────────────────
pub(crate) fn mean(v: &[f64]) -> f64 { v.iter().sum::<f64>() / v.len().max(1) as f64 }
fn slope(x: &[f64], y: &[f64]) -> f64 {
    let (mx, my) = (mean(x), mean(y));
    let (sxy, sxx) = x.iter().zip(y).fold((0.0, 0.0), |a, (a1, b1)| (a.0 + (a1 - mx) * (b1 - my), a.1 + (a1 - mx) * (a1 - mx)));
    if sxx > 0.0 { sxy / sxx } else { f64::NAN }
}
pub(crate) fn ranks(v: &[f64]) -> Vec<f64> {
    let mut ix: Vec<usize> = (0..v.len()).collect();
    ix.sort_by(|&a, &b| v[a].total_cmp(&v[b])); // NaN = 맨 뒤(전엔 panic) -- mfe4h 주식 σ48 결측
    let mut r = vec![0.0; v.len()];
    let mut i = 0;
    while i < ix.len() {
        let mut j = i;
        while j + 1 < ix.len() && v[ix[j + 1]] == v[ix[i]] { j += 1 }
        for k in i..=j { r[ix[k]] = (i + j) as f64 / 2.0 }
        i = j + 1;
    }
    r
}
pub(crate) fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let (mx, my) = (mean(x), mean(y));
    let (mut a, mut b, mut c) = (0.0, 0.0, 0.0);
    for (p, q) in x.iter().zip(y) { a += (p - mx) * (q - my); b += (p - mx).powi(2); c += (q - my).powi(2) }
    a / (b * c).sqrt()
}
fn spear(x: &[f64], y: &[f64]) -> f64 { pearson(&ranks(x), &ranks(y)) }
pub(crate) fn qt(v: &mut [f64], p: f64) -> f64 { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[((v.len() - 1) as f64 * p).round() as usize] }

// 이동 블록 붓스트랩: 행 번호 표본(길이 n, 블록 L) → 통계 함수. 반환 (점추정, 분위 5·10·2.5·97.5·95).
// ponytail: 마지막 붓스트랩의 «0 이하 비율»을 put 이 읽는다(판정 p 값) — 호출 순서에 기댐, 병렬로 돌리면 깨짐
thread_local!(pub(crate) static LAST: std::cell::Cell<f64> = std::cell::Cell::new(f64::NAN));
pub(crate) fn boot(n: usize, l: usize, seed: u64, f: &dyn Fn(&[usize]) -> f64) -> (f64, [f64; 5]) {
    let all: Vec<usize> = (0..n).collect();
    let mut rng = Rng(seed);
    let mut s: Vec<f64> = (0..NB).map(|_| {
        let mut ix = Vec::with_capacity(n);
        while ix.len() < n { let a = rng.next(n - l + 1); ix.extend(a..a + l) }
        ix.truncate(n);
        f(&ix)
    }).filter(|x| x.is_finite()).collect();
    LAST.with(|c| c.set(s.iter().filter(|&&x| x <= 0.0).count() as f64 / s.len().max(1) as f64));
    let q = [0.05, 0.10, 0.025, 0.975, 0.95].map(|p| qt(&mut s, p));
    (f(&all), q)
}
fn pick(v: &[f64], ix: &[usize]) -> Vec<f64> { ix.iter().map(|&i| v[i]).collect() }

/// 확장 창 OLS(절편 포함) — 행 i 예측은 0..i 로 적합. 첫 `warm` 행은 None.
pub(crate) fn ols(x: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    let k = x[0].len() + 1;
    let mut a = vec![vec![0.0; k + 1]; k];
    for (r, &yy) in x.iter().zip(y) {
        let row: Vec<f64> = std::iter::once(1.0).chain(r.iter().copied()).collect();
        for i in 0..k { for j in 0..k { a[i][j] += row[i] * row[j] } a[i][k] += row[i] * yy }
    }
    for i in 0..k { a[i][i] += 1e-9 } // 능선 아주 조금 — 특이 방지
    for c in 0..k { // 가우스 소거
        let p = (c..k).max_by(|&i, &j| a[i][c].abs().partial_cmp(&a[j][c].abs()).unwrap()).unwrap();
        a.swap(c, p);
        for r in 0..k { if r != c { let f = a[r][c] / a[c][c]; for j in c..=k { a[r][j] -= f * a[c][j] } } }
    }
    (0..k).map(|i| a[i][k] / a[i][i]).collect()
}
fn har_fc(x: &[Vec<f64>], ly: &[f64], warm: usize) -> Vec<Option<f64>> {
    (0..ly.len()).map(|i| {
        if i < warm { return None }
        let b = ols(&x[..i], &ly[..i]);
        let fit = |r: &Vec<f64>| b[0] + r.iter().zip(&b[1..]).map(|(p, q)| p * q).sum::<f64>();
        let smear = mean(&(0..i).map(|j| (ly[j] - fit(&x[j])).exp()).collect::<Vec<_>>()); // 로그 → 수준 보정
        Some(fit(&x[i]).exp() * smear)
    }).collect()
}
fn qlike(rv: f64, f: f64) -> f64 { rv / f - (rv / f).ln() - 1.0 }

struct Row { line: String, p: f64, ok: bool }
fn verdict(ok: bool) -> &'static str { if ok { "**통과**" } else { "불통과" } }

pub fn run(a: &[String]) {
    let dir = a.first().map(String::as_str).unwrap_or("tmp/qqqspy_opt_20261208");
    let ix = |s: &str| daily(&format!("{dir}/raw/{s}.csv"), None);
    let (vix, vix1d, vix9d, vix3m, vxn, vvix, skew) = (ix("VIX"), ix("VIX1D"), ix("VIX9D"), ix("VIX3M"), ix("VXN"), ix("VVIX"), ix("SKEW"));
    let gex_all = daily(&format!("{dir}/raw/DIX.csv"), Some(3));
    let dix = daily(&format!("{dir}/raw/DIX.csv"), Some(2));
    // GEX 직전 252행 순위(자기 포함, 작은 값 비율)
    let gv: Vec<(i64, f64)> = gex_all.iter().map(|(d, v)| (*d, *v)).collect();
    let grank: BTreeMap<i64, f64> = (0..gv.len()).filter(|&i| i >= 251).map(|i| {
        let w = &gv[i + 1 - 252..=i];
        (gv[i].0, w.iter().filter(|x| x.1 < gv[i].1).count() as f64 / 251.0)
    }).collect();
    let px_all = daily(&format!("{dir}/raw/DIX.csv"), Some(1));
    let pv: Vec<(i64, f64)> = px_all.iter().map(|(d, v)| (*d, *v)).collect();
    let prank: BTreeMap<i64, f64> = (251..pv.len()).map(|i| (pv[i].0, pv[i + 1 - 252..=i].iter().filter(|x| x.1 < pv[i].1).count() as f64 / 251.0)).collect();
    let last = |m: &BTreeMap<i64, f64>, d: i64| m.range(..=d).next_back().map(|x| *x.1); // d 이하 마지막 값
    let (d0, d1) = (day_of(D0).unwrap(), day_of(D1).unwrap());
    let cal: Vec<i64> = vix.keys().copied().filter(|&d| d >= d0 - 40 && d <= d1 + 10).collect();
    let mut out = String::new();
    writeln!(out, "# 결과: QQQ·SPY 무기한 × 무료 옵션 자료 (rtresearch optfree)\n\n사전등록 `docs/prereg/qqq_spy_options_free_20261208.md`(9e6d657f). 붓스트랩 {NB}회 · 날 블록(5일 지평은 5). 통과 = 사전 문턱.\n").unwrap();
    let mut table: Vec<(String, String, Row)> = vec![];

    for sym in ["SPYUSDT", "QQQUSDT"] {
        let px = load_px(&format!("{dir}/kl"), sym);
        let iv_of = |d: i64| if sym == "SPYUSDT" { last(&vix1d, d) } else { last(&vxn, d) };
        let wk_iv = |d: i64| if sym == "SPYUSDT" { last(&vix, d) } else { last(&vxn, d) };
        // 일별 행
        struct D { d: i64, cc: f64, rv: f64, rest: f64, last: f64, r5: f64, prev: i64 }
        let mut rows: Vec<D> = vec![];
        for w in cal.windows(2) {
            let (p, d) = (w[0], w[1]);
            if d < d0 + 1 || d > d1 { continue }
            let (cp, cd) = match (px.p(et_ms(p, 16, 0)), px.p(et_ms(d, 16, 0))) { (Some(a), Some(b)) => (a, b), _ => continue };
            let Some(rv) = px.rv(et_ms(p, 16, 0), et_ms(d, 16, 0)) else { continue };
            let k = cal.iter().position(|&x| x == d).unwrap();
            let r5 = cal.get(k + 4).and_then(|&e| px.p(et_ms(e, 16, 0))).map_or(f64::NAN, |c| (c / cp).ln());
            let (rest, lst) = match px.p(et_ms(d, 15, 30)) { Some(m) if ymd(d) != "2026-11-27" => ((m / cp).ln(), (cd / m).ln()), _ => (f64::NAN, f64::NAN) };
            rows.push(D { d, cc: (cd / cp).ln(), rv, rest, last: lst, r5, prev: p });
        }
        let n = rows.len();
        writeln!(out, "## {sym} — 거래일 {n} ({} ~ {})\n", ymd(rows[0].d), ymd(rows[n - 1].d)).unwrap();
        // 단측: p = 0 이하 비율 · 양측(H1c·R1·R5·R6): 2 × 작은 꼬리
        let mut put = |id: &str, desc: String, ok: bool| { let f = LAST.with(|c| c.get()); let two = ["H1c", "R1", "R5", "R6"].iter().any(|k| id.starts_with(k));
            table.push((id.to_string(), sym.to_string(), Row { line: format!("{desc} → {}", verdict(ok)), p: if two { 2.0 * f.min(1.0 - f) } else { f }, ok })) };

        // ── H1 감마 × 마감 30분 ──
        let h: Vec<&D> = rows.iter().filter(|r| r.rest.is_finite()).collect();
        let (xr, yl): (Vec<f64>, Vec<f64>) = (h.iter().map(|r| r.rest).collect(), h.iter().map(|r| r.last).collect());
        let gr: Vec<f64> = h.iter().map(|r| last(&grank, r.prev).unwrap_or(f64::NAN)).collect();
        let (b, q) = boot(h.len(), 1, 11, &|ix| slope(&pick(&xr, ix), &pick(&yl, ix)));
        put("H1a", format!("마지막 30분 ~ 나머지 기울기 β {b:+.4} (단측 90% 하한 {:+.4}, n {})", q[1], h.len()), q[1] > 0.0);
        let grp = |ix: &[usize], lo: bool| { let s: Vec<usize> = ix.iter().copied().filter(|&i| if lo { gr[i] < 1.0 / 3.0 } else { gr[i] > 2.0 / 3.0 }).collect(); slope(&pick(&xr, &s), &pick(&yl, &s)) };
        let (bd, q) = boot(h.len(), 1, 12, &|ix| grp(ix, true) - grp(ix, false));
        let (nlo, nhi) = (gr.iter().filter(|&&g| g < 1.0 / 3.0).count(), gr.iter().filter(|&&g| g > 2.0 / 3.0).count());
        let all: Vec<usize> = (0..h.len()).collect();
        put("H1b", format!("낮은 감마 β {:+.4}({nlo}일) − 높은 감마 β {:+.4}({nhi}일) = {bd:+.4} (단측 90% 하한 {:+.4})", grp(&all, true), grp(&all, false), q[1]), q[1] > 0.0);
        for (lab, lo_only) in [("H1c-i 전체", false), ("H1c-ii 낮은 감마", true)] {
            let s: Vec<usize> = (0..h.len()).filter(|&i| !lo_only || gr[i] < 1.0 / 3.0).collect();
            let pnl0: Vec<f64> = s.iter().map(|&i| xr[i].signum() * yl[i] * 1e4).collect();
            let net: Vec<f64> = pnl0.iter().map(|x| x - COST).collect();
            let (m, qn) = boot(net.len(), 1, 13, &|ix| mean(&pick(&net, ix)));
            let (m0, q0) = (m + COST, qn.map(|x| x + COST));
            let (lo95, hi95) = (qn[2], qn[3]);
            let mut rng = Rng(99);
            let mut rnd: Vec<f64> = (0..NB).map(|_| mean(&s.iter().map(|&i| if rng.next(2) == 0 { yl[i] } else { -yl[i] } * 1e4).collect::<Vec<_>>())).collect();
            let pct = rnd.iter().filter(|&&x| x < m0).count() as f64 / NB as f64 * 100.0;
            let lng = mean(&s.iter().map(|&i| yl[i] * 1e4).collect::<Vec<_>>());
            let wins = pnl0.iter().filter(|&&x| x > 0.0).count();
            let _ = qt(&mut rnd, 0.5);
            put(lab, format!("거래 {} · 비용 전 {m0:+.2}bp [{:+.2}, {:+.2}] · 엄격(왕복 {COST}bp) {m:+.2} [{lo95:+.2}, {hi95:+.2}] · 승 {wins}/{} · 무작위 방향 {pct:.0}분위 · 늘 롱 {lng:+.2} · 늘 숏 {:+.2} · 통과 후보(비용 0) {}", pnl0.len(), q0[2], q0[3], pnl0.len(), -lng, if q0[2] > 0.0 { "예" } else { "아니오" }), lo95 > 0.0);
        }
        // 보조: 첫 30분 → 마지막 30분
        let f30: Vec<(f64, f64)> = h.iter().filter_map(|r| { let a = px.p(et_ms(r.d, 9, 30))?; let b = px.p(et_ms(r.d, 10, 0))?; Some(((b / a).ln(), r.last)) }).collect();
        writeln!(out, "- 보조 Gao 외: 첫 30분 → 마지막 30분 기울기 {:+.4} (n {})", slope(&f30.iter().map(|x| x.0).collect::<Vec<_>>(), &f30.iter().map(|x| x.1).collect::<Vec<_>>()), f30.len()).unwrap();

        // ── 크기: HAR 확장 창 ──
        let lrv: Vec<f64> = rows.iter().map(|r| r.rv.ln()).collect();
        let k0 = 22;
        let idx: Vec<usize> = (k0..n).collect(); // 22일 이력 있는 행
        let har_x = |i: usize| vec![lrv[i - 1], mean(&rows[i - 5..i].iter().map(|r| r.rv).collect::<Vec<_>>()).ln(), mean(&rows[i - 22..i].iter().map(|r| r.rv).collect::<Vec<_>>()).ln()];
        let ly: Vec<f64> = idx.iter().map(|&i| lrv[i]).collect();
        let feat = |extra: &dyn Fn(usize) -> Option<Vec<f64>>| -> Option<Vec<Vec<f64>>> { idx.iter().map(|&i| { let mut x = har_x(i); x.extend(extra(i)?); Some(x) }).collect() };
        let warm = 40;
        let rvv: Vec<f64> = idx.iter().map(|&i| rows[i].rv).collect();
        let losses = |x: &[Vec<f64>]| -> Vec<f64> { har_fc(x, &ly, warm).iter().zip(&rvv).filter_map(|(f, &r)| Some(qlike(r, (*f)?))).collect() };
        let base = losses(&feat(&|_| Some(vec![])).unwrap());
        let naive: Vec<f64> = idx.iter().skip(warm).map(|&i| qlike(rows[i].rv, mean(&rows[i - 22..i].iter().map(|r| r.rv).collect::<Vec<_>>()))).collect();
        let cmp = |lb: &[f64], lm: &[f64], seed: u64| { let d: Vec<f64> = lb.iter().zip(lm).map(|(a, b)| a - b).collect(); boot(d.len(), 1, seed, &|ix| mean(&pick(&d, ix))) };
        let (pc, qpc) = cmp(&naive, &base, 21);
        let alive = qpc[1] > 0.0;
        writeln!(out, "- 양성 대조: 고정 22일 평균 QLIKE {:.3} → HAR {:.3} (개선 {pc:+.3}, 단측 90% 하한 {:+.3}) → 장치 {}", mean(&naive), mean(&base), qpc[1], if alive { "삶" } else { "죽음(크기 판정 보류)" }).unwrap();
        let iv = |i: usize| iv_of(rows[i].prev).map(|v| vec![((v / 100.0).powi(2) / 252.0).ln()]);
        let x_iv = feat(&iv).unwrap();
        let l_iv = losses(&x_iv);
        let (g, q) = cmp(&base, &l_iv, 22);
        put("H2", format!("HAR {:.3} → HAR+IV({}) {:.3} · 개선 {g:+.3} (단측 90% 하한 {:+.3}, 채점 {}일)", mean(&base), if sym == "SPYUSDT" { "VIX1D" } else { "VXN" }, mean(&l_iv), q[1], base.len()), alive && q[1] > 0.0);
        let rg = |i: usize| last(&grank, rows[i].prev).map(|g| vec![g]);
        let (g, q) = cmp(&base, &losses(&feat(&rg).unwrap()), 23);
        put("R2", format!("HAR + GEX 순위 · QLIKE 개선 {g:+.3} (단측 90% 하한 {:+.3})", q[1]), alive && q[1] > 0.0);
        let ts = |i: usize| { let p = rows[i].prev; Some(vec![(last(&vix9d, p)? / last(&vix, p)?).ln(), (last(&vix, p)? / last(&vix3m, p)?).ln()]) };
        let (g, q) = cmp(&base, &losses(&feat(&ts).unwrap()), 24);
        put("R3", format!("HAR + 기간구조(VIX9D/VIX·VIX/VIX3M) · QLIKE 개선 {g:+.3} (단측 90% 하한 {:+.3})", q[1]), alive && q[1] > 0.0);
        let vv = |i: usize| { let mut x = iv(i)?; x.push(last(&vvix, rows[i].prev)?.ln()); Some(x) };
        let (g, q) = cmp(&l_iv, &losses(&feat(&vv).unwrap()), 25);
        put("R4", format!("HAR+IV 위 VVIX · QLIKE 개선 {g:+.3} (단측 90% 하한 {:+.3})", q[1]), alive && q[1] > 0.0);
        // 보조: 띠 보정
        let z: Vec<f64> = rows.iter().filter_map(|r| Some(r.cc / (iv_of(r.prev)? / 100.0 / 252f64.sqrt()))).collect();
        let inside = z.iter().filter(|x| x.abs() < 1.0).count();
        writeln!(out, "- 보조 띠 보정({}): |z|<1 {inside}/{} = {:.1}% (이론 68.3%) · RMS(z) {:.2} (1 이면 맞음 · 작으면 띠가 넓음)", if sym == "SPYUSDT" { "VIX1D" } else { "VXN" }, z.len(), inside as f64 / z.len() as f64 * 100.0, (z.iter().map(|x| x * x).sum::<f64>() / z.len() as f64).sqrt()).unwrap();
        // 보조: 감마 3분위별 실현 변동성
        let mut by = [(0.0, 0); 3];
        for r in &rows { if let Some(g) = last(&grank, r.prev) { let k = ((g * 3.0) as usize).min(2); by[k].0 += (r.rv * 252.0).sqrt(); by[k].1 += 1 } }
        writeln!(out, "- 보조 전날 GEX 순위 3분위별 다음 날 실현 변동성(연율): 낮음 {:.1}%({}일) · 중간 {:.1}%({}) · 높음 {:.1}%({})", by[0].0 / by[0].1 as f64 * 100.0, by[0].1, by[1].0 / by[1].1 as f64 * 100.0, by[1].1, by[2].0 / by[2].1 as f64 * 100.0, by[2].1).unwrap();

        // ── H3 주말 ──
        let mut wk: Vec<(f64, f64)> = vec![];
        for w in cal.windows(2) {
            let (f, m) = (w[0], w[1]);
            if f < d0 || f > d1 || m - f != 3 { continue }
            if let (Some(cf), Some(pm), Some(v)) = (px.p(et_ms(f, 16, 0)), px.p(et_ms(m, 9, 30)), wk_iv(f)) { wk.push((v, (pm / cf).ln().abs())) }
        }
        let (wx, wy): (Vec<f64>, Vec<f64>) = (wk.iter().map(|x| x.0).collect(), wk.iter().map(|x| x.1).collect());
        let (s, q) = boot(wk.len(), 1, 31, &|ix| spear(&pick(&wx, ix), &pick(&wy, ix)));
        put("H3", format!("금요일 {} ↔ 주말 절대 수익 스피어만 {s:+.3} (단측 90% 하한 {:+.3}, 주말 {})", if sym == "SPYUSDT" { "VIX" } else { "VXN" }, q[1], wk.len()), q[1] > 0.0);

        // ── 방향 재검정 ──
        let ic = |sig: &dyn Fn(&D) -> Option<f64>, tgt: &dyn Fn(&D) -> f64, l: usize, seed: u64| {
            let v: Vec<(f64, f64)> = rows.iter().filter_map(|r| { let t = tgt(r); if !t.is_finite() { return None } Some((sig(r)?, t)) }).collect();
            let (x, y): (Vec<f64>, Vec<f64>) = (v.iter().map(|a| a.0).collect(), v.iter().map(|a| a.1).collect());
            let (s, q) = boot(x.len(), l, seed, &|ix| spear(&pick(&x, ix), &pick(&y, ix)));
            (s, q, x.len())
        };
        let two = |_s: f64, q: [f64; 5]| q[0] > 0.0 || q[4] < 0.0; // 양측 90%
        let (s, q, m) = ic(&|r| last(&grank, r.prev), &|r| r.cc, 1, 41);
        put("R1", format!("GEX 순위 → 다음 날 수익 IC {s:+.3} [{:+.3}, {:+.3}] n {m}", q[0], q[4]), two(s, q));
        for (id, tgt, l) in [("R5-1d", 0, 1), ("R5-5d", 1, 5)] {
            let (s, q, m) = ic(&|r| last(&skew, r.prev), &|r| if tgt == 0 { r.cc } else { r.r5 }, l, 42 + tgt as u64);
            put(id, format!("SKEW → {} 수익 IC {s:+.3} [{:+.3}, {:+.3}] n {m}", if tgt == 0 { "1일" } else { "5일" }, q[0], q[4]), two(s, q));
        }
        let vrp = |r: &D| { let k = rows.iter().position(|x| x.d == r.d)?; if k < 22 { return None } Some((last(&vix, r.prev)? / 100.0).powi(2) / 252.0 - mean(&rows[k - 22..k].iter().map(|x| x.rv).collect::<Vec<_>>())) };
        for (id, tgt, l) in [("R6-1d", 0, 1), ("R6-5d", 1, 5)] {
            let (s, q, m) = ic(&vrp, &|r| if tgt == 0 { r.cc } else { r.r5 }, l, 44 + tgt as u64);
            put(id, format!("VRP(VIX²/252 − 22일 RV) → {} 수익 IC {s:+.3} [{:+.3}, {:+.3}] n {m}", if tgt == 0 { "1일" } else { "5일" }, q[0], q[4]), two(s, q));
        }
        let (s, q, m) = ic(&|r| last(&dix, r.prev), &|r| r.r5, 5, 46);
        put("R7", format!("DIX → 5일 수익 IC {s:+.3} (단측 90% 하한 {:+.3}) n {m}", q[1]), q[1] > 0.0);
        // R8 감마 국면 × 다음 날 이어짐
        let v8: Vec<(f64, f64, f64)> = rows.windows(2).filter_map(|w| Some((w[0].cc, w[1].cc, last(&grank, w[1].prev)?))).collect();
        let g8 = |ix: &[usize], lo: bool| { let s: Vec<&(f64, f64, f64)> = ix.iter().map(|&i| &v8[i]).filter(|t| if lo { t.2 < 1.0 / 3.0 } else { t.2 > 2.0 / 3.0 }).collect(); slope(&s.iter().map(|t| t.0).collect::<Vec<_>>(), &s.iter().map(|t| t.1).collect::<Vec<_>>()) };
        let (d8, q) = boot(v8.len(), 1, 47, &|ix| g8(ix, true) - g8(ix, false));
        let a8: Vec<usize> = (0..v8.len()).collect();
        put("R8", format!("다음 날 이어짐 기울기 낮은 감마 {:+.3} − 높은 감마 {:+.3} = {d8:+.3} (단측 90% 하한 {:+.3})", g8(&a8, true), g8(&a8, false), q[1]), q[1] > 0.0);

        // ── 보조 견고성(결과 본 뒤 추가 · 판정 안 바꿈): 방향 통과 칸이 «직전 추세»의 사본인가 · 반기 부호 ──
        let partial = |x: &[f64], y: &[f64], z: &[f64]| { // 순위 편상관(z 통제)
            let (rx, ry, rz) = (ranks(x), ranks(y), ranks(z));
            let res = |a: &[f64]| { let b = slope(&rz, a); let (ma, mz) = (mean(a), mean(&rz)); a.iter().zip(&rz).map(|(p, q)| p - ma - b * (q - mz)).collect::<Vec<_>>() };
            pearson(&res(&rx), &res(&ry))
        };
        let r22 = |k: usize| if k >= 22 { Some(rows[k - 22..k].iter().map(|r| r.cc).sum::<f64>()) } else { None }; // d−1 까지 22일 수익
        let mid = rows[n / 2].d;
        for (lab, sig, five) in [("GEX 순위→1일", 0, false), ("SKEW→1일", 1, false), ("SKEW→5일", 1, true)] {
            let v: Vec<(f64, f64, f64, i64)> = (0..n).filter_map(|k| { let r = &rows[k]; let t = if five { r.r5 } else { r.cc }; if !t.is_finite() { return None }
                Some((if sig == 0 { last(&grank, r.prev)? } else { last(&skew, r.prev)? }, t, r22(k)?, r.d)) }).collect();
            let col = |f: &dyn Fn(&(f64, f64, f64, i64)) -> f64, w: &dyn Fn(i64) -> bool| v.iter().filter(|t| w(t.3)).map(f).collect::<Vec<f64>>();
            let all = |_: i64| true;
            let (x, y, z) = (col(&|t| t.0, &all), col(&|t| t.1, &all), col(&|t| t.2, &all));
            let h1 = spear(&col(&|t| t.0, &|d| d < mid), &col(&|t| t.1, &|d| d < mid));
            let h2 = spear(&col(&|t| t.0, &|d| d >= mid), &col(&|t| t.1, &|d| d >= mid));
            writeln!(out, "- 보조 견고성 {lab}: IC {:+.3}(n {}) · 신호↔직전 22일 수익 {:+.3} · 22일 수익 통제 편 IC {:+.3} · 직전 22일 수익 단독 IC {:+.3} · 앞 반기 {h1:+.3} / 뒤 반기 {h2:+.3}",
                spear(&x, &y), x.len(), spear(&x, &z), partial(&x, &y, &z), spear(&z, &y)).unwrap();
        }
        // GEX 의 «가격 수준 사본» 점검(코인 09-20 교훈): SPX 종가 252일 순위 통제 · GEX↔SKEW 겹침
        let v: Vec<(f64, f64, f64, f64)> = rows.iter().filter_map(|r| Some((last(&grank, r.prev)?, last(&skew, r.prev)?, last(&prank, r.prev)?, r.cc))).collect();
        let c = |f: fn(&(f64, f64, f64, f64)) -> f64| v.iter().map(f).collect::<Vec<f64>>();
        let (g, sk, pr, y) = (c(|t| t.0), c(|t| t.1), c(|t| t.2), c(|t| t.3));
        writeln!(out, "- 보조 수준 점검: GEX 순위↔SPX 가격 순위 {:+.3} · 가격 순위 통제 편 IC: GEX {:+.3} · SKEW {:+.3} · 가격 순위 단독 IC {:+.3} · GEX↔SKEW {:+.3} · SKEW 통제 편 GEX IC {:+.3}",
            spear(&g, &pr), partial(&g, &y, &pr), partial(&sk, &y, &pr), spear(&pr, &y), spear(&g, &sk), partial(&g, &y, &sk)).unwrap();
        // 주말: 금요일 IV 가 금요일까지의 실현 변동성(22일 평균) 위에 보태는가
        let mut wk2: Vec<(f64, f64, f64)> = vec![];
        for w in cal.windows(2) {
            let (f, m) = (w[0], w[1]);
            if f < d0 || f > d1 || m - f != 3 { continue }
            let Some(k) = rows.iter().position(|r| r.d == f) else { continue };
            if k < 21 { continue }
            if let (Some(cf), Some(pm), Some(v)) = (px.p(et_ms(f, 16, 0)), px.p(et_ms(m, 9, 30)), wk_iv(f)) {
                wk2.push((v, (pm / cf).ln().abs(), mean(&rows[k - 21..=k].iter().map(|r| r.rv).collect::<Vec<_>>())));
            }
        }
        // 띠 눈금: 주말(금 16:00→월 09:30) 분산 ÷ 내재 하루 분산 — 주말 1번이 «평일 며칠치»인가 (평일 같은 비 함께)
        let wd: f64 = mean(&rows.iter().filter_map(|r| Some(r.cc.powi(2) / (wk_iv(r.prev)? / 100.0).powi(2) * 252.0)).collect::<Vec<_>>());
        writeln!(out, "- 보조 띠 눈금({}): 주말 실현 분산 ÷ 내재 하루 분산 = {:.2}일치 · 평일 하루 같은 비 {:.2}", if sym == "SPYUSDT" { "VIX" } else { "VXN" },
            mean(&wk2.iter().map(|t| t.1.powi(2) / (t.0 / 100.0).powi(2) * 252.0).collect::<Vec<_>>()), wd).unwrap();
        let (a1, a2, a3): (Vec<f64>, Vec<f64>, Vec<f64>) = (wk2.iter().map(|t| t.0).collect(), wk2.iter().map(|t| t.1).collect(), wk2.iter().map(|t| t.2).collect());
        writeln!(out, "- 보조 주말(22일 RV 있는 {}주말): IV↔주말 절대 수익 {:+.3} · 22일 RV↔주말 절대 수익 {:+.3} · RV 통제 편 IV {:+.3} · IV↔RV {:+.3}", wk2.len(), spear(&a1, &a2), spear(&a3, &a2), partial(&a1, &a2, &a3), spear(&a1, &a3)).unwrap();
        // H1 반대(되돌림) 서술: 결과 본 뒤 알아챈 것 — 판정 아님
        let fade: Vec<f64> = (0..h.len()).map(|i| -xr[i].signum() * yl[i] * 1e4).collect();
        writeln!(out, "- 보조(사후 관찰 · 판정 아님) 마감 30분 되돌림(반대 방향) 비용 전 {:+.2}bp/거래 · 앞 반기 {:+.2} / 뒤 반기 {:+.2}", mean(&fade), mean(&fade[..fade.len() / 2]), mean(&fade[fade.len() / 2..])).unwrap();
        writeln!(out).unwrap();
    }
    writeln!(out, "## 주 판정 표\n\n| 판정 | 종목 | 결과 | p | Holm(족별) |\n|---|---|---|---|---|").unwrap();
    let passes = table.iter().filter(|t| t.2.line.contains("**통과**")).count();
    // 족별 Holm(종목마다): H1 · 크기(H2·H3·R2~R4) · 방향(R1·R5~R8) — 문턱 = 판정 등급과 같은 α(단측 .10 · 양측 .10, H1c 는 .05)
    let fam = |id: &str| if id.starts_with("H1") { 0 } else if ["H2", "H3", "R2", "R3", "R4"].iter().any(|k| id.starts_with(k)) { 1 } else { 2 };
    let mut holm = vec![false; table.len()];
    for sy in ["SPYUSDT", "QQQUSDT"] { for f in 0..3 {
        let mut ix: Vec<usize> = (0..table.len()).filter(|&i| table[i].1 == sy && fam(&table[i].0) == f).collect();
        ix.sort_by(|&a, &b| table[a].2.p.partial_cmp(&table[b].2.p).unwrap());
        let m = ix.len();
        for (k, &i) in ix.iter().enumerate() { let a = if table[i].0.starts_with("H1c") { 0.05 } else { 0.10 }; if table[i].2.p <= a / (m - k) as f64 { holm[i] = table[i].2.ok } else { break } } // 반대 방향 유의 = 기각이되 통과 아님
    } }
    for (i, (id, s, r)) in table.iter().enumerate() { writeln!(out, "| {id} | {} | {} | {:.3} | {} |", s.trim_end_matches("USDT"), r.line, r.p, if holm[i] { "통과" } else if r.ok { "탈락" } else { "—" }).unwrap() }
    writeln!(out, "\n통과 {passes}/{} 칸 (우연 기대 ≈ {:.1}).", table.len(), table.len() as f64 * 0.1).unwrap();
    std::fs::write(format!("{dir}/results.md"), &out).unwrap();
    print!("{out}");
}

pub fn selftest() {
    assert!((spear(&[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0, 25.0, 99.0]) - 1.0).abs() < 1e-12);
    assert!((slope(&[0.0, 1.0, 2.0], &[1.0, 3.0, 5.0]) - 2.0).abs() < 1e-12);
    // 2026-04-06 09:30 ET(서머타임) = 13:30 UTC = 1775482200000 (보관소 첫 봉 시각)
    assert_eq!(et_ms(day_of("2026-04-06").unwrap(), 9, 30), 1_775_482_200_000);
    assert_eq!(et_ms(day_of("2026-12-01").unwrap(), 16, 0), (rtbase::days_from_civil(2026, 12, 1) * 86_400 + 21 * 3600) * 1000);
    let b = ols(&[vec![0.0], vec![1.0], vec![2.0], vec![3.0]], &[1.0, 3.0, 5.0, 7.0]);
    assert!((b[0] - 1.0).abs() < 1e-6 && (b[1] - 2.0).abs() < 1e-6);
    // 주입 양성 대조: r_last = 0.2·r_rest + 잡음이면 β 하한 > 0
    let mut rng = Rng(5);
    let mut u = || (rng.next(10_000) as f64 / 10_000.0) - 0.5;
    let x: Vec<f64> = (0..170).map(|_| u()).collect();
    let y: Vec<f64> = x.iter().map(|v| 0.2 * v + 0.1 * u()).collect();
    let (_, q) = boot(170, 1, 7, &|ix| slope(&pick(&x, ix), &pick(&y, ix)));
    assert!(q[1] > 0.1, "주입 기울기 못 찾음 {q:?}");
    eprintln!("optfree selftest ok");
}
