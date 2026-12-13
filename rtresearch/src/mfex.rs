//! 제외했던 묶음 X → 4시간 MFE 사건 (docs/prereg/mfe_rescore_all_20261209.md «덧붙임 — 가족 X»)
//!   ZZ_MFE_DUMP=<파일> rtresearch mfex <five 폴더(m1t)> <x 폴더(bd·fund·opt)> <raw 폴더(metrics·aggTrades)>  → 채점 `zzentry mfeall`
//! 결정 = 그 시각까지 마감된 자료만 · 분위 = 직전 30일 같은 결정 시각 값의 10·90% · 방향 = 원 연구 주장.
use crate::zzentry::{mark, mcell, mcell_off, mflush};
use std::collections::{BTreeMap, VecDeque};

const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
const MIN: i64 = 60_000;
const HOUR: i64 = 3_600_000;
const DAY: i64 = 86_400_000;
const NAN: f64 = f64::NAN;
fn day0(y: i64, m: i64, d: i64) -> i64 { rtbase::days_from_civil(y, m, d) * DAY }
fn w0(sym: &str) -> i64 { if sym == "SOXLUSDT" { day0(2026, 5, 15) } else { day0(2026, 4, 6) } }
fn w1() -> i64 { crate::zzentry::t_end() }
fn sgn(x: f64) -> i8 { if x > 0.0 { 1 } else if x < 0.0 { -1 } else { 0 } }
fn ceil_min(t: i64) -> i64 { (t + MIN - 1).div_euclid(MIN) * MIN }

/// 1분 격자(하루 시작 정렬) · 자료 없는 분 = 앞 종가·거래량 0 · real = 실제 봉
pub(crate) struct M { pub t0: i64, pub c: Vec<f64>, pub h: Vec<f64>, pub l: Vec<f64>, pub v: Vec<f64>, pub tb: Vec<f64>, pub real: Vec<bool> }
impl M {
    pub(crate) fn load(path: &str) -> M {
        let rows: Vec<[f64; 7]> = std::fs::read_to_string(path).unwrap().lines().map(|l| { let v: Vec<f64> = l.split(' ').map(|x| x.parse().unwrap()).collect(); [v[0], v[1], v[2], v[3], v[4], v[5], v[6]] }).collect();
        let first = rows[0][0] as i64;
        let t0 = first - first.rem_euclid(DAY);
        let n = ((rows[rows.len() - 1][0] as i64 - t0) / MIN) as usize + 1;
        let mut m = M { t0, c: vec![NAN; n], h: vec![NAN; n], l: vec![NAN; n], v: vec![0.0; n], tb: vec![0.0; n], real: vec![false; n] };
        for r in &rows { let i = ((r[0] as i64 - t0) / MIN) as usize; m.h[i] = r[2]; m.l[i] = r[3]; m.c[i] = r[4]; m.v[i] = r[5]; m.tb[i] = r[6]; m.real[i] = true }
        for i in 1..n { if !m.real[i] { let p = m.c[i - 1]; m.c[i] = p; m.h[i] = p; m.l[i] = p } }
        m
    }
    pub(crate) fn n(&self) -> usize { self.c.len() }
    fn t(&self, i: usize) -> i64 { self.t0 + i as i64 * MIN }
    /// 시각 known 직전에 끝난 분
    pub(crate) fn at(&self, known: i64) -> Option<usize> { let k = (known - self.t0) / MIN - 1; (k >= 0 && (k as usize) < self.n()).then_some(k as usize) }
}
/// 시점 정렬 계열에서 known 이하 마지막 값(stale 넘게 묵으면 None)
pub(crate) fn asof(s: &[(i64, f64)], known: i64, stale: i64) -> Option<f64> {
    let k = s.partition_point(|x| x.0 <= known);
    (k > 0 && known - s[k - 1].0 <= stale && s[k - 1].1.is_finite()).then(|| s[k - 1].1)
}
/// 분위 사건: 직전 win 안 값 분포(최소 mn 개)의 상위 10% → +1 · 하위 10% → −1
fn decile(pts: &[(i64, f64)], win: i64, mn: usize) -> Vec<(i64, i8)> {
    let mut q: VecDeque<(i64, f64)> = VecDeque::new();
    let mut out = vec![];
    for &(t, v) in pts {
        while q.front().is_some_and(|x| x.0 < t - win) { q.pop_front(); }
        if q.len() >= mn && v.is_finite() {
            let mut w: Vec<f64> = q.iter().map(|x| x.1).collect();
            w.sort_by(f64::total_cmp);
            if v >= w[w.len() * 9 / 10] { out.push((t, 1)) } else if v <= w[w.len() / 10] { out.push((t, -1)) }
        }
        if v.is_finite() { q.push_back((t, v)) }
    }
    out
}
fn put(sym: &str, cell: &str, ev: impl IntoIterator<Item = (i64, i8)>, sign: i8) {
    mcell(sym, &format!("x:{cell}"));
    for (t, d) in ev { if d != 0 && t >= w0(sym) && t < w1() { mark(t, (d * sign) as f64, NAN) } }
    mcell_off();
}
pub(crate) fn zip_lines(path: &str, mut f: impl FnMut(&str)) {
    let out = std::process::Command::new("unzip").args(["-p", path]).output().unwrap();
    for l in String::from_utf8_lossy(&out.stdout).lines() { f(l) }
}
pub(crate) fn files(dir: &str, pat: &str) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir).map(|r| r.filter_map(|e| e.ok()).map(|e| e.path().to_string_lossy().into_owned()).filter(|p| p.contains(pat)).collect()).unwrap_or_default();
    v.sort();
    v
}
pub(crate) fn ts_of(s: &str) -> Option<i64> { // "2026-06-01 00:10:00"
    let n = |a: usize, b: usize| s.get(a..b)?.parse::<i64>().ok();
    Some(rtbase::days_from_civil(n(0, 4)?, n(5, 7)?, n(8, 10)?) * DAY + n(11, 13)? * HOUR + n(14, 16)? * MIN + n(17, 19)? * 1000)
}
/// metrics → [OI, 계정 롱숏비, 상위 포지션 롱숏비, 테이커 비] 계열(시각 = create_time)
pub(crate) fn metrics(raw: &str, sym: &str) -> [Vec<(i64, f64)>; 4] {
    let mut o: [Vec<(i64, f64)>; 4] = Default::default();
    for f in files(&format!("{raw}/{sym}"), "-metrics-") {
        zip_lines(&f, |l| {
            let w: Vec<&str> = l.split(',').collect();
            let Some(t) = ts_of(w[0]) else { return };
            // create_time X 행 = [X, X+5분) 구간 값(테이커 비로 실측 확인: 다음 5분 1분봉 비와 일치) → 알려지는 시각 X+5분
            for (k, c) in [(0, 2), (1, 6), (2, 5), (3, 7)] { o[k].push((t + 5 * MIN, w[c].parse().unwrap_or(NAN))) }
        });
    }
    for s in &mut o { s.sort_by_key(|x| x.0) }
    o
}
/// bookDepth → (±1% 불균형, ±5% 불균형) 계열
fn book(x: &str, sym: &str) -> [Vec<(i64, f64)>; 2] {
    let mut snap: BTreeMap<i64, [f64; 4]> = BTreeMap::new(); // [−1, +1, −5, +5]
    for f in files(&format!("{x}/bd/{sym}"), "-bookDepth-") {
        zip_lines(&f, |l| {
            let w: Vec<&str> = l.split(',').collect();
            let (Some(t), Ok(p), Ok(d)) = (ts_of(w[0]), w[1].parse::<f64>(), w[2].parse::<f64>()) else { return };
            let k = match p as i64 { -1 => 0, 1 => 1, -5 => 2, 5 => 3, _ => return };
            snap.entry(t).or_insert([NAN; 4])[k] = d;
        });
    }
    let imb = |a: f64, b: f64| (a - b) / (a + b);
    [snap.iter().map(|(&t, s)| (t, imb(s[0], s[1]))).collect(), snap.iter().map(|(&t, s)| (t, imb(s[2], s[3]))).collect()]
}
pub fn funding(x: &str, sym: &str) -> Vec<(i64, f64)> {
    let mut v = vec![];
    for f in files(&format!("{x}/fund/{sym}"), "-fundingRate-") {
        zip_lines(&f, |l| { let w: Vec<&str> = l.split(',').collect(); if let (Ok(t), Ok(r)) = (w[0].parse::<i64>(), w[2].parse::<f64>()) { v.push((ceil_min(t), r)) } });
    }
    v.sort_by_key(|x| x.0);
    v
}
/// 일별 CSV(날짜 첫 열 · YYYY-MM-DD 또는 MM/DD/YYYY) → (날, 값 열 col)
fn daily_csv(path: &str, col: usize) -> Vec<(i64, f64)> {
    let Ok(s) = std::fs::read_to_string(path) else { return vec![] };
    s.lines().skip(1).filter_map(|l| {
        let w: Vec<&str> = l.split(',').collect();
        let d = w[0].trim();
        let n = |a: usize, b: usize| d.get(a..b)?.parse::<i64>().ok();
        let day = if d.as_bytes().get(2) == Some(&b'/') { rtbase::days_from_civil(n(6, 10)?, n(0, 2)?, n(3, 5)?) } else { rtbase::days_from_civil(n(0, 4)?, n(5, 7)?, n(8, 10)?) };
        Some((day, w.get(col)?.trim().parse().ok()?))
    }).collect()
}
/// 날 d 값 → 다음 거래일(파일의 다음 날짜) 09:30 ET 결정
fn next_open(v: &[(i64, f64)]) -> Vec<(i64, f64)> { v.windows(2).map(|w| (crate::optfree::et_ms(w[1].0, 9, 30), w[0].1)).collect() }

/// «Claude 판단» 5분봉 (judge.rs 의 표·이탈 식 그대로 · 호가 = bookDepth ±1% · OI = metrics)
fn judge(m: &M, oi_s: &[(i64, f64)], b1: &[(i64, f64)]) -> (Vec<(i64, i8)>, Vec<(i64, i8)>) {
    let nb = m.n() / 5;
    let (mut c, mut hi, mut lo, mut d, mut v, mut okb) = (vec![0.0; nb], vec![0.0; nb], vec![0.0; nb], vec![0.0; nb], vec![0.0; nb], vec![false; nb]);
    for j in 0..nb {
        let r = j * 5..j * 5 + 5;
        c[j] = m.c[j * 5 + 4]; hi[j] = r.clone().map(|i| m.h[i]).fold(f64::MIN, f64::max); lo[j] = r.clone().map(|i| m.l[i]).fold(f64::MAX, f64::min);
        v[j] = r.clone().map(|i| m.v[i]).sum(); d[j] = r.clone().map(|i| 2.0 * m.tb[i] - m.v[i]).sum(); okb[j] = r.clone().all(|i| m.real[i]);
    }
    let bt = |j: usize| m.t0 + j as i64 * 300_000;
    let oi: Vec<f64> = (0..=nb).map(|j| asof(oi_s, bt(j), 300_000).unwrap_or(NAN)).collect(); // oi[j] = 봉 j 시작
    let imb: Vec<f64> = (0..nb).map(|j| asof(b1, bt(j + 1), 300_000).unwrap_or(NAN)).collect();
    let (mut bad, mut rp, mut vp, mut dp, mut pv) = (vec![0u32; nb + 1], vec![0.0; nb + 1], vec![0.0; nb + 1], vec![0.0; nb + 1], vec![0.0; nb + 1]);
    for i in 0..nb { bad[i + 1] = bad[i] + !okb[i] as u32; rp[i + 1] = rp[i] + hi[i] - lo[i]; vp[i + 1] = vp[i] + v[i]; dp[i + 1] = dp[i] + d[i]; pv[i + 1] = pv[i] + v[i] * c[i] }
    let (nn, mut cs, mut num, mut den, mut cur, mut veto) = (144usize, 0.0, 0.0, 0.0, 0.0, vec![0.0; nb]);
    for i in 0..nb {
        cs += c[i]; if i >= nn { cs -= c[i - nn] }
        let tr = if i == 0 { hi[i] - lo[i] } else { (hi[i] - lo[i]).max((hi[i] - c[i - 1]).abs()).max((lo[i] - c[i - 1]).abs()) };
        if tr.is_finite() { num = num * (1.0 - 1.0 / nn as f64) + tr; den = den * (1.0 - 1.0 / nn as f64) + 1.0 }
        if i + 1 < nn || !cs.is_finite() { continue }
        let (sma, atr) = (cs / nn as f64, num / den);
        let (dev, eps) = ((c[i] - sma) / sma, atr / c[i]);
        if dev > eps { cur = 1.0 } else if dev < -eps { cur = -1.0 }
        veto[i] = cur * if (c[i] - sma).abs() / atr < 1.0 { 0.5 } else { 1.0 };
    }
    let w: Vec<f64> = (0..nb).map(|i| if i >= 99 { (pv[i + 1] - pv[i - 99]) / (vp[i + 1] - vp[i - 99]) } else { NAN }).collect();
    let rng = |a: usize, b: usize| (rp[b + 1] - rp[a]) / (b - a + 1) as f64;
    let doi = |k: usize| oi[k + 1] - oi[k];
    let (mut dirv, mut brk) = (vec![], vec![]);
    for t in 300..nb {
        if bad[t + 1] != bad[t - 300] || !imb[t].is_finite() || !oi[t - 23..=t + 1].iter().all(|x| x.is_finite()) || !c[t].is_finite() { continue }
        let r24 = rng(t - 23, t);
        let s = w[t] - w[t - 6];
        let vw = if s < 0.0 && c[t] <= w[t] + 0.5 * r24 { -1.0 } else if s > 0.0 && c[t] >= w[t] - 0.5 * r24 { 1.0 } else { 0.0 };
        let cvd = |sg: f64| {
            let (a, x, dq) = (t - 23, |k: usize| sg * c[k], |k: usize| sg * dp[k + 1]);
            let mm = (a..t).fold(a, |mm, k| if x(k) < x(mm) { k } else { mm });
            if mm == a { return false }
            let p = (a..mm).fold(a, |p, k| if x(k) > x(p) { k } else { p });
            let (drop, cd) = (x(p) - x(mm), dq(p) - dq(mm));
            drop >= 2.0 * r24 && cd > 0.0 && (x(t) - x(mm)) / drop > 0.5 && (dq(t) - dq(mm)) / cd < 0.5
        };
        let cv = cvd(-1.0) as i8 as f64 - cvd(1.0) as i8 as f64;
        let bk = if imb[t] < -0.1 { -1.0 } else if imb[t] > 0.1 { 1.0 } else { 0.0 };
        let three = |sg: f64| (t - 2..=t).all(|k| sg * (c[k] - c[k - 1]) > 0.0 && doi(k) > 0.0) && sg * (c[t] - c[t - 3]) < 0.25 * r24;
        let hf = three(-1.0) as i8 as f64 - three(1.0) as i8 as f64;
        let sum = veto[t] + vw + cv + bk + hf;
        let known = bt(t + 1);
        if sum.abs() >= 2.0 { dirv.push((known, sgn(sum))) }
        let (hh, ll) = ((t - 12..t).fold(f64::MIN, |a, k| a.max(hi[k])), (t - 12..t).fold(f64::MAX, |a, k| a.min(lo[k])));
        let out = if c[t] > hh { 1.0 } else if c[t] < ll { -1.0 } else { 0.0 };
        let mut a: Vec<f64> = (t - 12..t).map(|k| d[k].abs()).collect();
        a.sort_by(f64::total_cmp);
        if out != 0.0 && out * d[t] >= 3.0 * (a[5] + a[6]) / 2.0 && doi(t) > 0.0 { brk.push((known, sgn(out))) }
    }
    (dirv, brk)
}

/// 틱 5개 차트(12-03 tick5 정의) · aggTrades 100틱 봉 → 5·10·20·50 묶음
fn tick5(raw: &str, sym: &str) -> Vec<(i64, i8)> {
    struct E { a: f64, v: f64, n: usize, k: usize }
    impl E { fn new(n: usize, wilder: bool) -> E { E { a: if wilder { 1.0 / n as f64 } else { 2.0 / (n as f64 + 1.0) }, v: NAN, n: 0, k: n } } fn up(&mut self, x: f64) { self.n += 1; self.v = if self.v.is_nan() { x } else { self.v + self.a * (x - self.v) } } fn ok(&self) -> bool { self.n >= self.k } }
    // 층: (묶음 수, 빠른 선, 느린 선)
    let mut lay: Vec<(usize, E, E, f64, f64, usize)> = vec![(50, E::new(20, false), E::new(50, true), 0.0, 0.0, 0), (20, E::new(5, false), E::new(20, false), 0.0, 0.0, 0), (10, E::new(5, false), E::new(20, false), 0.0, 0.0, 0), (5, E::new(20, false), E::new(20, false), 0.0, 0.0, 0)];
    // 각 층 진행 중 묶음의 저가·고가 · 직전 완결 묶음 상태
    let (mut lo5, mut hi5) = (f64::MAX, f64::MIN);
    let (mut p_long, mut p_short) = (false, false);
    let mut e100 = E::new(5, false);
    let (mut cnt, mut del, mut last_t, mut px) = (0usize, 0.0, 0i64, 0.0);
    let (mut out, mut last_ev) = (vec![], [i64::MIN / 2; 2]); // MIN 이면 t − MIN 이 넘쳐 음수 → 영원히 안 걸림(첫 실행 0건)
    for f in files(&format!("{raw}/{sym}"), "-aggTrades-") {
        zip_lines(&f, |l| {
            let w: Vec<&str> = l.split(',').collect();
            let (Ok(p), Ok(q), Ok(t)) = (w[1].parse::<f64>(), w[2].parse::<f64>(), w[5].parse::<i64>()) else { return };
            del += if w[6] == "true" { -q } else { q };
            px = p; last_t = t; cnt += 1;
            lo5 = lo5.min(p); hi5 = hi5.max(p);
            if cnt < 100 { return }
            // 100틱 봉 완결
            e100.up(px);
            let (d100, c100, t100) = (del, px, last_t);
            cnt = 0; del = 0.0;
            for (k, (g, f1, f2, _, _, m)) in lay.iter_mut().enumerate() {
                *m += 1;
                if *m < *g { continue }
                *m = 0; f1.up(c100); f2.up(c100);
                if k == 3 { p_long = f1.ok() && lo5 <= f1.v; p_short = f1.ok() && hi5 >= f1.v; lo5 = f64::MAX; hi5 = f64::MIN }
            }
            if !lay.iter().all(|x| x.1.ok() && x.2.ok()) || !e100.ok() { return }
            let tr = sgn(lay[0].1.v - lay[0].2.v);
            let al = |s: i8| lay[1..3].iter().all(|x| sgn(x.1.v - x.2.v) == s);
            for (s, pb) in [(1i8, p_long), (-1i8, p_short)] {
                let k = (s < 0) as usize;
                if tr == s && al(s) && pb && sgn(c100 - e100.v) == s && sgn(d100) == s && t100 - last_ev[k] >= 300_000 { out.push((ceil_min(t100 + 1), s)); last_ev[k] = t100 }
            }
        });
    }
    out
}

/// 파비오식 경매: 전 세션 1분 거래량 프로파일 VA 70%·POC → 균형 출발이면 VA 끝 되밀림(델타 반대) · 불균형이면 VA 끝 되돌림 뒤 갭 쪽(델타 같은 쪽)
fn fabio(m: &M, stock: bool) -> Vec<(i64, i8)> {
    // 세션 = (시작 분, 끝 분)
    let days = (m.t(m.n() - 1) - m.t0) / DAY + 1;
    let ses: Vec<(usize, usize)> = (0..days).filter_map(|k| {
        let d = m.t0 / DAY + k;
        let (a, b) = if stock { let wd = (d + 4).rem_euclid(7); if !(1..=5).contains(&wd) { return None } (crate::optfree::et_ms(d, 9, 30), crate::optfree::et_ms(d, 16, 0)) } else { (d * DAY, (d + 1) * DAY) };
        let (i, j) = (((a - m.t0) / MIN) as usize, ((b - m.t0) / MIN) as usize);
        (j <= m.n() && (i..j).filter(|&x| m.real[x]).count() * 2 > j - i).then_some((i, j))
    }).collect();
    let mut out = vec![];
    for w in ses.windows(2) {
        let ((a0, b0), (a1, b1)) = (w[0], w[1]);
        let bin = m.c[b0 - 1] * 5e-4;
        let mut prof: BTreeMap<i64, f64> = BTreeMap::new();
        for i in a0..b0 { if m.real[i] { *prof.entry((m.c[i] / bin).floor() as i64).or_insert(0.0) += m.v[i] } }
        let tot: f64 = prof.values().sum();
        let Some((&poc, _)) = prof.iter().max_by(|a, b| a.1.total_cmp(b.1)) else { continue };
        let (mut lo, mut hi, mut acc) = (poc, poc, prof[&poc]);
        while acc < 0.7 * tot {
            let (dn, up) = (prof.range(..lo).next_back(), prof.range(hi + 1..).next());
            match (dn, up) { (Some(x), Some(y)) => if x.1 >= y.1 { lo = *x.0; acc += x.1 } else { hi = *y.0; acc += y.1 }, (Some(x), None) => { lo = *x.0; acc += x.1 }, (None, Some(y)) => { hi = *y.0; acc += y.1 }, _ => break }
        }
        let (val, vah) = (lo as f64 * bin, (hi + 1) as f64 * bin);
        let open = m.c[a1];
        let bal = open >= val && open <= vah;
        let (mut done_h, mut done_l) = (false, false);
        for i in a1 + 1..b1 {
            if !m.real[i] { continue }
            let dl = 2.0 * m.tb[i] - m.v[i];
            let k = m.t(i) + MIN;
            if bal {
                if !done_h && m.h[i] >= vah && m.c[i] < vah && dl < 0.0 { out.push((k, -1)); done_h = true }
                if !done_l && m.l[i] <= val && m.c[i] > val && dl > 0.0 { out.push((k, 1)); done_l = true }
            } else if open > vah {
                if !done_h && m.l[i] <= vah && m.c[i] > vah && dl > 0.0 { out.push((k, 1)); done_h = true }
            } else if !done_l && m.h[i] >= val && m.c[i] < val && dl < 0.0 { out.push((k, -1)); done_l = true }
        }
    }
    out
}

fn asset(sym: &str, five: &str, x: &str, raw: &str, ms: &BTreeMap<&str, M>, books: &BTreeMap<&str, [Vec<(i64, f64)>; 2]>) {
    let m = &ms[sym];
    let met = metrics(raw, sym);
    let bk = &books[sym];
    let _ = five;
    // 정시 결정 시각 (창 안 · 직전 30일 분위용으로 창 30일 전부터)
    let hours: Vec<i64> = ((w0(sym) - 31 * DAY) / HOUR..w1() / HOUR).map(|h| h * HOUR).filter(|&k| m.at(k).is_some_and(|i| i >= 1500 && m.real[i])).collect();
    let r = |k: i64, back: i64| -> f64 { let (Some(i), Some(j)) = (m.at(k), m.at(k - back)) else { return NAN }; m.c[i] / m.c[j] - 1.0 };
    let win = 30 * DAY;
    // x_gap: 5분 종가−VWMA100 의 7봉 기울기
    let gap = |k: i64| -> f64 {
        let Some(i) = m.at(k) else { return NAN };
        let g = |e: usize| -> f64 { // 분 e 에서 끝나는 5분봉 기준
            if e < 505 { return NAN }
            let (mut pv, mut vv) = (0.0, 0.0);
            for j in 0..100 { let end = e - 5 * j; let v: f64 = (end - 4..=end).map(|q| m.v[q]).sum(); pv += m.c[end] * v; vv += v }
            if vv > 0.0 { (m.c[e] - pv / vv) / m.c[e] } else { NAN }
        };
        if i < 540 { return NAN }
        g(i) - g(i - 35)
    };
    put(sym, "x_gap 종가−VWMA100 기울기 분위 → 따르기", decile(&hours.iter().map(|&k| (k, gap(k))).collect::<Vec<_>>(), win, 200), 1);
    let delta = |k: i64| -> f64 { let Some(i) = m.at(k) else { return NAN }; let (d, v) = (i - 59..=i).fold((0.0, 0.0), |a, q| (a.0 + 2.0 * m.tb[q] - m.v[q], a.1 + m.v[q])); if v > 0.0 { d / v } else { NAN } };
    put(sym, "x_delta 1h 체결 델타 분위 → 따르기", decile(&hours.iter().map(|&k| (k, delta(k))).collect::<Vec<_>>(), win, 200), 1);
    let oi = |k: i64| asof(&met[0], k, 15 * MIN);
    let oireg: Vec<(i64, f64)> = hours.iter().filter_map(|&k| { let (a, b) = (oi(k)?, oi(k - HOUR)?); (a < b).then(|| (k, r(k, HOUR))) }).collect();
    put(sym, "x_oireg OI↓ 국면 1h 수익 분위 → 반대", decile(&oireg, win, 100), -1);
    put(sym, "x_book5 호가 ±5% 불균형 분위 → 따르기", decile(&hours.iter().map(|&k| (k, asof(&bk[1], k, 5 * MIN).unwrap_or(NAN))).collect::<Vec<_>>(), win, 200), 1);
    put(sym, "x_book1 호가 ±1% 불균형 분위 → 따르기", decile(&hours.iter().map(|&k| (k, asof(&bk[0], k, 5 * MIN).unwrap_or(NAN))).collect::<Vec<_>>(), win, 200), 1);
    let ot = match sym { "ETHUSDT" => "BTCUSDT", "BTCUSDT" => "ETHUSDT", "QQQUSDT" => "SPYUSDT", _ => "QQQUSDT" };
    put(sym, "x_xbook 다른 자산 호가 ±1% 분위 → 따르기", decile(&hours.iter().map(|&k| (k, asof(&books[ot][0], k, 5 * MIN).unwrap_or(NAN))).collect::<Vec<_>>(), win, 200), 1);
    let fund = funding(x, sym);
    put(sym, "x_fund_carry 펀딩 받는 쪽", fund.iter().map(|&(t, v)| (t, -sgn(v))), 1);
    put(sym, "x_fund_ext 펀딩 분위 → 반대", decile(&fund, win, 20), -1);
    for (k, nm, sg) in [(1usize, "x_lsr 계정 롱숏비 분위 → 반대", -1i8), (2, "x_toplsr 상위 포지션 롱숏비 분위 → 따르기", 1), (3, "x_taker 테이커 매수/매도비 분위 → 따르기", 1)] {
        put(sym, nm, decile(&hours.iter().map(|&t| (t, asof(&met[k], t, 15 * MIN).unwrap_or(NAN))).collect::<Vec<_>>(), win, 100), sg);
    }
    let h4: Vec<i64> = hours.iter().copied().filter(|k| k % (4 * HOUR) == 0).collect();
    let d4r = decile(&h4.iter().map(|&k| (k, r(k, 4 * HOUR))).collect::<Vec<_>>(), win, 100);
    let d4o: BTreeMap<i64, i8> = decile(&h4.iter().map(|&k| (k, match (oi(k), oi(k - 4 * HOUR)) { (Some(a), Some(b)) => a / b - 1.0, _ => NAN })).collect::<Vec<_>>(), win, 100).into_iter().collect();
    put(sym, "x_crash_oi 4h 급락 + OI 급감 → 롱", d4r.iter().filter(|(k, s)| *s == -1 && d4o.get(k) == Some(&-1)).map(|&(k, _)| (k, 1)), 1);
    put(sym, "x_shock 1h 충격 분위 → 따르기", decile(&hours.iter().map(|&k| (k, r(k, HOUR))).collect::<Vec<_>>(), win, 200), 1);
    let brk: Vec<(i64, i8)> = hours.iter().filter_map(|&k| {
        let i = m.at(k)?;
        if i < 24 * 60 + 120 { return None }
        let (a, b) = (i + 1 - 25 * 60, i - 60); // 직전 24h(지난 1시간 제외)
        let (hh, ll) = ((a..=b).map(|q| m.h[q]).fold(f64::MIN, f64::max), (a..=b).map(|q| m.l[q]).fold(f64::MAX, f64::min));
        let (cn, cp) = (m.c[i], m.c[i - 60]);
        if cn > hh && cp <= hh { Some((k, 1)) } else if cn < ll && cp >= ll { Some((k, -1)) } else { None }
    }).collect();
    put(sym, "x_brk24_fade 24h 고저 첫 돌파 → 반대", brk, -1);
    let (jd, jb) = judge(m, &met[0], &bk[0]);
    put(sym, "x_judge 판단 5표 합 → 부호", jd, 1);
    put(sym, "x_judge_brk 이탈 발동 → 밖 쪽", jb, 1);
    put(sym, "x_fabio 경매 레벨 + 1분 델타", fabio(m, sym != "ETHUSDT" && sym != "BTCUSDT"), 1);
    // 미 지수 옵션(시장 신호 · 5종목 공통)
    let dix = daily_csv(&format!("{x}/opt/DIX.csv"), 2);
    put(sym, "x_dix DIX 분위 → 따르기", decile(&next_open(&dix), win, 15), 1);
    let skew = daily_csv(&format!("{x}/opt/SKEW.csv"), 1);
    put(sym, "x_skew SKEW 분위 → 반대", decile(&next_open(&skew), win, 15), -1);
    let vix = daily_csv(&format!("{x}/opt/VIX.csv"), 4);
    let dv: Vec<(i64, f64)> = vix.windows(2).map(|w| (w[1].0, w[1].1 - w[0].1)).collect();
    put(sym, "x_vix VIX 1일 변화 분위 → 반대", decile(&next_open(&dv), win, 15), -1);
    if let Ok(s) = std::fs::read_to_string(format!("{x}/opt/dvol_{}.json", &sym[..3])) {
        let j: serde_json::Value = serde_json::from_str(&s).unwrap();
        let rows: Vec<(i64, f64)> = j["result"]["data"].as_array().map(|a| a.iter().map(|r| (r[0].as_i64().unwrap() + DAY, r[4].as_f64().unwrap())).collect()).unwrap_or_default();
        let ch: Vec<(i64, f64)> = rows.windows(2).map(|w| (w[1].0, w[1].1 - w[0].1)).collect();
        put(sym, "x_dvol DVOL 1일 변화 분위 → 반대", decile(&ch, win, 20), -1);
    }
    if std::env::var("ZZ_NO_TICK").is_err() { put(sym, "x_tick5 틱 차트 5개 정렬", tick5(raw, sym), 1) }
}

pub fn run(a: &[String]) {
    std::env::var("ZZ_MFE_DUMP").expect("ZZ_MFE_DUMP");
    let (five, x, raw) = (&a[0], &a[1], &a[2]);
    let ms: BTreeMap<&str, M> = SYMS.iter().map(|&s| (s, M::load(&format!("{five}/m1t_{s}.txt")))).collect();
    let books: BTreeMap<&str, [Vec<(i64, f64)>; 2]> = SYMS.iter().map(|&s| (s, book(x, s))).collect();
    eprintln!("호가 {}", books.iter().map(|(s, b)| format!("{s} {}", b[0].len())).collect::<Vec<_>>().join(" · "));
    for sym in SYMS {
        if std::env::var("ZZ_ONLY").is_ok_and(|o| o != sym) { continue }
        if std::env::var("ZZ_TICK_ONLY").is_ok() { put(sym, "x_tick5 틱 차트 5개 정렬", tick5(raw, sym), 1) } else { asset(sym, five, x, raw, &ms, &books) }
        mflush();
        eprintln!("{sym} 끝");
    }
}

pub fn selftest() {
    let pts: Vec<(i64, f64)> = (0..40).map(|i| (i as i64 * HOUR, i as f64)).collect();
    let d = decile(&pts, 30 * DAY, 20);
    assert!(d.iter().all(|e| e.1 == 1) && d.len() == 20, "단조 증가면 전부 상위");
    assert_eq!(asof(&[(10, 1.0), (20, 2.0)], 25, 10), Some(2.0));
    assert_eq!(asof(&[(10, 1.0)], 25, 10), None);
    assert_eq!(ceil_min(60_001), 120_000);
    assert_eq!(ts_of("1970-01-01 00:01:00"), Some(60_000));
    eprintln!("mfex selftest OK");
}
