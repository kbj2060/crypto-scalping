//! 지그재그 3선(가격·CVD·OI) + VWMA100 → 롱/숏 진입 자리 · 지그재그 거래량 가중 A/B (2026-12-08)
//! 사전등록 docs/prereg/zigzag_vwma_entry_20261208.md (9f336ef6 · 계산 전 커밋)
//!   zzentry build <klines 폴더(<심볼>/*.zip)> <metrics 일별 zip 폴더> <TOTAL_<심볼>_metrics_2024_2026.csv 폴더> <출력 폴더>
//!   zzentry run <출력 폴더>   → <출력 폴더>/zzentry.md
//! 지그재그 = rtui/src/zz.rs(12-08 인과판) 그대로 옮기고 «확정 봉» 만 더 기록한다.
//! ponytail: rtui 는 wasm·egui 크레이트라 여기서 못 부른다 → 같은 식 사본 + selftest 가 rtui 시험과 같은 값을 확인.
use crate::Rng;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::io::{BufRead, BufReader};

const SYMS: [&str; 2] = ["ETHUSDT", "BTCUSDT"];
const SYM5: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
/// ZZ_SYMS5 = 5종목(사용자 12-09 «테스트는 5종목 모두») · 없으면 옛 ETH·BTC(원자료 재현용)
fn sy() -> Vec<&'static str> { if std::env::var("ZZ_SYMS5").is_ok() { SYM5.to_vec() } else { SYMS.to_vec() } }
/// 시험 시작: ETH·BTC = 현물 ETF 거래 시작 · 주식 = 바이낸스 선물 자료 시작
pub(crate) fn t0_of(sym: &str) -> i64 {
    match sym { "ETHUSDT" => day0(2024, 7, 23), "BTCUSDT" => day0(2024, 1, 11), "SOXLUSDT" => day0(2026, 5, 15), _ => day0(2026, 4, 6) }
}
fn is_stock(sym: &str) -> bool { !matches!(sym, "ETHUSDT" | "BTCUSDT") }
const M5: i64 = 300_000;
const DAY: i64 = 86_400_000;
const N_AVG: usize = 7;
const LANE_N: usize = 288;
const LANE_K: f64 = 5.0;
const PCT: f64 = 0.01;
const VW: usize = 100;
const CAP: usize = 576;
const NB: usize = 2000;
const NR: usize = 200;
const HZ: [usize; 3] = [12, 48, 144];
fn day0(y: i64, m: i64, d: i64) -> i64 { rtbase::days_from_civil(y, m, d) * DAY }
/// 자료 끝(배타 · ms). 연구 = 2026-12-07 고정 · 전진 기록기(fwd6) = FWD_T1 로 늘림
pub(crate) fn t_end() -> i64 { std::env::var("FWD_T1").ok().and_then(|s| s.parse().ok()).unwrap_or(day0(2026, 12, 7)) }
thread_local! { static ETF_ETH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
/// 구간(진입 시각): 학습(예열 2주 뺌) · 검증 · 시험
/// ZZ_HOLDOUT 이 있으면 2022~23 보류 구간 하나만(지표 타점 덧붙임 · e0871fb1)
fn periods() -> Vec<(&'static str, i64, i64)> {
    if std::env::var("ZZ_HOLDOUT").is_ok() { return vec![("보류 22-01-15~23-12", day0(2022, 1, 15), day0(2024, 1, 1))] }
    // ZZ_ETF: 학습 시작 = 그 자산 현물 ETF 거래 시작일(flow4 덧붙임 2 · 1b8325b6)
    if std::env::var("ZZ_ETF").is_ok() {
        let (nm, t0) = if ETF_ETH.with(|c| c.get()) { ("학습 ETF 24-07-23~25-12", day0(2024, 7, 23)) } else { ("학습 ETF 24-01-11~25-12", day0(2024, 1, 11)) };
        return vec![(nm, t0, day0(2026, 1, 1)), ("검증 26-01~05", day0(2026, 1, 1), day0(2026, 6, 1)), ("시험 26-06~12-06", day0(2026, 6, 1), day0(2026, 12, 7))];
    }
    vec![("학습 24-01-15~25-12", day0(2024, 1, 15), day0(2026, 1, 1)), ("검증 26-01~05", day0(2026, 1, 1), day0(2026, 6, 1)), ("시험 26-06~12-06", day0(2026, 6, 1), day0(2026, 12, 7))]
}

// ── build ────────────────────────────────────────────────────────────────────
fn zip_lines(path: &str, mut f: impl FnMut(&str)) {
    let mut ch = std::process::Command::new("unzip").args(["-p", path]).stdout(std::process::Stdio::piped()).spawn().expect("unzip");
    let rd = BufReader::with_capacity(1 << 20, ch.stdout.take().unwrap());
    for l in rd.lines() { f(&l.unwrap()) }
    ch.wait().unwrap();
}
/// «2026-08-22 01:15:00» → ms(UTC)
fn ms_of(s: &str) -> i64 {
    let n = |a: usize, b: usize| s[a..b].parse::<i64>().unwrap();
    day0(n(0, 4), n(5, 7), n(8, 10)) + ((n(11, 13) * 60 + n(14, 16)) * 60 + n(17, 19)) * 1000
}
fn build(a: &[String]) {
    let (kl, met, total, out) = (&a[0], &a[1], &a[2], &a[3]);
    // 선택: 시작·끝 해(끝 해 1월 1일 앞까지) -- 주면 chartind 용 m1l_<심볼>.txt 도 쓴다
    let yr = |k: usize, d: i64| a.get(k).map_or(d, |y| day0(y.parse().unwrap(), 1, 1));
    let (t_lo, t_hi) = (yr(4, day0(2024, 1, 1)), yr(5, t_end()));
    std::fs::create_dir_all(out).unwrap();
    for sym in sy() {
        if !std::path::Path::new(&format!("{kl}/{sym}")).exists() { continue }
        let mut files: Vec<String> = std::fs::read_dir(format!("{kl}/{sym}")).unwrap().filter_map(|e| e.ok()).map(|e| e.path().to_string_lossy().into_owned()).filter(|p| p.ends_with(".zip")).collect();
        files.sort();
        let mut m1: BTreeMap<i64, [f64; 7]> = BTreeMap::new(); // 분 → o h l c v qv tbv
        for f in &files {
            zip_lines(f, |l| {
                if !l.as_bytes().first().is_some_and(u8::is_ascii_digit) { return }
                let x: Vec<&str> = l.split(',').collect();
                let t: i64 = x[0].parse().unwrap();
                if t < t_lo || t >= t_hi { return }
                let p = |k: usize| x[k].parse::<f64>().unwrap();
                m1.insert(t, [p(1), p(2), p(3), p(4), p(5), p(7), p(9)]);
            });
        }
        let mut b5: BTreeMap<i64, [f64; 7]> = BTreeMap::new();
        for (t, r) in &m1 {
            let e = b5.entry(t - t.rem_euclid(M5)).or_insert([r[0], r[1], r[2], r[3], 0.0, 0.0, 0.0]);
            e[1] = e[1].max(r[1]); e[2] = e[2].min(r[2]); e[3] = r[3]; e[4] += r[4]; e[5] += r[5]; e[6] += r[6];
        }
        // OI: TOTAL(+5분 끝 라벨 보정 완료본) + 일별 보관소(시작 라벨 → +5분)
        let mut oi: BTreeMap<i64, f64> = BTreeMap::new();
        for l in std::fs::read_to_string(format!("{total}/TOTAL_{sym}_metrics_2024_2026.csv")).unwrap_or_default().lines().skip(1) {
            let x: Vec<&str> = l.split(',').collect();
            if let Ok(v) = x[2].parse::<f64>() { oi.insert(ms_of(x[0]), v); }
        }
        let md = if std::path::Path::new(&format!("{met}/{sym}")).exists() { format!("{met}/{sym}") } else { met.to_string() };
        let mut daily: Vec<String> = std::fs::read_dir(&md).unwrap().filter_map(|e| e.ok()).map(|e| e.path().to_string_lossy().into_owned()).filter(|p| p.contains(&format!("{sym}-metrics-"))).collect();
        daily.sort();
        for f in &daily {
            zip_lines(f, |l| {
                if !l.as_bytes().first().is_some_and(u8::is_ascii_digit) { return }
                let x: Vec<&str> = l.split(',').collect();
                if let Ok(v) = x[2].parse::<f64>() { oi.insert(ms_of(x[0]) + M5, v); }
            });
        }
        let mut s = String::new();
        if a.len() > 4 { std::fs::write(format!("{out}/m1l_{sym}.txt"), m1.iter().map(|(t, r)| format!("{t} {} {} {} {} {}\n", r[0], r[1], r[2], r[3], r[4])).collect::<String>()).unwrap(); }
        // m1t = t o h l c v 테이커 매수량(mfex·srflow 입력) -- 12-13 fwd6 덧붙임
        if a.len() > 4 { std::fs::write(format!("{out}/m1t_{sym}.txt"), m1.iter().map(|(t, r)| format!("{t} {} {} {} {} {} {}\n", r[0], r[1], r[2], r[3], r[4], r[6])).collect::<String>()).unwrap(); }
        let mut t = t_lo;
        let (mut have, mut miss) = (0, 0);
        while t < t_hi {
            // 봉 t 의 OI = 라벨 ≤ t(봉 시작 시각) 중 마지막 · 1시간 넘게 낡았으면 없음
            let o = oi.range(..=t).next_back().filter(|(l, _)| t - **l <= 3_600_000).map_or(f64::NAN, |(_, v)| *v);
            match b5.get(&t) {
                Some(r) => { have += 1; writeln!(s, "{t} {} {} {} {} {} {} {} {o}", r[0], r[1], r[2], r[3], r[4], r[5], r[6]).unwrap() }
                None => { miss += 1; writeln!(s, "{t} NaN NaN NaN NaN NaN NaN NaN {o}").unwrap() }
            }
            t += M5;
        }
        std::fs::write(format!("{out}/b5_{sym}.txt"), s).unwrap();
        eprintln!("{sym}: 5분봉 {have} · 빈 봉 {miss} · OI 라벨 {}", oi.len());
    }
}

// ── 지그재그(rtui zz.rs 사본 + 확정 봉) ──────────────────────────────────────
fn smooth(v: &[Option<f64>], w: &[f64], n: usize) -> Vec<Option<f64>> {
    (0..v.len()).map(|i| {
        v[i]?;
        let (mut sw, mut sx, mut m, mut sp) = (0.0, 0.0, 0.0, 0.0);
        for j in (i + 1).saturating_sub(n.max(1))..=i { if let Some(x) = v[j].filter(|x| x.is_finite()) { let wj = w[j].max(0.0); sw += wj; sx += wj * x; m += 1.0; sp += x; } }
        Some(if sw > 0.0 { sx / sw } else { sp / m })
    }).collect()
}
fn lane_thr(v: &[Option<f64>], k: f64, n: usize) -> Vec<f64> {
    let d: Vec<Option<f64>> = (0..v.len()).map(|i| if i == 0 { None } else { v[i].zip(v[i - 1]).map(|(a, b)| (a - b).abs()).filter(|x| x.is_finite()) }).collect();
    let (mut sum, mut cnt) = (0.0, 0usize);
    (0..v.len()).map(|i| {
        if let Some(x) = d[i] { sum += x; cnt += 1; }
        if i >= n { if let Some(x) = d[i - n] { sum -= x; cnt -= 1; } }
        if cnt == 0 { f64::INFINITY } else { k * sum / cnt as f64 }
    }).collect()
}
/// 확정 꼭지: c = 확정 봉(이 봉 마감에 앎) · i·y = 그림 자리(실제 값 최고·최저 — c 이하) · hi = 고점
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pv { c: usize, i: usize, y: f64, hi: bool }
fn zz(raw: &[Option<f64>], s: &[Option<f64>], n: usize, thr: impl Fn(usize, f64) -> f64) -> Vec<Pv> {
    let mut it = s.iter().enumerate().filter_map(|(i, x)| x.filter(|x| x.is_finite()).map(|x| (i, x)));
    let Some(first) = it.next() else { return vec![] };
    let (mut lo, mut hi, mut trend, mut found) = (first, first, 0i8, vec![]);
    for (i, p) in it {
        match trend {
            0 => {
                if p < lo.1 { lo = (i, p); }
                if p > hi.1 { hi = (i, p); }
                if hi.1 - lo.1 >= thr(i, lo.1) {
                    if lo.0 < hi.0 { found.push((i, lo, false)); trend = 1; hi = (i, p); } else { found.push((i, hi, true)); trend = -1; lo = (i, p); }
                }
            }
            1 => { if p > hi.1 { hi = (i, p); } if hi.1 - p >= thr(i, p) { found.push((i, hi, true)); trend = -1; lo = (i, p); } }
            _ => { if p < lo.1 { lo = (i, p); } if p - lo.1 >= thr(i, lo.1) { found.push((i, lo, false)); trend = 1; hi = (i, p); } }
        }
    }
    let mut from = 0;
    found.into_iter().map(|(c, (i, sy), h)| {
        let lo_b = from.max((i + 1).saturating_sub(n.max(1))).min(i);
        let best = (lo_b..=i).filter_map(|j| raw[j].filter(|x| x.is_finite()).map(|x| (j, x))).reduce(|a, b| if (h && b.1 > a.1) || (!h && b.1 < a.1) { b } else { a }).unwrap_or((i, sy));
        from = best.0 + 1;
        Pv { c, i: best.0, y: best.1, hi: h }
    }).collect()
}
/// 다리 방향(봉 t): 확정 봉 ≤ t 인 마지막 꼭지가 저점이면 +1 · 고점이면 −1 · 없으면 0
fn legs(p: &[Pv], n: usize) -> Vec<i8> {
    let mut g = vec![0i8; n];
    for (k, q) in p.iter().enumerate() {
        let end = p.get(k + 1).map_or(n, |r| r.c);
        for x in &mut g[q.c..end] { *x = if q.hi { -1 } else { 1 } }
    }
    g
}

// ── run ──────────────────────────────────────────────────────────────────────
struct S { t: Vec<i64>, o: Vec<f64>, h: Vec<f64>, l: Vec<f64>, c: Vec<f64>, v: Vec<f64>, qv: Vec<f64>, tb: Vec<f64>, oi: Vec<f64> }
fn load(path: &str) -> S {
    let mut s = S { t: vec![], o: vec![], h: vec![], l: vec![], c: vec![], v: vec![], qv: vec![], tb: vec![], oi: vec![] };
    for l in std::fs::read_to_string(path).unwrap().lines() {
        let x: Vec<&str> = l.split(' ').collect();
        let p = |k: usize| x[k].parse::<f64>().unwrap();
        s.t.push(x[0].parse().unwrap()); s.o.push(p(1)); s.h.push(p(2)); s.l.push(p(3)); s.c.push(p(4)); s.v.push(p(5)); s.qv.push(p(6)); s.tb.push(p(7)); s.oi.push(p(8));
    }
    s
}
fn opt(v: &[f64]) -> Vec<Option<f64>> { v.iter().map(|x| Some(*x).filter(|x| x.is_finite())).collect() }
/// 화면 mcVwma: Σ(종가×량)/Σ량 · 지난 n 봉이 전부 거래량 > 0 일 때만
fn vwma(c: &[f64], v: &[f64], n: usize) -> Vec<Option<f64>> {
    let (mut pv, mut q, mut have) = (0.0, 0.0, 0usize);
    (0..c.len()).map(|j| {
        if v[j] > 0.0 && c[j].is_finite() { pv += v[j] * c[j]; q += v[j]; have += 1; }
        if j >= n && v[j - n] > 0.0 && c[j - n].is_finite() { pv -= v[j - n] * c[j - n]; q -= v[j - n]; have -= 1; }
        (have == n).then(|| pv / q)
    }).collect()
}
/// 팔: 평균 가중 (A = 거래량·거래대금 · B = 동일 · C = 평균 없음 n 1)
#[derive(Clone, Copy, PartialEq)]
enum Arm { A, B, C }
struct Z { price: Vec<Pv>, cvd: Vec<Option<f64>>, leg_cvd: Vec<i8>, leg_oi: Vec<i8>, vw: Vec<Option<f64>>, pv_cvd: Vec<Pv>, leg_price: Vec<i8>, ap: Vec<f64> }
fn zigs(s: &S, arm: Arm) -> Z {
    let n = s.c.len();
    let (na, ones) = (if arm == Arm::C { 1 } else { N_AVG }, vec![1.0; n]);
    let (wp, wl) = if arm == Arm::A { (&s.v, &s.qv) } else { (&ones, &ones) };
    // 가격: ATR14(EWM span 14) — 그 봉까지 · 빈 봉은 앞 값
    let (mut atr, mut pc, mut ap) = (f64::NAN, f64::NAN, vec![f64::NAN; n]);
    for i in 0..n {
        if s.c[i].is_finite() {
            let tr = if pc.is_finite() { (s.h[i] - s.l[i]).max((s.h[i] - pc).abs()).max((s.l[i] - pc).abs()) } else { s.h[i] - s.l[i] };
            atr = if atr.is_finite() { atr + (tr - atr) * 2.0 / 15.0 } else { tr };
            pc = s.c[i];
            ap[i] = atr / s.c[i];
        } else if i > 0 { ap[i] = ap[i - 1]; }
    }
    let raw = opt(&s.c);
    let price = zz(&raw, &smooth(&raw, wp, na), na, |i, x| ap[i].max(PCT) * x);
    let mut cum = 0.0;
    let cvd: Vec<Option<f64>> = (0..n).map(|i| if s.c[i].is_finite() { cum += 2.0 * s.tb[i] - s.v[i]; Some(cum) } else { None }).collect();
    let lane = |v: &[Option<f64>]| { let k = lane_thr(v, LANE_K, LANE_N); zz(v, &smooth(v, wl, na), na, |i, _| k[i]) };
    let oi = opt(&s.oi);
    let pv_cvd = lane(&cvd);
    Z { leg_cvd: legs(&pv_cvd, n), leg_oi: legs(&lane(&oi), n), cvd, leg_price: legs(&price, n), price, vw: vwma(&s.c, &s.v, VW), pv_cvd, ap }
}
/// 한 거래
#[derive(Clone)]
struct Tr { e: usize, side: f64, net: f64, gross: f64, long: f64, mk: Option<f64>, hold: usize, hz: [f64; 3], cell: Option<usize>, div: bool }
const CELL: [&str; 8] = ["T−C−O−", "T−C−O+", "T−C+O−", "T−C+O+", "T+C−O−", "T+C−O+", "T+C+O−", "T+C+O+"];
fn trades(s: &S, z: &Z) -> Vec<Tr> {
    let n = s.c.len();
    let p = &z.price;
    let mut out = vec![];
    for (k, q) in p.iter().enumerate() {
        let (c, side) = (q.c, if q.hi { -1.0 } else { 1.0 });
        let e = c + 1;
        let nat = p.get(k + 1).map(|r| r.c + 1).filter(|&x| x <= e + CAP);
        let x = nat.unwrap_or(e + CAP);
        if x >= n || !s.o[e].is_finite() || !s.o[x].is_finite() { continue }
        let long = (s.o[x] / s.o[e] - 1.0) * 1e4;
        let gross = side * long;
        // 메이커: 확정 봉 종가 지정가 · 다음 3 봉 안 1bp 관통이면 체결(0) · 진입 미체결 = 거래 없음 · 청산 미체결 = 3 봉째 종가 4bp
        let lim = s.c[c];
        let fill = (c + 1..=(c + 3).min(n - 1)).find(|&f| if side > 0.0 { s.l[f] <= lim * (1.0 - 1e-4) } else { s.h[f] >= lim * (1.0 + 1e-4) });
        let mk = fill.and_then(|f| {
            let (xp, cost) = match nat {
                Some(_) => {
                    let c2 = p[k + 1].c;
                    if c2 < f || c2 + 3 >= n { return None }
                    let l2 = s.c[c2];
                    match (c2 + 1..=c2 + 3).find(|&g| if side > 0.0 { s.h[g] >= l2 * (1.0 + 1e-4) } else { s.l[g] <= l2 * (1.0 - 1e-4) }) { Some(_) => (l2, 0.0), None => (s.c[c2 + 3], 4.0) }
                }
                None => (s.o[x], 4.0),
            };
            Some(side * (xp / lim - 1.0) * 1e4 - cost)
        });
        let hz = HZ.map(|h| if e + h < n && s.o[e + h].is_finite() { side * (s.o[e + h] / s.o[e] - 1.0) * 1e4 } else { f64::NAN });
        let cell = z.vw[c].filter(|_| s.c[c].is_finite()).map(|vw| {
            let t = side * (s.c[c] - vw) > 0.0;
            let cv = z.leg_cvd[c] as f64 == side;
            let o = z.leg_oi[c] == 1;
            (t as usize) * 4 + (cv as usize) * 2 + o as usize
        });
        let div = k >= 2 && {
            let (a, b) = (p[k - 2], *q);
            match (z.cvd[a.i], z.cvd[b.i]) { (Some(ca), Some(cb)) => if side > 0.0 { b.y < a.y && cb > ca } else { b.y > a.y && cb < ca }, _ => false }
        };
        out.push(Tr { e, side, net: gross - 10.0, gross, long, mk, hold: x - e, hz, cell, div });
    }
    out
}
/// 날 블록 재표집: (점추정, 2.5·97.5, 10·90 분위, 양측 p)
fn boot(v: &[(i64, f64)], days: &[i64], rng: &mut Rng) -> (f64, [f64; 4], f64) {
    let mut by: HashMap<i64, (f64, f64)> = HashMap::new();
    for (d, x) in v { let e = by.entry(*d).or_insert((0.0, 0.0)); e.0 += x; e.1 += 1.0; }
    let agg: Vec<(f64, f64)> = days.iter().map(|d| by.get(d).copied().unwrap_or((0.0, 0.0))).collect();
    let tot = agg.iter().fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    let est = if tot.1 > 0.0 { tot.0 / tot.1 } else { f64::NAN };
    let mut st: Vec<f64> = (0..NB).filter_map(|_| {
        let (mut a, mut b) = (0.0, 0.0);
        for _ in 0..agg.len() { let r = agg[rng.next(agg.len())]; a += r.0; b += r.1; }
        (b > 0.0).then(|| a / b)
    }).collect();
    st.sort_by(f64::total_cmp);
    let q = |p: f64| st.get(((st.len() as f64 - 1.0) * p).round() as usize).copied().unwrap_or(f64::NAN);
    let (le, ge) = (st.iter().filter(|x| **x <= 0.0).count() as f64, st.iter().filter(|x| **x >= 0.0).count() as f64);
    (est, [q(0.025), q(0.975), q(0.10), q(0.90)], (2.0 * le.min(ge) / st.len().max(1) as f64).min(1.0))
}
/// 날 블록 재표집 — 일 손익 평균(빈 날 = 0)
fn boot_daily(d: &[f64], rng: &mut Rng) -> (f64, f64, f64) {
    let m = d.iter().sum::<f64>() / d.len() as f64;
    let mut st: Vec<f64> = (0..NB).map(|_| (0..d.len()).map(|_| d[rng.next(d.len())]).sum::<f64>() / d.len() as f64).collect();
    st.sort_by(f64::total_cmp);
    let q = |p: f64| st[((st.len() as f64 - 1.0) * p).round() as usize];
    (m, q(0.10), q(0.90))
}
fn mean(v: &[f64]) -> f64 { if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 } }
fn median(v: &[f64]) -> f64 { let mut w = v.to_vec(); w.sort_by(f64::total_cmp); if w.is_empty() { f64::NAN } else { w[w.len() / 2] } }
fn mdd(v: &[f64]) -> f64 { let (mut cum, mut pk, mut dd) = (0.0, 0.0f64, 0.0f64); for x in v { cum += x; pk = pk.max(cum); dd = dd.min(cum - pk); } dd }
/// 같은 칸 무작위 진입: 같은 건수·롱 수 · 구간 안 무작위 봉 · 진입 뒤 첫 반대 가격 꼭지 확정 다음 봉 시가 청산(상한 576) · 엄격 비용 → 실제 평균의 분위(%)
fn rnd_q(s: &S, z: &Z, sel: &[&Tr], lo: usize, hi: usize, rng: &mut Rng) -> f64 {
    let n = s.c.len();
    let (mut nh, mut nl) = (vec![usize::MAX; n + 1], vec![usize::MAX; n + 1]);
    for q in &z.price { if q.hi { nh[q.c] = q.c } else { nl[q.c] = q.c } }
    for t in (0..n).rev() { nh[t] = nh[t].min(nh[t + 1]); nl[t] = nl[t].min(nl[t + 1]); }
    let real = mean(&sel.iter().map(|t| t.net).collect::<Vec<_>>());
    let nlong = sel.iter().filter(|t| t.side > 0.0).count();
    let mut below = 0;
    for _ in 0..NR {
        let mut v = vec![];
        while v.len() < sel.len() {
            let e = lo + rng.next(hi - lo);
            let side = if v.len() < nlong { 1.0 } else { -1.0 };
            let nx = if side > 0.0 { nh[e] } else { nl[e] };
            let x = if nx != usize::MAX && nx + 1 <= e + CAP { nx + 1 } else { e + CAP };
            if x >= n || !s.o[e].is_finite() || !s.o[x].is_finite() { continue }
            v.push(side * (s.o[x] / s.o[e] - 1.0) * 1e4 - 10.0);
        }
        if mean(&v) < real { below += 1 }
    }
    100.0 * below as f64 / NR as f64
}
fn fmt(x: f64) -> String { if x.is_finite() { format!("{x:+.1}") } else { "—".into() } }

struct Row { mean: [f64; 3], mk: [f64; 3], p_tr: f64, q_tr: f64 }
fn run(a: &[String]) {
    let dir = &a[0];
    let mut md = String::new();
    let mut rng = Rng(0x9e3779b97f4a7c15);
    writeln!(md, "# zzentry 원 출력 (사전등록 docs/prereg/zigzag_vwma_entry_20261208.md · 9f336ef6)\n").unwrap();
    let mut verdict_rows: HashMap<(&str, String), Row> = HashMap::new();
    let mut ab_daily: HashMap<(&str, usize), [Vec<f64>; 3]> = HashMap::new();
    for sym in SYMS {
        let s = load(&format!("{dir}/b5_{sym}.txt"));
        let idx = |t: i64| s.t.partition_point(|x| *x < t);
        for arm in [Arm::A, Arm::B, Arm::C] {
            let an = match arm { Arm::A => "A 거래량 가중", Arm::B => "B 동일 가중", Arm::C => "C 평균 없음" };
            let z = zigs(&s, arm);
            let tr = trades(&s, &z);
            writeln!(md, "## {sym} · {an} — 가격 꼭지 {} · CVD·OI 다리 바뀜 {}·{}\n", z.price.len(), z.leg_cvd.windows(2).filter(|w| w[0] != w[1]).count(), z.leg_oi.windows(2).filter(|w| w[0] != w[1]).count()).unwrap();
            for (pi, (pn, t0, t1)) in periods().iter().enumerate() {
                let (lo, hi) = (idx(*t0), idx(*t1));
                let days: Vec<i64> = (t0 / DAY..t1 / DAY).collect();
                let in_p: Vec<&Tr> = tr.iter().filter(|t| t.e >= lo && t.e < hi).collect();
                // A/B 일 손익(E 전체 · 엄격)
                let mut daily = vec![0.0; days.len()];
                for t in &in_p { daily[(s.t[t.e] / DAY - t0 / DAY) as usize] += t.net; }
                ab_daily.entry((sym, pi)).or_insert_with(|| [vec![], vec![], vec![]])[arm as usize] = daily;
                if arm == Arm::C { continue }
                writeln!(md, "### {pn} ({}일)\n\n| 칸 | 건수(/일) | 롱/숏 | 승률 | 평균 bp | 95% | p | 중앙 | 보유 h | 모델−롱 | 모델−숏 | 롱만 | 숏만 | 메이커 평균(체결) | 무작위 분위 | MDD bp | 1h·4h·12h |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|", days.len()).unwrap();
                let mut cells: Vec<(String, Vec<&Tr>)> = vec![("E 전체".into(), in_p.clone())];
                for (ci, cn) in CELL.iter().enumerate() { cells.push((cn.to_string(), in_p.iter().copied().filter(|t| t.cell == Some(ci)).collect())) }
                cells.push(("D 다이버전스".into(), in_p.iter().copied().filter(|t| t.div).collect()));
                for (cn, sel) in &cells {
                    if sel.is_empty() { writeln!(md, "| {cn} | 0 | | | | | | | | | | | | | | | |").unwrap(); continue }
                    let net: Vec<f64> = sel.iter().map(|t| t.net).collect();
                    let (m, ci, p) = boot(&sel.iter().map(|t| (s.t[t.e] / DAY, t.net)).collect::<Vec<_>>(), &days, &mut rng);
                    let mk: Vec<f64> = sel.iter().filter_map(|t| t.mk).collect();
                    let q = if arm == Arm::A || cn == "E 전체" { rnd_q(&s, &z, sel, lo, hi, &mut rng) } else { f64::NAN };
                    let nl = sel.iter().filter(|t| t.side > 0.0).count();
                    let side_m = |sd: f64| mean(&sel.iter().filter(|t| t.side == sd).map(|t| t.net).collect::<Vec<_>>());
                    let hz: Vec<String> = (0..3).map(|k| fmt(mean(&sel.iter().map(|t| t.hz[k]).filter(|x| x.is_finite()).collect::<Vec<_>>()))).collect();
                    writeln!(md, "| {cn} | {} ({:.2}) | {nl}/{} | {:.0}% | {} | [{}, {}] | {p:.3} | {} | {:.1} | {} | {} | {} | {} | {} ({}) | {} | {:.0} | {} |",
                        sel.len(), sel.len() as f64 / days.len() as f64, sel.len() - nl, 100.0 * net.iter().filter(|x| **x > 0.0).count() as f64 / net.len() as f64,
                        fmt(m), fmt(ci[0]), fmt(ci[1]), fmt(median(&net)), mean(&sel.iter().map(|t| t.hold as f64 / 12.0).collect::<Vec<_>>()),
                        fmt(mean(&sel.iter().map(|t| t.gross - t.long).collect::<Vec<_>>())), fmt(mean(&sel.iter().map(|t| t.gross + t.long).collect::<Vec<_>>())),
                        fmt(side_m(1.0)), fmt(side_m(-1.0)), fmt(mean(&mk)), mk.len(), if q.is_finite() { format!("{q:.0}") } else { "—".into() }, mdd(&net), hz.join(" · ")).unwrap();
                    if arm == Arm::A {
                        let r = verdict_rows.entry((sym, cn.clone())).or_insert(Row { mean: [f64::NAN; 3], mk: [f64::NAN; 3], p_tr: f64::NAN, q_tr: f64::NAN });
                        r.mean[pi] = m; r.mk[pi] = mean(&mk);
                        if pi == 0 { r.p_tr = p; r.q_tr = q; }
                    }
                }
                writeln!(md).unwrap();
            }
        }
    }
    // ── 판정 ──
    writeln!(md, "## 판정 (사전등록 그대로)\n\n### 진입 9칸 (ETH 판정 · BTC 학습 부호)\n\n| 칸 | 학습 평균 | p | Holm | 무작위 분위 | 검증 | 시험 | BTC 학습 | 메이커 학습·검증·시험 | 엄격 | 후보 | 거꾸로 |\n|---|---|---|---|---|---|---|---|---|---|---|---|").unwrap();
    let names: Vec<String> = CELL.iter().map(|c| c.to_string()).chain(["D 다이버전스".to_string()]).collect();
    let mut ps: Vec<(usize, f64)> = names.iter().enumerate().map(|(k, c)| (k, verdict_rows.get(&("ETHUSDT", c.clone())).map_or(1.0, |r| r.p_tr))).collect();
    ps.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut holm = vec![false; names.len()];
    for (j, (k, p)) in ps.iter().enumerate() { if *p <= 0.05 / (names.len() - j) as f64 { holm[*k] = true } else { break } }
    for (k, c) in names.iter().enumerate() {
        let Some(r) = verdict_rows.get(&("ETHUSDT", c.clone())) else { continue };
        let b = verdict_rows.get(&("BTCUSDT", c.clone()));
        let (bt, bmk) = (b.map_or(f64::NAN, |b| b.mean[0]), b.map_or(f64::NAN, |b| b.mk[0]));
        let strict = r.mean[0] > 0.0 && holm[k] && r.q_tr > 95.0 && r.mean[1] > 0.0 && r.mean[2] > 0.0 && bt > 0.0;
        let cand = r.mk.iter().all(|x| *x > 0.0) && r.q_tr >= 50.0 && bmk > 0.0;
        let rev = r.mean[0] < 0.0 && holm[k] && r.mean[1] < 0.0 && r.mean[2] < 0.0;
        writeln!(md, "| {c} | {} | {:.3} | {} | {:.0} | {} | {} | {} | {} · {} · {} | {} | {} | {} |", fmt(r.mean[0]), r.p_tr, if holm[k] { "생존" } else { "—" }, r.q_tr,
            fmt(r.mean[1]), fmt(r.mean[2]), fmt(bt), fmt(r.mk[0]), fmt(r.mk[1]), fmt(r.mk[2]), if strict { "✅" } else { "✗" }, if cand { "○" } else { "✗" }, if rev { "⚠️" } else { "" }).unwrap();
    }
    writeln!(md, "\n### 거래량 가중 A/B — E 전체 일 손익(엄격 · bp/일) A − B · 날 블록 10·90 분위\n\n| 자산 | 구간 | A | B | A−B | 10% | 90% | (보조) C 평균 없음 | A−C |\n|---|---|---|---|---|---|---|---|---|").unwrap();
    for sym in SYMS {
        for (pi, (pn, ..)) in periods().iter().enumerate() {
            let d = &ab_daily[&(sym, pi)];
            let diff: Vec<f64> = d[0].iter().zip(&d[1]).map(|(a, b)| a - b).collect();
            let (m, lo, hi) = boot_daily(&diff, &mut rng);
            writeln!(md, "| {sym} | {pn} | {} | {} | {} | {} | {} | {} | {} |", fmt(mean(&d[0])), fmt(mean(&d[1])), fmt(m), fmt(lo), fmt(hi), fmt(mean(&d[2])), fmt(mean(&d[0]) - mean(&d[2]))).unwrap();
        }
    }
    std::fs::write(format!("{dir}/zzentry.md"), &md).unwrap();
    print!("{md}");
}

pub fn run_cli(a: &[String]) {
    match a.first().map(String::as_str) {
        Some("build") => build(&a[1..]),
        Some("run") => run(&a[1..]),
        Some("r2") => r2(&a[1..]),
        Some("r3") => r3(&a[1..]),
        Some("r4") => r4(&a[1..]),
        Some("r5") => r5(&a[1..]),
        Some("ind") => ind(&a[1..]),
        Some("exit") => exit_design(&a[1..]),
        Some("zl") => zl(&a[1..]),
        Some("gap") => gap(&a[1..]),
        Some("flow4") => flow4(&a[1..]),
        Some("radar") => radar(&a[1..]),
        Some("flowml") => flowml(&a[1..]),
        Some("dir4h") => dir4h(&a[1..]),
        Some("macroml") => macroml(&a[1..]),
        Some("macrocheck") => macrocheck(&a[1..]),
        Some("rev4h") => rev4h(&a[1..]),
        Some("sr1") => sr1(&a[1..]),
        Some("srflow") => srflow(&a[1..]),
        Some("mfe4h") => mfe4h(&a[1..]),
        Some("mfeall") => mfeall(&a[1..]),
        Some("mfe4h-fit") => mfe4h_fit(&a[1..]),
        Some("mfedeep") => mfedeep(&a[1..]),
        Some("mfezz") => mfezz(&a[1..]),
        _ => eprintln!("zzentry build <kl> <metrics> <total> <out> | run <out>"),
    }
}

/// rtui zz.rs 시험과 같은 값 + 확정 봉 · 진입은 확정 봉 다음 · 봉 더하기 불변
pub fn selftest() {
    { // pooled_p: 같은 가중(종목 평균의 평균) · 전부 양수면 p 0 · 건수 미달 종목 뺌
        let (a, p, n) = pooled_p(&[vec![(1, 1.0), (2, 3.0)], vec![(1, 4.0)], vec![]], 1, &mut Rng(3));
        assert!((a - 3.0).abs() < 1e-12 && p == 0.0 && n == 2, "pooled_p {a} {p} {n}");
        let (_, p2, _) = pooled_p(&[(0..40).map(|d| (d, if d % 2 == 0 { 1.0 } else { -1.2 })).collect()], 30, &mut Rng(3));
        assert!(p2 > 0.5, "음수 평균이면 p 큼 {p2}");
    }
    { // mfe_m1: known = 분 1 시작 · 기준 = 분 0 종가 100 · 240분 안 고가 102 · 저가 99 → (2%, 1%) · 기준가 주면 그 값 · 241번째 분은 안 셈
      let mut m: Vec<[f64; 5]> = (0..300).map(|k| [k as f64 * 60_000.0, 100.0, 100.5, 99.5, 100.0]).collect();
      m[10][2] = 102.0; m[50][3] = 99.0; m[241][2] = 200.0;
      let (a, b) = mfe_m1(&m, 60_000, f64::NAN).unwrap();
      assert!((a - 0.02).abs() < 1e-12 && (b - 0.01).abs() < 1e-12);
      let (a2, _) = mfe_m1(&m, 60_000, 101.0).unwrap();
      assert!((a2 - (102.0 / 101.0 - 1.0)).abs() < 1e-12 && mfe_m1(&m, 90_000, f64::NAN).is_none()); }
    sr1_selftest();
    { // mfe_at: 봉 0 종가 100 · 봉 10 고가 103 · 봉 20 저가 98 → MFE_L 3% · MFE_S 2% · 봉 0 자기 고저는 안 셈
      let z = |v: f64| vec![v; 49];
      let mut m = S { t: (0..49).collect(), o: z(100.0), h: z(100.5), l: z(99.5), c: z(100.0), v: z(1.0), qv: z(1.0), tb: z(0.5), oi: z(1.0) };
      m.h[10] = 103.0; m.l[20] = 98.0; m.h[0] = 200.0;
      let (a, b) = mfe_at(&m, 0).unwrap();
      assert!((a - 0.03).abs() < 1e-12 && (b - 0.02).abs() < 1e-12 && mfe_at(&m, 1).is_none()); }
    srflow_selftest();
    let pq = pref(&[1.0, f64::NAN, 3.0, 5.0]);
    assert!(wmean(&pq, 3, 2) == 4.0 && wmean(&pq, 2, 2).is_nan());
    gb_selftest();
    let x = solve(vec![vec![2.0, 1.0], vec![1.0, 3.0]], vec![3.0, 5.0]);
    assert!((x[0] - 0.8).abs() < 1e-12 && (x[1] - 1.4).abs() < 1e-12);
    let v = [Some(100.0), Some(100.5), Some(101.2), None, Some(100.1), Some(99.0), Some(99.5), Some(101.0)];
    let p = zz(&v, &v, 1, |_, s| 0.01 * s);
    assert_eq!(p.iter().map(|q| (q.i, q.y, q.c, q.hi)).collect::<Vec<_>>(), vec![(0, 100.0, 2, false), (2, 101.2, 4, true), (5, 99.0, 7, false)]);
    assert_eq!(legs(&p, 9), vec![0, 0, 1, 1, -1, -1, -1, 1, 1]);
    let raw: Vec<Option<f64>> = [100.0, 101.0, 106.0, 101.0, 100.0, 99.0, 94.0, 99.0, 100.0].map(Some).to_vec();
    let s = smooth(&raw, &[1.0; 9], 3);
    let p = zz(&raw, &s, 3, |_, x| 0.02 * x);
    assert_eq!(p.iter().map(|q| (q.i, q.y, q.c)).collect::<Vec<_>>(), vec![(0, 100.0, 2), (2, 106.0, 5)]);
    assert!(p.iter().all(|q| q.i <= q.c), "그림 자리는 확정 봉 이하");
    assert_eq!(lane_thr(&[Some(0.0), Some(2.0), None, Some(1.0), Some(0.0)], 5.0, 2), vec![f64::INFINITY, 10.0, 10.0, f64::INFINITY, 5.0]);
    assert_eq!(smooth(&[Some(0.0), Some(4.0), Some(8.0), None], &[1.0, 1.0, 2.0, 5.0], 2), vec![Some(0.0), Some(2.0), Some(20.0 / 3.0), None]);
    assert_eq!(vwma(&[1.0, 2.0, 3.0], &[1.0, 1.0, 2.0], 2), vec![None, Some(1.5), Some(8.0 / 3.0)]);
    // 봉 더하기: 확정 꼭지(확정 봉 포함)는 덧붙기만
    let (mut x, mut seed) = (100.0, 11u64);
    let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 11) as f64 / (1u64 << 53) as f64 };
    let (mut r, mut w) = (vec![], vec![]);
    for i in 0..500 { x += (rnd() - 0.5) * 0.6 + if i == 300 { 20.0 } else { 0.0 }; r.push(Some(x)); w.push(0.5 + rnd()); }
    let run = |t: usize| { let k = lane_thr(&r[..t], 5.0, 288); zz(&r[..t], &smooth(&r[..t], &w[..t], 7), 7, |i, _| k[i]) };
    for t in 30..r.len() { let (a, b) = (run(t), run(t + 1)); assert_eq!(&b[..a.len()], &a[..], "봉 {t}"); }
    // 거래: 진입 = 확정 봉 + 1 · 청산 = 다음 꼭지 확정 봉 + 1
    let n = 40;
    let c: Vec<f64> = (0..n).map(|i| 100.0 + if i < 10 { -(i as f64) * 0.3 } else if i < 25 { -3.0 + (i - 10) as f64 * 0.4 } else { 3.0 - (i - 25) as f64 * 0.4 }).collect();
    let s = S { t: (0..n as i64).map(|i| i * M5).collect(), o: c.clone(), h: c.iter().map(|x| x + 0.05).collect(), l: c.iter().map(|x| x - 0.05).collect(), c: c.clone(), v: vec![1.0; n], qv: vec![1.0; n], tb: vec![0.5; n], oi: vec![1.0; n] };
    let z = zigs(&s, Arm::B);
    let tr = trades(&s, &z);
    assert!(!tr.is_empty());
    for (t, q) in tr.iter().zip(&z.price) { assert_eq!(t.e, q.c + 1, "진입은 확정 봉 다음 봉"); }
    // 청산: 100 → 103 까지 오르고 → 99 로 내림 · 익절 2%(지정가 2bp) · 추적 1%(최고 103 → 101.97 손절 · 봉 13 시가 101.8) · 손절 0.5% 는 안 닿음
    let px: Vec<f64> = (0..30).map(|i| if i <= 10 { 100.0 + 0.3 * i as f64 } else { 103.0 - 0.4 * (i - 10) as f64 }).collect();
    let s = S { t: (0..30).map(|i| i * M5).collect(), o: px.clone(), h: px.clone(), l: px.clone(), c: px.clone(), v: vec![1.0; 30], qv: vec![1.0; 30], tb: vec![0.5; 30], oi: vec![1.0; 30] };
    let (z0, vw) = (vec![0i8; 30], vec![None; 30]);
    let (xb, v, c) = xtrade(&s, &z0, &z0, &z0, &vw, X::TpSl(2.0, 0.5), 0, 1.0).unwrap();
    assert!(xb == 7 && (v - 203.0).abs() < 1e-6 && (c - 205.0).abs() < 1e-6, "익절 {xb} {v}"); // 봉 7 시가 102.1 > 102 → 시가 체결
    let (xb, v, _) = xtrade(&s, &z0, &z0, &z0, &vw, X::Trail(1.0), 0, 1.0).unwrap();
    assert!(xb == 13 && (v - (101.8 / 100.0 - 1.0) * 1e4 + 10.0).abs() < 1e-6, "추적 {xb} {v}"); // 시가 101.8 이 이미 손절 101.97 아래
    // 다리 단위 존 지정가: 롱 다리 [0, 100) · 봉 10 저가 100.0 에 지정가 100.5 체결 · 청산 = 봉 101 시가
    let n = 120;
    let px: Vec<f64> = (0..n).map(|i| 100.0 + 0.1 * i as f64).collect();
    let mut lw = px.clone();
    lw[10] = 100.0;
    let s = S { t: (0..n as i64).map(|i| i * M5).collect(), o: px.clone(), h: px.clone(), l: lw, c: px.clone(), v: vec![1.0; n], qv: vec![1.0; n], tb: vec![0.5; n], oi: vec![1.0; n] };
    let lg: Vec<i8> = (0..n).map(|i| if i < 100 { 1 } else { -1 }).collect();
    let r = |e: f64| (110.1 / e - 1.0) * 1e4;
    let (v, c, k) = zl_leg(&s, &z, &lg, 0, 100, 1.0, Some((5, 100.5)), false);
    assert!(k == 1 && (v - r(100.5) + 7.0).abs() < 1e-6 && (c - r(100.5) + 5.0).abs() < 1e-6, "F0 체결 {k} {v}");
    assert_eq!(zl_leg(&s, &z, &lg, 0, 100, 1.0, None, false), (0.0, 0.0, 0), "F0 신호 없음 = 매매 없음");
    assert_eq!(zl_leg(&s, &z, &lg, 0, 100, 1.0, Some((5, 99.0)), false).2, 0, "F0 못 닿음 = 매매 없음");
    for sig in [None, Some((5, 99.0)), Some((50, 104.9))] {
        let (v, _, k) = zl_leg(&s, &z, &lg, 0, 100, 1.0, sig, true);
        assert!(k == 2 && (v - r(104.8) + 10.0).abs() < 1e-6, "F1 대체 = 봉 48 시가 {sig:?} {k} {v}");
    }
    assert_eq!(zl_leg(&s, &z, &lg, 0, 40, 1.0, None, true).2, 0, "F1 4시간 전에 다리 끝 = 매매 없음");
    // 사후 지그재그 선: 꼭지 (0, 100) · (4, 104) 사이 반 코사인 · 가운데 102 · 꼭지 밖은 NaN
    let pl = post_line(&[Pv { c: 2, i: 0, y: 100.0, hi: false }, Pv { c: 6, i: 4, y: 104.0, hi: true }], 6);
    assert!(pl[0] == 100.0 && (pl[2] - 102.0).abs() < 1e-9 && pl[4] == 104.0 && pl[5].is_nan(), "{pl:?}");
    // 하루 IC: 완전 단조 = 1 · 부분 IC 는 통제 변수와 같은 순서면 0 근처
    let x: Vec<f64> = (0..40).map(|i| i as f64).collect();
    let y: Vec<f64> = x.iter().map(|v| v * v).collect();
    assert!((day_ic(&x, &y, None) - 1.0).abs() < 1e-9 && !(day_ic(&x, &y, Some(&x)).abs() > 1e-6));
    // 전체 순위 IC(날 묶음 합): 완전 단조 = 1
    assert!((pooled_ic(&x.iter().map(|v| ((*v as i64) / 10, *v, v * v, -v)).collect::<Vec<_>>(), &mut Rng(7)).0 - 1.0).abs() < 1e-9);
    // flow4: 꼬리 창 표준편차 = 봉 t 포함 지난 w 개(NaN 뺌) · 충격 비대칭 = 매도 충격 0 이면 +1
    let sd = roll_sd(&[1.0, f64::NAN, 3.0, 5.0], 2);
    assert!(sd[0].is_nan() && sd[1].is_nan() && sd[2].is_nan() && (sd[3] - 2f64.sqrt()).abs() < 1e-12, "{sd:?}");
    let a = asym(&[0.001, 0.002, 0.0, 0.0, 0.0, 0.0015], &[1.0, 2.0, -1.0, -2.0, -1.5, 1.5]);
    assert!((a - 1.0).abs() < 1e-12, "{a}");
    assert!(asym(&[0.001, 0.0], &[1.0, -1.0]).is_nan(), "한쪽 3봉 미만 = 없음");
    eprintln!("zzentry selftest ok");
}

// ── 2라운드 이후: 청산 고정(H 봉) · 진입만 바꿈 (docs/prereg/zigzag_entry_timing_r2_20261209.md) ──
const H: usize = 48;
const WAIT: usize = 48;
/// R1 주 판정 9칸 학습 p(ETH · 6602a8f4 원 출력) -- 누적 Holm 에 넣는다
const R1_P: [f64; 9] = [0.060, 0.710, 0.121, 0.907, 0.216, 0.126, 0.047, 0.181, 0.979];
#[derive(Clone, Copy)]
enum Ent { Mkt, Lim(f64), Vwma }
#[derive(Clone, Copy)]
struct Ev { c: usize, side: f64, ent: Ent }
struct T2 { c: usize, side: f64, net: f64, cand: Option<f64>, raw: f64, off: f64, v0: f64, hz: [f64; 2] }
fn touch(s: &S, f: usize, side: f64, l: f64) -> bool { if side > 0.0 { s.l[f] <= l * (1.0 - 1e-4) } else { s.h[f] >= l * (1.0 + 1e-4) } }
/// 체결 (봉 f, 값) · 지정가는 c+1..=c+WAIT 안 관통
fn fill(s: &S, z: &Z, c: usize, side: f64, ent: Ent) -> Option<(usize, f64)> {
    let n = s.c.len();
    match ent {
        Ent::Mkt => (c + 1 < n && s.o[c + 1].is_finite()).then(|| (c + 1, s.o[c + 1])),
        Ent::Lim(l) => (c + 1..=(c + WAIT).min(n - 1)).find(|&f| touch(s, f, side, l)).map(|f| (f, l)),
        Ent::Vwma => (c + 1..=(c + WAIT).min(n - 1)).find_map(|f| z.vw[f - 1].filter(|l| touch(s, f, side, *l)).map(|l| (f, l))),
    }
}
fn ret(s: &S, f: usize, px: f64, side: f64, h: usize) -> f64 { s.c.get(f + h).filter(|x| x.is_finite()).map_or(f64::NAN, |x| side * (x / px - 1.0) * 1e4) }
fn eval(s: &S, z: &Z, evs: &[Ev]) -> (Vec<T2>, Vec<f64>) {
    let (mut out, mut missed) = (vec![], vec![]);
    for e in evs {
        let v0 = fill(s, z, e.c, e.side, Ent::Mkt).map_or(f64::NAN, |(f, px)| ret(s, f, px, e.side, H) - 10.0);
        let mkt = matches!(e.ent, Ent::Mkt);
        let Some((f, px)) = fill(s, z, e.c, e.side, e.ent) else { if v0.is_finite() { missed.push(v0) } continue };
        let raw = ret(s, f, px, e.side, H);
        if !raw.is_finite() { continue }
        // 후보 비용: 지정가 0 · 시장가 칸은 종가c 지정가 3봉 관통(0) · 청산 5
        let cand = if mkt { (e.c + 1..=(e.c + 3).min(s.c.len() - 1)).find(|&g| touch(s, g, e.side, s.c[e.c])).map(|g| ret(s, g, s.c[e.c], e.side, H) - 5.0).filter(|x| x.is_finite()) } else { Some(raw - 5.0) };
        out.push(T2 { c: e.c, side: e.side, net: raw - if mkt { 10.0 } else { 7.0 }, cand, raw, off: e.side * (s.c[e.c] - px) / s.c[e.c] * 1e4, v0, hz: [ret(s, f, px, e.side, 12), ret(s, f, px, e.side, 144)] });
    }
    (out, missed)
}
/// 같은 방식 무작위: 무작위 봉 r · 시장가 = r+1 시가 · 지정가 = 실제 거래 거리(off) 하나를 뽑아 종가r 기준 · 같은 대기·체결·H 청산 · 엄격 비용 → 실제 평균의 분위
fn rnd2(s: &S, z: &Z, sel: &[&T2], mkt: bool, lo: usize, hi: usize, rng: &mut Rng) -> f64 {
    let real = mean(&sel.iter().map(|t| t.net).collect::<Vec<_>>());
    let nl = sel.iter().filter(|t| t.side > 0.0).count();
    let mut below = 0;
    for _ in 0..NR {
        let (mut v, mut tries) = (vec![], 0);
        while v.len() < sel.len() && tries < sel.len() * 50 {
            tries += 1;
            let r = lo + rng.next(hi - lo);
            let side = if v.len() < nl { 1.0 } else { -1.0 };
            if !s.c[r].is_finite() { continue }
            let ent = if mkt { Ent::Mkt } else { Ent::Lim(s.c[r] * (1.0 - side * sel[rng.next(sel.len())].off / 1e4)) };
            let Some((f, px)) = fill(s, z, r, side, ent) else { continue };
            let x = ret(s, f, px, side, H);
            if x.is_finite() { v.push(x - if mkt { 10.0 } else { 7.0 }) }
        }
        if mean(&v) < real { below += 1 }
    }
    100.0 * below as f64 / NR as f64
}
/// 신호: S1 = 가격 꼭지 확정 · S2 = S1 ∩ T+C+O+ · 구조(HL/LH) · CVD 선행
fn t_plus(s: &S, z: &Z, c: usize, side: f64) -> bool { z.vw[c].is_some_and(|vw| side * (s.c[c] - vw) > 0.0) }
fn tco(s: &S, z: &Z, c: usize, side: f64) -> bool { t_plus(s, z, c, side) && z.leg_cvd[c] as f64 == side && z.leg_oi[c] == 1 }
fn r2_cells(s: &S, z: &Z) -> Vec<(&'static str, Vec<Ev>)> {
    let p = &z.price;
    let s1: Vec<(usize, Pv)> = p.iter().copied().enumerate().collect();
    let side = |q: &Pv| if q.hi { -1.0 } else { 1.0 };
    let ev = |sel: &dyn Fn(usize, &Pv) -> bool, ent: &dyn Fn(&Pv) -> Ent| -> Vec<Ev> { s1.iter().filter(|(k, q)| sel(*k, q)).map(|(_, q)| Ev { c: q.c, side: side(q), ent: ent(q) }).collect() };
    let half = |q: &Pv| Ent::Lim(s.c[q.c] - side(q) * 0.5 * (s.c[q.c] - q.y).abs());
    let hl = |k: usize, q: &Pv| k >= 2 && if q.hi { q.y < p[k - 2].y } else { q.y > p[k - 2].y };
    let all = |_: usize, _: &Pv| true;
    let s2 = |_: usize, q: &Pv| tco(s, z, q.c, side(q));
    vec![
        ("기준 S1·V0 시장가", ev(&all, &|_| Ent::Mkt)),
        ("기준 S2·V0 시장가", ev(&s2, &|_| Ent::Mkt)),
        ("R2-1 S1·50% 되돌림 지정가", ev(&all, &half)),
        ("R2-2 S1·VWMA 지정가(T+)", ev(&|_, q| t_plus(s, z, q.c, side(q)), &|_| Ent::Vwma)),
        ("R2-3 S1·HL/LH 구조 시장가", ev(&hl, &|_| Ent::Mkt)),
        ("R2-4 S2·50% 되돌림 지정가", ev(&s2, &half)),
        ("R2-5 S2·VWMA 지정가", ev(&s2, &|_| Ent::Vwma)),
        ("R2-6 S2·HL/LH 구조 시장가", ev(&|k, q| s2(k, q) && hl(k, q), &|_| Ent::Mkt)),
        ("R2-7 CVD 선행 시장가", z.pv_cvd.iter().filter(|q| z.leg_price[q.c] as f64 == -side(q)).map(|q| Ev { c: q.c, side: side(q), ent: Ent::Mkt }).collect()),
    ]
}
struct V2 { m: [f64; 3], cand: [f64; 3], p: f64, q: f64, btc: f64, btc_cand: f64 }
fn r2(a: &[String]) {
    let dir = &a[0];
    let mut md = String::new();
    let mut rng = Rng(0x2545f4914f6cdd1d);
    writeln!(md, "# zzentry r2 원 출력 (사전등록 docs/prereg/zigzag_entry_timing_r2_20261209.md · 6cbe7e82) · 팔 B 동일 가중 · 청산 = 진입 봉 + {H} 봉 종가\n").unwrap();
    let mut res: HashMap<(&str, &str), ([f64; 3], [f64; 3], f64, f64)> = HashMap::new();
    for sym in SYMS {
        let s = load(&format!("{dir}/b5_{sym}.txt"));
        let z = zigs(&s, Arm::B);
        let idx = |t: i64| s.t.partition_point(|x| *x < t);
        writeln!(md, "## {sym}\n").unwrap();
        for (cn, evs) in r2_cells(&s, &z) {
            let mkt = !matches!(evs.first().map(|e| e.ent), Some(Ent::Lim(_)) | Some(Ent::Vwma));
            writeln!(md, "### {cn}\n\n| 구간 | 사건 | 체결(률) | 롱/숏 | 승률 | 엄격 평균 bp | 95% | p | 후보 평균(건) | 무작위 분위 | 진입가 개선 bp | 체결 건 V0 | 놓친 건 V0(건) | 롱만 | 숏만 | 모델−롱 | 모델−숏 | 1h·12h 비용 전 | MDD |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|").unwrap();
            let r = res.entry((sym, cn)).or_insert(([f64::NAN; 3], [f64::NAN; 3], f64::NAN, f64::NAN));
            for (pi, (pn, t0, t1)) in periods().iter().enumerate() {
                let (lo, hi) = (idx(*t0), idx(*t1));
                let days: Vec<i64> = (t0 / DAY..t1 / DAY).collect();
                let pe: Vec<Ev> = evs.iter().copied().filter(|e| e.c >= lo && e.c < hi).collect();
                let (pt, missed) = eval(&s, &z, &pe);
                let sel: Vec<&T2> = pt.iter().collect();
                if sel.is_empty() { writeln!(md, "| {pn} | {} | 0 | | | | | | | | | | | | | | | | |", pe.len()).unwrap(); continue }
                let net: Vec<f64> = sel.iter().map(|t| t.net).collect();
                let (m, ci, p) = boot(&sel.iter().map(|t| (s.t[t.c] / DAY, t.net)).collect::<Vec<_>>(), &days, &mut rng);
                let cand: Vec<f64> = sel.iter().filter_map(|t| t.cand).collect();
                let q = rnd2(&s, &z, &sel, mkt, lo, hi, &mut rng);
                let nl = sel.iter().filter(|t| t.side > 0.0).count();
                let sm = |sd: f64| mean(&sel.iter().filter(|t| t.side == sd).map(|t| t.net).collect::<Vec<_>>());
                let hz = |k: usize| fmt(mean(&sel.iter().map(|t| t.hz[k]).filter(|x| x.is_finite()).collect::<Vec<_>>()));
                writeln!(md, "| {pn} | {} | {} ({:.0}%) | {nl}/{} | {:.0}% | {} | [{}, {}] | {p:.3} | {} ({}) | {q:.0} | {} | {} | {} ({}) | {} | {} | {} | {} | {} · {} | {:.0} |",
                    pe.len(), sel.len(), 100.0 * sel.len() as f64 / pe.len() as f64, sel.len() - nl, 100.0 * net.iter().filter(|x| **x > 0.0).count() as f64 / net.len() as f64,
                    fmt(m), fmt(ci[0]), fmt(ci[1]), fmt(mean(&cand)), cand.len(), fmt(mean(&sel.iter().map(|t| t.off).collect::<Vec<_>>())),
                    fmt(mean(&sel.iter().map(|t| t.v0).filter(|x| x.is_finite()).collect::<Vec<_>>())), fmt(mean(&missed)), missed.len(), fmt(sm(1.0)), fmt(sm(-1.0)),
                    fmt(mean(&sel.iter().map(|t| t.raw * (1.0 - t.side)).collect::<Vec<_>>())), fmt(mean(&sel.iter().map(|t| t.raw * (1.0 + t.side)).collect::<Vec<_>>())),
                    hz(0), hz(1), mdd(&net)).unwrap();
                r.0[pi] = m; r.1[pi] = mean(&cand);
                if pi == 0 { r.2 = p; r.3 = q; }
            }
            writeln!(md).unwrap();
        }
    }
    // 판정: 누적 Holm(R1 9 + R2 7)
    let cells: Vec<&str> = r2_cells(&load(&format!("{dir}/b5_ETHUSDT.txt")), &zigs(&load(&format!("{dir}/b5_ETHUSDT.txt")), Arm::B)).iter().map(|c| c.0).filter(|c| c.starts_with("R2")).collect();
    let mut ps: Vec<(Option<&str>, f64)> = R1_P.iter().map(|p| (None, *p)).chain(cells.iter().map(|c| (Some(*c), res[&("ETHUSDT", *c)].2))).collect();
    ps.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut holm: Vec<&str> = vec![];
    for (j, (c, p)) in ps.iter().enumerate() { if *p <= 0.05 / (ps.len() - j) as f64 { if let Some(c) = c { holm.push(c) } } else { break } }
    writeln!(md, "## 판정 (누적 Holm {}칸)\n\n| 칸 | ETH 학습 | p | Holm | 무작위 | 검증 | 시험 | BTC 학습 | 후보 ETH 학습·검증·시험 · BTC | 엄격 | 후보 |\n|---|---|---|---|---|---|---|---|---|---|---|", ps.len()).unwrap();
    for c in &cells {
        let (e, b) = (&res[&("ETHUSDT", *c)], &res[&("BTCUSDT", *c)]);
        let v = V2 { m: e.0, cand: e.1, p: e.2, q: e.3, btc: b.0[0], btc_cand: b.1[0] };
        let h = holm.contains(c);
        let strict = v.m[0] > 0.0 && h && v.q > 95.0 && v.m[1] > 0.0 && v.m[2] > 0.0 && v.btc > 0.0;
        let cand = v.cand.iter().all(|x| *x > 0.0) && v.q >= 50.0 && v.btc_cand > 0.0;
        writeln!(md, "| {c} | {} | {:.3} | {} | {:.0} | {} | {} | {} | {} · {} · {} · {} | {} | {} |", fmt(v.m[0]), v.p, if h { "생존" } else { "—" }, v.q, fmt(v.m[1]), fmt(v.m[2]), fmt(v.btc),
            fmt(v.cand[0]), fmt(v.cand[1]), fmt(v.cand[2]), fmt(v.btc_cand), if strict { "✅" } else { "✗" }, if cand { "○" } else { "✗" }).unwrap();
    }
    std::fs::write(format!("{dir}/zzentry_r2.md"), &md).unwrap();
    print!("{md}");
}

// ── 3라운드: 큰 추세 안 눌림 진입 + 추세 청산 (docs/prereg/zigzag_entry_timing_r3_20261209.md) ──
const CAP7: usize = 2016;
const R2_P: [f64; 7] = [0.204, 0.101, 0.470, 0.359, 0.329, 0.826, 0.000];
#[derive(Clone, Copy, PartialEq)]
enum Ex { Leg3, VwmaX, Fix(usize) }
/// 청산 실행 봉(시가) x: 봉 f 부터 살펴 조건이 처음 맞는 봉 t → t+1 · 상한 f+CAP7
fn exit_at(s: &S, z: &Z, leg3: &[i8], ex: Ex, f: usize, side: f64) -> Option<usize> {
    let n = s.c.len();
    let x = match ex {
        Ex::Fix(h) => f + h,
        _ => (f..(f + CAP7).min(n)).find(|&t| match ex { Ex::Leg3 => leg3[t] as f64 == -side, _ => z.vw[t].is_some_and(|v| side * (s.c[t] - v) < 0.0) }).map_or(f + CAP7, |t| t + 1),
    };
    (x < n && s.o[x].is_finite()).then_some(x)
}
struct T3 { c: usize, f: usize, x: usize, side: f64, net: f64, cand: Option<f64>, raw: f64 }
fn eval3(s: &S, z: &Z, leg3: &[i8], evs: &[(usize, f64)], ex: Ex) -> Vec<T3> {
    let n = s.c.len();
    evs.iter().filter_map(|&(c, side)| {
        let f = c + 1;
        if f >= n || !s.o[f].is_finite() { return None }
        let x = exit_at(s, z, leg3, ex, f, side)?;
        let raw = side * (s.o[x] / s.o[f] - 1.0) * 1e4;
        let cand = (c + 1..=(c + 3).min(n - 1)).find(|&g| touch(s, g, side, s.c[c])).and_then(|g| exit_at(s, z, leg3, ex, g, side).map(|x2| side * (s.o[x2] / s.c[c] - 1.0) * 1e4 - 5.0));
        Some(T3 { c, f, x, side, net: raw - 10.0, cand, raw })
    }).collect()
}
fn rnd3(s: &S, z: &Z, leg3: &[i8], sel: &[&T3], ex: Ex, lo: usize, hi: usize, rng: &mut Rng) -> f64 {
    let real = mean(&sel.iter().map(|t| t.net).collect::<Vec<_>>());
    let nl = sel.iter().filter(|t| t.side > 0.0).count();
    let mut below = 0;
    for _ in 0..NR {
        let ev: Vec<(usize, f64)> = (0..sel.len()).map(|k| (lo + rng.next(hi - lo), if k < nl { 1.0 } else { -1.0 })).collect();
        let v: Vec<f64> = eval3(s, z, leg3, &ev, ex).iter().map(|t| t.net).collect();
        if mean(&v) < real { below += 1 }
    }
    100.0 * below as f64 / NR as f64
}
fn r3_cells(s: &S, z: &Z, leg3: &[i8]) -> Vec<(&'static str, Vec<(usize, f64)>, Ex)> {
    let n = s.c.len();
    let sd = |q: &Pv| if q.hi { -1.0 } else { 1.0 };
    let piv: Vec<(usize, f64)> = z.price.iter().map(|q| (q.c, sd(q))).collect();
    let co = |c: usize, side: f64| z.leg_cvd[c] as f64 == side && z.leg_oi[c] == 1;
    let vtr = |c: usize, side: f64| c >= 12 && t_plus(s, z, c, side) && match (z.vw[c], z.vw[c - 12]) { (Some(a), Some(b)) => side * (a - b) > 0.0, _ => false };
    let f = |p: &dyn Fn(usize, f64) -> bool| piv.iter().copied().filter(|&(c, sd)| p(c, sd)).collect::<Vec<_>>();
    // 돌파: 마지막 확정 1% 고점(저점) 값 -- 봉 c 까지 확정된 것
    let (mut hi_y, mut lo_y) = (vec![f64::NAN; n], vec![f64::NAN; n]);
    let (mut h, mut l, mut k) = (f64::NAN, f64::NAN, 0);
    for t in 0..n {
        while k < z.price.len() && z.price[k].c <= t { if z.price[k].hi { h = z.price[k].y } else { l = z.price[k].y } k += 1; }
        hi_y[t] = h; lo_y[t] = l;
    }
    let brk: Vec<(usize, f64)> = (1..n).filter_map(|c| {
        if !s.c[c].is_finite() || !s.c[c - 1].is_finite() { return None }
        let side = if s.c[c] > hi_y[c - 1] && s.c[c - 1] <= hi_y[c - 1] { 1.0 } else if s.c[c] < lo_y[c - 1] && s.c[c - 1] >= lo_y[c - 1] { -1.0 } else { return None };
        co(c, side).then_some((c, side))
    }).collect();
    vec![
        ("R3-1 3% 다리 안 1% 눌림 → 3% 꺾임 청산", f(&|c, sd| leg3[c] as f64 == sd), Ex::Leg3),
        ("R3-2 R3-1 ∩ CVD·OI", f(&|c, sd| leg3[c] as f64 == sd && co(c, sd)), Ex::Leg3),
        ("R3-3 VWMA 추세 안 1% 눌림 → VWMA 반대편 청산", f(&|c, sd| vtr(c, sd)), Ex::VwmaX),
        ("R3-4 R3-3 ∩ CVD·OI", f(&|c, sd| vtr(c, sd) && co(c, sd)), Ex::VwmaX),
        ("R3-5 1% 꼭지 돌파 ∩ CVD·OI → VWMA 반대편 청산", brk, Ex::VwmaX),
        ("R3-6 S2 12시간", f(&|c, sd| tco(s, z, c, sd)), Ex::Fix(144)),
    ]
}
fn r3(a: &[String]) {
    let dir = &a[0];
    let mut md = String::new();
    let mut rng = Rng(0x853c49e6748fea9b);
    writeln!(md, "# zzentry r3 원 출력 (사전등록 docs/prereg/zigzag_entry_timing_r3_20261209.md · 4f6e38ff) · 팔 B · 진입 c+1 시가 · 청산 신호 다음 봉 시가\n").unwrap();
    let mut res: HashMap<(&str, &str), ([f64; 3], [f64; 3], f64, f64)> = HashMap::new();
    let mut names = vec![];
    for sym in SYMS {
        let s = load(&format!("{dir}/b5_{sym}.txt"));
        let z = zigs(&s, Arm::B);
        let raw = opt(&s.c);
        let leg3 = legs(&zz(&raw, &smooth(&raw, &vec![1.0; s.c.len()], N_AVG), N_AVG, |i, x| z.ap[i].max(0.03) * x), s.c.len());
        let idx = |t: i64| s.t.partition_point(|x| *x < t);
        writeln!(md, "## {sym} · 3% 다리 바뀜 {}\n", leg3.windows(2).filter(|w| w[0] != w[1]).count()).unwrap();
        for (cn, evs, ex) in r3_cells(&s, &z, &leg3) {
            if sym == "ETHUSDT" { names.push(cn) }
            writeln!(md, "### {cn}\n\n| 구간 | 건수(/일) | 롱/숏 | 겹친 건 | 승률 | 평균 bp | 95% | p | 후보(건) | 무작위 | 보유 h | 롱만 | 숏만 | 모델−롱 | 모델−숏 | 일 손익 bp | MDD |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|").unwrap();
            let r = res.entry((sym, cn)).or_insert(([f64::NAN; 3], [f64::NAN; 3], f64::NAN, f64::NAN));
            for (pi, (pn, t0, t1)) in periods().iter().enumerate() {
                let (lo, hi) = (idx(*t0), idx(*t1));
                let days: Vec<i64> = (t0 / DAY..t1 / DAY).collect();
                let pe: Vec<(usize, f64)> = evs.iter().copied().filter(|e| e.0 >= lo && e.0 < hi).collect();
                let tr = eval3(&s, &z, &leg3, &pe, ex);
                let sel: Vec<&T3> = tr.iter().collect();
                if sel.is_empty() { writeln!(md, "| {pn} | 0 | | | | | | | | | | | | | | | |").unwrap(); continue }
                let net: Vec<f64> = sel.iter().map(|t| t.net).collect();
                let (m, ci, p) = boot(&sel.iter().map(|t| (s.t[t.c] / DAY, t.net)).collect::<Vec<_>>(), &days, &mut rng);
                let cand: Vec<f64> = sel.iter().filter_map(|t| t.cand).collect();
                let q = rnd3(&s, &z, &leg3, &sel, ex, lo, hi, &mut rng);
                let nl = sel.iter().filter(|t| t.side > 0.0).count();
                let ov = sel.iter().enumerate().filter(|(k, t)| sel[..*k].iter().any(|u| u.side == t.side && u.x > t.f)).count();
                let sm = |sd: f64| mean(&sel.iter().filter(|t| t.side == sd).map(|t| t.net).collect::<Vec<_>>());
                writeln!(md, "| {pn} | {} ({:.2}) | {nl}/{} | {ov} | {:.0}% | {} | [{}, {}] | {p:.3} | {} ({}) | {q:.0} | {:.1} | {} | {} | {} | {} | {} | {:.0} |",
                    sel.len(), sel.len() as f64 / days.len() as f64, sel.len() - nl, 100.0 * net.iter().filter(|x| **x > 0.0).count() as f64 / net.len() as f64,
                    fmt(m), fmt(ci[0]), fmt(ci[1]), fmt(mean(&cand)), cand.len(), mean(&sel.iter().map(|t| (t.x - t.f) as f64 / 12.0).collect::<Vec<_>>()), fmt(sm(1.0)), fmt(sm(-1.0)),
                    fmt(mean(&sel.iter().map(|t| t.raw * (1.0 - t.side)).collect::<Vec<_>>())), fmt(mean(&sel.iter().map(|t| t.raw * (1.0 + t.side)).collect::<Vec<_>>())),
                    fmt(net.iter().sum::<f64>() / days.len() as f64), mdd(&net)).unwrap();
                r.0[pi] = m; r.1[pi] = mean(&cand);
                if pi == 0 { r.2 = p; r.3 = q; }
            }
            writeln!(md).unwrap();
        }
    }
    let mut ps: Vec<(Option<&str>, f64)> = R1_P.iter().chain(R2_P.iter()).map(|p| (None, *p)).chain(names.iter().map(|c| (Some(*c), res[&("ETHUSDT", *c)].2))).collect();
    ps.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut holm: Vec<&str> = vec![];
    for (j, (c, p)) in ps.iter().enumerate() { if *p <= 0.05 / (ps.len() - j) as f64 { if let Some(c) = c { holm.push(c) } } else { break } }
    writeln!(md, "## 판정 (누적 Holm {}칸)\n\n| 칸 | ETH 학습 | p | Holm | 무작위 | 검증 | 시험 | BTC 학습 | 후보 ETH 학습·검증·시험 · BTC | 엄격 | 후보 |\n|---|---|---|---|---|---|---|---|---|---|---|", ps.len()).unwrap();
    for c in &names {
        let (e, b) = (&res[&("ETHUSDT", *c)], &res[&("BTCUSDT", *c)]);
        let h = holm.contains(c);
        let strict = e.0[0] > 0.0 && h && e.3 > 95.0 && e.0[1] > 0.0 && e.0[2] > 0.0 && b.0[0] > 0.0;
        let cand = e.1.iter().all(|x| *x > 0.0) && e.3 >= 50.0 && b.1[0] > 0.0;
        writeln!(md, "| {c} | {} | {:.3} | {} | {:.0} | {} | {} | {} | {} · {} · {} · {} | {} | {} |", fmt(e.0[0]), e.2, if h { "생존" } else { "—" }, e.3, fmt(e.0[1]), fmt(e.0[2]), fmt(b.0[0]),
            fmt(e.1[0]), fmt(e.1[1]), fmt(e.1[2]), fmt(b.1[0]), if strict { "✅" } else { "✗" }, if cand { "○" } else { "✗" }).unwrap();
    }
    std::fs::write(format!("{dir}/zzentry_r3.md"), &md).unwrap();
    print!("{md}");
}

// ── 4라운드: 3% 다리당 1회 진입 · 타점 대조 = 같은 방향 다리 안 무작위 (docs/prereg/zigzag_entry_timing_r4_20261209.md) ──
const R3_P: [f64; 6] = [0.110, 0.025, 0.735, 0.744, 0.713, 0.920];
fn leg3_of(s: &S, z: &Z) -> Vec<i8> { let raw = opt(&s.c); legs(&zz(&raw, &smooth(&raw, &vec![1.0; s.c.len()], N_AVG), N_AVG, |i, x| z.ap[i].max(0.03) * x), s.c.len()) }
/// 다리 구간 (a, b, s): 봉 a 에 s 로 확정 · 봉 b 에 바뀜(b = n 이면 끝까지)
fn segs(leg3: &[i8]) -> Vec<(usize, usize, f64)> {
    let n = leg3.len();
    let st: Vec<usize> = (1..n).filter(|&t| leg3[t] != leg3[t - 1] && leg3[t] != 0).collect();
    st.iter().enumerate().map(|(k, &a)| (a, st.get(k + 1).copied().unwrap_or(n), leg3[a] as f64)).collect()
}
/// 타점 대조: 같은 방향 다리 안 무작위 봉 r(leg3[r] = s) · r+1 시가 · 같은 청산
/// 봉 c 가 속한 3% 다리 [a, b)
fn leg_span(leg3: &[i8], c: usize) -> (usize, usize) {
    let (mut a, mut b) = (c, c);
    while a > 0 && leg3[a - 1] == leg3[c] { a -= 1 }
    while b + 1 < leg3.len() && leg3[b + 1] == leg3[c] { b += 1 }
    (a, b + 1)
}
/// 12-09 정정: 타점 대조는 **실제 거래와 같은 다리** 안 무작위 봉(다리마다 1건). 예전(시간 균등 · 방향만 같음)은 긴 다리(돈 되는 추세)를 더 자주 뽑아 대조가 유리했다.
fn rnd4(s: &S, z: &Z, leg3: &[i8], sel: &[&T3], _lo: usize, _hi: usize, rng: &mut Rng) -> f64 {
    let real = mean(&sel.iter().map(|t| t.net).collect::<Vec<_>>());
    let sp: Vec<(usize, usize, f64)> = sel.iter().map(|t| { let (a, b) = leg_span(leg3, t.c); (a, b, t.side) }).collect();
    let mut below = 0;
    for _ in 0..NR {
        let ev: Vec<(usize, f64)> = sp.iter().map(|&(a, b, sd)| (a + rng.next(b - a), sd)).collect();
        if mean(&eval3(s, z, leg3, &ev, Ex::Leg3).iter().map(|t| t.net).collect::<Vec<_>>()) < real { below += 1 }
    }
    100.0 * below as f64 / NR as f64
}
fn r4(a: &[String]) {
    let dir = &a[0];
    let mut md = String::new();
    let mut rng = Rng(0xda942042e4dd58b5);
    writeln!(md, "# zzentry r4 원 출력 (사전등록 docs/prereg/zigzag_entry_timing_r4_20261209.md · fa95b15d) · 팔 B · 3% 다리당 1회 · 청산 = 다리 꺾임 확정 다음 시가\n").unwrap();
    let ld: Vec<(S, Z)> = SYMS.iter().map(|sym| { let s = load(&format!("{dir}/b5_{sym}.txt")); let z = zigs(&s, Arm::B); (s, z) }).collect();
    let l3: Vec<Vec<i8>> = ld.iter().map(|(s, z)| leg3_of(s, z)).collect();
    assert_eq!(ld[0].0.t, ld[1].0.t, "두 자산 봉 격자 같아야 함");
    let names = ["R4-1 다리 확정 즉시", "R4-2 다리 안 첫 1% 눌림", "R4-3 첫 1% 눌림 ∩ CVD·OI", "R4-4 다리 안 VWMA 지정가", "R4-5 R4-2 ∩ 다른 자산 3% 다리 일치"];
    let mut res: HashMap<(&str, &str), ([f64; 3], [f64; 3], f64, f64)> = HashMap::new();
    for (ai, sym) in SYMS.iter().enumerate() {
        let (s, z) = (&ld[ai].0, &ld[ai].1);
        let (leg3, other) = (&l3[ai], &l3[1 - ai]);
        let n = s.c.len();
        let idx = |t: i64| s.t.partition_point(|x| *x < t);
        writeln!(md, "## {sym}\n").unwrap();
        let sg = segs(leg3);
        let first = |a: usize, b: usize, sd: f64, ok: &dyn Fn(usize) -> bool| z.price.iter().find(|q| q.c >= a && q.c < b && (if q.hi { -1.0 } else { 1.0 }) == sd && ok(q.c)).map(|q| (q.c, sd));
        let co = |c: usize, sd: f64| z.leg_cvd[c] as f64 == sd && z.leg_oi[c] == 1;
        for (ci, cn) in names.iter().enumerate() {
            // 거래 만들기
            let tr: Vec<T3> = if ci == 3 {
                sg.iter().filter_map(|&(a, b, sd)| {
                    let f = (a + 1..b.min(n)).find(|&f| z.vw[f - 1].is_some_and(|v| sd * (s.c[f - 1] - v) > 0.0 && touch(s, f, sd, v)))?;
                    let px = z.vw[f - 1].unwrap();
                    let x = exit_at(s, z, leg3, Ex::Leg3, f, sd)?;
                    let raw = sd * (s.o[x] / px - 1.0) * 1e4;
                    Some(T3 { c: f - 1, f, x, side: sd, net: raw - 7.0, cand: Some(raw - 5.0), raw })
                }).collect()
            } else {
                let ev: Vec<(usize, f64)> = sg.iter().filter_map(|&(a, b, sd)| match ci { 0 => Some((a, sd)), 1 => first(a, b, sd, &|_| true), 2 => first(a, b, sd, &|c| co(c, sd)), _ => first(a, b, sd, &|c| other[c] as f64 == sd) }).collect();
                eval3(s, z, leg3, &ev, Ex::Leg3)
            };
            writeln!(md, "### {cn}\n\n| 구간 | 건수 | 롱/숏 | 승률 | 평균 bp | 95% | p | 후보 | 대조(가) 아무 봉 | 대조(나) 같은 다리 | 보유 h | 롱만 | 숏만 | 일 손익 | MDD |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|").unwrap();
            let r = res.entry((sym, cn)).or_insert(([f64::NAN; 3], [f64::NAN; 3], f64::NAN, f64::NAN));
            for (pi, (pn, t0, t1)) in periods().iter().enumerate() {
                let (lo, hi) = (idx(*t0), idx(*t1));
                let days: Vec<i64> = (t0 / DAY..t1 / DAY).collect();
                let sel: Vec<&T3> = tr.iter().filter(|t| t.c >= lo && t.c < hi).collect();
                if sel.is_empty() { writeln!(md, "| {pn} | 0 | | | | | | | | | | | | | |").unwrap(); continue }
                let net: Vec<f64> = sel.iter().map(|t| t.net).collect();
                let (m, ci95, p) = boot(&sel.iter().map(|t| (s.t[t.c] / DAY, t.net)).collect::<Vec<_>>(), &days, &mut rng);
                let qa = rnd3(s, z, leg3, &sel, Ex::Leg3, lo, hi, &mut rng);
                let qb = rnd4(s, z, leg3, &sel, lo, hi, &mut rng);
                let nl = sel.iter().filter(|t| t.side > 0.0).count();
                let sm = |sd: f64| mean(&sel.iter().filter(|t| t.side == sd).map(|t| t.net).collect::<Vec<_>>());
                writeln!(md, "| {pn} | {} | {nl}/{} | {:.0}% | {} | [{}, {}] | {p:.3} | {} | {qa:.0} | {qb:.0} | {:.1} | {} | {} | {} | {:.0} |",
                    sel.len(), sel.len() - nl, 100.0 * net.iter().filter(|x| **x > 0.0).count() as f64 / net.len() as f64, fmt(m), fmt(ci95[0]), fmt(ci95[1]),
                    fmt(mean(&sel.iter().filter_map(|t| t.cand).collect::<Vec<_>>())), mean(&sel.iter().map(|t| (t.x - t.f) as f64 / 12.0).collect::<Vec<_>>()),
                    fmt(sm(1.0)), fmt(sm(-1.0)), fmt(net.iter().sum::<f64>() / days.len() as f64), mdd(&net)).unwrap();
                r.0[pi] = m; r.1[pi] = mean(&sel.iter().filter_map(|t| t.cand).collect::<Vec<_>>());
                if pi == 0 { r.2 = p; r.3 = if ci == 0 { qa } else { qb }; }
            }
            // 월별 순손익 합(bp)
            let mut mon: BTreeMap<i64, f64> = BTreeMap::new();
            for t in &tr { let (y, m, _) = rtbase::civil_from_days(s.t[t.c] / DAY); *mon.entry(y * 100 + m).or_default() += t.net; }
            writeln!(md, "\n월별 합(bp): {}\n", mon.iter().filter(|(k, _)| **k >= 202401).map(|(k, v)| format!("{}-{:02} {:+.0}", k / 100 % 100, k % 100, v)).collect::<Vec<_>>().join(" · ")).unwrap();
        }
    }
    let mut ps: Vec<(Option<&str>, f64)> = R1_P.iter().chain(R2_P.iter()).chain(R3_P.iter()).map(|p| (None, *p)).chain(names.iter().map(|c| (Some(*c), res[&("ETHUSDT", *c)].2))).collect();
    ps.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut holm: Vec<&str> = vec![];
    for (j, (c, p)) in ps.iter().enumerate() { if *p <= 0.05 / (ps.len() - j) as f64 { if let Some(c) = c { holm.push(c) } } else { break } }
    writeln!(md, "## 판정 (누적 Holm {}칸 · 무작위 = R4-1 대조(가) · 나머지 대조(나))\n\n| 칸 | ETH 학습 | p | Holm | 무작위 | 검증 | 시험 | BTC 학습 | 후보 ETH 학습·검증·시험 · BTC | 엄격 | 후보 |\n|---|---|---|---|---|---|---|---|---|---|---|", ps.len()).unwrap();
    for c in &names {
        let (e, b) = (&res[&("ETHUSDT", *c)], &res[&("BTCUSDT", *c)]);
        let h = holm.contains(c);
        let strict = e.0[0] > 0.0 && h && e.3 > 95.0 && e.0[1] > 0.0 && e.0[2] > 0.0 && b.0[0] > 0.0;
        let cand = e.1.iter().all(|x| *x > 0.0) && e.3 >= 50.0 && b.1[0] > 0.0;
        writeln!(md, "| {c} | {} | {:.3} | {} | {:.0} | {} | {} | {} | {} · {} · {} · {} | {} | {} |", fmt(e.0[0]), e.2, if h { "생존" } else { "—" }, e.3, fmt(e.0[1]), fmt(e.0[2]), fmt(b.0[0]),
            fmt(e.1[0]), fmt(e.1[1]), fmt(e.1[2]), fmt(b.1[0]), if strict { "✅" } else { "✗" }, if cand { "○" } else { "✗" }).unwrap();
    }
    std::fs::write(format!("{dir}/zzentry_r4.md"), &md).unwrap();
    print!("{md}");
}

// ── 5라운드: 덜 밀리는 진입(MAE) · 1% 꼭지 손절 (docs/prereg/zigzag_entry_timing_r5_20261209.md) ──
const R4_P: [f64; 5] = [0.443, 0.474, 0.130, 0.220, 0.474];
struct T5 { c: usize, x: usize, side: f64, net: f64, stopped: bool, dist: f64, hold: usize }
/// 진입 c+1 시가 · 손절 촉발값 l(롱: 저가 ≤ l 이면 min(시가, l)) 을 추세 청산보다 먼저 · 추세 청산 = 3% 다리 −s 확정 다음 시가 · 상한 7일
fn trade5(s: &S, leg3: &[i8], c: usize, side: f64, l: f64) -> Option<T5> {
    let (n, f) = (s.c.len(), c + 1);
    if f >= n || !s.o[f].is_finite() { return None }
    let e = s.o[f];
    for t in f..(f + CAP7).min(n) {
        if !s.c[t].is_finite() { continue }
        if (side > 0.0 && s.l[t] <= l) || (side < 0.0 && s.h[t] >= l) {
            let px = if side > 0.0 { s.o[t].min(l) } else { s.o[t].max(l) };
            return Some(T5 { c, x: t, side, net: side * (px / e - 1.0) * 1e4 - 10.0, stopped: true, dist: side * (e - l) / e * 1e4, hold: t - f });
        }
        if leg3[t] as f64 == -side { return (t + 1 < n && s.o[t + 1].is_finite()).then(|| T5 { c, x: t + 1, side, net: side * (s.o[t + 1] / e - 1.0) * 1e4 - 10.0, stopped: false, dist: side * (e - l) / e * 1e4, hold: t + 1 - f }) }
    }
    let x = f + CAP7;
    (x < n && s.o[x].is_finite()).then(|| T5 { c, x, side, net: side * (s.o[x] / e - 1.0) * 1e4 - 10.0, stopped: false, dist: side * (e - l) / e * 1e4, hold: CAP7 })
}
/// 진입(c+1 시가) 뒤 48봉 안 최대 역행(bp, 양수 = 밀림)
fn mae48(s: &S, c: usize, side: f64) -> f64 {
    let f = c + 1;
    if f + 48 >= s.c.len() || !s.o[f].is_finite() { return f64::NAN }
    let e = s.o[f];
    (f..f + 48).filter(|&t| s.c[t].is_finite()).map(|t| if side > 0.0 { (e - s.l[t]) / e * 1e4 } else { (s.h[t] - e) / e * 1e4 }).fold(f64::NEG_INFINITY, f64::max)
}
fn rnd5(s: &S, leg3: &[i8], sel: &[&T5], _lo: usize, _hi: usize, rng: &mut Rng) -> f64 {
    let real = mean(&sel.iter().map(|t| t.net).collect::<Vec<_>>());
    let mut below = 0;
    for _ in 0..NR {
        let v: Vec<f64> = (0..sel.len()).filter_map(|k| {
            let sd = sel[k].side;
            let (a, b) = leg_span(leg3, sel[k].c);
            let r = a + rng.next(b - a); // 12-09 정정: 같은 다리(rnd4 참고)
            let e = *s.o.get(r + 1)?;
            trade5(s, leg3, r, sd, e * (1.0 - sd * sel[rng.next(sel.len())].dist / 1e4)).map(|t| t.net)
        }).collect();
        if mean(&v) < real { below += 1 }
    }
    100.0 * below as f64 / NR as f64
}
fn r5(a: &[String]) {
    let dir = &a[0];
    let mut md = String::new();
    let mut rng = Rng(0x6a09e667f3bcc909);
    writeln!(md, "# zzentry r5 원 출력 (사전등록 docs/prereg/zigzag_entry_timing_r5_20261209.md · b357348a) · 팔 B · 3% 다리 · 1% 꼭지 손절(5bp 너머)\n").unwrap();
    let names = ["R5-2 첫 눌림 + 꼭지 손절", "R5-3 첫 눌림 ∩ CVD·OI + 꼭지 손절", "R5-4 모든 눌림 한 포지션 + 꼭지 손절", "R5-5 R5-4 ∩ CVD·OI"];
    let mut res: HashMap<(&str, &str), ([f64; 3], [f64; 3], f64, f64)> = HashMap::new();
    let mut mae_rows = vec![];
    for sym in SYMS {
        let s = load(&format!("{dir}/b5_{sym}.txt"));
        let z = zigs(&s, Arm::B);
        let leg3 = leg3_of(&s, &z);
        let idx = |t: i64| s.t.partition_point(|x| *x < t);
        let sg = segs(&leg3);
        let co = |c: usize, sd: f64| z.leg_cvd[c] as f64 == sd && z.leg_oi[c] == 1;
        let sd_of = |q: &Pv| if q.hi { -1.0 } else { 1.0 };
        let trig = |q: &Pv| q.y * (1.0 - sd_of(q) * 5e-4);
        writeln!(md, "## {sym}\n").unwrap();
        // R5-1 MAE: 다리 안 첫 1% 눌림 vs 같은 다리 무작위(20배)
        let firsts: Vec<(usize, f64)> = sg.iter().filter_map(|&(a, b, sd)| z.price.iter().find(|q| q.c >= a && q.c < b && sd_of(q) == sd).map(|q| (q.c, sd))).collect();
        for (pi, (pn, t0, t1)) in periods().iter().enumerate() {
            if sym == "BTCUSDT" && pi > 0 { break }
            let (lo, hi) = (idx(*t0), idx(*t1));
            let fp: Vec<(usize, f64)> = firsts.iter().copied().filter(|e| e.0 >= lo && e.0 < hi).collect();
            let act: Vec<f64> = fp.iter().map(|&(c, sd)| mae48(&s, c, sd)).filter(|x| x.is_finite()).collect();
            let mut rnd = vec![]; // 12-09 정정: 같은 다리 안 20개씩
            for &(c, sd) in &fp { let (a, b) = leg_span(&leg3, c); for _ in 0..20 { let x = mae48(&s, a + rng.next(b - a), sd); if x.is_finite() { rnd.push(x) } } }
            let d0 = median(&act) - median(&rnd);
            let mut bs: Vec<f64> = (0..NB).map(|_| median(&(0..act.len()).map(|_| act[rng.next(act.len())]).collect::<Vec<_>>()) - median(&(0..rnd.len()).map(|_| rnd[rng.next(rnd.len())]).collect::<Vec<_>>())).collect();
            bs.sort_by(f64::total_cmp);
            let up90 = bs[(NB as f64 * 0.9) as usize];
            mae_rows.push(format!("| {sym} | {pn} | {} | {:.0} | {} | {:.0} | {} | {} |", act.len(), median(&act), rnd.len(), median(&rnd), fmt(d0), fmt(up90)));
        }
        for (ci, cn) in names.iter().enumerate() {
            let ok = |q: &Pv| ci % 2 == 0 || co(q.c, sd_of(q));
            let tr: Vec<T5> = if ci < 2 {
                sg.iter().filter_map(|&(a, b, sd)| z.price.iter().find(|q| q.c >= a && q.c < b && sd_of(q) == sd && ok(q)).and_then(|q| trade5(&s, &leg3, q.c, sd, trig(q)))).collect()
            } else {
                let mut out: Vec<T5> = vec![];
                let mut free = 0;
                for q in &z.price {
                    let sd = sd_of(q);
                    if q.c < free || leg3[q.c] as f64 != sd || !ok(q) { continue }
                    if let Some(t) = trade5(&s, &leg3, q.c, sd, trig(q)) { free = t.x + 1; out.push(t) }
                }
                out
            };
            writeln!(md, "### {cn}\n\n| 구간 | 건수 | 롱/숏 | 승률 | 평균 bp | 95% | p | 후보(지정가 진입 0) | 대조(같은 다리·같은 손절 거리) | 손절 비율 | 손절 거리 bp | 보유 h | 롱만 | 숏만 | 일 손익 | MDD |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|").unwrap();
            let r = res.entry((sym, cn)).or_insert(([f64::NAN; 3], [f64::NAN; 3], f64::NAN, f64::NAN));
            for (pi, (pn, t0, t1)) in periods().iter().enumerate() {
                let (lo, hi) = (idx(*t0), idx(*t1));
                let days: Vec<i64> = (t0 / DAY..t1 / DAY).collect();
                let sel: Vec<&T5> = tr.iter().filter(|t| t.c >= lo && t.c < hi).collect();
                if sel.is_empty() { writeln!(md, "| {pn} | 0 | | | | | | | | | | | | | | |").unwrap(); continue }
                let net: Vec<f64> = sel.iter().map(|t| t.net).collect();
                let (m, c95, p) = boot(&sel.iter().map(|t| (s.t[t.c] / DAY, t.net)).collect::<Vec<_>>(), &days, &mut rng);
                let q = rnd5(&s, &leg3, &sel, lo, hi, &mut rng);
                // ponytail: 후보 = 진입 비용 5bp 만 뺌(지정가 진입 체결 시뮬 생략 · 손절·추세 청산은 시장가 그대로) -- 엄격보다 5bp 높은 상한
                let cand = mean(&net) + 5.0;
                let nl = sel.iter().filter(|t| t.side > 0.0).count();
                let sm = |sd: f64| mean(&sel.iter().filter(|t| t.side == sd).map(|t| t.net).collect::<Vec<_>>());
                writeln!(md, "| {pn} | {} | {nl}/{} | {:.0}% | {} | [{}, {}] | {p:.3} | {} | {q:.0} | {:.0}% | {:.0} | {:.1} | {} | {} | {} | {:.0} |",
                    sel.len(), sel.len() - nl, 100.0 * net.iter().filter(|x| **x > 0.0).count() as f64 / net.len() as f64, fmt(m), fmt(c95[0]), fmt(c95[1]), fmt(cand),
                    100.0 * sel.iter().filter(|t| t.stopped).count() as f64 / sel.len() as f64, median(&sel.iter().map(|t| t.dist).collect::<Vec<_>>()),
                    mean(&sel.iter().map(|t| t.hold as f64 / 12.0).collect::<Vec<_>>()), fmt(sm(1.0)), fmt(sm(-1.0)), fmt(net.iter().sum::<f64>() / days.len() as f64), mdd(&net)).unwrap();
                r.0[pi] = m; r.1[pi] = cand;
                if pi == 0 { r.2 = p; r.3 = q; }
            }
            writeln!(md).unwrap();
        }
    }
    writeln!(md, "## R5-1 MAE (48봉 안 최대 역행 중앙값 bp · 작을수록 덜 밀림) — 다리 안 첫 1% 눌림 vs 같은 다리 무작위\n\n| 자산 | 구간 | 눌림 건 | 눌림 MAE | 무작위 건 | 무작위 MAE | 차이 | 90% 상한 |\n|---|---|---|---|---|---|---|---|\n{}\n", mae_rows.join("\n")).unwrap();
    let mut ps: Vec<(Option<&str>, f64)> = R1_P.iter().chain(R2_P.iter()).chain(R3_P.iter()).chain(R4_P.iter()).map(|p| (None, *p)).chain(names.iter().map(|c| (Some(*c), res[&("ETHUSDT", *c)].2))).collect();
    ps.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut holm: Vec<&str> = vec![];
    for (j, (c, p)) in ps.iter().enumerate() { if *p <= 0.05 / (ps.len() - j) as f64 { if let Some(c) = c { holm.push(c) } } else { break } }
    writeln!(md, "## 판정 (매매 칸 · 누적 Holm {}칸 + R5-1 1칸 = 32)\n\n| 칸 | ETH 학습 | p | Holm | 대조 분위 | 검증 | 시험 | BTC 학습 | 후보 ETH 학습·검증·시험 · BTC | 엄격 | 후보 |\n|---|---|---|---|---|---|---|---|---|---|---|", ps.len()).unwrap();
    for c in &names {
        let (e, b) = (&res[&("ETHUSDT", *c)], &res[&("BTCUSDT", *c)]);
        let h = holm.contains(c);
        let strict = e.0[0] > 0.0 && h && e.3 > 95.0 && e.0[1] > 0.0 && e.0[2] > 0.0 && b.0[0] > 0.0;
        let cand = e.1.iter().all(|x| *x > 0.0) && e.3 >= 50.0 && b.1[0] > 0.0;
        writeln!(md, "| {c} | {} | {:.3} | {} | {:.0} | {} | {} | {} | {} · {} · {} · {} | {} | {} |", fmt(e.0[0]), e.2, if h { "생존" } else { "—" }, e.3, fmt(e.0[1]), fmt(e.0[2]), fmt(b.0[0]),
            fmt(e.1[0]), fmt(e.1[1]), fmt(e.1[2]), fmt(b.1[0]), if strict { "✅" } else { "✗" }, if cand { "○" } else { "✗" }).unwrap();
    }
    std::fs::write(format!("{dir}/zzentry_r5.md"), &md).unwrap();
    print!("{md}");
}

// ── 지표 17종 타점 (docs/prereg/indicator_entry_timing_20261209.md) ──
/// 한 칸 표: rows = (결정 봉 c, 방향, 엄격 순 bp, 후보 순 bp) · ctl(고른 행 번호, lo, hi) = 대조 분위
fn rep(md: &mut String, s: &S, cn: &str, rows: &[(usize, f64, f64, Option<f64>)], ctl: &mut dyn FnMut(&[usize], usize, usize, &mut Rng) -> f64, rng: &mut Rng) -> ([f64; 3], [f64; 3], f64, f64) {
    let idx = |t: i64| s.t.partition_point(|x| *x < t);
    let mut r = ([f64::NAN; 3], [f64::NAN; 3], f64::NAN, f64::NAN);
    writeln!(md, "### {cn}\n\n| 구간 | 건수(/일) | 롱/숏 | 승률 | 평균 bp | 95% | p | 후보(건) | 대조 분위 | 롱만 | 숏만 | 일 손익 | MDD |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|").unwrap();
    for (pi, (pn, t0, t1)) in periods().iter().enumerate() {
        let (lo, hi) = (idx(*t0), idx(*t1));
        let days: Vec<i64> = (t0 / DAY..t1 / DAY).collect();
        let ks: Vec<usize> = (0..rows.len()).filter(|&k| rows[k].0 >= lo && rows[k].0 < hi).collect();
        if ks.is_empty() { writeln!(md, "| {pn} | 0 | | | | | | | | | | | |").unwrap(); continue }
        let net: Vec<f64> = ks.iter().map(|&k| rows[k].2).collect();
        let (m, c95, p) = boot(&ks.iter().map(|&k| (s.t[rows[k].0] / DAY, rows[k].2)).collect::<Vec<_>>(), &days, rng);
        let cand: Vec<f64> = ks.iter().filter_map(|&k| rows[k].3).collect();
        let q = ctl(&ks, lo, hi, rng);
        let nl = ks.iter().filter(|&&k| rows[k].1 > 0.0).count();
        let sm = |sd: f64| mean(&ks.iter().filter(|&&k| rows[k].1 == sd).map(|&k| rows[k].2).collect::<Vec<_>>());
        writeln!(md, "| {pn} | {} ({:.2}) | {nl}/{} | {:.0}% | {} | [{}, {}] | {p:.3} | {} ({}) | {q:.0} | {} | {} | {} | {:.0} |", ks.len(), ks.len() as f64 / days.len() as f64, ks.len() - nl,
            100.0 * net.iter().filter(|x| **x > 0.0).count() as f64 / net.len() as f64, fmt(m), fmt(c95[0]), fmt(c95[1]), fmt(mean(&cand)), cand.len(), fmt(sm(1.0)), fmt(sm(-1.0)), fmt(net.iter().sum::<f64>() / days.len() as f64), mdd(&net)).unwrap();
        r.0[pi] = m; r.1[pi] = mean(&cand);
        if pi == 0 { r.2 = p; r.3 = q; }
    }
    writeln!(md).unwrap();
    r
}
fn ind(a: &[String]) {
    use crate::chartune::{signals, C};
    let (dir, m1) = (&a[0], &a[1]);
    let mut md = String::new();
    let mut rng = Rng(0x3c6ef372fe94f82b);
    writeln!(md, "# zzentry ind 원 출력 (사전등록 docs/prereg/indicator_entry_timing_20261209.md · 8f4f29e2) · ETH 화면 값 · (가) 4시간 · (나) 3% 다리 안 첫 신호 → 다리 꺾임\n").unwrap();
    let cfg: [(&str, C); 17] = [("ORB 45분·창 72", C::Orb(45, 72)), ("ORB 60분·창 144", C::Orb(60, 144)), ("CCI 1h n20 ±100", C::Cci(60, 20, 100.0)), ("RSI2 15m 10/90 SMA200", C::Rsi(15, 2, 10.0, 200)),
        ("RSI 다이버전스 15m", C::Div(15, 5, 60, 14)), ("스윙 돌파 1h N50", C::Sw(60, 50)), ("스윙 돌파 30m N50", C::Sw(30, 50)), ("OB 15m N10", C::Ob(15, 10)), ("OB 5m N10", C::Ob(5, 10)),
        ("FVG 15m", C::Fvg(15, 0.0)), ("EMA 5 교차", C::Ema(5)), ("EMA 20 교차", C::Ema(20)), ("SMMA 21 교차", C::Smma(21)), ("SMMA 50 교차", C::Smma(50)), ("VWMA 100 교차", C::Vwma(100)),
        ("볼린저 20·2σ 되돌림", C::Bb(20, 2.0)), ("일봉 SMA 50 교차", C::Smad(50))];
    let mut res: HashMap<(&str, String), ([f64; 3], [f64; 3], f64, f64)> = HashMap::new();
    for sym in SYMS {
        let s = load(&format!("{dir}/b5_{sym}.txt"));
        let z = zigs(&s, Arm::B);
        let leg3 = leg3_of(&s, &z);
        let n = s.c.len();
        let k = crate::chartind::load_file(&format!("{m1}/m1l_{sym}.txt"), s.t[0], s.t[n - 1] + M5);
        let bs: HashMap<usize, crate::chartind::B> = [5usize, 15, 30, 60].iter().map(|&m| (m, crate::chartind::bars(&k, m))).collect();
        let sg = segs(&leg3);
        let mut seg_of = vec![usize::MAX; n];
        for (j, &(a0, b0, _)) in sg.iter().enumerate() { for x in &mut seg_of[a0..b0] { *x = j } }
        writeln!(md, "## {sym}\n").unwrap();
        for (nm, c) in cfg {
            if std::env::var("ZZ_ONLY").is_ok_and(|o| o != nm) { continue }
            let sigs = signals(c, &bs);
            // 알려진 시각 → 결정 봉(5분) = 그 시각 직전 봉 · 진입 = 다음 봉
            let ev: Vec<(usize, f64, f64)> = sigs.iter().filter_map(|&(t, d, zb, zt)| {
                let e = s.t.partition_point(|x| *x < t);
                (e >= 1 && e < n).then(|| (e - 1, d as f64, if zb.is_finite() { if d > 0 { zt } else { zb } } else { f64::NAN }))
            }).collect();
            let lim = ev.first().is_some_and(|e| e.2.is_finite());
            // (가) 단독 · 4시간
            let evs: Vec<Ev> = ev.iter().map(|&(c, sd, l)| Ev { c, side: sd, ent: if l.is_finite() { Ent::Lim(l) } else { Ent::Mkt } }).collect();
            let (t2, _) = eval(&s, &z, &evs);
            let rows: Vec<(usize, f64, f64, Option<f64>)> = t2.iter().map(|t| (t.c, t.side, t.net, t.cand)).collect();
            let r = rep(&mut md, &s, &format!("(가) {nm} — 단독 4시간{}", if lim { " · 존 지정가" } else { "" }), &rows,
                &mut |ks, lo, hi, rng| { let sel: Vec<&T2> = ks.iter().map(|&k| &t2[k]).collect(); rnd2(&s, &z, &sel, !lim, lo, hi, rng) }, &mut rng);
            res.insert((sym, format!("(가) {nm}")), r);
            // (나) 3% 다리 안 첫 신호 → 다리 꺾임
            let mut seen = vec![false; sg.len()];
            let first: Vec<(usize, f64, f64)> = ev.iter().copied().filter(|&(c, sd, _)| leg3[c] as f64 == sd && seg_of[c] != usize::MAX && !std::mem::replace(&mut seen[seg_of[c]], true)).collect();
            let t3: Vec<T3> = if lim {
                first.iter().filter_map(|&(c, sd, l)| {
                    let end = sg[seg_of[c]].1.min(n);
                    let f = (c + 1..(c + 1 + WAIT).min(end)).find(|&f| touch(&s, f, sd, l))?;
                    let x = exit_at(&s, &z, &leg3, Ex::Leg3, f, sd)?;
                    let raw = sd * (s.o[x] / l - 1.0) * 1e4;
                    Some(T3 { c, f, x, side: sd, net: raw - 7.0, cand: Some(raw - 5.0), raw })
                }).collect()
            } else { eval3(&s, &z, &leg3, &first.iter().map(|e| (e.0, e.1)).collect::<Vec<_>>(), Ex::Leg3) };
            let rows: Vec<(usize, f64, f64, Option<f64>)> = t3.iter().map(|t| (t.c, t.side, t.net, t.cand)).collect();
            let r = rep(&mut md, &s, &format!("(나) {nm} — 3% 다리 안 첫 신호{}", if lim { " · 존 지정가(대조는 시장가)" } else { "" }), &rows,
                &mut |ks, lo, hi, rng| { let sel: Vec<&T3> = ks.iter().map(|&k| &t3[k]).collect(); rnd4(&s, &z, &leg3, &sel, lo, hi, rng) }, &mut rng);
            res.insert((sym, format!("(나) {nm}")), r);
            // 보조(사후 · 12-09 대조 정정 뒤): 같은 다리의 «다리 확정 즉시 진입»(R4-1) 대비 짝 차이 = 이른 진입을 뺀 타점 몫
            let imm: Vec<T3> = eval3(&s, &z, &leg3, &t3.iter().map(|t| (sg[seg_of[t.c]].0, t.side)).collect::<Vec<_>>(), Ex::Leg3);
            let rows: Vec<(usize, f64, f64, Option<f64>)> = t3.iter().zip(&imm).map(|(t, i)| (t.c, t.side, t.net - i.net, None)).collect();
            rep(&mut md, &s, &format!("(나-짝) {nm} — 같은 다리 즉시 진입 대비 차이(보조)"), &rows, &mut |_, _, _, _| f64::NAN, &mut rng);
        }
    }
    if std::env::var("ZZ_ONLY").is_ok() { std::fs::write(format!("{dir}/zzentry_ind.md"), &md).unwrap(); print!("{md}"); return }
    let names: Vec<String> = ["(가)", "(나)"].iter().flat_map(|g| cfg.iter().map(move |(nm, _)| format!("{g} {nm}"))).collect();
    let mut ps: Vec<(usize, f64)> = names.iter().enumerate().map(|(j, c)| (j, res[&("ETHUSDT", c.clone())].2)).map(|(j, p)| (j, if p.is_finite() { p } else { 1.0 })).collect();
    ps.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut holm = vec![false; names.len()];
    for (j, (k, p)) in ps.iter().enumerate() { if *p <= 0.05 / (names.len() - j) as f64 { holm[*k] = true } else { break } }
    writeln!(md, "## 판정 (Holm {}칸)\n\n| 칸 | ETH 학습 | p | Holm | 대조 | 검증 | 시험 | BTC 학습 | 후보 ETH 학습·검증·시험 · BTC | 엄격 | 후보 |\n|---|---|---|---|---|---|---|---|---|---|---|", names.len()).unwrap();
    for (j, c) in names.iter().enumerate() {
        let (e, b) = (&res[&("ETHUSDT", c.clone())], &res[&("BTCUSDT", c.clone())]);
        let strict = e.0[0] > 0.0 && holm[j] && e.3 > 95.0 && e.0[1] > 0.0 && e.0[2] > 0.0 && b.0[0] > 0.0;
        let cand = e.1.iter().all(|x| *x > 0.0) && e.3 >= 50.0 && b.1[0] > 0.0;
        writeln!(md, "| {c} | {} | {:.3} | {} | {:.0} | {} | {} | {} | {} · {} · {} · {} | {} | {} |", fmt(e.0[0]), e.2, if holm[j] { "생존" } else { "—" }, e.3, fmt(e.0[1]), fmt(e.0[2]), fmt(b.0[0]),
            fmt(e.1[0]), fmt(e.1[1]), fmt(e.1[2]), fmt(b.1[0]), if strict { "✅" } else { "✗" }, if cand { "○" } else { "✗" }).unwrap();
    }
    std::fs::write(format!("{dir}/zzentry_ind.md"), &md).unwrap();
    print!("{md}");
}

// ── 청산 설계 (docs/prereg/exit_design_trend_leg_20261209.md) ──
#[derive(Clone, Copy)]
enum X { Flip, TpSl(f64, f64), Trail(f64), Be(f64), Half(f64), Zz(usize), Vw, Time(usize) }
fn xname(x: X) -> String {
    match x {
        X::Flip => "X0 3% 다리 꺾임".into(), X::TpSl(t, l) => format!("X1 익절 {t}% · 손절 {l}%"), X::Trail(k) => format!("X2 추적 {k}%"), X::Be(a) => format!("X3 본전 +{a}%"),
        X::Half(b) => format!("X4 절반 익절 +{b}%"), X::Zz(k) => format!("X5 {}% 지그재그 꺾임", k), X::Vw => "X6 VWMA100 반대편".into(), X::Time(n) => format!("X7 {n}봉"),
    }
}
fn xgrid() -> Vec<X> {
    let mut v = vec![X::Flip];
    for t in [1.0, 2.0, 3.0, 5.0] { for l in [0.5, 1.0, 2.0, 3.0] { v.push(X::TpSl(t, l)) } }
    for k in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0] { v.push(X::Trail(k)) }
    for a in [0.5, 1.0, 2.0] { v.push(X::Be(a)) }
    for b in [1.0, 2.0, 3.0, 5.0] { v.push(X::Half(b)) }
    v.extend([X::Zz(1), X::Zz(2), X::Vw]);
    for n in [12, 48, 144, 288] { v.push(X::Time(n)) }
    v
}
/// 한 거래: 진입 봉 f 시가 · (청산 봉, 엄격 순 bp, 후보 순 bp)
fn xtrade(s: &S, leg3: &[i8], leg1: &[i8], leg2: &[i8], vw: &[Option<f64>], x: X, f: usize, side: f64) -> Option<(usize, f64, f64)> {
    let n = s.c.len();
    if f >= n || !s.o[f].is_finite() { return None }
    let e = s.o[f];
    let r = |px: f64| side * (px / e - 1.0) * 1e4;
    let at_open = |t: usize| (t < n && s.o[t].is_finite()).then(|| (t, r(s.o[t]) - 10.0, r(s.o[t]) - 10.0));
    let lo = |t: usize, lv: f64| if side > 0.0 { s.l[t] <= lv } else { s.h[t] >= lv };
    let hi = |t: usize, lv: f64| if side > 0.0 { s.h[t] >= lv } else { s.l[t] <= lv };
    let worse = |t: usize, lv: f64| if side > 0.0 { s.o[t].min(lv) } else { s.o[t].max(lv) };
    let better = |t: usize, lv: f64| if side > 0.0 { s.o[t].max(lv) } else { s.o[t].min(lv) };
    let (mut peak, mut armed, mut half): (f64, bool, Option<f64>) = (e, false, None);
    for t in f..(f + CAP7).min(n) {
        if !s.c[t].is_finite() { continue }
        let flip = |leg: &[i8]| leg[t] as f64 == -side;
        match x {
            X::TpSl(tp, sl) => {
                let (sp, tpp) = (e * (1.0 - side * sl / 100.0), e * (1.0 + side * tp / 100.0));
                if lo(t, sp) { let v = r(worse(t, sp)); return Some((t, v - 10.0, v - 10.0)) }
                if hi(t, tpp) { let v = r(better(t, tpp)); return Some((t, v - 7.0, v - 5.0)) }
            }
            X::Trail(k) => {
                let sp = peak * (1.0 - side * k / 100.0);
                if lo(t, sp) { let v = r(worse(t, sp)); return Some((t, v - 10.0, v - 10.0)) }
                peak = if side > 0.0 { peak.max(s.h[t]) } else { peak.min(s.l[t]) };
            }
            X::Be(a) => {
                if armed && lo(t, e) { let v = r(worse(t, e)); return Some((t, v - 10.0, v - 10.0)) }
                if hi(t, e * (1.0 + side * a / 100.0)) { armed = true }
                if flip(leg3) { return at_open(t + 1) }
            }
            X::Half(b) => {
                let tpp = e * (1.0 + side * b / 100.0);
                if half.is_none() && hi(t, tpp) { half = Some(r(better(t, tpp))) }
                if flip(leg3) {
                    let (t1, ..) = at_open(t + 1)?;
                    let rest = r(s.o[t1]);
                    return Some(match half { Some(h) => (t1, 0.5 * h + 0.5 * rest - 5.0 - 1.0 - 2.5, 0.5 * h + 0.5 * rest - 5.0 - 2.5), None => (t1, rest - 10.0, rest - 10.0) });
                }
            }
            X::Flip => if flip(leg3) { return at_open(t + 1) },
            X::Zz(k) => if flip(if k == 1 { leg1 } else { leg2 }) { return at_open(t + 1) },
            X::Vw => if vw[t].is_some_and(|v| side * (s.c[t] - v) < 0.0) { return at_open(t + 1) },
            X::Time(nb) => if t == f + nb { return at_open(t) },
        }
    }
    let (t1, ..) = at_open(f + CAP7)?;
    let rest = r(s.o[t1]);
    Some(match (x, half) { (X::Half(_), Some(h)) => (t1, 0.5 * h + 0.5 * rest - 8.5, 0.5 * h + 0.5 * rest - 7.5), _ => (t1, rest - 10.0, rest - 10.0) })
}
/// 거래 (진입 봉 f, 청산 봉 x, 엄격, 후보)
type XT = (usize, usize, f64, f64);
fn calmar(v: &[&XT]) -> f64 {
    let mut w: Vec<&&XT> = v.iter().collect();
    w.sort_by_key(|t| t.1);
    let net: Vec<f64> = w.iter().map(|t| t.2).collect();
    net.iter().sum::<f64>() / mdd(&net).abs().max(1.0)
}
fn ninv(p: f64) -> f64 { let (mut a, mut b) = (-10.0, 10.0); for _ in 0..100 { let m = (a + b) / 2.0; if crate::chartind::phi(m) < p { a = m } else { b = m } } (a + b) / 2.0 }
struct XA { s: S, leg3: Vec<i8>, leg1: Vec<i8>, leg2: Vec<i8>, vw: Vec<Option<f64>> }
fn xasset(path: &str) -> XA {
    let s = load(path);
    let z = zigs(&s, Arm::B);
    let leg3 = leg3_of(&s, &z);
    let raw = opt(&s.c);
    let leg2 = legs(&zz(&raw, &smooth(&raw, &vec![1.0; s.c.len()], N_AVG), N_AVG, |i, x| z.ap[i].max(0.02) * x), s.c.len());
    XA { leg3, leg1: z.leg_price.clone(), leg2, vw: z.vw.clone(), s }
}
fn xtrades(a: &XA, x: X, entries: &[(usize, f64)], t0: i64, t1: i64) -> Vec<XT> {
    entries.iter().filter(|(f, _)| a.s.t[*f] >= t0 && a.s.t[*f] < t1).filter_map(|&(f, sd)| xtrade(&a.s, &a.leg3, &a.leg1, &a.leg2, &a.vw, x, f, sd).map(|(xb, v, c)| (f, xb, v, c))).collect()
}
fn leg_entries(a: &XA) -> Vec<(usize, f64)> { segs(&a.leg3).iter().map(|&(s0, _, sd)| (s0 + 1, sd)).collect() }
fn rand_entries(a: &XA, rng: &mut Rng) -> Vec<(usize, f64)> { segs(&a.leg3).iter().filter(|(s0, b, _)| b > s0).map(|&(s0, b, sd)| (s0 + 1 + rng.next(b.min(a.s.c.len() - 1) - s0), sd)).collect() }
fn exit_design(a: &[String]) {
    let dir = &a[0];
    let hold_dir = a.get(1);
    let mut md = String::new();
    let mut rng = Rng(0xbb67ae8584caa73b);
    let (d0, d1) = (day0(2024, 1, 15), day0(2026, 12, 7));
    writeln!(md, "# zzentry exit 원 출력 (사전등록 docs/prereg/exit_design_trend_leg_20261209.md · d80ac4a7) · 진입 = 3% 다리 확정 다음 시가 · 개발 2024-01-15~2026-12-06\n").unwrap();
    let eth = xasset(&format!("{dir}/b5_ETHUSDT.txt"));
    let btc = xasset(&format!("{dir}/b5_BTCUSDT.txt"));
    let grid = xgrid();
    let (ee, be) = (leg_entries(&eth), leg_entries(&btc));
    let er = rand_entries(&eth, &mut rng);
    let all: Vec<Vec<XT>> = grid.iter().map(|&x| xtrades(&eth, x, &ee, d0, d1)).collect();
    writeln!(md, "## 청산 규칙 비교 (개발 · 거래당 순 bp · 엄격)\n\n| 규칙 | ETH 건 | 평균 | 총합 | MDD | Calmar | 승률 | 보유 h | 2024 · 2025 · 2026 | 후보 평균 | BTC 평균 | BTC Calmar | 같은 다리 무작위 진입 ETH 평균 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|").unwrap();
    let mut cal = vec![];
    for (j, &x) in grid.iter().enumerate() {
        let v: Vec<&XT> = all[j].iter().collect();
        let net: Vec<f64> = v.iter().map(|t| t.2).collect();
        let yr = |y: i64| fmt(mean(&v.iter().filter(|t| eth.s.t[t.0] >= day0(y, 1, 1) && eth.s.t[t.0] < day0(y + 1, 1, 1)).map(|t| t.2).collect::<Vec<_>>()));
        let bt = xtrades(&btc, x, &be, d0, d1);
        let bv: Vec<&XT> = bt.iter().collect();
        let rt: Vec<f64> = xtrades(&eth, x, &er, d0, d1).iter().map(|t| t.2).collect();
        let c = calmar(&v);
        cal.push(c);
        let mut w = v.clone(); w.sort_by_key(|t| t.1);
        writeln!(md, "| {} | {} | {} | {:.0} | {:.0} | {c:.2} | {:.0}% | {:.1} | {} · {} · {} | {} | {} | {:.2} | {} |", xname(x), v.len(), fmt(mean(&net)), net.iter().sum::<f64>(), mdd(&w.iter().map(|t| t.2).collect::<Vec<_>>()),
            100.0 * net.iter().filter(|x| **x > 0.0).count() as f64 / net.len() as f64, mean(&v.iter().map(|t| (t.1 - t.0) as f64 / 12.0).collect::<Vec<_>>()), yr(2024), yr(2025), yr(2026),
            fmt(mean(&v.iter().map(|t| t.3).collect::<Vec<_>>())), fmt(mean(&bt.iter().map(|t| t.2).collect::<Vec<_>>())), calmar(&bv), fmt(mean(&rt))).unwrap();
    }
    // CPCV
    let ng = 6;
    let edges: Vec<i64> = (0..=ng).map(|g| d0 + (d1 - d0) * g as i64 / ng as i64).collect();
    let emb = 7 * DAY;
    let mut below = 0; let mut nsp = 0;
    let mut rows = vec![];
    for g1 in 0..ng { for g2 in g1 + 1..ng {
        let tr = |t: i64| (t >= edges[g1] && t < edges[g1 + 1]) || (t >= edges[g2] && t < edges[g2 + 1]);
        let near = |a0: i64, a1: i64| [g1, g2].iter().any(|&g| a1 >= edges[g] - emb && a0 < edges[g + 1] + emb);
        let ts = |tx: &XT| (eth.s.t[tx.0], eth.s.t[tx.1.min(eth.s.t.len() - 1)]);
        let trc: Vec<f64> = all.iter().map(|v| calmar(&v.iter().filter(|t| { let (a0, a1) = ts(t); !tr(a0) && !near(a0, a1) }).collect::<Vec<_>>())).collect();
        let tec: Vec<f64> = all.iter().map(|v| calmar(&v.iter().filter(|t| tr(ts(t).0)).collect::<Vec<_>>())).collect();
        let best = (0..grid.len()).max_by(|&i, &j| trc[i].total_cmp(&trc[j])).unwrap();
        let rank = 1 + tec.iter().filter(|c| **c > tec[best]).count();
        nsp += 1; if rank > grid.len() / 2 { below += 1 }
        rows.push(format!("| {}+{} | {} | {:.2} | {:.2} | {rank}/{} |", g1 + 1, g2 + 1, xname(grid[best]), trc[best], tec[best], grid.len()));
    } }
    let pbo = below as f64 / nsp as f64;
    let sel = (0..grid.len()).max_by(|&i, &j| cal[i].total_cmp(&cal[j])).unwrap();
    // DSR
    let sr: Vec<f64> = all.iter().map(|v| { let x: Vec<f64> = v.iter().map(|t| t.2).collect(); let m = mean(&x); m / (x.iter().map(|y| (y - m).powi(2)).sum::<f64>() / x.len() as f64).sqrt() }).collect();
    let srm = mean(&sr);
    let vsr = sr.iter().map(|x| (x - srm).powi(2)).sum::<f64>() / (sr.len() - 1) as f64;
    let nt = grid.len() as f64;
    let g = 0.5772156649;
    let sr0 = vsr.sqrt() * ((1.0 - g) * ninv(1.0 - 1.0 / nt) + g * ninv(1.0 - 1.0 / (nt * std::f64::consts::E)));
    let xs: Vec<f64> = all[sel].iter().map(|t| t.2).collect();
    let (m, tt) = (mean(&xs), xs.len() as f64);
    let sd = (xs.iter().map(|y| (y - m).powi(2)).sum::<f64>() / tt).sqrt();
    let sk = xs.iter().map(|y| ((y - m) / sd).powi(3)).sum::<f64>() / tt;
    let ku = xs.iter().map(|y| ((y - m) / sd).powi(4)).sum::<f64>() / tt;
    let dsr = crate::chartind::phi((sr[sel] - sr0) * (tt - 1.0).sqrt() / (1.0 - sk * sr[sel] + (ku - 1.0) / 4.0 * sr[sel].powi(2)).sqrt());
    let btc_m = mean(&xtrades(&btc, grid[sel], &be, d0, d1).iter().map(|t| t.2).collect::<Vec<_>>());
    let pass = pbo < 0.2 && dsr > 0.95 && cal[sel] > cal[0] && btc_m > 0.0;
    writeln!(md, "\n## CPCV (ETH · 6묶음 · 시험 2묶음 · 정화+금지 7일)\n\n| 시험 묶음 | 학습 1등 | 학습 Calmar | 시험 Calmar | 시험 순위 |\n|---|---|---|---|---|\n{}\n", rows.join("\n")).unwrap();
    writeln!(md, "## 판정\n- 선택(개발 Calmar 1등) = **{}** · Calmar {:.2} (X0 {:.2}) · 거래당 SR {:.3} · SR0(38 시행) {:.3} · 왜도 {sk:.2} · 첨도 {ku:.2} · 거래 {tt}\n- PBO = {below}/{nsp} = {pbo:.2} (< 0.2) · DSR = {dsr:.3} (> 0.95) · BTC 개발 평균 {} (> 0)\n- **개발 {}**\n", xname(grid[sel]), cal[sel], cal[0], sr[sel], sr0, fmt(btc_m), if pass { "통과 → 보류 구간 1회" } else { "불통과 → 보류 구간 안 엶" }).unwrap();
    if pass { if let Some(h) = hold_dir {
        let (h0, h1) = (day0(2022, 1, 15), day0(2024, 1, 1));
        let days: Vec<i64> = (h0 / DAY..h1 / DAY).collect();
        writeln!(md, "## 보류 2022-01-15~2023-12 (1회)\n\n| 자산 | 건 | 선택 평균 | 95% | 후보 평균 | X0 평균 | 선택−X0 | 95% |\n|---|---|---|---|---|---|---|---|").unwrap();
        for sym in SYMS {
            let ha = xasset(&format!("{h}/b5_{sym}.txt"));
            let en = leg_entries(&ha);
            let a1 = xtrades(&ha, grid[sel], &en, h0, h1);
            let a0: HashMap<usize, f64> = xtrades(&ha, X::Flip, &en, h0, h1).iter().map(|t| (t.0, t.2)).collect();
            let (m1, c1, _) = boot(&a1.iter().map(|t| (ha.s.t[t.0] / DAY, t.2)).collect::<Vec<_>>(), &days, &mut rng);
            let dv: Vec<(i64, f64)> = a1.iter().filter_map(|t| a0.get(&t.0).map(|b| (ha.s.t[t.0] / DAY, t.2 - b))).collect();
            let (md2, c2, _) = boot(&dv, &days, &mut rng);
            writeln!(md, "| {sym} | {} | {} | [{}, {}] | {} | {} | {} | [{}, {}] |", a1.len(), fmt(m1), fmt(c1[0]), fmt(c1[1]), fmt(mean(&a1.iter().map(|t| t.3).collect::<Vec<_>>())),
                fmt(mean(&a0.values().copied().collect::<Vec<_>>())), fmt(md2), fmt(c2[0]), fmt(c2[1])).unwrap();
        }
    } }
    std::fs::write(format!("{dir}/zzentry_exit.md"), &md).unwrap();
    print!("{md}");
}

// ── 다리 단위 존 지정가 (docs/prereg/zone_limit_leg_unit_20261209.md · 27011fb0) ──
const DL: usize = 48;
/// 다리 [a, b) 방향 sd · 신호 (결정 봉 c, 지정가 l) · f1 = 4시간 뒤 시장가 대체 → (엄격, 후보, 0 없음·1 체결·2 대체)
fn zl_leg(s: &S, z: &Z, leg3: &[i8], a: usize, b: usize, sd: f64, sig: Option<(usize, f64)>, f1: bool) -> (f64, f64, u8) {
    let n = s.c.len();
    let end = if f1 { (a + DL).min(b) } else { b }.min(n);
    if let Some((c, l)) = sig.filter(|&(c, _)| c < end) {
        let f = (c + 1..(c + 1 + WAIT).min(end)).find(|&f| touch(s, f, sd, l));
        if let Some(x) = f.and_then(|f| exit_at(s, z, leg3, Ex::Leg3, f, sd)) { let raw = sd * (s.o[x] / l - 1.0) * 1e4; return (raw - 7.0, raw - 5.0, 1) }
    }
    let g = a + DL;
    if f1 && g < b.min(n) && s.o[g].is_finite() {
        if let Some(x) = exit_at(s, z, leg3, Ex::Leg3, g, sd) { let raw = sd * (s.o[x] / s.o[g] - 1.0) * 1e4; return (raw - 10.0, raw - 10.0, 2) }
    }
    (0.0, 0.0, 0)
}
fn zl(a: &[String]) {
    use crate::chartune::{signals, C};
    let (dir, m1) = (&a[0], &a[1]);
    let mut md = String::new();
    let mut rng = Rng(0x510e527fade682d1);
    writeln!(md, "# zzentry zl 원 출력 (사전등록 docs/prereg/zone_limit_leg_unit_20261209.md · 27011fb0) · 3% 다리 단위 · D = 전략 − 즉시 진입(다리당 bp, 매매 없음 = 0)\n").unwrap();
    let cfg: [(&str, C); 3] = [("OB 5m N10", C::Ob(5, 10)), ("FVG 15m", C::Fvg(15, 0.0)), ("OB 15m N10", C::Ob(15, 10))];
    let mut names = vec![];
    for (nm, _) in cfg { for f1 in [false, true] { names.push(format!("{nm} · {}", if f1 { "F1 4시간 뒤 시장가" } else { "F0 포기" })) } }
    // (ETH|BTC, 칸) → (D[3], 후보 D[3], p 학습, 대조 학습, 전략 거래당[3], 전략 후보 거래당[3])
    let mut res: HashMap<(&str, String), [[f64; 3]; 6]> = HashMap::new();
    for sym in SYMS {
        let s = load(&format!("{dir}/b5_{sym}.txt"));
        let z = zigs(&s, Arm::B);
        let leg3 = leg3_of(&s, &z);
        let n = s.c.len();
        let k = crate::chartind::load_file(&format!("{m1}/m1l_{sym}.txt"), s.t[0], s.t[n - 1] + M5);
        let bs: HashMap<usize, crate::chartind::B> = [5usize, 15].iter().map(|&m| (m, crate::chartind::bars(&k, m))).collect();
        let sg = segs(&leg3);
        let mut seg_of = vec![usize::MAX; n];
        for (j, &(a0, b0, _)) in sg.iter().enumerate() { for x in &mut seg_of[a0..b0] { *x = j } }
        let imm: Vec<(f64, f64)> = sg.iter().map(|&(a0, _, sd)| eval3(&s, &z, &leg3, &[(a0, sd)], Ex::Leg3).first().map_or((0.0, 0.0), |t| (t.net, t.cand.unwrap_or(0.0)))).collect();
        let idx = |t: i64| s.t.partition_point(|x| *x < t);
        writeln!(md, "## {sym} · 3% 다리 {}\n", sg.len()).unwrap();
        for (ci, (_, c)) in cfg.iter().enumerate() {
            // 다리마다 첫 같은 방향 존 신호 (결정 봉, 지정가)
            let mut first: Vec<Option<(usize, f64)>> = vec![None; sg.len()];
            for (t, d, zb, zt) in signals(*c, &bs) {
                let e = s.t.partition_point(|x| *x < t);
                if e < 1 || e >= n { continue }
                let cc = e - 1;
                let j = seg_of[cc];
                if j == usize::MAX || sg[j].2 != d as f64 || first[j].is_some() { continue }
                first[j] = Some((cc, if d > 0 { zt } else { zb }));
            }
            for f1 in [false, true] {
                let cn = names[ci * 2 + f1 as usize].clone();
                if std::env::var("ZZ_ONLY").is_ok_and(|o| o != cn) { continue }
                let win = |j: usize| { let (a0, b0, _) = sg[j]; if f1 { (a0 + DL).min(b0) } else { b0 }.min(n) };
                writeln!(md, "### {cn}\n\n| 구간 | 다리 | 신호 다리 | 체결 | 대체 | D 평균 | 95% | p | 후보 D | 대조 분위 | 전략 거래당 | 후보 거래당 | 즉시 다리당 | 체결 다리 D | 안 탄 다리 D | 롱만 D | 숏만 D | 전략 일 손익 | 전략 MDD | 즉시 MDD |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|").unwrap();
                let r = res.entry((sym, cn.clone())).or_insert([[f64::NAN; 3]; 6]);
                for (pi, (pn, t0, t1)) in periods().iter().enumerate() {
                    let (lo, hi) = (idx(*t0), idx(*t1));
                    let days: Vec<i64> = (t0 / DAY..t1 / DAY).collect();
                    let js: Vec<usize> = (0..sg.len()).filter(|&j| sg[j].0 >= lo && sg[j].0 < hi).collect();
                    if js.is_empty() { continue }
                    let sigj = |j: usize| first[j].filter(|&(c, _)| c < win(j));
                    let st: Vec<(f64, f64, u8)> = js.iter().map(|&j| zl_leg(&s, &z, &leg3, sg[j].0, sg[j].1, sg[j].2, sigj(j), f1)).collect();
                    let d: Vec<f64> = js.iter().zip(&st).map(|(&j, x)| x.0 - imm[j].0).collect();
                    let dc: Vec<f64> = js.iter().zip(&st).map(|(&j, x)| x.1 - imm[j].1).collect();
                    let (m, c95, p) = boot(&js.iter().zip(&d).map(|(&j, v)| (s.t[sg[j].0] / DAY, *v)).collect::<Vec<_>>(), &days, &mut rng);
                    // 대조: 신호 다리마다 같은 창 안 무작위 봉 · 깊이 = 실제 깊이 분포
                    let dep: Vec<f64> = js.iter().filter_map(|&j| sigj(j).map(|(c, l)| sg[j].2 * (s.c[c] - l) / s.c[c])).filter(|x| x.is_finite()).collect();
                    let real = mean(&st.iter().map(|x| x.0).collect::<Vec<_>>());
                    let mut below = 0;
                    if !dep.is_empty() {
                        for _ in 0..NR {
                            let v: Vec<f64> = js.iter().zip(&st).map(|(&j, x)| match sigj(j) {
                                None => x.0,
                                Some(_) => { let (a0, b0, sd) = sg[j]; let rr = a0 + rng.next(win(j) - a0); let l = s.c[rr] * (1.0 - sd * dep[rng.next(dep.len())]); zl_leg(&s, &z, &leg3, a0, b0, sd, Some((rr, l)), f1).0 }
                            }).collect();
                            if mean(&v) < real { below += 1 }
                        }
                    }
                    let q = if dep.is_empty() { f64::NAN } else { 100.0 * below as f64 / NR as f64 };
                    let trd: Vec<&(f64, f64, u8)> = st.iter().filter(|x| x.2 > 0).collect();
                    let nsig = js.iter().filter(|&&j| sigj(j).is_some()).count();
                    let nf = st.iter().filter(|x| x.2 == 1).count();
                    let pick = |f: &dyn Fn(usize) -> bool| mean(&(0..js.len()).filter(|&i| f(i)).map(|i| d[i]).collect::<Vec<_>>());
                    let ord = |v: Vec<(usize, f64)>| { let mut v = v; v.sort_by_key(|x| x.0); v.into_iter().map(|x| x.1).collect::<Vec<_>>() };
                    let snet = ord(js.iter().zip(&st).filter(|(_, x)| x.2 > 0).map(|(&j, x)| (sg[j].0, x.0)).collect());
                    let inet = ord(js.iter().map(|&j| (sg[j].0, imm[j].0)).collect());
                    let (sn, sc) = (mean(&trd.iter().map(|x| x.0).collect::<Vec<_>>()), mean(&trd.iter().map(|x| x.1).collect::<Vec<_>>()));
                    writeln!(md, "| {pn} | {} | {nsig} | {nf} | {} | {} | [{}, {}] | {p:.3} | {} | {q:.0} | {} | {} | {} | {} | {} | {} | {} | {} | {:.0} | {:.0} |", js.len(), st.iter().filter(|x| x.2 == 2).count(),
                        fmt(m), fmt(c95[0]), fmt(c95[1]), fmt(mean(&dc)), fmt(sn), fmt(sc), fmt(mean(&js.iter().map(|&j| imm[j].0).collect::<Vec<_>>())),
                        fmt(pick(&|i| st[i].2 == 1)), fmt(pick(&|i| st[i].2 == 0)), fmt(pick(&|i| sg[js[i]].2 > 0.0)), fmt(pick(&|i| sg[js[i]].2 < 0.0)),
                        fmt(snet.iter().sum::<f64>() / days.len() as f64), mdd(&snet), mdd(&inet)).unwrap();
                    r[0][pi] = m; r[1][pi] = mean(&dc); r[4][pi] = sn; r[5][pi] = sc;
                    if pi == 0 { r[2][0] = p; r[3][0] = q; }
                }
                writeln!(md).unwrap();
            }
        }
    }
    let out = format!("{dir}/zzentry_zl.md");
    if std::env::var("ZZ_ONLY").is_ok() || std::env::var("ZZ_HOLDOUT").is_ok() { std::fs::write(&out, &md).unwrap(); print!("{md}"); return }
    let mut ps: Vec<(usize, f64)> = names.iter().enumerate().map(|(j, c)| (j, res[&("ETHUSDT", c.clone())][2][0])).map(|(j, p)| (j, if p.is_finite() { p } else { 1.0 })).collect();
    ps.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut holm = vec![false; names.len()];
    for (j, (k, p)) in ps.iter().enumerate() { if *p <= 0.05 / (names.len() - j) as f64 { holm[*k] = true } else { break } }
    writeln!(md, "## 판정 (Holm {}칸)\n\n| 칸 | ETH D 학습 · 검증 · 시험 | p | Holm | 대조 | BTC D 학습 | 전략 거래당 ETH | 후보 D ETH · BTC 학습 | 후보 거래당 ETH | 엄격 | 후보 |\n|---|---|---|---|---|---|---|---|---|---|---|", names.len()).unwrap();
    for (j, c) in names.iter().enumerate() {
        let (e, b) = (&res[&("ETHUSDT", c.clone())], &res[&("BTCUSDT", c.clone())]);
        let pos = |v: &[f64; 3]| v.iter().all(|x| *x > 0.0);
        let strict = holm[j] && e[0][0] > 0.0 && e[3][0] > 95.0 && pos(&e[0]) && b[0][0] > 0.0 && pos(&e[4]);
        let cand = pos(&e[1]) && pos(&e[5]) && e[3][0] >= 50.0 && b[1][0] > 0.0;
        writeln!(md, "| {c} | {} · {} · {} | {:.3} | {} | {:.0} | {} | {} · {} · {} | {} · {} · {} · {} | {} · {} · {} | {} | {} |", fmt(e[0][0]), fmt(e[0][1]), fmt(e[0][2]), e[2][0], if holm[j] { "생존" } else { "—" }, e[3][0], fmt(b[0][0]),
            fmt(e[4][0]), fmt(e[4][1]), fmt(e[4][2]), fmt(e[1][0]), fmt(e[1][1]), fmt(e[1][2]), fmt(b[1][0]), fmt(e[5][0]), fmt(e[5][1]), fmt(e[5][2]), if strict { "✅" } else { "✗" }, if cand { "○" } else { "✗" }).unwrap();
    }
    std::fs::write(&out, &md).unwrap();
    print!("{md}");
}

// ── 지그재그 − VWMA100 차이 기울기 (docs/prereg/zz_vwma_gap_slope_20261209.md · 140ad733) ──
/// 화면 과거 모양: 확정 꼭지 (i, y) 사이 반 코사인 · 첫 꼭지 앞·마지막 꼭지 뒤 = NaN (미래 포함 -- 판정 안 함)
fn post_line(p: &[Pv], n: usize) -> Vec<f64> {
    let mut v = vec![f64::NAN; n];
    for w in p.windows(2) {
        let (a, b) = (w[0], w[1]);
        for t in a.i..=b.i.min(n - 1) { let u = if b.i > a.i { (t - a.i) as f64 / (b.i - a.i) as f64 } else { 1.0 }; v[t] = a.y + (b.y - a.y) * (1.0 - (std::f64::consts::PI * u).cos()) / 2.0 }
    }
    v
}
/// 하루 스피어만 IC · ctl 이 있으면 그 순위를 뺀 잔차 상관(부분 IC)
fn day_ic(x: &[f64], y: &[f64], ctl: Option<&[f64]>) -> f64 {
    use crate::optfree::{pearson, ranks};
    let (rx, ry) = (ranks(x), ranks(y));
    let Some(m) = ctl else { return pearson(&rx, &ry) };
    let rm = ranks(m);
    let res = |r: &[f64]| { let (mm, mr) = (mean(&rm), mean(r)); let (sxy, sxx) = rm.iter().zip(r).fold((0.0, 0.0), |a, (p, q)| (a.0 + (p - mm) * (q - mr), a.1 + (p - mm) * (p - mm))); let b = if sxx > 0.0 { sxy / sxx } else { 0.0 }; r.iter().zip(&rm).map(|(q, p)| q - mr - b * (p - mm)).collect::<Vec<_>>() };
    pearson(&res(&rx), &res(&ry))
}
/// 보조(사후): 구간 전체 순위 상관(날 안 겹침 치우침 없음) · 날 묶음 합을 재표집 → (IC, 10%, 90%, 부분 IC, 10%, 90%) · 행 = (날, x, y, 통제 m)
fn pooled_ic(rows: &[(i64, f64, f64, f64)], rng: &mut Rng) -> (f64, f64, f64, f64, f64, f64) {
    let (e, ep, mut st) = ic_boot(rows, rng);
    let q = |v: &mut Vec<f64>, p: f64| { v.sort_by(f64::total_cmp); v[((v.len() as f64 - 1.0) * p).round() as usize] };
    let (mut a, mut b): (Vec<f64>, Vec<f64>) = st.drain(..).unzip();
    (e, q(&mut a, 0.10), q(&mut a, 0.90), ep, q(&mut b, 0.10), q(&mut b, 0.90))
}
/// 전체 순위 IC(x,y) · 부분 IC(x,y | m) 과 날 블록 재표집 2000개 -- 행은 날 순서로 정렬돼 있어야 함
fn ic_boot(rows: &[(i64, f64, f64, f64)], rng: &mut Rng) -> (f64, f64, Vec<(f64, f64)>) {
    use crate::optfree::ranks;
    let (rx, ry, rm) = (ranks(&rows.iter().map(|r| r.1).collect::<Vec<_>>()), ranks(&rows.iter().map(|r| r.2).collect::<Vec<_>>()), ranks(&rows.iter().map(|r| r.3).collect::<Vec<_>>()));
    let mut by: Vec<[f64; 10]> = vec![];
    let mut last = i64::MIN;
    for (k, r) in rows.iter().enumerate() {
        if r.0 != last { by.push([0.0; 10]); last = r.0 }
        let a = by.last_mut().unwrap();
        let (x, y, m) = (rx[k], ry[k], rm[k]);
        for (j, v) in [1.0, x, y, m, x * x, y * y, m * m, x * y, x * m, y * m].iter().enumerate() { a[j] += v }
    }
    let cor = |s: &[f64; 10]| {
        let n = s[0];
        let c = |a: usize, b: usize, aa: usize, bb: usize| (s[ab(a, b)] - s[a] * s[b] / n) / ((s[aa] - s[a] * s[a] / n) * (s[bb] - s[b] * s[b] / n)).sqrt();
        fn ab(a: usize, b: usize) -> usize { match (a, b) { (1, 2) => 7, (1, 3) => 8, _ => 9 } }
        let (xy, xm, ym) = (c(1, 2, 4, 5), c(1, 3, 4, 6), c(2, 3, 5, 6));
        (xy, (xy - xm * ym) / ((1.0 - xm * xm) * (1.0 - ym * ym)).sqrt())
    };
    let tot = by.iter().fold([0.0; 10], |mut a, b| { for j in 0..10 { a[j] += b[j] } a });
    let (e, ep) = cor(&tot);
    let st: Vec<(f64, f64)> = (0..NB).map(|_| { let mut a = [0.0; 10]; for _ in 0..by.len() { let b = by[rng.next(by.len())]; for j in 0..10 { a[j] += b[j] } } cor(&a) }).collect();
    (e, ep, st)
}
/// 날 평균 IC · 재표집 → (평균, 10% 하한, 90% 상한, p(≤0), p(≥0))
fn boot_ic(d: &[f64], rng: &mut Rng) -> (f64, f64, f64, f64, f64) {
    let m = mean(d);
    let mut st: Vec<f64> = (0..NB).map(|_| (0..d.len()).map(|_| d[rng.next(d.len())]).sum::<f64>() / d.len() as f64).collect();
    st.sort_by(f64::total_cmp);
    let q = |p: f64| st[((st.len() as f64 - 1.0) * p).round() as usize];
    let f = |c: &dyn Fn(f64) -> bool| st.iter().filter(|x| c(**x)).count() as f64 / NB as f64;
    (m, q(0.10), q(0.90), f(&|x| x <= 0.0), f(&|x| x >= 0.0))
}
fn gap(a: &[String]) {
    let dir = &a[0];
    let mut md = String::new();
    let mut rng = Rng(0x1f83d9abfb41bd6b);
    writeln!(md, "# zzentry gap 원 출력 (사전등록 docs/prereg/zz_vwma_gap_slope_20261209.md · 140ad733) · G = (Z − VWMA100)/VWMA100 bp · 지표 = G(t) − G(t−k) · 앞 = 종가 t → t+h\n").unwrap();
    const VAR: [&str; 3] = ["사후 선(미래 포함 · 판정 안 함)", "실시간 끝값 = 종가", "7봉 평균선"];
    let (ks, hs) = ([3usize, 12], [3usize, 12, 48]);
    // (sym, 갈래, k, h) → [구간] (IC, 하한, 상한, p+, p−, 부분 IC, 부분 하한, 부분 상한)
    let mut res: HashMap<(&str, usize, usize, usize), Vec<[f64; 8]>> = HashMap::new();
    let mut pic: Option<(S, Vec<Pv>, Vec<Option<f64>>, [Vec<f64>; 3], Vec<[f64; 10]>)> = None;
    for sym in SYMS {
        let mut s = load(&format!("{dir}/b5_{sym}.txt"));
        let n = s.c.len();
        // 보조(사후 · 판정 아님): ZZ_NULL = 5분 수익률·거래량 짝을 섞은 무작위 걸음 → 통계 자체의 치우침 크기
        if let Ok(seed) = std::env::var("ZZ_NULL") {
            let mut r = Rng(seed.parse().unwrap());
            let ix: Vec<usize> = (1..n).filter(|&t| s.c[t].is_finite() && s.c[t - 1].is_finite()).collect();
            let mut pr: Vec<(f64, f64)> = ix.iter().map(|&t| ((s.c[t] / s.c[t - 1]).ln(), s.v[t])).collect();
            for i in (1..pr.len()).rev() { pr.swap(i, r.next(i + 1)) }
            for (&t, (lr, v)) in ix.iter().zip(pr) { s.c[t] = s.c[t - 1] * lr.exp(); s.v[t] = v; }
            for t in 0..n { if s.c[t].is_finite() { s.o[t] = s.c[t]; s.h[t] = s.c[t]; s.l[t] = s.c[t]; } }
        }
        let raw = opt(&s.c);
        let sm = smooth(&raw, &vec![1.0; n], N_AVG);
        let pv = zz(&raw, &sm, N_AVG, |_, x| PCT * x);
        let vw = vwma(&s.c, &s.v, VW);
        let zl = [post_line(&pv, n), s.c.clone(), sm.iter().map(|x| x.unwrap_or(f64::NAN)).collect::<Vec<_>>()];
        let g: Vec<Vec<f64>> = zl.iter().map(|z| (0..n).map(|t| vw[t].map_or(f64::NAN, |w| (z[t] - w) / w * 1e4)).collect()).collect();
        let idx = |t: i64| s.t.partition_point(|x| *x < t);
        writeln!(md, "## {sym} · 꼭지 {}\n\n| 갈래 | k | h | 구간 | 날 | IC | 90% | 부분 IC(모멘텀 뺌) | 90% | 모멘텀 IC | 적중 | 상위10% − 하위10% bp | 전체 IC(보조) | 90% | 전체 부분 IC | 90% |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|", pv.len()).unwrap();
        let mut deciles = vec![];
        for (vi, gv) in g.iter().enumerate() {
            for &k in &ks {
                for &h in &hs {
                    let mut per = vec![];
                    for (pi, (pn, t0, t1)) in periods().iter().enumerate() {
                        let sk = std::env::var("ZZ_SKIP").map_or(0, |v| v.parse::<usize>().unwrap()); // 보조(사후): 앞 수익을 sk 봉 뒤부터 -- 종가 잡음(되튐) 몫 빼기
                        let (lo, hi) = (idx(*t0).max(k), idx(*t1).min(n.saturating_sub(h + sk)));
                        let mut byd: Vec<(i64, f64, f64, f64)> = (lo..hi).filter_map(|t| {
                            let (x, y, m) = (gv[t] - gv[t - k], (s.c[t + sk + h] / s.c[t + sk] - 1.0) * 1e4, (s.c[t] / s.c[t - k] - 1.0) * 1e4);
                            (x.is_finite() && y.is_finite() && m.is_finite()).then_some((s.t[t] / DAY, x, y, m))
                        }).collect();
                        byd.sort_by_key(|r| r.0);
                        let (mut ic, mut pic_, mut mic) = (vec![], vec![], vec![]);
                        for ch in byd.chunk_by(|a, b| a.0 == b.0).filter(|c| c.len() >= 30) {
                            let (x, y, m): (Vec<f64>, Vec<f64>, Vec<f64>) = (ch.iter().map(|r| r.1).collect(), ch.iter().map(|r| r.2).collect(), ch.iter().map(|r| r.3).collect());
                            ic.push(day_ic(&x, &y, None)); pic_.push(day_ic(&x, &y, Some(&m))); mic.push(day_ic(&m, &y, None));
                        }
                        let (ic, pic_, mic): (Vec<f64>, Vec<f64>, Vec<f64>) = (ic.into_iter().filter(|v| v.is_finite()).collect(), pic_.into_iter().filter(|v| v.is_finite()).collect(), mic.into_iter().filter(|v| v.is_finite()).collect());
                        let b = boot_ic(&ic, &mut rng);
                        let bp = boot_ic(&pic_, &mut rng);
                        let hit = byd.iter().filter(|r| r.1 != 0.0 && r.2 != 0.0).map(|r| (r.1 > 0.0) == (r.2 > 0.0)).fold((0, 0), |a, e| (a.0 + e as usize, a.1 + 1));
                        let mut xs: Vec<(f64, f64)> = byd.iter().map(|r| (r.1, r.2)).collect();
                        xs.sort_by(|a, b| a.0.total_cmp(&b.0));
                        let dec: Vec<f64> = (0..10).map(|q| mean(&xs[q * xs.len() / 10..(q + 1) * xs.len() / 10].iter().map(|r| r.1).collect::<Vec<_>>())).collect();
                        if sym == "ETHUSDT" && pi == 0 && k == 12 && h == 12 { deciles.push(<[f64; 10]>::try_from(dec.as_slice()).unwrap()) }
                        let pl = pooled_ic(&byd, &mut rng);
                        writeln!(md, "| {} | {k} | {h} | {pn} | {} | {:+.4} | [{:+.4}, {:+.4}] | {:+.4} | [{:+.4}, {:+.4}] | {:+.4} | {:.1}% | {} | {:+.4} | [{:+.4}, {:+.4}] | {:+.4} | [{:+.4}, {:+.4}] |", VAR[vi], ic.len(), b.0, b.1, b.2, bp.0, bp.1, bp.2, mean(&mic),
                            100.0 * hit.0 as f64 / hit.1.max(1) as f64, fmt(dec[9] - dec[0]), pl.0, pl.1, pl.2, pl.3, pl.4, pl.5).unwrap();
                        per.push([b.0, b.1, b.2, b.3, b.4, bp.0, bp.1, bp.2]);
                    }
                    res.insert((sym, vi, k, h), per);
                }
            }
        }
        writeln!(md).unwrap();
        if sym == "ETHUSDT" && !std::env::var("ZZ_HOLDOUT").is_ok() { pic = Some((s, pv, vw, [g[0].clone(), g[1].clone(), g[2].clone()], deciles)) }
    }
    // 판정: 실시간 두 갈래 12칸 · Holm 단측 α 0.10 (양쪽 방향 각각)
    let mut cells: Vec<(usize, usize, usize)> = vec![];
    for v in [1usize, 2] { for k in ks { for h in hs { cells.push((v, k, h)) } } }
    let holm = |pi: usize| { let mut ps: Vec<(usize, f64)> = cells.iter().enumerate().map(|(j, c)| (j, res[&("ETHUSDT", c.0, c.1, c.2)][0][pi])).collect(); ps.sort_by(|a, b| a.1.total_cmp(&b.1)); let mut ok = vec![false; cells.len()]; for (j, (c, p)) in ps.iter().enumerate() { if *p <= 0.10 / (cells.len() - j) as f64 { ok[*c] = true } else { break } } ok };
    let (hp, hn) = (holm(3), holm(4));
    writeln!(md, "## 판정 (실시간 12칸 · Holm 단측 0.10)\n\n| 갈래 | k | h | ETH IC 학습 · 검증 · 시험 | p+ | BTC 학습 | 부분 IC ETH 학습 [하한] · 검증 · 시험 | 방향 상관 | 고유 정보 | 거꾸로 | 후보(부호 일치) |\n|---|---|---|---|---|---|---|---|---|---|---|").unwrap();
    for (j, &(v, k, h)) in cells.iter().enumerate() {
        let (e, b) = (&res[&("ETHUSDT", v, k, h)], &res[&("BTCUSDT", v, k, h)]);
        let dir_ok = hp[j] && e[0][1] > 0.0 && e[1][0] > 0.0 && e[2][0] > 0.0 && b[0][0] > 0.0;
        let own = dir_ok && e[0][6] > 0.0 && e[1][5] > 0.0 && e[2][5] > 0.0;
        let rev = hn[j] && e[0][2] < 0.0 && e[1][0] < 0.0 && e[2][0] < 0.0 && b[0][0] < 0.0;
        let sg = |x: f64| x.signum();
        let cand = [e[0][0], e[1][0], e[2][0], b[0][0]].iter().all(|x| sg(*x) == sg(e[0][0]));
        writeln!(md, "| {} | {k} | {h} | {:+.4} · {:+.4} · {:+.4} | {:.3} | {:+.4} | {:+.4} [{:+.4}] · {:+.4} · {:+.4} | {} | {} | {} | {} |", VAR[v], e[0][0], e[1][0], e[2][0], e[0][3], b[0][0], e[0][5], e[0][6], e[1][5], e[2][5],
            if dir_ok { "✅" } else { "✗" }, if own { "✅" } else { "✗" }, if rev { "⚠️" } else { "—" }, if cand { format!("○ {}", if e[0][0] > 0.0 { "+" } else { "−" }) } else { "✗".into() }).unwrap();
    }
    let out = if std::env::var("ZZ_NULL").is_ok() { "zzentry_gap_null.md" } else if std::env::var("ZZ_SKIP").is_ok() { "zzentry_gap_skip1.md" } else { "zzentry_gap.md" };
    std::fs::write(format!("{dir}/{out}"), &md).unwrap();
    print!("{md}");
    if std::env::var("ZZ_NULL").is_ok() || std::env::var("ZZ_SKIP").is_ok() { return }
    if let Some((s, pv, vw, g, dec)) = pic { std::fs::write(format!("{dir}/zz_vwma_gap.svg"), gap_svg(&s, &pv, &vw, &g, &dec)).unwrap() }
}
/// 그림: ETH 마지막 3일(864봉) 가격·VWMA100·지그재그(사후 실선 · 마지막 확정 꼭지 뒤 = 화면 점선) · 차이 기울기(k 12) 세 갈래 · 학습 10분위별 앞 1시간 수익
fn gap_svg(s: &S, pv: &[Pv], vw: &[Option<f64>], g: &[Vec<f64>; 3], dec: &[[f64; 10]]) -> String {
    let n = s.c.len();
    let (t0, w, x0) = (n - 864, 1800.0, 90.0);
    let pw = w - x0 - 30.0;
    let x = |t: usize| x0 + (t - t0) as f64 / 863.0 * pw;
    let mut o = format!("<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='1500' font-family='Noto Sans KR, sans-serif' font-size='18'><rect width='100%' height='100%' fill='#fff'/>");
    let path = |pts: Vec<(f64, f64)>, col: &str, lw: f64, dash: &str| { let mut d = String::new(); let mut pen = false; for (px, py) in pts { if py.is_finite() { d += &format!("{}{px:.1},{py:.1}", if pen { " L" } else { " M" }); pen = true } else { pen = false } } format!("<path d='{d}' fill='none' stroke='{col}' stroke-width='{lw}' {dash}/>") };
    let axis = |o: &mut String, y0: f64, h: f64, lo: f64, hi: f64, unit: &str| { for k in 0..=4 { let v = lo + (hi - lo) * k as f64 / 4.0; let py = y0 + h - (v - lo) / (hi - lo) * h; *o += &format!("<line x1='{x0}' x2='{}' y1='{py:.1}' y2='{py:.1}' stroke='#e5e5e5'/><text x='{}' y='{:.1}' text-anchor='end' fill='#666' font-size='15'>{v:.1}{unit}</text>", x0 + pw, x0 - 6.0, py + 5.0) } };
    // 1) 가격
    let (y0, h) = (60.0, 560.0);
    let (lo, hi) = (t0..n).fold((f64::MAX, f64::MIN), |a, t| (a.0.min(s.l[t]), a.1.max(s.h[t])));
    let y = |v: f64| y0 + h - (v - lo) / (hi - lo) * h;
    o += "<text x='90' y='38' font-size='24' font-weight='700'>ETH 5분봉 마지막 3일 — 가격 · VWMA100(주황) · 지그재그(파랑: 실선 = 꼭지 확정 뒤 그린 사후 선 · 점선 = 그 시점 화면 끝)</text>";
    axis(&mut o, y0, h, lo, hi, "");
    for t in t0..n { let (c0, c1) = (s.o[t], s.c[t]); let col = if c1 >= c0 { "#26a69a" } else { "#ef5350" }; o += &format!("<line x1='{0:.1}' x2='{0:.1}' y1='{1:.1}' y2='{2:.1}' stroke='{col}' stroke-width='1'/><rect x='{3:.1}' y='{4:.1}' width='1.4' height='{5:.1}' fill='{col}'/>", x(t), y(s.h[t]), y(s.l[t]), x(t) - 0.7, y(c0.max(c1)), (y(c0.min(c1)) - y(c0.max(c1))).max(0.8)) }
    o += &path((t0..n).map(|t| (x(t), vw[t].map_or(f64::NAN, y))).collect(), "#f57c00", 2.5, "");
    let pl = post_line(pv, n);
    o += &path((t0..n).map(|t| (x(t), y(pl[t]))).collect(), "#1565c0", 3.0, "");
    if let Some(lp) = pv.iter().rev().find(|p| p.i >= t0) { let lt = n - 1; o += &path(vec![(x(lp.i), y(lp.y)), (x(lt), y(s.c[lt]))], "#1565c0", 2.5, "stroke-dasharray='8 6'"); }
    for p in pv.iter().filter(|p| p.i >= t0) { o += &format!("<circle cx='{:.1}' cy='{:.1}' r='5' fill='#1565c0'/>", x(p.i), y(p.y)); if p.c < n { o += &format!("<line x1='{0:.1}' x2='{0:.1}' y1='{1:.1}' y2='{2:.1}' stroke='#1565c0' stroke-dasharray='2 3' opacity='0.6'/>", x(p.c), y0, y0 + h) } }
    // 2) 차이 기울기 k 12
    let (y0, h) = (700.0, 380.0);
    let sl: Vec<Vec<f64>> = g.iter().map(|gv| (t0..n).map(|t| gv[t] - gv[t - 12]).collect()).collect();
    let m = sl.iter().flatten().filter(|v| v.is_finite()).fold(0.0f64, |a, v| a.max(v.abs()));
    let y = |v: f64| y0 + h / 2.0 - v / m * h / 2.0;
    o += &format!("<text x='90' y='{}' font-size='22' font-weight='700'>차이 G = (지그재그 − VWMA100)/VWMA100 의 1시간 기울기 G(t) − G(t−12) · bp</text>", y0 - 16.0);
    axis(&mut o, y0, h, -m, m, "");
    o += &format!("<line x1='{x0}' x2='{}' y1='{:.1}' y2='{:.1}' stroke='#999'/>", x0 + pw, y(0.0), y(0.0));
    for (k, (col, nm)) in [("#90a4ae", "사후 선(미래 포함)"), ("#d81b60", "실시간 끝값 = 종가"), ("#2e7d32", "7봉 평균선")].iter().enumerate() {
        o += &path((t0..n).map(|t| (x(t), y(sl[k][t - t0]))).collect(), col, if k == 0 { 3.5 } else { 2.0 }, "");
        o += &format!("<rect x='{}' y='{}' width='26' height='6' fill='{col}'/><text x='{}' y='{}'>{nm}</text>", 110.0 + 330.0 * k as f64, y0 + h + 22.0, 142.0 + 330.0 * k as f64, y0 + h + 29.0);
    }
    // 3) 10분위 막대: ETH 학습 · k 12 · 앞 1시간 -- 왼쪽 = 세 갈래(사후 선 크기) · 오른쪽 = 실시간 두 갈래만 확대
    let (y0, h) = (1180.0, 260.0);
    o += &format!("<text x='90' y='{}' font-size='22' font-weight='700'>지표 10분위(왼쪽 = 가장 하락 기울기) → 다음 1시간 평균 수익 bp · ETH 학습 2024~25 · 오른쪽 = 실시간 두 갈래만 확대</text>", y0 - 16.0);
    let half = (pw - 60.0) / 2.0;
    for (xl, ks) in [(x0, vec![0usize, 1, 2]), (x0 + half + 60.0, vec![1, 2])] {
        let m = ks.iter().flat_map(|&k| dec[k].iter()).fold(0.0f64, |a, v| a.max(v.abs())) * 1.15;
        let y = |v: f64| y0 + h / 2.0 - v / m * h / 2.0;
        for q in [-1.0, -0.5, 0.0, 0.5, 1.0] { let v = q * m / 1.15; o += &format!("<line x1='{xl}' x2='{}' y1='{:.1}' y2='{:.1}' stroke='#e5e5e5'/><text x='{}' y='{:.1}' text-anchor='end' fill='#666' font-size='15'>{v:+.1}</text>", xl + half, y(v), y(v), xl - 6.0, y(v) + 5.0) }
        o += &format!("<line x1='{xl}' x2='{}' y1='{:.1}' y2='{:.1}' stroke='#999'/>", xl + half, y(0.0), y(0.0));
        let bw = half / 10.0;
        for (kk, &k) in ks.iter().enumerate() {
            let col = ["#90a4ae", "#d81b60", "#2e7d32"][k];
            let wd = (bw - 12.0) / ks.len() as f64;
            for (q, v) in dec[k].iter().enumerate() { o += &format!("<rect x='{:.1}' y='{:.1}' width='{:.1}' height='{:.1}' fill='{col}'/>", xl + bw * q as f64 + 6.0 + kk as f64 * wd, y(v.max(0.0)), wd - 2.0, (y(0.0) - y(v.abs())).abs()) }
        }
        for q in 0..10 { o += &format!("<text x='{:.1}' y='{}' text-anchor='middle' fill='#666' font-size='14'>{}</text>", xl + bw * (q as f64 + 0.5), y0 + h + 20.0, q + 1) }
    }
    o + "</svg>"
}

// ── OI·CVD·가격·거래량 얽은 신호 4종 (docs/prereg/flow4_oi_cvd_entangled_20261209.md · e79869a1) ──
const TW: usize = 2016;
/// 봉 t 포함 지난 w 개 표본 표준편차(NaN 뺌 · 절반 미만이면 NaN)
fn roll_sd(x: &[f64], w: usize) -> Vec<f64> {
    let (mut s1, mut s2, mut k) = (0.0, 0.0, 0usize);
    (0..x.len()).map(|t| {
        if x[t].is_finite() { s1 += x[t]; s2 += x[t] * x[t]; k += 1 }
        if t >= w && x[t - w].is_finite() { s1 -= x[t - w]; s2 -= x[t - w] * x[t - w]; k -= 1 }
        if t + 1 < w || 2 * k < w || k < 2 { f64::NAN } else { ((s2 - s1 * s1 / k as f64) / (k as f64 - 1.0)).max(0.0).sqrt() }
    }).collect()
}
fn roll_mean(x: &[f64], w: usize) -> Vec<f64> {
    let (mut s1, mut k) = (0.0, 0usize);
    (0..x.len()).map(|t| {
        if x[t].is_finite() { s1 += x[t]; k += 1 }
        if t >= w && x[t - w].is_finite() { s1 -= x[t - w]; k -= 1 }
        if t + 1 < w || 2 * k < w { f64::NAN } else { s1 / k as f64 }
    }).collect()
}
/// 지난 w 개의 q 분위 -- ponytail: 12봉(1시간)마다 다시 계산하고 그 사이는 앞 값(과거만 봄) · 매 봉 정확히 하려면 순서 통계 트리
fn roll_q(x: &[f64], w: usize, q: f64) -> Vec<f64> {
    let mut out = vec![f64::NAN; x.len()];
    let mut cur = f64::NAN;
    for t in 0..x.len() {
        if t + 1 >= w && t % 12 == 0 {
            let mut v: Vec<f64> = x[t + 1 - w..=t].iter().copied().filter(|v| v.is_finite()).collect();
            cur = if 2 * v.len() < w { f64::NAN } else { let k = ((v.len() - 1) as f64 * q) as usize; *v.select_nth_unstable_by(k, f64::total_cmp).1 };
        }
        out[t] = cur;
    }
    out
}
/// 충격 비대칭 A = (λ+ − λ−)/(|λ+|+|λ−|) · λ± = 흐름 부호별 Σρx/Σx² · 각 쪽 3봉 미만이면 NaN
fn asym(rho: &[f64], x: &[f64]) -> f64 {
    let (mut a, mut b, mut na, mut c, mut d, mut nc) = (0.0, 0.0, 0, 0.0, 0.0, 0);
    for (r, f) in rho.iter().zip(x) {
        if !r.is_finite() || !f.is_finite() { return f64::NAN }
        if *f > 0.0 { a += r * f; b += f * f; na += 1 } else if *f < 0.0 { c += r * f; d += f * f; nc += 1 }
    }
    if na < 3 || nc < 3 { return f64::NAN }
    let (lp, lm) = (a / b, c / d);
    if lp.abs() + lm.abs() == 0.0 { f64::NAN } else { (lp - lm) / (lp.abs() + lm.abs()) }
}
#[derive(Clone, Copy, PartialEq)]
enum FX { Hold(usize), Sq }
struct Fl { s: S, f: Vec<f64>, r: [Vec<f64>; 3], sk: [Vec<f64>; 3], dk: [Vec<f64>; 2], vk: [Vec<f64>; 2], sd_r12: Vec<f64>, sd_d12: Vec<f64>, sd_d48: Vec<f64>, vb12: Vec<f64>, vb6: Vec<f64>, vbar: Vec<f64>, rq20: Vec<f64>, sq70: Vec<f64>, rng48: Vec<f64> }
fn fl_of(s: S) -> Fl {
    let n = s.c.len();
    let f: Vec<f64> = (0..n).map(|t| 2.0 * s.tb[t] - s.v[t]).collect();
    let back = |k: usize, g: &dyn Fn(usize) -> f64| -> Vec<f64> { (0..n).map(|t| if t < k { f64::NAN } else { g(t) }).collect() };
    let ret = |k: usize| back(k, &|t| s.c[t] / s.c[t - k] - 1.0);
    let sum = |x: &[f64], k: usize| -> Vec<f64> { (0..n).map(|t| if t + 1 < k { f64::NAN } else { x[t + 1 - k..=t].iter().sum() }).collect() };
    let cvd = |k: usize| { let (a, b) = (sum(&f, k), sum(&s.v, k)); (0..n).map(|t| a[t] / b[t]).collect::<Vec<_>>() };
    let doi = |k: usize| back(k, &|t| s.oi[t] / s.oi[t - k] - 1.0);
    let (r6, r12, r48) = (ret(6), ret(12), ret(48));
    let (d12, d48) = (doi(12), doi(48));
    let (v6, v12) = (sum(&s.v, 6), sum(&s.v, 12));
    let rng48: Vec<f64> = (0..n).map(|t| if t < 47 { f64::NAN } else { let w = t + 1 - 48..=t; (s.h[w.clone()].iter().copied().fold(f64::MIN, f64::max) - s.l[w].iter().copied().fold(f64::MAX, f64::min)) / s.c[t] }).collect();
    let s48 = cvd(48);
    let as48: Vec<f64> = s48.iter().map(|x| x.abs()).collect();
    Fl { sd_r12: roll_sd(&r12, TW), sd_d12: roll_sd(&d12, TW), sd_d48: roll_sd(&d48, TW), vb12: roll_mean(&v12, TW), vb6: roll_mean(&v6, TW), vbar: roll_mean(&s.v, TW),
        rq20: roll_q(&rng48, TW, 0.2), sq70: roll_q(&as48, TW, 0.7), rng48, r: [r6, r12, r48], sk: [cvd(6), cvd(12), s48], dk: [d12, d48], vk: [v6, v12], f, s }
}
/// 결정 봉 t · 방향 → (엄격 순, 후보 순, 보유 봉)
fn fl_trade(fl: &Fl, t: usize, side: f64, ex: FX) -> Option<(f64, Option<f64>, usize)> {
    let s = &fl.s;
    let n = s.c.len();
    let exit = |f: usize| -> usize { match ex { FX::Hold(h) => f + h, FX::Sq => (f + 6..(f + 144).min(n)).find(|&u| fl.dk[0][u] <= -fl.sd_d12[u] && fl.vk[0][u] < fl.vb6[u]).map_or(f + 144, |u| u + 1) } };
    let f = t + 1;
    let x = exit(f);
    if x >= n || !s.o[f].is_finite() || !s.o[x].is_finite() { return None }
    let net = side * (s.o[x] / s.o[f] - 1.0) * 1e4 - 10.0;
    let cand = (t + 1..=(t + 3).min(n - 1)).find(|&g| touch(s, g, side, s.c[t])).and_then(|g| { let x2 = exit(g); (x2 < n && s.o[x2].is_finite()).then(|| side * (s.o[x2] / s.c[t] - 1.0) * 1e4 - 5.0) });
    Some((net, cand, x - f))
}
/// 칸별 신호 (결정 봉, 방향)
fn fl_cells(fl: &Fl) -> Vec<(&'static str, Vec<(usize, f64)>, FX, bool)> {
    let s = &fl.s;
    let n = s.c.len();
    let ok = |x: f64| x.is_finite();
    // 1. 사건
    let (mut ev, mut last) = (vec![], [0usize; 2]);
    for t in TW..n {
        let (r, sd, v, vb, d, sdd) = (fl.r[1][t], fl.sd_r12[t], fl.vk[1][t], fl.vb12[t], fl.dk[0][t], fl.sd_d12[t]);
        if ![r, sd, v, vb].iter().all(|x| ok(*x)) || r.abs() < 2.0 * sd || v < 1.5 * vb { continue }
        let m = r.signum();
        let k = (m > 0.0) as usize;
        if last[k] != 0 && t < last[k] + 12 { continue }
        last[k] = t;
        let cls = if !ok(d) || !ok(sdd) { 'M' } else if d <= -sdd { 'F' } else if d >= sdd { 'N' } else { 'M' };
        ev.push((t, m, cls));
    }
    let pick = |c: char, rev: bool| ev.iter().filter(|e| c == '*' || e.2 == c).map(|e| (e.0, if rev { -e.1 } else { e.1 })).collect::<Vec<_>>();
    let fx: Vec<(usize, f64)> = ev.iter().filter(|e| e.2 == 'F').filter_map(|&(t0, m, _)| (t0 + 1..=(t0 + 72).min(n - 1)).find(|&t| ok(fl.sk[0][t]) && ok(fl.r[0][t]) && m * fl.sk[0][t] >= 0.05 && m * fl.r[0][t] <= 0.0).map(|t| (t, -m))).collect();
    // 2. 충격 비대칭
    let stream = |gate: bool| {
        let (mut out, mut last) = (vec![], [0usize; 2]);
        for t in TW..n {
            let vb = fl.vbar[t];
            if !ok(vb) || vb <= 0.0 { continue }
            let rho: Vec<f64> = (t - 11..=t).map(|i| s.c[i] / s.c[i - 1] - 1.0).collect();
            let x: Vec<f64> = (t - 11..=t).map(|i| fl.f[i] / vb).collect();
            let a = asym(&rho, &x);
            let s12 = fl.sk[1][t];
            if !ok(a) || !ok(s12) { continue }
            let side = if a >= 0.5 && s12 <= 0.0 { 1.0 } else if a <= -0.5 && s12 >= 0.0 { -1.0 } else { continue };
            if gate && !(fl.dk[0][t] > 0.0) { continue }
            let k = (side > 0.0) as usize;
            if last[k] != 0 && t < last[k] + 12 { continue }
            last[k] = t;
            out.push((t, side));
        }
        out
    };
    // 3. 스퀴즈 상태 기계
    let squeeze = |against: bool| {
        let mut out = vec![];
        let mut arm: Option<(usize, f64, f64, f64)> = None; // (만료 봉, 상자 위, 상자 아래, 군중 q)
        for t in TW..n {
            if let Some((until, hi, lo, q)) = arm {
                if t > until { arm = None } else if ok(fl.vbar[t]) && s.v[t] >= 2.0 * fl.vbar[t] {
                    let (dn, up) = (s.c[t] < lo, s.c[t] > hi);
                    let brk = if against { (q > 0.0 && dn) || (q < 0.0 && up) } else { (q > 0.0 && up) || (q < 0.0 && dn) };
                    if brk { out.push((t, if against { -q } else { q })); arm = None; continue }
                }
            }
            let (rg, rq, d, sdd, sc, sq) = (fl.rng48[t], fl.rq20[t], fl.dk[1][t], fl.sd_d48[t], fl.sk[2][t], fl.sq70[t]);
            if [rg, rq, d, sdd, sc, sq].iter().all(|x| ok(*x)) && rg <= rq && d >= sdd && sc.abs() >= sq && sc != 0.0 {
                let w = t + 1 - 48..=t;
                arm = Some((t + 48, s.h[w.clone()].iter().copied().fold(f64::MIN, f64::max), s.l[w].iter().copied().fold(f64::MAX, f64::min), sc.signum()));
            }
        }
        out
    };
    let (sq_a, sq_w) = (squeeze(true), squeeze(false));
    let (a0, a1) = (stream(false), stream(true));
    vec![
        ("1-F-48 털림 → 반대 4시간", pick('F', true), FX::Hold(48), true), ("1-F-144 털림 → 반대 12시간", pick('F', true), FX::Hold(144), true),
        ("1-N-48 새 포지션 → 같은 쪽 4시간", pick('N', false), FX::Hold(48), true), ("1-N-144 새 포지션 → 같은 쪽 12시간", pick('N', false), FX::Hold(144), true),
        ("1-FX-48 털림 + 소진 확인 → 반대 4시간", fx.clone(), FX::Hold(48), true), ("1-FX-144 털림 + 소진 확인 → 반대 12시간", fx, FX::Hold(144), true),
        ("2-12 충격 비대칭 1시간", a0.clone(), FX::Hold(12), true), ("2-48 충격 비대칭 4시간", a0, FX::Hold(48), true),
        ("2-OI-12 충격 비대칭 + OI↑ 1시간", a1.clone(), FX::Hold(12), true), ("2-OI-48 충격 비대칭 + OI↑ 4시간", a1, FX::Hold(48), true),
        ("3-X 스퀴즈 군중 반대 점화 → 소진 청산", sq_a.clone(), FX::Sq, true), ("3-48 스퀴즈 군중 반대 점화 → 4시간", sq_a, FX::Hold(48), true),
        ("보조 1-모든 사건 → 반대 12시간(OI 무시)", pick('*', true), FX::Hold(144), false), ("보조 1-모든 사건 → 같은 쪽 4시간(OI 무시)", pick('*', false), FX::Hold(48), false),
        ("보조 1-M 사건 → 반대 12시간", pick('M', true), FX::Hold(144), false), ("보조 3-군중 같은 쪽 점화 → 소진 청산", sq_w, FX::Sq, false),
    ]
}
/// 4. OI 국면별 구간 전체 IC 와 차 · 행 = (날, x, y, OI↑) → (IC↑, IC↓, ΔIC, 10%, 90%, p(≤0), p(≥0))
fn regime_dic(rows: &[(i64, f64, f64, bool)], rng: &mut Rng) -> [f64; 7] {
    use crate::optfree::ranks;
    let mut agg: BTreeMap<i64, [[f64; 6]; 2]> = BTreeMap::new();
    for g in [true, false] {
        let sub: Vec<&(i64, f64, f64, bool)> = rows.iter().filter(|r| r.3 == g).collect();
        let (rx, ry) = (ranks(&sub.iter().map(|r| r.1).collect::<Vec<_>>()), ranks(&sub.iter().map(|r| r.2).collect::<Vec<_>>()));
        for (k, r) in sub.iter().enumerate() { let a = &mut agg.entry(r.0).or_insert([[0.0; 6]; 2])[g as usize]; for (j, v) in [1.0, rx[k], ry[k], rx[k] * rx[k], ry[k] * ry[k], rx[k] * ry[k]].iter().enumerate() { a[j] += v } }
    }
    let cor = |s: &[f64; 6]| { let n = s[0]; (s[5] - s[1] * s[2] / n) / ((s[3] - s[1] * s[1] / n) * (s[4] - s[2] * s[2] / n)).sqrt() };
    let days: Vec<[[f64; 6]; 2]> = agg.into_values().collect();
    let tot = |pick: &mut dyn FnMut() -> usize| { let mut a = [[0.0; 6]; 2]; for _ in 0..days.len() { let d = days[pick()]; for g in 0..2 { for j in 0..6 { a[g][j] += d[g][j] } } } a };
    let mut i = 0;
    let all = tot(&mut || { i += 1; i - 1 });
    let (up, dn) = (cor(&all[1]), cor(&all[0]));
    let mut st: Vec<f64> = (0..NB).map(|_| { let a = tot(&mut || rng.next(days.len())); cor(&a[1]) - cor(&a[0]) }).collect();
    st.sort_by(f64::total_cmp);
    let q = |p: f64| st[((st.len() as f64 - 1.0) * p).round() as usize];
    let fr = |c: &dyn Fn(f64) -> bool| st.iter().filter(|x| c(**x)).count() as f64 / NB as f64;
    [up, dn, up - dn, q(0.10), q(0.90), fr(&|x| x <= 0.0), fr(&|x| x >= 0.0)]
}
fn flow4(a: &[String]) {
    let dir = &a[0];
    let mut md = String::new();
    let mut rng = Rng(0x9b05688c2b3e6c1f);
    let hold = std::env::var("ZZ_HOLDOUT").is_ok();
    writeln!(md, "# zzentry flow4 원 출력 (사전등록 docs/prereg/flow4_oi_cvd_entangled_20261209.md · e79869a1) · 엄격 10bp · 후보 = 종가 지정가 3봉 0 + 청산 5\n").unwrap();
    let mut res: HashMap<(&str, String), ([f64; 3], [f64; 3], f64, f64)> = HashMap::new();
    let mut pres: HashMap<(&str, usize), Vec<[f64; 7]>> = HashMap::new();
    let mut names: Vec<String> = vec![];
    const PC: [(usize, usize); 4] = [(12, 12), (12, 48), (48, 48), (48, 144)];
    for sym in sy() {
        ETF_ETH.with(|c| c.set(sym == "ETHUSDT"));
        let fl = fl_of(load(&format!("{dir}/b5_{sym}.txt")));
        let s = &fl.s;
        let n = s.c.len();
        writeln!(md, "## {sym}\n").unwrap();
        for (cn, sig, ex, main) in fl_cells(&fl) {
            if sym == "ETHUSDT" && main { names.push(cn.to_string()) }
            mcell(sym, &format!("flow4:{cn}"));
            let te = t0_of(sym);
            for &(t, sd) in &sig { if s.t[t] >= te { mark(s.t[t] + 300_000, sd, f64::NAN) } }
            mcell_off();
            if is_stock(sym) { continue } // 주식: MFE 재채점 사건만(bp 통계 구간은 ETH·BTC 용)
            if std::env::var("ZZ_ONLY").is_ok_and(|o| !o.split(';').any(|x| x == cn)) { continue }
            let tr: Vec<(usize, f64, f64, Option<f64>, usize)> = sig.iter().filter_map(|&(t, sd)| fl_trade(&fl, t, sd, ex).map(|(v, c, h)| (t, sd, v, c, h))).collect();
            let rows: Vec<(usize, f64, f64, Option<f64>)> = tr.iter().map(|t| (t.0, t.1, t.2, t.3)).collect();
            let hold_h = mean(&tr.iter().map(|t| t.4 as f64 / 12.0).collect::<Vec<_>>());
            let r = rep(&mut md, s, &format!("{cn} · 평균 보유 {hold_h:.1}h"), &rows, &mut |ks, lo, hi, rng| {
                let real = mean(&ks.iter().map(|&k| rows[k].2).collect::<Vec<_>>());
                let sides: Vec<f64> = ks.iter().map(|&k| rows[k].1).collect();
                let lo = lo.max(TW);
                let mut below = 0;
                for _ in 0..NR {
                    let v: Vec<f64> = sides.iter().filter_map(|&sd| (0..20).find_map(|_| fl_trade(&fl, lo + rng.next(hi - lo), sd, ex).map(|x| x.0))).collect();
                    if mean(&v) < real { below += 1 }
                }
                100.0 * below as f64 / NR as f64
            }, &mut rng);
            res.insert((sym, cn.to_string()), r);
        }
        // 4. 예측
        if is_stock(sym) { continue }
        if std::env::var("ZZ_ONLY").is_ok_and(|o| !o.split(';').any(|x| x.starts_with("4-"))) { continue }
        writeln!(md, "### 4. OI 국면별 모멘텀 IC (구간 전체 스피어만)\n\n| k | h | 구간 | 행 OI↑/OI↓ | IC OI↑ | IC OI↓ | ΔIC | 90% | p(≤0) | 상위10%−하위10% bp OI↑ · OI↓(보조) |\n|---|---|---|---|---|---|---|---|---|---|").unwrap();
        let idx = |t: i64| s.t.partition_point(|x| *x < t);
        for (pi, &(k, h)) in PC.iter().enumerate() {
            let name = format!("4-k{k}-h{h}");
            if std::env::var("ZZ_ONLY").is_ok_and(|o| !o.split(';').any(|x| x == name)) { continue }
            let mut per = vec![];
            for (pn, t0, t1) in periods() {
                let (lo, hi) = (idx(t0).max(TW), idx(t1).min(n.saturating_sub(h)));
                let rows: Vec<(i64, f64, f64, bool)> = (lo..hi).filter_map(|t| {
                    let (x, y, d) = (s.c[t] / s.c[t - k] - 1.0, s.c[t + h] / s.c[t] - 1.0, s.oi[t] / s.oi[t - k] - 1.0);
                    (x.is_finite() && y.is_finite() && d.is_finite() && d != 0.0).then_some((s.t[t] / DAY, x, y, d > 0.0))
                }).collect();
                let nu = rows.iter().filter(|r| r.3).count();
                let v = regime_dic(&rows, &mut rng);
                let spread = |g: bool| { let mut w: Vec<(f64, f64)> = rows.iter().filter(|r| r.3 == g).map(|r| (r.1, r.2 * 1e4)).collect(); w.sort_by(|a, b| a.0.total_cmp(&b.0)); let m = w.len() / 10; mean(&w[w.len() - m..].iter().map(|r| r.1).collect::<Vec<_>>()) - mean(&w[..m].iter().map(|r| r.1).collect::<Vec<_>>()) };
                writeln!(md, "| {k} | {h} | {pn} | {nu}/{} | {:+.4} | {:+.4} | {:+.4} | [{:+.4}, {:+.4}] | {:.3} | {} · {} |", rows.len() - nu, v[0], v[1], v[2], v[3], v[4], v[5], fmt(spread(true)), fmt(spread(false))).unwrap();
                per.push(v);
            }
            pres.insert((sym, pi), per);
            writeln!(md).unwrap();
        }
        writeln!(md).unwrap();
    }
    mflush();
    let out = if hold { "zzentry_flow4_holdout.md" } else if std::env::var("ZZ_ETF").is_ok() { "zzentry_flow4_etf.md" } else { "zzentry_flow4.md" };
    if hold || std::env::var("ZZ_ONLY").is_ok() { std::fs::write(format!("{dir}/{out}"), &md).unwrap(); print!("{md}"); return }
    let mut ps: Vec<(usize, f64)> = names.iter().enumerate().map(|(j, c)| (j, res[&("ETHUSDT", c.clone())].2)).map(|(j, p)| (j, if p.is_finite() { p } else { 1.0 })).collect();
    ps.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut holm = vec![false; names.len()];
    for (j, (k, p)) in ps.iter().enumerate() { if *p <= 0.05 / (names.len() - j) as f64 { holm[*k] = true } else { break } }
    writeln!(md, "## 판정 — 매매 (Holm {}칸)\n\n| 칸 | ETH 학습 | p | Holm | 대조 | 검증 | 시험 | BTC 학습 | 후보 ETH 학습·검증·시험 · BTC | 엄격 | 후보 |\n|---|---|---|---|---|---|---|---|---|---|---|", names.len()).unwrap();
    for (j, c) in names.iter().enumerate() {
        let (e, b) = (&res[&("ETHUSDT", c.clone())], &res[&("BTCUSDT", c.clone())]);
        let strict = e.0[0] > 0.0 && holm[j] && e.3 > 95.0 && e.0[1] > 0.0 && e.0[2] > 0.0 && b.0[0] > 0.0;
        let cand = e.1.iter().all(|x| *x > 0.0) && e.3 >= 50.0 && b.1[0] > 0.0;
        writeln!(md, "| {c} | {} | {:.3} | {} | {:.0} | {} | {} | {} | {} · {} · {} · {} | {} | {} |", fmt(e.0[0]), e.2, if holm[j] { "생존" } else { "—" }, e.3, fmt(e.0[1]), fmt(e.0[2]), fmt(b.0[0]),
            fmt(e.1[0]), fmt(e.1[1]), fmt(e.1[2]), fmt(b.1[0]), if strict { "✅" } else { "✗" }, if cand { "○" } else { "✗" }).unwrap();
    }
    let mut pp: Vec<(usize, f64)> = (0..PC.len()).map(|i| (i, pres[&("ETHUSDT", i)][0][5])).collect();
    pp.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut ph = vec![false; PC.len()];
    for (j, (k, p)) in pp.iter().enumerate() { if *p <= 0.10 / (PC.len() - j) as f64 { ph[*k] = true } else { break } }
    let mut pn: Vec<(usize, f64)> = (0..PC.len()).map(|i| (i, pres[&("ETHUSDT", i)][0][6])).collect();
    pn.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut nh = vec![false; PC.len()];
    for (j, (k, p)) in pn.iter().enumerate() { if *p <= 0.10 / (PC.len() - j) as f64 { nh[*k] = true } else { break } }
    writeln!(md, "\n## 판정 — 예측 (Holm 4칸 단측 0.10)\n\n| 칸 | ETH ΔIC 학습 [하한] · 검증 · 시험 | BTC 학습 | 부호 뒤집힘 | 엄격 | 거꾸로 | 후보 |\n|---|---|---|---|---|---|---|").unwrap();
    for (i, &(k, h)) in PC.iter().enumerate() {
        let (e, b) = (&pres[&("ETHUSDT", i)], &pres[&("BTCUSDT", i)]);
        let strict = ph[i] && e[0][3] > 0.0 && e[1][2] > 0.0 && e[2][2] > 0.0 && b[0][2] > 0.0;
        let rev = nh[i] && e[0][4] < 0.0 && e[1][2] < 0.0 && e[2][2] < 0.0 && b[0][2] < 0.0;
        let flip = e.iter().all(|v| v[0] > 0.0 && v[1] < 0.0);
        let cand = [e[0][2], e[1][2], e[2][2], b[0][2]].iter().all(|x| x.signum() == e[0][2].signum());
        writeln!(md, "| 4-k{k}-h{h} | {:+.4} [{:+.4}] · {:+.4} · {:+.4} | {:+.4} | {} | {} | {} | {} |", e[0][2], e[0][3], e[1][2], e[2][2], b[0][2], if flip { "예" } else { "—" }, if strict { "✅" } else { "✗" }, if rev { "⚠️" } else { "—" },
            if cand { format!("○ {}", if e[0][2] > 0.0 { "+" } else { "−" }) } else { "✗".into() }).unwrap();
    }
    std::fs::write(format!("{dir}/{out}"), &md).unwrap();
    print!("{md}");
}

// ── 위험 레이더 HAR-1m 재구성 (docs/prereg/etf_period_retest_20261209.md) ──
// 원본 = scripts/research_realtime_risk_radar_20261115.py coin_run 의 15분 QLIKE 부분(경보·띠 제외).

/// x[i-w+1..=i] 합·NaN 수(과거, 자기 포함) -- 앞쪽 w-1 칸 NaN
fn rad_win(cs: &[f64], cn: &[f64], i: usize, w: usize) -> (f64, f64) {
    if i + 1 < w { return (f64::NAN, f64::NAN) }
    (cs[i + 1] - cs[i + 1 - w], cn[i + 1] - cn[i + 1 - w])
}

/// 가우스 소거(부분 피벗) -- a·x = b
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for k in 0..n {
        let p = (k..n).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs())).unwrap();
        a.swap(k, p); b.swap(k, p);
        for i in k + 1..n { let f = a[i][k] / a[k][k]; for j in k..n { a[i][j] -= f * a[k][j] } b[i] -= f * b[k] }
    }
    let mut x = vec![0.0; n];
    for k in (0..n).rev() { x[k] = (b[k] - (k + 1..n).map(|j| a[k][j] * x[j]).sum::<f64>()) / a[k][k] }
    x
}

const RWIN: [usize; 7] = [1, 5, 15, 60, 240, 1440, 10080];

/// (분 시작 m0, 1분 종가 격자) → 행별 (설계 행 55칸, y15, b0 분산, b1 분산)
fn rad_rows(m0: i64, c: &[f64]) -> (Vec<[f64; 55]>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = c.len();
    let r2: Vec<f64> = (0..n).map(|i| if i == 0 { f64::NAN } else { (c[i].ln() - c[i - 1].ln()).powi(2) }).collect();
    let (mut cs, mut cn) = (vec![0.0; n + 1], vec![0.0; n + 1]);
    for i in 0..n { cs[i + 1] = cs[i] + if r2[i].is_nan() { 0.0 } else { r2[i] }; cn[i + 1] = cn[i] + r2[i].is_nan() as u8 as f64 }
    // B0: 직전 완결 168 시간봉 로그수익 표준편차(최소 150개)
    let hidx: Vec<usize> = (0..n).filter(|&i| (i as i64 + m0 + 1) % 60 == 0).collect();
    let hr: Vec<f64> = (0..hidx.len()).map(|j| if j == 0 { f64::NAN } else { c[hidx[j]].ln() - c[hidx[j - 1]].ln() }).collect();
    let hsd: Vec<f64> = (0..hr.len()).map(|j| {
        let v: Vec<f64> = hr[j.saturating_sub(167)..=j].iter().copied().filter(|x| !x.is_nan()).collect();
        if v.len() < 150 { return f64::NAN }
        let m = v.iter().sum::<f64>() / v.len() as f64;
        (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
    }).collect();
    let (mut xs, mut ys, mut b0, mut b1) = (Vec::with_capacity(n), vec![f64::NAN; n], vec![f64::NAN; n], vec![f64::NAN; n]);
    let mut hj = 0usize;
    for i in 0..n {
        let mut x = [0.0; 55];
        x[0] = 1.0;
        for (q, &w) in RWIN.iter().enumerate() {
            let (s, k) = rad_win(&cs, &cn, i, w);
            let ok = if w <= 240 { k == 0.0 } else { k <= 0.05 * w as f64 };
            x[1 + q] = if ok { 0.5 * (s * w as f64 / (w as f64 - k).max(1.0)).max(1e-10 * w as f64).ln() } else { f64::NAN };
        }
        let ts = (i as i64 + m0 + 1) * 60;
        let cell = ((ts / 3600) % 24 + 24 * (((ts / 86400 + 3) % 7 >= 5) as i64)) as usize;
        if cell > 0 { x[7 + cell] = 1.0 }
        if i + 15 < n {
            let (s, k) = (cs[i + 16] - cs[i + 1], cn[i + 16] - cn[i + 1]);
            if k == 0.0 { ys[i] = s.max(1e-8 * 15.0).sqrt() }
        }
        while hj + 1 < hidx.len() && hidx[hj + 1] <= i { hj += 1 }
        if !hidx.is_empty() && hidx[hj] <= i { b0[i] = hsd[hj].powi(2) * 15.0 / 60.0 }
        b1[i] = (2.0 * x[4]).exp() * 15.0 / 60.0;
        xs.push(x);
    }
    (xs, ys, b0, b1)
}

/// 학습 [tr0,tr1) 분 · 시험 [te0,te1) 분 → (시험 분 수, 날 수, QLIKE har·b0·b1, ΔB0 (평균·90% 상한·이긴 날), ΔB1 (같음))
fn rad_score(m0: i64, xs: &[[f64; 55]], ys: &[f64], b0: &[f64], b1: &[f64], tr: (i64, i64), te: (i64, i64), rng: &mut Rng) -> String {
    let inr = |i: usize, r: (i64, i64)| { let m = i as i64 + m0; m >= r.0 && m < r.1 };
    let (mut xtx, mut xty) = (vec![vec![0.0; 55]; 55], vec![0.0; 55]);
    let trok: Vec<usize> = (0..ys.len()).filter(|&i| inr(i, tr) && ys[i].is_finite() && xs[i].iter().all(|v| v.is_finite())).collect();
    for &i in &trok { let ly = ys[i].ln(); for a in 0..55 { xty[a] += xs[i][a] * ly; for b in 0..55 { xtx[a][b] += xs[i][a] * xs[i][b] } } }
    let beta = solve(xtx, xty);
    let yh = |i: usize| xs[i].iter().zip(&beta).map(|(a, b)| a * b).sum::<f64>();
    let cst = trok.iter().map(|&i| ys[i].powi(2) / (2.0 * yh(i)).exp()).sum::<f64>() / trok.len() as f64;
    let sc = |v: &[f64]| { let k: Vec<f64> = (0..ys.len()).filter(|&i| inr(i, tr) && v[i].is_finite() && v[i] > 0.0 && ys[i].is_finite()).map(|i| ys[i].powi(2) / v[i]).collect(); k.iter().sum::<f64>() / k.len() as f64 };
    let (s0, s1) = (sc(b0), sc(b1));
    let ql = |y: f64, f: f64| { let x = y * y / f; x - x.ln() - 1.0 };
    let mut days: BTreeMap<i64, [f64; 6]> = BTreeMap::new(); // 날 → (q har, q b0, q b1, d0 합, d1 합, 수)
    for i in 0..ys.len() {
        if !inr(i, te) || !ys[i].is_finite() { continue }
        let f = cst * (2.0 * yh(i)).exp();
        let (g0, g1) = (b0[i] * s0, b1[i] * s1);
        if !(f.is_finite() && g0.is_finite() && g1.is_finite()) { continue }
        let q = [ql(ys[i], f), ql(ys[i], g0), ql(ys[i], g1)];
        let e = days.entry((i as i64 + m0) / 1440).or_default();
        e[0] += q[0]; e[1] += q[1]; e[2] += q[2]; e[3] += q[0] - q[1]; e[4] += q[0] - q[2]; e[5] += 1.0;
    }
    let nn: f64 = days.values().map(|e| e[5]).sum();
    let tot = |k: usize| days.values().map(|e| e[k]).sum::<f64>() / nn;
    let mut dq = |k: usize| {
        let dm: Vec<f64> = days.values().map(|e| e[k] / e[5]).collect();
        let mut bs: Vec<f64> = (0..2000).map(|_| (0..dm.len()).map(|_| dm[rng.next(dm.len())]).sum::<f64>() / dm.len() as f64).collect();
        bs.sort_by(f64::total_cmp);
        format!("{:+.3} [상한 {:+.3}] · 이긴 날 {:.0}%", tot(k), bs[1799], 100.0 * dm.iter().filter(|x| **x < 0.0).count() as f64 / dm.len() as f64)
    };
    let (d0, d1) = (dq(3), dq(4));
    format!("{} 분 · {} 일 | **{:.3}** / {:.3} / {:.3} | {d0} | {d1}", nn, days.len(), tot(0), tot(1), tot(2))
}

fn radar(a: &[String]) {
    let dir = &a[0];
    let mn = |y, m, d| day0(y, m, d) / 60_000;
    let mut rng = Rng(20261115);
    let mut md = String::from("# 위험 레이더 HAR-1m 재구성 · ETF 이후 학습 (사전등록 docs/prereg/etf_period_retest_20261209.md)\n\n\
        QLIKE 낮을수록 좋음 · 현행 = B0(직전 168 시간봉 σ × 학습 눈금) · 지속성 = B1(직전 60분) · Δ = HAR − 기준 · 상한 = 날 재표집 2000회 단측 90%\n\n\
        | 자산 | 학습 | 시험 | 건수 | QLIKE HAR / 현행 / 지속성 | Δ현행 | Δ지속성 |\n|---|---|---|---|---|---|---|\n");
    for sym in SYMS {
        let f = std::fs::File::open(format!("{dir}/m1l_{sym}.txt")).expect("m1l");
        let mut tc: Vec<(i64, f64)> = BufReader::new(f).lines().map(|l| {
            let l = l.unwrap(); let v: Vec<&str> = l.split_whitespace().collect();
            (v[0].parse::<i64>().unwrap() / 60_000, v[4].parse().unwrap())
        }).collect();
        tc.sort_by_key(|x| x.0); tc.dedup_by_key(|x| x.0);
        let m0 = tc[0].0;
        let mut c = vec![f64::NAN; (tc.last().unwrap().0 - m0 + 1) as usize];
        for (m, x) in &tc { c[(m - m0) as usize] = *x }
        let (xs, ys, b0, b1) = rad_rows(m0, &c);
        let etf = if sym == "ETHUSDT" { (mn(2024, 7, 23), "ETF 2024-07-23") } else { (mn(2024, 1, 11), "ETF 2024-01-11") };
        for (tr0, trn) in [(mn(2024, 1, 8), "원래 2024-01-08"), etf] {
            for (te, ten) in [((mn(2026, 6, 1), mn(2026, 10, 28)), "시험 26-06-01~10-27"), ((mn(2026, 10, 28), mn(2026, 12, 7)), "보조 26-10-28~12-06(원 채점 뒤)")] {
                let r = rad_score(m0, &xs, &ys, &b0, &b1, (tr0, mn(2026, 1, 1)), te, &mut rng);
                writeln!(md, "| {sym} | {trn}~25-12 | {ten} | {r} |").unwrap();
                eprintln!("{sym} {trn} {ten} {r}");
            }
        }
    }
    std::fs::write(format!("{dir}/radar_etf.md"), &md).unwrap();
    println!("{md}");
}

// ── flowml: OI·CVD·가격·거래량 ML 상호작용 (docs/prereg/flow_ml_interaction_20261209.md) ──
const NBIN: usize = 32;
const NF: usize = 15;
const MINLEAF: f64 = 500.0;
const LR: f64 = 0.05;
const CK: [usize; 5] = [50, 100, 200, 400, 800];
const FNAME: [&str; NF] = ["r6", "r12", "r48", "r144", "압축", "위치48", "cvd6", "cvd12", "cvd48", "oi12", "oi48", "oi144", "v6", "v12", "v1"];
const PVF: [usize; 9] = [0, 1, 2, 3, 4, 5, 12, 13, 14]; // 가격·거래량만
#[derive(Clone, Copy)]
enum Nd { Sp(usize, u8, usize, usize), Lf(f64) }

/// 학습 값의 분위 경계(최대 31개) -- 칸 0 = NaN, 1.. = 경계 기준 순서
fn bin_cuts(col: &[f64]) -> Vec<f64> {
    let mut v: Vec<f64> = col.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() { return vec![] }
    v.sort_by(f64::total_cmp);
    let mut c: Vec<f64> = (1..NBIN).map(|k| v[k * (v.len() - 1) / NBIN]).collect();
    c.dedup();
    c
}
fn bin_of(x: f64, c: &[f64]) -> u8 { if x.is_finite() { 1 + c.partition_point(|v| *v < x) as u8 } else { 0 } }

/// 깊이 우선 회귀 나무(제곱 손실 · 잎 = 잔차 합 / (수 + 1))
fn grow<const N: usize>(xb: &[[u8; N]], g: &[f64], idx: Vec<usize>, feats: &[usize], depth: usize, tr: &mut Vec<Nd>) -> usize {
    let n = idx.len() as f64;
    let gs: f64 = idx.iter().map(|&i| g[i]).sum();
    let me = tr.len();
    tr.push(Nd::Lf(gs / (n + 1.0)));
    if depth == 0 { return me }
    let parent = gs * gs / (n + 1.0);
    let mut best: Option<(f64, usize, u8)> = None;
    for &f in feats {
        let (mut hs, mut hc) = ([0.0f64; NBIN + 1], [0.0f64; NBIN + 1]);
        for &i in &idx { let b = xb[i][f] as usize; hs[b] += g[i]; hc[b] += 1.0 }
        let (mut ls, mut lc) = (0.0, 0.0);
        for b in 0..NBIN {
            ls += hs[b]; lc += hc[b];
            let (rs, rc) = (gs - ls, n - lc);
            if lc < MINLEAF || rc < MINLEAF { continue }
            let gain = ls * ls / (lc + 1.0) + rs * rs / (rc + 1.0) - parent;
            if gain > best.map_or(1e-12, |x| x.0) { best = Some((gain, f, b as u8)) }
        }
    }
    let Some((_, f, b)) = best else { return me };
    let (l, r): (Vec<usize>, Vec<usize>) = idx.into_iter().partition(|&i| xb[i][f] <= b);
    let li = grow(xb, g, l, feats, depth - 1, tr);
    let ri = grow(xb, g, r, feats, depth - 1, tr);
    tr[me] = Nd::Sp(f, b, li, ri);
    me
}
fn pred_tree<const N: usize>(tr: &[Nd], x: &[u8; N]) -> f64 {
    let mut k = 0;
    loop { match tr[k] { Nd::Lf(v) => return v, Nd::Sp(f, b, l, r) => k = if x[f] <= b { l } else { r } } }
}
/// 부스팅 → (평가 집합별·체크포인트별 예측, 나무들)
fn boost<const N: usize>(xb: &[[u8; N]], y: &[f64], feats: &[usize], depth: usize, ck: &[usize], ev: &[&[[u8; N]]]) -> (Vec<Vec<Vec<f64>>>, Vec<Vec<Nd>>) {
    let base = mean(y);
    let mut p = vec![base; y.len()];
    let mut ep: Vec<Vec<f64>> = ev.iter().map(|e| vec![base; e.len()]).collect();
    let mut out: Vec<Vec<Vec<f64>>> = vec![vec![]; ev.len()];
    let mut trees = vec![];
    for m in 1..=ck[ck.len() - 1] {
        let g: Vec<f64> = (0..y.len()).map(|i| y[i] - p[i]).collect();
        let mut tr = vec![];
        grow(xb, &g, (0..y.len()).collect(), feats, depth, &mut tr);
        for i in 0..y.len() { p[i] += LR * pred_tree(&tr, &xb[i]) }
        for (s, e) in ev.iter().enumerate() { for i in 0..e.len() { ep[s][i] += LR * pred_tree(&tr, &e[i]) } }
        trees.push(tr);
        if ck.contains(&m) { for s in 0..ev.len() { out[s].push(ep[s].clone()) } }
    }
    (out, trees)
}
fn spear(x: &[f64], y: &[f64]) -> f64 {
    use crate::optfree::ranks;
    let (a, b) = (ranks(x), ranks(y));
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (p, q) in a.iter().zip(&b) { sab += (p - ma) * (q - mb); saa += (p - ma).powi(2); sbb += (q - mb).powi(2) }
    sab / (saa * sbb).sqrt()
}
fn gb_selftest() {
    // 양성 대조: y = x1·x2 + 잡음 → 깊이 2 는 잡고 깊이 1(덧셈)은 못 잡아야
    let mut rng = Rng(42);
    let u = |r: &mut Rng| r.next(1_000_000) as f64 / 1e6 * 2.0 - 1.0;
    let raw: Vec<(f64, f64, f64)> = (0..30000).map(|_| { let (a, b) = (u(&mut rng), u(&mut rng)); (a, b, a * b + 0.3 * u(&mut rng)) }).collect();
    let (c1, c2) = (bin_cuts(&raw.iter().map(|r| r.0).collect::<Vec<_>>()), bin_cuts(&raw.iter().map(|r| r.1).collect::<Vec<_>>()));
    let xb: Vec<[u8; NF]> = raw.iter().map(|r| { let mut x = [0u8; NF]; x[0] = bin_of(r.0, &c1); x[1] = bin_of(r.1, &c2); x }).collect();
    let y: Vec<f64> = raw.iter().map(|r| r.2).collect();
    let (tr, te) = (&xb[..20000], &xb[20000..]);
    let ic = |d: usize| { let (o, _) = boost(tr, &y[..20000], &[0, 1], d, &CK, &[te]); spear(&o[0][2], &y[20000..]) };
    let (i1, i2) = (ic(1), ic(2));
    assert!(i2 > 0.6 && i1.abs() < 0.1, "부스팅 양성 대조 실패: 깊이1 {i1:.3} 깊이2 {i2:.3}");
    assert_eq!(bin_of(f64::NAN, &c1), 0);
}

fn flowml(a: &[String]) {
    let dir = &a[0];
    let mut rng = Rng(0x243f6a8885a308d3);
    let mut md = String::from("# OI·CVD·가격·거래량 ML 상호작용 탐색 (사전등록 docs/prereg/flow_ml_interaction_20261209.md)\n\n\
        IC = 시험 전체 순위 상관(예측, 앞 h 봉 수익) · [10% 하한] · p = 날 재표집 중 ≤0 비율 · 부분 IC = 다른 모델 예측을 통제한 IC\n\n");
    // (자산, h) → [P1 ic, p, P2 par, p, P3 par, p, 위약 분위, 매매 평균, 양측 p, val P1, val P2]
    let mut res: BTreeMap<(&str, usize), [f64; 11]> = BTreeMap::new();
    for sym in sy() {
        let s = load(&format!("{dir}/b5_{sym}.txt"));
        let fl = fl_of(s);
        let s = &fl.s;
        let n = s.c.len();
        let x: Vec<[f64; NF]> = (0..n).map(|t| {
            let sr = fl.sd_r12[t];
            let r144 = if t >= 144 { s.c[t] / s.c[t - 144] - 1.0 } else { f64::NAN };
            let pos = if t >= 47 { let w = t + 1 - 48..=t; let (hi, lo) = (s.h[w.clone()].iter().copied().fold(f64::MIN, f64::max), s.l[w].iter().copied().fold(f64::MAX, f64::min)); (s.c[t] - lo) / (hi - lo) } else { f64::NAN };
            let o144 = if t >= 144 { (s.oi[t] / s.oi[t - 144] - 1.0) / (fl.sd_d48[t] * 3f64.sqrt()) } else { f64::NAN };
            [fl.r[0][t] / sr, fl.r[1][t] / sr, fl.r[2][t] / sr, r144 / sr, fl.rng48[t] / fl.rq20[t], pos,
             fl.sk[0][t], fl.sk[1][t], fl.sk[2][t], fl.dk[0][t] / fl.sd_d12[t], fl.dk[1][t] / fl.sd_d48[t], o144,
             fl.vk[0][t] / fl.vb6[t], fl.vk[1][t] / fl.vb12[t], s.v[t] / fl.vbar[t]]
        }).collect();
        let t0 = t0_of(sym);
        let (v0, e0, e1) = if is_stock(sym) { (day0(2026, 9, 1), day0(2026, 10, 15), day0(2026, 12, 7)) } else { (day0(2026, 1, 1), day0(2026, 6, 1), day0(2026, 12, 7)) };
        for h in [12usize, 48] {
            let ok = |t: usize| t + h < n && s.c[t].is_finite() && s.c[t + h].is_finite() && fl.sd_r12[t].is_finite() && fl.sd_r12[t] > 0.0;
            let pick = |a: i64, b: i64| -> Vec<usize> { (0..n).filter(|&t| t % 3 == 0 && ok(t) && s.t[t] >= a && s.t[t] < b && s.t[t + h] < b).collect() };
            let (itr, iva, ite) = (pick(t0, v0), pick(v0, e0), pick(e0, e1));
            let cuts: Vec<Vec<f64>> = (0..NF).map(|f| bin_cuts(&itr.iter().map(|&t| x[t][f]).collect::<Vec<_>>())).collect();
            let xb = |ix: &[usize]| -> Vec<[u8; NF]> { ix.iter().map(|&t| { let mut b = [0u8; NF]; for f in 0..NF { b[f] = bin_of(x[t][f], &cuts[f]) } b }).collect() };
            let (btr, bva, bte) = (xb(&itr), xb(&iva), xb(&ite));
            let fwd = |ix: &[usize]| -> Vec<f64> { ix.iter().map(|&t| s.c[t + h] / s.c[t] - 1.0).collect() };
            let (fva, fte) = (fwd(&iva), fwd(&ite));
            let ytr: Vec<f64> = itr.iter().map(|&t| ((s.c[t + h] / s.c[t] - 1.0) / (fl.sd_r12[t] * (h as f64 / 12.0).sqrt())).clamp(-4.0, 4.0)).collect();
            writeln!(md, "## {sym} h{h} ({}분)\n\n행: 학습 {} · 검증 {} · 시험 {} (3봉마다)\n\n| 모델 | 깊이 | 나무 50 · 100 · 200 · 400 · 800 검증 IC |\n|---|---|---|", h * 5, itr.len(), iva.len(), ite.len()).unwrap();
            let all: Vec<usize> = (0..NF).collect();
            // 모델별 고르기 → (검증 IC, 깊이, 나무, 검증 예측, 시험 예측, 나무들)
            let mut sel = |nm: &str, feats: &[usize], depths: &[usize]| {
                let mut best: (f64, usize, usize, Vec<f64>, Vec<f64>, Vec<Vec<Nd>>) = (f64::MIN, 0, 0, vec![], vec![], vec![]);
                for &d in depths {
                    let (o, trees) = boost(&btr, &ytr, feats, d, &CK, &[&bva, &bte]);
                    let ics: Vec<f64> = (0..CK.len()).map(|k| spear(&o[0][k], &fva)).collect();
                    writeln!(md, "| {nm} | {d} | {} |", ics.iter().map(|v| format!("{v:+.4}")).collect::<Vec<_>>().join(" · ")).unwrap();
                    for k in 0..CK.len() { if ics[k] > best.0 { best = (ics[k], d, CK[k], o[0][k].clone(), o[1][k].clone(), trees[..CK[k]].to_vec()) } }
                }
                best
            };
            let full = sel("전체", &all, &[1, 2, 3, 4]);
            let pv = sel("가격·거래량만", &PVF, &[1, 2, 3, 4]);
            let add = sel("덧셈(깊이 1)", &all, &[1]);
            writeln!(md, "\n고른 것: 전체 깊이 {} 나무 {} (검증 {:+.4}) · 가격·거래량만 깊이 {} 나무 {} ({:+.4}) · 덧셈 나무 {} ({:+.4})\n", full.1, full.2, full.0, pv.1, pv.2, pv.0, add.2, add.0).unwrap();
            let day = |ix: &[usize]| -> Vec<i64> { ix.iter().map(|&t| s.t[t] / DAY).collect() };
            let (dte, dva) = (day(&ite), day(&iva));
            let rows = |d: &[i64], p: &[f64], y: &[f64], m: &[f64]| -> Vec<(i64, f64, f64, f64)> { (0..p.len()).map(|i| (d[i], p[i], y[i], m[i])).collect() };
            let stat = |rows: &[(i64, f64, f64, f64)], rng: &mut Rng| {
                let (e, ep, st) = ic_boot(rows, rng);
                let lo = |v: Vec<f64>| { let mut v = v; v.sort_by(f64::total_cmp); (v[((v.len() - 1) as f64 * 0.10).round() as usize], v.iter().filter(|x| **x <= 0.0).count() as f64 / v.len() as f64) };
                let (a, pa) = lo(st.iter().map(|x| x.0).collect());
                let (b, pb) = lo(st.iter().map(|x| x.1).collect());
                (e, a, pa, ep, b, pb)
            };
            let p12 = stat(&rows(&dte, &full.4, &fte, &pv.4), &mut rng);
            let p3 = stat(&rows(&dte, &full.4, &fte, &add.4), &mut rng);
            let v12 = stat(&rows(&dva, &full.3, &fva, &pv.3), &mut rng);
            // 위약: 7일 이상 원형 이동
            let nt = fte.len();
            let real = spear(&full.4, &fte);
            let lo_s = 7 * 96;
            let pl: Vec<f64> = (0..200).map(|k| { let sh = lo_s + k * (nt - 2 * lo_s) / 200; let y2: Vec<f64> = (0..nt).map(|i| fte[(i + sh) % nt]).collect(); spear(&full.4, &y2) }).collect();
            let plq = 100.0 * pl.iter().filter(|v| **v < real).count() as f64 / pl.len() as f64;
            // 매매: 검증 예측 10·90% 분위 문턱
            let mut vs = full.3.clone();
            vs.sort_by(f64::total_cmp);
            let (q10, q90) = (vs[vs.len() / 10], vs[vs.len() * 9 / 10]);
            let (mut tr, mut lg, mut sh) = (vec![], vec![], vec![]);
            mcell(sym, &format!("flowml:h{h}"));
            for (i, &t) in ite.iter().enumerate() {
                let side = if full.4[i] >= q90 { 1.0 } else if full.4[i] <= q10 { -1.0 } else { continue };
                mark(s.t[t] + 300_000, side, f64::NAN);
                if let Some((net, _, _)) = fl_trade(&fl, t, side, FX::Hold(h)) { tr.push((dte[i], net)); if side > 0.0 { lg.push(net) } else { sh.push(net) } }
            }
            mcell_off();
            let mut ud = dte.clone(); ud.dedup();
            let (tm, tq, tp) = boot(&tr, &ud, &mut rng);
            // 10분위 평균 수익(bp)
            let mut ord: Vec<usize> = (0..nt).collect();
            ord.sort_by(|&a, &b| full.4[a].total_cmp(&full.4[b]));
            let dec: Vec<String> = (0..10).map(|k| { let w = &ord[k * nt / 10..(k + 1) * nt / 10]; format!("{:+.1}", w.iter().map(|&i| fte[i]).sum::<f64>() / w.len() as f64 * 1e4) }).collect();
            // 같은 나무 안 피쳐 짝(보조)
            let mut pairs: BTreeMap<(usize, usize), usize> = BTreeMap::new();
            for tr in &full.5 {
                let mut fs: Vec<usize> = tr.iter().filter_map(|nd| if let Nd::Sp(f, ..) = nd { Some(*f) } else { None }).collect();
                fs.sort(); fs.dedup();
                for i in 0..fs.len() { for j in i + 1..fs.len() { *pairs.entry((fs[i], fs[j])).or_default() += 1 } }
            }
            let mut pv2: Vec<((usize, usize), usize)> = pairs.into_iter().collect();
            pv2.sort_by(|a, b| b.1.cmp(&a.1));
            let top: Vec<String> = pv2.iter().take(8).map(|((a, b), c)| format!("{}×{} {c}", FNAME[*a], FNAME[*b])).collect();
            writeln!(md, "| 판정 칸 | 값 |\n|---|---|\n\
                | P1 시험 IC(전체) | {:+.4} [{:+.4}] p {:.3} · 검증 {:+.4} |\n\
                | P2 OI·CVD 몫 = 부분 IC(전체 \\| 가격·거래량만) | {:+.4} [{:+.4}] p {:.3} · 검증 {:+.4} |\n\
                | P3 상호작용 몫 = 부분 IC(전체 \\| 덧셈) | {:+.4} [{:+.4}] p {:.3} |\n\
                | 가격·거래량만 시험 IC | {:+.4} |\n\
                | 위약(7일+ 원형 이동 200) 분위 | {plq:.0} |\n\
                | 매매 10분위 h봉 보유 10bp | {:+.1}bp [{:+.1}, {:+.1}] 양측 p {:.3} · {}건(롱 {} {:+.1} · 숏 {} {:+.1}) |\n\
                | 시험 10분위 평균 앞 수익(bp, 낮음→높음) | {} |\n\
                | 같은 나무 피쳐 짝 상위(보조) | {} |\n",
                p12.0, p12.1, p12.2, v12.0, p12.3, p12.4, p12.5, v12.3, p3.3, p3.4, p3.5, spear(&pv.4, &fte),
                tm, tq[0], tq[1], tp, tr.len(), lg.len(), mean(&lg), sh.len(), mean(&sh), dec.join(" · "), top.join(" · ")).unwrap();
            res.insert((sym, h), [p12.0, p12.2, p12.3, p12.5, p3.3, p3.5, plq, tm, tp, v12.0, v12.3]);
            eprintln!("{sym} h{h} 끝");
        }
    }
    // 판정 (ETH 2칸 · Holm 2)
    let holm = |ps: [f64; 2], a: f64| -> [bool; 2] { let (i, j) = if ps[0] <= ps[1] { (0, 1) } else { (1, 0) }; let mut o = [false; 2]; if ps[i] <= a / 2.0 { o[i] = true; if ps[j] <= a { o[j] = true } } o };
    let e = |h: usize| res[&("ETHUSDT", h)];
    let b = |h: usize| res[&("BTCUSDT", h)];
    let (h1, h2, h3) = (holm([e(12)[1], e(48)[1]], 0.10), holm([e(12)[3], e(48)[3]], 0.10), holm([e(12)[5], e(48)[5]], 0.10));
    let ht = holm([e(12)[8], e(48)[8]], 0.05);
    writeln!(md, "## 판정 (ETH 2칸 · Holm 2)\n\n| 칸 | P1 | P2 OI·CVD 몫 | BTC P1·P2 | 위약 | 예측 엄격 | 예측 후보 | P3 상호작용 | 매매 | 매매 판정 |\n|---|---|---|---|---|---|---|---|---|---|").unwrap();
    for (k, h) in [12usize, 48].iter().enumerate() {
        let (x, y) = (e(*h), b(*h));
        let btc = y[0] > 0.0 && y[2] > 0.0;
        let strict = h1[k] && h2[k] && btc && x[6] >= 90.0;
        let cand = x[0] > 0.0 && x[2] > 0.0 && x[9] > 0.0 && x[10] > 0.0 && btc;
        let tstrict = ht[k] && x[7] > 0.0 && y[7] > 0.0;
        let tcand = x[7] > 0.0 && y[7] > 0.0;
        writeln!(md, "| h{h} | {:+.4} p {:.3} | {:+.4} p {:.3} | {:+.4} · {:+.4} | {:.0} | {} | {} | {:+.4} p {:.3} {} | {:+.1}bp p {:.3} · BTC {:+.1} | {} |",
            x[0], x[1], x[2], x[3], y[0], y[2], x[6], if strict { "**통과**" } else { "✗" }, if cand { "○" } else { "✗" },
            x[4], x[5], if h3[k] { "Holm 통과" } else { "✗" }, x[7], x[8], y[7], if tstrict { "**통과**" } else if tcand { "후보" } else { "✗" }).unwrap();
    }
    mflush();
    std::fs::write(format!("{dir}/zzentry_flowml.md"), &md).unwrap();
    println!("{md}");
}

// ── dir4h: 4시간 방향 매달 최근 1년 재학습 전진 (docs/prereg/dir4h_walkforward_etf_20261209.md) ──
const N4: usize = 24;
const F4: [&str; N4] = ["r12", "r48", "r144", "r288", "r864", "r2016", "−SMA288", "−SMA2016", "위치288", "σ48/σ288", "σ288/30일", "압축",
    "cvd12", "cvd48", "cvd288", "oi48", "oi288", "oi/7일", "거래량48", "상대48", "상대288", "자기−상대288", "UTC시", "주말"];

/// 접두 합(유한 값만)과 유한 개수 -- 창 [t+1-k, t] 평균은 유한 90% 이상일 때만
fn pref(x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (mut s, mut c) = (vec![0.0; x.len() + 1], vec![0.0; x.len() + 1]);
    for i in 0..x.len() { let ok = x[i].is_finite(); s[i + 1] = s[i] + if ok { x[i] } else { 0.0 }; c[i + 1] = c[i] + ok as u8 as f64 }
    (s, c)
}
fn wmean(p: &(Vec<f64>, Vec<f64>), t: usize, k: usize) -> f64 {
    if t + 1 < k { return f64::NAN }
    let c = p.1[t + 1] - p.1[t + 1 - k];
    if c < 0.9 * k as f64 { f64::NAN } else { (p.0[t + 1] - p.0[t + 1 - k]) / c }
}

fn feats4(me: &Fl, ot: &Fl) -> Vec<[f64; N4]> {
    // 서빙과 같은 함수(rtmodel::mfe4h::feats) -- 12-09 옮김 · 옮기기 전후 mfe4h 5종목 출력 같음으로 대조
    let b = |s: &S| rtmodel::mfe4h::Bars { t: s.t.clone(), h: s.h.clone(), l: s.l.clone(), c: s.c.clone(), v: s.v.clone(), tb: s.tb.clone(), oi: s.oi.clone() };
    rtmodel::mfe4h::feats(&b(&me.s), &b(&ot.s))
}

fn dir4h(a: &[String]) {
    let dir = &a[0];
    // 지평 봉(기본 48 = 4시간) · ZZ_DIR_H=3·12 = 15분·1시간 모델(docs/prereg/mfe_rescore_all_20261209.md m_dir15·m_dir1h)
    let hz: usize = std::env::var("ZZ_DIR_H").ok().and_then(|v| v.parse().ok()).unwrap_or(48);
    let cell = if hz == 48 { "dir4h".to_string() } else { format!("m_dir{}", hz * 5) };
    let mut rng = Rng(0x13198a2e03707344);
    let fls: HashMap<&str, Fl> = sy().into_iter().map(|s| (s, fl_of(load(&format!("{dir}/b5_{s}.txt"))))).collect();
    let mut md = String::from("# 4시간 방향 — 매달 최근 1년 재학습 전진 (사전등록 docs/prereg/dir4h_walkforward_etf_20261209.md)\n\n\
        전진 25-08~26-12-06 · 깊이 3·나무 200 고정 · 두 표적(±2 자름·부호) · IC = 전진 전체 순위 상관 · [10% 하한] · 매매 = UTC 4시간 경계 · 단위 bp\n\n");
    let months: Vec<(i64, i64, String)> = (0..17).map(|k| {
        let (y, m) = (2025 + (7 + k) / 12, (7 + k) % 12 + 1);
        let (y2, m2) = (2025 + (8 + k) / 12, (8 + k) % 12 + 1);
        let end = if (y, m) == (2026, 12) { day0(2026, 12, 7) } else { day0(y2, m2, 1) };
        (day0(y, m, 1), end, format!("{y}-{m:02}"))
    }).collect();
    let halves = [("25-08~12", day0(2025, 8, 1), day0(2026, 1, 1)), ("26-01~06", day0(2026, 1, 1), day0(2026, 7, 1)), ("26-07~12", day0(2026, 7, 1), day0(2026, 12, 7))];
    // 자산 → [P1 ic, lo, p, 위약 분위, T1 평균, 2.5, 97.5, p, 모델−롱, 모델−숏, 무작위 분위, 지정가 평균, 기준 r48 IC]
    let mut res: BTreeMap<&str, [f64; 13]> = BTreeMap::new();
    for sym in sy() {
        // 다른 자산: ETH↔BTC · SOXL·SPY → QQQ · QQQ → SPY
        let (me, ot) = (&fls[sym], &fls[match sym { "ETHUSDT" => "BTCUSDT", "BTCUSDT" => "ETHUSDT", "QQQUSDT" => "SPYUSDT", _ => "QQQUSDT" }]);
        let s = &me.s;
        let n = s.c.len();
        let x = feats4(me, ot);
        let t0 = t0_of(sym);
        let ok = |t: usize| t + hz + 1 < n && s.c[t].is_finite() && s.c[t + hz].is_finite() && me.sd_r12[t].is_finite() && me.sd_r12[t] > 0.0;
        let y = |t: usize| s.c[t + hz] / s.c[t] - 1.0;
        let tt: Vec<usize> = (0..n).filter(|&t| t % 3 == 0 && ok(t)).collect();
        let all: Vec<usize> = (0..N4).collect();
        let (mut oos, mut dec): (Vec<(usize, f64)>, Vec<(usize, f64)>) = (vec![], vec![]);
        let mut usage = [0usize; N4];
        let mut mrows: Vec<String> = vec![];
        for (m0, m1, nm) in &months {
            if *m0 - t0 < 60 * DAY { continue } // 주식: 학습 이력 60일 미만 달 건너뜀(ETH·BTC 는 해당 없음)
            let tr: Vec<usize> = tt.iter().copied().filter(|&t| s.t[t] >= t0.max(m0 - 365 * DAY) && s.t[t + hz] < *m0).collect();
            let ev: Vec<usize> = tt.iter().copied().filter(|&t| s.t[t] >= *m0 && s.t[t] < *m1).collect();
            let dc: Vec<usize> = (0..n).filter(|&t| s.t[t] >= *m0 && s.t[t] < *m1 && (s.t[t] / 300_000 + 1) % hz.max(12) as i64 == 0 && ok(t)).collect();
            let cuts: Vec<Vec<f64>> = (0..N4).map(|f| bin_cuts(&tr.iter().map(|&t| x[t][f]).collect::<Vec<_>>())).collect();
            let xb = |ix: &[usize]| -> Vec<[u8; N4]> { ix.iter().map(|&t| { let mut b = [0u8; N4]; for f in 0..N4 { b[f] = bin_of(x[t][f], &cuts[f]) } b }).collect() };
            let (btr, bev, bdc) = (xb(&tr), xb(&ev), xb(&dc));
            let ya: Vec<f64> = tr.iter().map(|&t| (y(t) / (me.sd_r12[t] * 2.0)).clamp(-2.0, 2.0)).collect();
            let yb: Vec<f64> = tr.iter().map(|&t| if y(t) > 0.0 { 1.0 } else if y(t) < 0.0 { -1.0 } else { 0.0 }).collect();
            let (oa, ta) = boost(&btr, &ya, &all, 3, &[200], &[&btr, &bev, &bdc]);
            let (ob, _) = boost(&btr, &yb, &all, 3, &[200], &[&btr, &bev, &bdc]);
            let sdv = |v: &[f64]| { let m = mean(v); (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt() };
            let (sa, sb) = (sdv(&oa[0][0]), sdv(&ob[0][0]));
            let comb = |k: usize| -> Vec<f64> { (0..oa[k][0].len()).map(|i| oa[k][0][i] / sa + ob[k][0][i] / sb).collect() };
            let (pev, pdc) = (comb(1), comb(2));
            for tr in &ta { for nd in tr { if let Nd::Sp(f, ..) = nd { usage[*f] += 1 } } }
            let ic = spear(&pev, &ev.iter().map(|&t| y(t)).collect::<Vec<_>>());
            mrows.push(format!("{nm} {ic:+.3}({})", tr.len()));
            oos.extend(ev.iter().copied().zip(pev));
            dec.extend(dc.iter().copied().zip(pdc));
        }
        // P1 · 기준선 · 위약
        let rows: Vec<(i64, f64, f64, f64)> = oos.iter().map(|&(t, p)| (s.t[t] / DAY, p, y(t), x[t][1])).collect();
        let (e, _, st) = ic_boot(&rows, &mut rng);
        let mut bs: Vec<f64> = st.iter().map(|v| v.0).collect();
        bs.sort_by(f64::total_cmp);
        let (lo, p1) = (bs[((bs.len() - 1) as f64 * 0.10).round() as usize], bs.iter().filter(|v| **v <= 0.0).count() as f64 / bs.len() as f64);
        let (pp, yy): (Vec<f64>, Vec<f64>) = rows.iter().map(|r| (r.1, r.2)).unzip();
        let nt = yy.len();
        let pl: Vec<f64> = (0..200).map(|k| { let sh = 672 + k * (nt - 1344) / 200; spear(&pp, &(0..nt).map(|i| yy[(i + sh) % nt]).collect::<Vec<_>>()) }).collect();
        let plq = 100.0 * pl.iter().filter(|v| **v < e).count() as f64 / 200.0;
        let base48 = spear(&rows.iter().map(|r| r.3).collect::<Vec<_>>(), &yy);
        let base288 = spear(&oos.iter().map(|&(t, _)| x[t][3]).collect::<Vec<_>>(), &yy);
        // 매매: 문턱 = 이전 달까지의 전진 예측 10·90% 분위
        let (mut tr_net, mut tr_c, mut lg, mut sh, mut sides): (Vec<(i64, f64)>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<(i64, f64, f64)>) = (vec![], vec![], vec![], vec![], vec![]);
        for &(t, p) in &dec {
            let mut prior: Vec<f64> = oos.iter().filter(|(u, _)| s.t[*u] < months.iter().find(|m| s.t[t] >= m.0 && s.t[t] < m.1).unwrap().0).map(|v| v.1).collect();
            if prior.len() < 100 { continue }
            prior.sort_by(f64::total_cmp);
            let (q10, q90) = (prior[prior.len() / 10], prior[prior.len() * 9 / 10]);
            let side = if p >= q90 { 1.0 } else if p <= q10 { -1.0 } else { continue };
            mcell(sym, &cell);
            mark(s.t[t] + 300_000, side, f64::NAN);
            mcell_off();
            let (Some(a), Some(l), Some(sv)) = (fl_trade(me, t, side, FX::Hold(48)), fl_trade(me, t, 1.0, FX::Hold(48)), fl_trade(me, t, -1.0, FX::Hold(48))) else { continue };
            tr_net.push((s.t[t] / DAY, a.0));
            if let Some(c) = a.1 { tr_c.push(c) }
            lg.push(l.0); sh.push(sv.0);
            sides.push((s.t[t] / DAY, l.0, sv.0));
        }
        let mut ud: Vec<i64> = dec.iter().map(|&(t, _)| s.t[t] / DAY).collect();
        ud.dedup();
        let (tm, tq, tp) = boot(&tr_net, &ud, &mut rng);
        let rnd: Vec<f64> = (0..1000).map(|_| mean(&sides.iter().map(|v| if rng.next(2) == 0 { v.1 } else { v.2 }).collect::<Vec<_>>())).collect();
        let rq = 100.0 * rnd.iter().filter(|v| **v < tm).count() as f64 / 1000.0;
        let (ml, ms) = (tm - mean(&lg), tm - mean(&sh));
        // 반기·10분위·피쳐
        let half: Vec<String> = halves.iter().map(|(nm, a, b)| {
            let r: Vec<&(i64, f64, f64, f64)> = rows.iter().filter(|r| r.0 * DAY >= *a && r.0 * DAY < *b).collect();
            let tn: Vec<f64> = tr_net.iter().filter(|v| v.0 * DAY >= *a && v.0 * DAY < *b).map(|v| v.1).collect();
            format!("{nm} IC {:+.3} · 매매 {:+.1}bp({}건)", spear(&r.iter().map(|v| v.1).collect::<Vec<_>>(), &r.iter().map(|v| v.2).collect::<Vec<_>>()), mean(&tn), tn.len())
        }).collect();
        let mut ord: Vec<usize> = (0..nt).collect();
        ord.sort_by(|&a, &b| pp[a].total_cmp(&pp[b]));
        let decs: Vec<String> = (0..10).map(|k| { let w = &ord[k * nt / 10..(k + 1) * nt / 10]; format!("{:+.1}", w.iter().map(|&i| yy[i]).sum::<f64>() / w.len() as f64 * 1e4) }).collect();
        let mut fu: Vec<(usize, usize)> = usage.iter().copied().enumerate().collect();
        fu.sort_by(|a, b| b.1.cmp(&a.1));
        writeln!(md, "## {sym}\n\n| 항목 | 값 |\n|---|---|\n\
            | P1 전진 IC (행 {nt}) | {e:+.4} [{lo:+.4}] p {p1:.3} |\n\
            | 위약(7일+ 원형 이동 200) 분위 | {plq:.0} |\n\
            | 기준선 IC r48 · r288 (모델 없음) | {base48:+.4} · {base288:+.4} |\n\
            | T1 매매 10bp (UTC 4시간 경계 상·하위 10%) | {tm:+.1}bp [{:+.1}, {:+.1}] 양측 p {tp:.3} · {}건 |\n\
            | 모델−롱 · 모델−숏 (같은 봉) | {ml:+.1} · {ms:+.1} |\n\
            | 무작위 방향 1,000회 대비 분위 | {rq:.1} |\n\
            | 지정가 경로(관통 체결만 · 5bp) | {:+.1}bp ({}건) |\n\
            | 반기 | {} |\n\
            | 달별 IC(학습 행) | {} |\n\
            | 전진 10분위 평균 4시간 수익(bp) | {} |\n\
            | 분기 많이 쓴 피쳐 | {} |\n",
            tq[0], tq[1], tr_net.len(), mean(&tr_c), tr_c.len(), half.join(" · "), mrows.join(" · "), decs.join(" · "),
            fu.iter().take(10).map(|(f, c)| format!("{} {c}", F4[*f])).collect::<Vec<_>>().join(" · ")).unwrap();
        res.insert(sym, [e, lo, p1, plq, tm, tq[0], tq[1], tp, ml, ms, rq, mean(&tr_c), base48]);
        eprintln!("{sym} 끝");
    }
    let (e, b) = (res["ETHUSDT"], res["BTCUSDT"]);
    let pred_strict = e[1] > 0.0 && b[0] > 0.0 && e[3] >= 90.0;
    let trade_strict = e[5] > 0.0 && b[4] > 0.0 && e[8] > 0.0 && e[9] > 0.0 && e[10] >= 95.0;
    let trade_cand = e[11] > 0.0 && b[11] > 0.0;
    writeln!(md, "## 판정 (ETH · BTC 는 재현 조건)\n\n| 칸 | ETH | BTC | 판정 |\n|---|---|---|---|\n\
        | P1 예측 IC | {:+.4} [{:+.4}] · 위약 {:.0} | {:+.4} | {} |\n\
        | T1 매매 10bp | {:+.1} [{:+.1}, {:+.1}] · −롱 {:+.1} · −숏 {:+.1} · 무작위 {:.0} | {:+.1} | {} |\n\
        | 지정가 후보 | {:+.1} | {:+.1} | {} |",
        e[0], e[1], e[3], b[0], if pred_strict { "**엄격 통과**" } else { "✗" },
        e[4], e[5], e[6], e[8], e[9], e[10], b[4], if trade_strict { "**엄격 통과**" } else { "✗" },
        e[11], b[11], if trade_cand { "○ 후보" } else { "✗" }).unwrap();
    mflush();
    std::fs::write(format!("{dir}/zzentry_dir4h.md"), &md).unwrap();
    println!("{md}");
}

// ── macroml: dir4h 24피쳐 + 매크로 10종 1시간봉 20피쳐 증분 (docs/prereg/macro_ml_dir4h_20261212.md) ──
const MAC: [&str; 10] = ["GC", "SI", "CL", "NQ", "ES", "VIX", "DXY", "ZN", "JPY", "KRW"];
const NX: usize = N4 + 20;
const HOUR: i64 = 3_600_000;

/// 야후 1시간봉 «시작 ms 종가» → (쓸 수 있는 시각 = 시작 + 1시간 + 15분, 종가) -- 15분 = 실시간 지연 여유
fn load_mac(path: &str) -> Vec<(i64, f64)> {
    std::fs::read_to_string(path).unwrap().lines().map(|l| { let mut x = l.split(' '); (x.next().unwrap().parse::<i64>().unwrap() + HOUR + 900_000, x.next().unwrap().parse().unwrap()) }).collect()
}
/// 시각 t 에 알려진 마지막 종가(없으면 NaN)
fn mac_at(m: &[(i64, f64)], t: i64) -> f64 { let k = m.partition_point(|v| v.0 <= t); if k == 0 { f64::NAN } else { m[k - 1].1 } }
/// 봉 마감 시각(열림 + 5분)에 알려진 매크로 20열(종목마다 4시간·24시간 로그 수익) · lag = 위약 밀기(0 = 실제)
/// wins[j] = 종목 j 의 월물 교체 구간 -- 그 안이면 두 열 NaN(12-13 자료 검증: 야후 연속 선물이 교체 때 0.6~4.8% 튐)
fn mac_feats(mac: &[Vec<(i64, f64)>], wins: &[Vec<(i64, i64)>], ts: &[i64], lag: i64) -> Vec<[f64; 20]> {
    ts.iter().map(|&t0| {
        let t = t0 + M5 - lag;
        let mut r = [f64::NAN; 20];
        for (j, m) in mac.iter().enumerate() {
            if wins[j].iter().any(|w| t > w.0 && t <= w.1) { continue }
            let c = mac_at(m, t); r[2 * j] = (c / mac_at(m, t - 4 * HOUR)).ln(); r[2 * j + 1] = (c / mac_at(m, t - DAY)).ln()
        }
        r
    }).collect()
}
fn rawpairs(p: &str) -> Vec<(i64, f64)> { std::fs::read_to_string(p).unwrap().lines().map(|l| { let mut x = l.split(' '); (x.next().unwrap().parse().unwrap(), x.next().unwrap().parse().unwrap()) }).collect() }
/// ETF 1시간봉 끝: 다음 봉이 +1시간이면 +1시간, 아니면(그날 마지막 · 30분 봉) +30분 → (끝, 종가, 그날 마지막)
fn etf_ends(e: &[(i64, f64)]) -> Vec<(i64, f64, bool)> { (0..e.len()).map(|k| { let full = k + 1 < e.len() && e[k + 1].0 - e[k].0 == HOUR; (e[k].0 + if full { HOUR } else { HOUR / 2 }, e[k].1, !full) }).collect() }
/// 선물·짝 ETF 16시 ET 일간 로그 수익(선물 봉 시작 = 끝 − 1시간 + sh) → (ETF, 선물, 앞 날 끝, 이날 끝)
fn daily_pair(mdir: &str, f: &str, etf: &str, sh: i64) -> (Vec<f64>, Vec<f64>, Vec<i64>, Vec<i64>) {
    let fm: HashMap<i64, f64> = rawpairs(&format!("{mdir}/mac_{f}.txt")).into_iter().collect();
    let e: Vec<(i64, f64)> = etf_ends(&rawpairs(&format!("{mdir}/etf_{etf}.txt"))).into_iter().filter(|v| v.2).map(|v| (v.0, v.1)).collect();
    let mut o = (vec![], vec![], vec![], vec![]);
    for k in 1..e.len() {
        let (Some(a), Some(b)) = (fm.get(&(e[k - 1].0 - HOUR + sh)), fm.get(&(e[k].0 - HOUR + sh))) else { continue };
        o.0.push((e[k].1 / e[k - 1].1).ln()); o.1.push((b / a).ln()); o.2.push(e[k - 1].0); o.3.push(e[k].0);
    }
    o
}
const ROLL_PAIR: [(&str, &str); 5] = [("NQ", "QQQ"), ("ES", "SPY"), ("GC", "GLD"), ("SI", "SLV"), ("CL", "USO")];
/// 월물 교체 구간: 선물 − 기울기·ETF 일간 잔차가 6 MAD 넘고 40bp 이상인 날 → (앞 날 16시, 이날 16시 + 24시간] (24시간 수익 창까지 덮음)
/// ponytail: 교체 시각을 정확히 못 집어 하루+24시간을 통째로 가림 · ETF 휴장일 교체는 다음 날 잔차로 잡힘 -- 정확히 하려면 월물별 원자료(유료)
fn roll_wins(mdir: &str) -> Vec<Vec<(i64, i64)>> {
    MAC.iter().map(|m| {
        let Some(&(_, etf)) = ROLL_PAIR.iter().find(|p| p.0 == *m) else { return vec![] };
        let (x, y, e0, e1) = daily_pair(mdir, m, etf, 0);
        let beta = { let (mx, my) = (mean(&x), mean(&y)); x.iter().zip(&y).map(|(a, b)| (a - mx) * (b - my)).sum::<f64>() / x.iter().map(|a| (a - mx).powi(2)).sum::<f64>() };
        let res: Vec<f64> = (0..x.len()).map(|i| (y[i] - beta * x[i]) * 1e4).collect();
        let med = median(&res);
        let mad = median(&res.iter().map(|v| (v - med).abs()).collect::<Vec<_>>()) * 1.4826;
        (0..res.len()).filter(|&i| (res[i] - med).abs() > 6.0 * mad && res[i].abs() >= 40.0).map(|i| (e0[i], e1[i] + DAY)).collect()
    }).collect()
}
/// 짝 IC 차 IC(pb,y) − IC(pa,y) · 같은 날 블록을 함께 재표집 → (차, 10% 하한, 90% 상한, p(≤0)) -- 행은 날 순서
fn dic_boot(rows: &[(i64, f64, f64, f64)], rng: &mut Rng) -> (f64, f64, f64, f64) {
    use crate::optfree::ranks;
    let col = |k: usize| ranks(&rows.iter().map(|r| [r.1, r.2, r.3][k]).collect::<Vec<_>>());
    let (ra, rb, ry) = (col(0), col(1), col(2));
    let mut by: Vec<[f64; 9]> = vec![];
    let mut last = i64::MIN;
    for (k, r) in rows.iter().enumerate() {
        if r.0 != last { by.push([0.0; 9]); last = r.0 }
        let (a, b, y) = (ra[k], rb[k], ry[k]);
        for (j, v) in [1.0, a, b, y, a * a, b * b, y * y, a * y, b * y].iter().enumerate() { by.last_mut().unwrap()[j] += v }
    }
    let d = |s: &[f64; 9]| {
        let c = |x: usize, xx: usize, xy: usize| (s[xy] - s[x] * s[3] / s[0]) / ((s[xx] - s[x] * s[x] / s[0]) * (s[6] - s[3] * s[3] / s[0])).sqrt();
        c(2, 5, 8) - c(1, 4, 7)
    };
    let tot = by.iter().fold([0.0; 9], |mut a, b| { for j in 0..9 { a[j] += b[j] } a });
    let mut st: Vec<f64> = (0..NB).map(|_| { let mut a = [0.0; 9]; for _ in 0..by.len() { let b = by[rng.next(by.len())]; for j in 0..9 { a[j] += b[j] } } d(&a) }).collect();
    st.sort_by(f64::total_cmp);
    (d(&tot), st[NB / 10], st[NB * 9 / 10], st.iter().filter(|x| **x <= 0.0).count() as f64 / NB as f64)
}

fn macroml(a: &[String]) {
    let (dir, mdir) = (&a[0], &a[1]);
    let mut rng = Rng(0x5be0cd19137e2179);
    let mac: Vec<Vec<(i64, f64)>> = MAC.iter().map(|m| load_mac(&format!("{mdir}/mac_{m}.txt"))).collect();
    let wins = roll_wins(mdir);
    let fls: HashMap<&str, Fl> = SYM5.iter().map(|&s| (s, fl_of(load(&format!("{dir}/b5_{s}.txt"))))).collect();
    let mut md = String::from("# 4시간 방향 ML + 매크로 10종 — 있음 vs 없음 (사전등록 docs/prereg/macro_ml_dir4h_20261212.md)\n\n");
    // 시각 트립와이어: 야후 NQ·ES 1시간 수익 ↔ 바이낸스 QQQ·SPY 같은 시간(밀기 −1·0·+1시간) -- 0 이 최대가 아니면 중단
    for (mi, sym) in [(3usize, "QQQUSDT"), (4, "SPYUSDT")] {
        let s = &fls[sym].s;
        let px = |x: i64| { let k = s.t.partition_point(|v| *v < x - M5); if k < s.t.len() && s.t[k] == x - M5 { s.c[k] } else { f64::NAN } };
        let m = &mac[mi];
        let cs: Vec<f64> = [-HOUR, 0, HOUR].iter().map(|&lag| {
            let (mut u, mut w) = (vec![], vec![]);
            for k in 1..m.len() {
                let st = m[k].0 - HOUR - 900_000;
                if m[k].0 - m[k - 1].0 != HOUR || st < s.t[0] { continue }
                let q = (px(st + HOUR + lag) / px(st + lag)).ln();
                if q.is_finite() { u.push((m[k].1 / m[k - 1].1).ln()); w.push(q) }
            }
            spear(&u, &w)
        }).collect();
        writeln!(md, "- 시각 트립와이어 {} ↔ {sym}: 밀기 −1h {:+.3} · 0 {:+.3} · +1h {:+.3}", MAC[mi], cs[0], cs[1], cs[2]).unwrap();
        assert!(cs[1] > cs[0] && cs[1] > cs[2], "매크로 시각 어긋남");
    }
    let months: Vec<(i64, i64, String)> = (0..17).map(|k| {
        let (y, m) = (2025 + (7 + k) / 12, (7 + k) % 12 + 1);
        let (y2, m2) = (2025 + (8 + k) / 12, (8 + k) % 12 + 1);
        (day0(y, m, 1), if (y, m) == (2026, 12) { day0(2026, 12, 7) } else { day0(y2, m2, 1) }, format!("{y}-{m:02}"))
    }).collect();
    let plant_rho: f64 = std::env::var("ZZ_PLANT").ok().and_then(|v| v.parse().ok()).unwrap_or(0.03);
    let variants = ["A 없음(24)", "B 매크로(44)", "P28 위약 28일 밀기", "P56 위약 56일 밀기", "P84 위약 84일 밀기", "PL1 심은 신호", "PL2 심은 신호", "PL3 심은 신호"];
    // 자산 → 변형별 (IC, ΔIC vs A (차, 하한, 상한, p), 매매 (평균, 2.5, 97.5, p, 건수, −롱, −숏, 무작위 분위))
    let mut res: BTreeMap<&str, Vec<(f64, (f64, f64, f64, f64), [f64; 8])>> = BTreeMap::new();
    for sym in SYM5 {
        let (me, ot) = (&fls[sym], &fls[match sym { "ETHUSDT" => "BTCUSDT", "BTCUSDT" => "ETHUSDT", "QQQUSDT" => "SPYUSDT", _ => "QQQUSDT" }]);
        let s = &me.s;
        let n = s.c.len();
        let base = feats4(me, ot);
        let t0 = t0_of(sym);
        let ok = |t: usize| t + 49 < n && s.c[t].is_finite() && s.c[t + 48].is_finite() && me.sd_r12[t].is_finite() && me.sd_r12[t] > 0.0;
        let y = |t: usize| s.c[t + 48] / s.c[t] - 1.0;
        let tt: Vec<usize> = (0..n).filter(|&t| t % 3 == 0 && ok(t)).collect();
        let mk = |lag: i64| -> Vec<[f64; NX]> {
            let m = mac_feats(&mac, &wins, &s.t, lag);
            (0..n).map(|t| { let mut r = [0.0; NX]; r[..N4].copy_from_slice(&base[t]); r[N4..].copy_from_slice(&m[t]); r }).collect()
        };
        let real = mk(0);
        // 매달 최근 1년 재학습 전진 -- dir4h 와 같은 식(깊이 3 · 나무 200 · 두 표적)
        let wf = |x: &[[f64; NX]], nf: usize| -> (Vec<(usize, f64)>, Vec<(usize, f64)>) {
            let fs: Vec<usize> = (0..nf).collect();
            let (mut oos, mut dec) = (vec![], vec![]);
            for (m0, m1, _) in &months {
                if *m0 - t0 < 60 * DAY { continue }
                let tr: Vec<usize> = tt.iter().copied().filter(|&t| s.t[t] >= t0.max(m0 - 365 * DAY) && s.t[t + 48] < *m0).collect();
                let ev: Vec<usize> = tt.iter().copied().filter(|&t| s.t[t] >= *m0 && s.t[t] < *m1).collect();
                let dc: Vec<usize> = (0..n).filter(|&t| s.t[t] >= *m0 && s.t[t] < *m1 && (s.t[t] / M5 + 1) % 48 == 0 && ok(t)).collect();
                let cuts: Vec<Vec<f64>> = (0..NX).map(|f| if f < nf { bin_cuts(&tr.iter().map(|&t| x[t][f]).collect::<Vec<_>>()) } else { vec![] }).collect();
                let xb = |ix: &[usize]| -> Vec<[u8; NX]> { ix.iter().map(|&t| { let mut b = [0u8; NX]; for f in 0..nf { b[f] = bin_of(x[t][f], &cuts[f]) } b }).collect() };
                let (btr, bev, bdc) = (xb(&tr), xb(&ev), xb(&dc));
                let ya: Vec<f64> = tr.iter().map(|&t| (y(t) / (me.sd_r12[t] * 2.0)).clamp(-2.0, 2.0)).collect();
                let yb: Vec<f64> = tr.iter().map(|&t| y(t).signum() * (y(t) != 0.0) as u8 as f64).collect();
                let (oa, _) = boost(&btr, &ya, &fs, 3, &[200], &[&btr, &bev, &bdc]);
                let (ob, _) = boost(&btr, &yb, &fs, 3, &[200], &[&btr, &bev, &bdc]);
                let sdv = |v: &[f64]| { let m = mean(v); (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt() };
                let (sa, sb) = (sdv(&oa[0][0]), sdv(&ob[0][0]));
                let comb = |k: usize| -> Vec<f64> { (0..oa[k][0].len()).map(|i| oa[k][0][i] / sa + ob[k][0][i] / sb).collect() };
                oos.extend(ev.iter().copied().zip(comb(1)));
                dec.extend(dc.iter().copied().zip(comb(2)));
            }
            (oos, dec)
        };
        // 매매: dir4h T1 과 같음(UTC 4시간 경계 · 이전 달까지 전진 예측 10·90% 분위 · 48봉 보유 · 10bp)
        let trade = |oos: &[(usize, f64)], dec: &[(usize, f64)], rng: &mut Rng| -> [f64; 8] {
            let (mut net, mut lg, mut sh, mut sides) = (vec![], vec![], vec![], vec![]);
            for &(t, p) in dec {
                let m0 = months.iter().find(|m| s.t[t] >= m.0 && s.t[t] < m.1).unwrap().0;
                let mut prior: Vec<f64> = oos.iter().filter(|(u, _)| s.t[*u] < m0).map(|v| v.1).collect();
                if prior.len() < 100 { continue }
                prior.sort_by(f64::total_cmp);
                let side = if p >= prior[prior.len() * 9 / 10] { 1.0 } else if p <= prior[prior.len() / 10] { -1.0 } else { continue };
                let (Some(a), Some(l), Some(sv)) = (fl_trade(me, t, side, FX::Hold(48)), fl_trade(me, t, 1.0, FX::Hold(48)), fl_trade(me, t, -1.0, FX::Hold(48))) else { continue };
                net.push((s.t[t] / DAY, a.0)); lg.push(l.0); sh.push(sv.0); sides.push((l.0, sv.0));
            }
            if net.is_empty() { return [f64::NAN; 8] }
            let mut ud: Vec<i64> = dec.iter().map(|&(t, _)| s.t[t] / DAY).collect();
            ud.dedup();
            let (tm, tq, tp) = boot(&net, &ud, rng);
            let rq = 100.0 * (0..1000).filter(|_| mean(&sides.iter().map(|v| if rng.next(2) == 0 { v.0 } else { v.1 }).collect::<Vec<_>>()) < tm).count() as f64 / 1000.0;
            [tm, tq[0], tq[1], tp, net.len() as f64, tm - mean(&lg), tm - mean(&sh), rq]
        };
        let mut out: Vec<(Vec<(usize, f64)>, Vec<(usize, f64)>)> = vec![wf(&real, N4), wf(&real, NX)];
        for d in [28, 56, 84] { out.push(wf(&mk(d * DAY), NX)) }
        // 검정력 대조: 매크로 첫 열(금 4시간)을 «앞 4시간 수익과 상관 ρ» 인 가짜 열로 바꿈 -- 미래를 담은 열이라 판정에 안 씀
        for k in 0..3u64 {
            let mut r2 = Rng(0x9e3779b97f4a7c15 ^ k.wrapping_mul(0x2545f4914f6cdd1d));
            let mut g = || { let u = (r2.next(1 << 30) as f64 + 0.5) / (1u64 << 30) as f64; let v = (r2.next(1 << 30) as f64 + 0.5) / (1u64 << 30) as f64; (-2.0 * u.ln()).sqrt() * (6.283185307179586 * v).cos() };
            let mut x = real.clone();
            for t in 0..n { x[t][N4] = if ok(t) { plant_rho * (y(t) / (me.sd_r12[t] * 2.0)).clamp(-3.0, 3.0) + (1.0 - plant_rho * plant_rho).sqrt() * g() } else { f64::NAN } }
            out.push(wf(&x, NX));
        }
        let ya: Vec<f64> = out[0].0.iter().map(|&(t, _)| y(t)).collect();
        let mut v = vec![];
        for (k, (oos, dec)) in out.iter().enumerate() {
            assert!(oos.iter().map(|o| o.0).eq(out[0].0.iter().map(|o| o.0)));
            let rows: Vec<(i64, f64, f64, f64)> = (0..oos.len()).map(|i| (s.t[oos[i].0] / DAY, out[0].0[i].1, oos[i].1, ya[i])).collect();
            let ic = spear(&oos.iter().map(|o| o.1).collect::<Vec<_>>(), &ya);
            let d = if k == 0 { (0.0, 0.0, 0.0, 1.0) } else { dic_boot(&rows, &mut rng) };
            v.push((ic, d, if k < 2 { trade(oos, dec, &mut rng) } else { [f64::NAN; 8] }));
        }
        writeln!(md, "\n## {sym} (전진 행 {})\n\n| 변형 | IC | ΔIC vs A [10%, 90%] p(≤0) | 매매 10bp 평균 [2.5, 97.5] p · 건 · −롱 · −숏 · 무작위 분위 |\n|---|---|---|---|", ya.len()).unwrap();
        for (k, (ic, d, tr)) in v.iter().enumerate() {
            let tcol = if tr[0].is_finite() { format!("{:+.1} [{:+.1}, {:+.1}] p {:.3} · {} · {:+.1} · {:+.1} · {:.0}", tr[0], tr[1], tr[2], tr[3], tr[4], tr[5], tr[6], tr[7]) } else { "-".into() };
            writeln!(md, "| {} | {ic:+.4} | {} | {tcol} |", variants[k], if k == 0 { "-".into() } else { format!("{:+.4} [{:+.4}, {:+.4}] {:.3}", d.0, d.1, d.2, d.3) }).unwrap();
        }
        res.insert(sym, v);
        eprintln!("{sym} 끝");
    }
    // 판정 (사전등록 §주 판정)
    let e = &res["ETHUSDT"];
    let others: Vec<&str> = SYM5[1..].to_vec();
    let rep_ic = others.iter().filter(|s| res[*s][1].1 .0 > 0.0).count();
    let rep_tr = others.iter().filter(|s| res[*s][1].2[0] > 0.0).count();
    let pmax = (2..5).map(|k| e[k].1 .0).fold(f64::MIN, f64::max);
    let power = (5..8).filter(|&k| e[k].1 .1 > 0.0).count();
    let p1 = e[1].1 .1 > 0.0 && e[1].1 .0 > pmax && rep_ic >= 3;
    let p1c = e[1].1 .0 > 0.0 && e[1].1 .0 > (2..5).map(|k| e[k].1 .0).sum::<f64>() / 3.0 && rep_ic >= 3;
    let t = e[1].2;
    let t1 = t[1] > 0.0 && t[5] > 0.0 && t[6] > 0.0 && t[7] >= 95.0 && rep_tr >= 3;
    writeln!(md, "\n## 판정 (ETH 주 · 나머지 4종목 재현 ≥3/4)\n\n| 칸 | 값 | 판정 |\n|---|---|---|\n\
        | P1 ΔIC(B−A) | {:+.4} [10% {:+.4}] · 위약 최대 {pmax:+.4} · 재현 {rep_ic}/4 | {} |\n\
        | 검정력(심은 ρ {plant_rho}) | ETH 하한 > 0: {power}/3 | {} |\n\
        | T1 B 매매 10bp | {:+.1} [{:+.1}, {:+.1}] · −롱 {:+.1} · −숏 {:+.1} · 무작위 {:.0} · 재현 {rep_tr}/4 | {} |",
        e[1].1 .0, e[1].1 .1, if p1 { "**엄격 통과**" } else if p1c { "○ 후보" } else if power < 2 { "판정 불가(검정력 부족)" } else { "✗" },
        if power >= 2 { "충분" } else { "부족" },
        t[0], t[1], t[2], t[5], t[6], t[7], if t1 { "**엄격 통과**" } else { "✗" }).unwrap();
    std::fs::write(format!("{dir}/macroml.md"), &md).unwrap();
    println!("{md}");
}

/// macrocheck <b5 폴더> <매크로 폴더> -- macroml 전 자료 검증(사용자 «나스닥·S&P 는 바이낸스 데이터라 정확하지 않을 것 · 데이터 먼저 검증»)
/// A 바이낸스 주식 선물(QQQ·SPY·SOXL USDT) ↔ 실제 ETF(야후 1시간봉, 정규장) · B 야후 연속 선물 ↔ 짝 ETF 16시 마감 일간 · C 빈 시간·중복·튀기
fn macrocheck(a: &[String]) {
    let (dir, mdir) = (&a[0], &a[1]);
    let raw = rawpairs;
    let ds = |ms: i64| { let (y, m, d) = rtbase::civil_from_days(ms.div_euclid(DAY)); format!("{y}-{m:02}-{d:02}") };
    let q = |v: &mut Vec<f64>, p: f64| -> f64 { if v.is_empty() { return f64::NAN } v.sort_by(f64::total_cmp); v[((v.len() - 1) as f64 * p).round() as usize] };
    let pear = |x: &[f64], y: &[f64]| { let (mx, my) = (mean(x), mean(y)); let (mut a, mut b, mut c) = (0.0, 0.0, 0.0); for i in 0..x.len() { a += (x[i] - mx) * (y[i] - my); b += (x[i] - mx).powi(2); c += (y[i] - my).powi(2) } (a / (b * c).sqrt(), a / c) };
    // ETF 봉 끝: 다음 봉이 +1시간이면 +1시간, 아니면(그날 마지막 · 30분 봉) +30분
    let ends = etf_ends;
    let mut md = String::from("# macroml 자료 검증 (2026-12-12)\n\n## A. 바이낸스 주식 선물 ↔ 실제 ETF (야후 1시간봉 · 정규장)\n\n| 종목 | 비교 봉 | 가격 차 중앙 [5%, 95%] bp | \\|차\\| 99% · >50bp · >100bp | 시간 수익 상관 · 기울기 · 차이 σ bp | 밤사이(16시→다음 날 10:30) 상관 · 차이 σ bp | 5분봉 빠짐 · 거래량 0 정규장 / 장외 |\n|---|---|---|---|---|---|---|\n");
    let mut monthly = String::new();
    for (sym, etf) in [("QQQUSDT", "QQQ"), ("SPYUSDT", "SPY"), ("SOXLUSDT", "SOXL")] {
        let s = load(&format!("{dir}/b5_{sym}.txt"));
        let px = |x: i64| { let k = s.t.partition_point(|v| *v < x - M5); if k < s.t.len() && s.t[k] == x - M5 { s.c[k] } else { f64::NAN } };
        let e = ends(&raw(&format!("{mdir}/etf_{etf}.txt")));
        let (mut dev, mut by_m): (Vec<f64>, BTreeMap<String, Vec<f64>>) = (vec![], BTreeMap::new());
        let (mut re, mut rb, mut oe, mut ob) = (vec![], vec![], vec![], vec![]);
        for k in 0..e.len() {
            let b = px(e[k].0);
            if !b.is_finite() { continue }
            let d = (b / e[k].1 - 1.0) * 1e4;
            dev.push(d);
            by_m.entry(ds(e[k].0)[..7].to_string()).or_default().push(d);
            if k == 0 { continue }
            let b0 = px(e[k - 1].0);
            if !b0.is_finite() { continue }
            let (x, y) = ((e[k].1 / e[k - 1].1).ln(), (b / b0).ln());
            if e[k].0 - e[k - 1].0 == HOUR { re.push(x); rb.push(y) } else if e[k - 1].2 && e[k].0 - e[k - 1].0 < 4 * DAY { oe.push(x); ob.push(y) }
        }
        let mut ad: Vec<f64> = dev.iter().map(|v| v.abs()).collect();
        let (c1, b1) = pear(&rb, &re);
        let (c2, _) = pear(&ob, &oe);
        let sdd = |x: &[f64], y: &[f64]| { let d: Vec<f64> = x.iter().zip(y).map(|(a, b)| (a - b) * 1e4).collect(); let m = mean(&d); (d.iter().map(|v| (v - m).powi(2)).sum::<f64>() / d.len() as f64).sqrt() };
        // 빠진 5분봉 · 거래량 0 (정규장 = ETF 봉 구간 안)
        let miss: i64 = s.t.windows(2).map(|w| (w[1] - w[0]) / M5 - 1).sum();
        let rth = |t: i64| { let k = e.partition_point(|v| v.0 <= t); k < e.len() && t >= e[k].0 - if e[k].2 { HOUR / 2 } else { HOUR } };
        let (mut z, mut zn) = ([0.0; 2], [0.0; 2]);
        for i in 0..s.t.len() { let r = if rth(s.t[i]) { 0 } else { 1 }; zn[r] += 1.0; if s.v[i] == 0.0 { z[r] += 1.0 } }
        let (mut d1, mut d2) = (dev.clone(), dev.clone());
        writeln!(md, "| {sym}↔{etf} | {} ({} ~ {}) | {:+.1} [{:+.1}, {:+.1}] | {:.0} · {} · {} | {c1:.3} · {b1:.2} · {:.1} ({}) | {c2:.3} · {:.1} ({}) | {miss} · {:.1}% / {:.1}% |",
            dev.len(), ds(s.t[0]), ds(*s.t.last().unwrap()), q(&mut d1, 0.5), q(&mut d2, 0.05), q(&mut dev.clone(), 0.95), q(&mut ad, 0.99), ad.iter().filter(|v| **v > 50.0).count(), ad.iter().filter(|v| **v > 100.0).count(),
            sdd(&rb, &re), re.len(), sdd(&ob, &oe), oe.len(), 100.0 * z[0] / zn[0], 100.0 * z[1] / zn[1]).unwrap();
        writeln!(monthly, "- {sym} 달별 가격 차 중앙(bp): {}", by_m.iter_mut().map(|(m, v)| format!("{} {:+.0}", &m[2..], q(v, 0.5))).collect::<Vec<_>>().join(" · ")).unwrap();
    }
    md.push_str(&monthly);
    // B. 야후 연속 선물 ↔ 짝 ETF: ETF 그날 마지막 봉 끝(16시 ET) 기준 일간 수익 · 선물 봉 시작 = 끝 − 1시간 (+ 밀기 ±1시간 = 시각 검사)
    md.push_str("\n## B. 야후 연속 선물 ↔ 짝 ETF (16시 ET 일간 수익)\n\n| 선물↔ETF | 일수 | 상관 밀기 −1h · 0 · +1h | 기울기 | 잔차 σ bp | 잔차 튐(>6 MAD) 날짜 · bp |\n|---|---|---|---|---|---|\n");
    for (f, etf) in [("NQ", "QQQ"), ("ES", "SPY"), ("GC", "GLD"), ("SI", "SLV"), ("CL", "USO"), ("ZN", "IEF"), ("DXY", "UUP")] {
        let cs: Vec<f64> = [-HOUR, 0, HOUR].iter().map(|&sh| { let (x, y, _, _) = daily_pair(mdir, f, etf, sh); pear(&y, &x).0 }).collect();
        let (x, y, _, dd) = daily_pair(mdir, f, etf, 0);
        let (_, beta) = pear(&y, &x);
        let res: Vec<f64> = (0..x.len()).map(|i| (y[i] - beta * x[i]) * 1e4).collect();
        let med = median(&res);
        let mad = median(&res.iter().map(|v| (v - med).abs()).collect::<Vec<_>>()) * 1.4826;
        let out: Vec<String> = (0..res.len()).filter(|&i| (res[i] - med).abs() > 6.0 * mad).map(|i| format!("{} {:+.0}", &ds(dd[i])[2..], res[i])).collect();
        let sd = (res.iter().map(|v| (v - mean(&res)).powi(2)).sum::<f64>() / res.len() as f64).sqrt();
        writeln!(md, "| {f}↔{etf} | {} | {:.3} · **{:.3}** · {:.3} | {beta:.2} | {sd:.0} | {} |", x.len(), cs[0], cs[1], cs[2], if out.is_empty() { "없음".to_string() } else { out.join(" · ") }).unwrap();
    }
    let wins = roll_wins(mdir);
    md.push_str("\n월물 교체로 가린 구간(macroml 매크로 열 NaN): ");
    md.push_str(&MAC.iter().zip(&wins).filter(|(_, w)| !w.is_empty()).map(|(m, w)| format!("{m} {}번 · {:.1}% 시간 ({})", w.len(), 100.0 * w.iter().map(|v| (v.1 - v.0) as f64).sum::<f64>() / (730.0 * DAY as f64), w.iter().map(|v| ds(v.1 - DAY)[2..].to_string()).collect::<Vec<_>>().join(" "))).collect::<Vec<_>>().join(" / "));
    md.push('\n');
    // C. 1시간봉 빈 시간(2시간 초과 · 48시간 미만 = 주말 아닌 구멍) · 중복 · 0 이하 · 시간 수익 튐(>10 × 중앙 |수익|)
    md.push_str("\n## C. 야후 1시간봉 자체 점검\n\n| 종목 | 봉 | 처음 ~ 끝 | 중복·역순 · 0 이하 | 평일 구멍(2~48시간) 수 · 큰 것 | 시간 수익 튐(>10×중앙) 날짜 · bp |\n|---|---|---|---|---|---|\n");
    for f in MAC {
        let m = raw(&format!("{mdir}/mac_{f}.txt"));
        let bad = m.windows(2).filter(|w| w[1].0 <= w[0].0).count();
        let nonpos = m.iter().filter(|v| v.1 <= 0.0).count();
        let mut gaps: Vec<(i64, i64)> = m.windows(2).map(|w| (w[1].0 - w[0].0, w[0].0)).filter(|g| g.0 > 2 * HOUR && g.0 < 48 * HOUR).collect();
        gaps.sort_by(|a, b| b.0.cmp(&a.0));
        let r: Vec<(f64, i64)> = m.windows(2).filter(|w| w[1].0 - w[0].0 <= 2 * HOUR).map(|w| ((w[1].1 / w[0].1).ln() * 1e4, w[1].0)).collect();
        let mr = median(&r.iter().map(|v| v.0.abs()).collect::<Vec<_>>());
        let mut jumps: Vec<&(f64, i64)> = r.iter().filter(|v| v.0.abs() > 10.0 * mr).collect();
        jumps.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
        writeln!(md, "| {f} | {} | {} ~ {} | {bad} · {nonpos} | {} · {} | {} ({}개) |", m.len(), ds(m[0].0), ds(m.last().unwrap().0),
            gaps.len(), gaps.iter().take(3).map(|g| format!("{} {}h", &ds(g.1)[2..], g.0 / HOUR)).collect::<Vec<_>>().join(" · "),
            jumps.iter().take(4).map(|v| format!("{} {:+.0}", &ds(v.1)[2..], v.0)).collect::<Vec<_>>().join(" · "), jumps.len()).unwrap();
    }
    std::fs::write(format!("{mdir}/macrocheck.md"), &md).unwrap();
    println!("{md}");
}

// ── rev4h: 무모델 4시간 되돌림 (docs/prereg/rev4h_rule_20261209.md) ──
/// 칸 하나: 지난 k 봉 z 가 직전 90일 결정 봉 q·(1−q) 분위 밖이면 반대로 4시간
/// → 구간별 (거래 (날, 순, 지정가, 항상롱, 항상숏, 방향))
fn rev_trades(fl: &Fl, k: usize, q: f64, t0: i64) -> Vec<(i64, f64, Option<f64>, f64, f64, f64)> {
    let s = &fl.s;
    let n = s.c.len();
    let mut hist: std::collections::VecDeque<(i64, f64)> = Default::default();
    let mut out = vec![];
    for t in k..n {
        if (s.t[t] / 300_000 + 1) % 48 != 0 || s.t[t] < t0 { continue }
        let z = (s.c[t] / s.c[t - k] - 1.0) / (fl.sd_r12[t] * (k as f64 / 12.0).sqrt());
        if !z.is_finite() { continue }
        while hist.front().is_some_and(|h| h.0 < s.t[t] - 90 * DAY) { hist.pop_front(); }
        if hist.len() >= 180 {
            let mut v: Vec<f64> = hist.iter().map(|h| h.1).collect();
            v.sort_by(f64::total_cmp);
            let (lo, hi) = (v[((v.len() - 1) as f64 * q) as usize], v[((v.len() - 1) as f64 * (1.0 - q)).ceil() as usize]);
            let side = if z >= hi { -1.0 } else if z <= lo { 1.0 } else { 0.0 };
            if side != 0.0 {
                mark(s.t[t] + 300_000, side, f64::NAN);
                if let (Some(a), Some(l), Some(sv)) = (fl_trade(fl, t, side, FX::Hold(48)), fl_trade(fl, t, 1.0, FX::Hold(48)), fl_trade(fl, t, -1.0, FX::Hold(48))) {
                    out.push((s.t[t] / DAY, a.0, a.1, l.0, sv.0, side));
                }
            }
        }
        hist.push_back((s.t[t], z));
    }
    out
}

fn rev4h(a: &[String]) {
    let dir = &a[0];
    let mut rng = Rng(0xa4093822299f31d0);
    let mut md = String::from("# 무모델 4시간 되돌림 (사전등록 docs/prereg/rev4h_rule_20261209.md)\n\n\
        UTC 4시간 경계 · 지난 k 봉 z 가 직전 90일 상·하위 q 밖이면 반대로 4시간 · 단위 bp/거래 · [2.5%, 97.5%] 날 블록 재표집\n\n\
        | 자산 | 칸 | 구간 | 건수 (롱/숏) | 10bp 순익 | 양측 p | 규칙−롱 · 규칙−숏 | 무작위 분위 | 지정가(5bp) | 롱만 · 숏만 |\n|---|---|---|---|---|---|---|---|---|---|\n");
    let mut main: BTreeMap<&str, [f64; 7]> = BTreeMap::new(); // 평균, 2.5, 97.5, −롱, −숏, 무작위, 지정가
    let mut ics = String::new();
    for sym in sy() {
        let fl = fl_of(load(&format!("{dir}/b5_{sym}.txt")));
        let s = &fl.s;
        let t0 = t0_of(sym);
        let (d0, d1) = (day0(2025, 8, 1), day0(2026, 12, 7));
        for (vn, k, q) in [("주 4시간·10%", 48usize, 0.10), ("보조 4시간·5%", 48, 0.05), ("보조 4시간·20%", 48, 0.20), ("보조 1일·10%", 288, 0.10)] {
            if vn.starts_with('주') { mcell(sym, "rev4h") }
            let tr = rev_trades(&fl, k, q, t0);
            mcell_off();
            if is_stock(sym) { continue } // 주식: MFE 재채점 사건만
            for (pn, a0, a1) in [("보류", t0, d0), ("발견", d0, d1)] {
                let w: Vec<_> = tr.iter().filter(|v| v.0 * DAY >= a0 && v.0 * DAY < a1).collect();
                if w.is_empty() { continue }
                let days: Vec<i64> = { let mut d: Vec<i64> = (a0 / DAY..a1 / DAY).collect(); d.dedup(); d };
                let (m, qq, p) = boot(&w.iter().map(|v| (v.0, v.1)).collect::<Vec<_>>(), &days, &mut rng);
                let (ml, ms) = (m - mean(&w.iter().map(|v| v.3).collect::<Vec<_>>()), m - mean(&w.iter().map(|v| v.4).collect::<Vec<_>>()));
                let rnd: Vec<f64> = (0..1000).map(|_| mean(&w.iter().map(|v| if rng.next(2) == 0 { v.3 } else { v.4 }).collect::<Vec<_>>())).collect();
                let rq = 100.0 * rnd.iter().filter(|x| **x < m).count() as f64 / 1000.0;
                let cand: Vec<f64> = w.iter().filter_map(|v| v.2).collect();
                let (lg, sh): (Vec<f64>, Vec<f64>) = (w.iter().filter(|v| v.5 > 0.0).map(|v| v.1).collect(), w.iter().filter(|v| v.5 < 0.0).map(|v| v.1).collect());
                writeln!(md, "| {sym} | {vn} | {pn} | {} ({}/{}) | {m:+.1} [{:+.1}, {:+.1}] | {p:.3} | {ml:+.1} · {ms:+.1} | {rq:.1} | {:+.1} ({}건) | {:+.1} · {:+.1} |",
                    w.len(), lg.len(), sh.len(), qq[0], qq[1], mean(&cand), cand.len(), mean(&lg), mean(&sh)).unwrap();
                if vn.starts_with("주") && pn == "보류" { main.insert(sym, [m, qq[0], qq[1], ml, ms, rq, mean(&cand)]); }
            }
        }
        // 보조 판정: 보류 구간 3봉마다 z48 ↔ 4시간 앞 수익 IC
        let n = s.c.len();
        let rows: Vec<(i64, f64, f64, f64)> = (48..n.saturating_sub(48)).filter(|&t| t % 3 == 0 && s.t[t] >= t0 && s.t[t] < d0)
            .map(|t| { let z = (s.c[t] / s.c[t - 48] - 1.0) / fl.sd_r12[t]; (s.t[t] / DAY, z, s.c[t + 48] / s.c[t] - 1.0, z) })
            .filter(|r| r.1.is_finite() && r.2.is_finite()).collect();
        let (e, _, st) = ic_boot(&rows, &mut rng);
        let mut v: Vec<f64> = st.iter().map(|x| x.0).collect();
        v.sort_by(f64::total_cmp);
        writeln!(ics, "| {sym} | {e:+.4} | {:+.4} | {} |", v[((v.len() - 1) as f64 * 0.90).round() as usize], rows.len()).unwrap();
        eprintln!("{sym} 끝");
    }
    let (e, b) = (main["ETHUSDT"], main["BTCUSDT"]);
    let strict = e[1] > 0.0 && b[0] > 0.0 && e[3] > 0.0 && e[4] > 0.0 && e[5] >= 95.0;
    let cand = (e[0] > 0.0 || e[6] > 0.0) && (b[0] > 0.0 || b[6] > 0.0) && e[3] > 0.0 && e[4] > 0.0;
    writeln!(md, "\n## 보조 판정: 보류 구간 IC (z48 ↔ 4시간 앞 수익, 되돌림이면 90% 상한 < 0)\n\n| 자산 | IC | 90% 상한 | 행 |\n|---|---|---|---|\n{ics}\n\
        ## 판정 (ETH 보류 · 주 칸)\n\n| 조건 | ETH | BTC |\n|---|---|---|\n\
        | 10bp 순익 [2.5%, 97.5%] | {:+.1} [{:+.1}, {:+.1}] | {:+.1} |\n| 규칙−롱 · 규칙−숏 | {:+.1} · {:+.1} | {:+.1} · {:+.1} |\n| 무작위 분위 | {:.1} | {:.1} |\n| 지정가 | {:+.1} | {:+.1} |\n\n\
        **엄격: {}** · **후보: {}**\n",
        e[0], e[1], e[2], b[0], e[3], e[4], b[3], b[4], e[5], b[5], e[6], b[6], if strict { "통과" } else { "✗" }, if cand { "○" } else { "✗" }).unwrap();
    mflush();
    std::fs::write(format!("{dir}/zzentry_rev4h.md"), &md).unwrap();
    println!("{md}");
}

// ── sr1: 지지1·저항1 되돌림 자동매매 (docs/prereg/sr1_bounce_auto_20261209.md) ──
/// 1분봉 (t ms, o, h, l, c)
pub(crate) fn load_m1(path: &str) -> Vec<[f64; 5]> { load_mn::<5>(path) }
/// 1분봉 앞 N 열 (m1t = t o h l c v 매수체결량)
fn load_mn<const N: usize>(path: &str) -> Vec<[f64; N]> {
    let mut v: Vec<[f64; N]> = std::fs::read_to_string(path).unwrap().lines().filter_map(|l| {
        let x: Vec<f64> = l.split_whitespace().take(N).filter_map(|w| w.parse().ok()).collect();
        (x.len() == N).then(|| std::array::from_fn(|i| x[i]))
    }).collect();
    v.sort_by(|a, b| a[0].total_cmp(&b[0]));
    v.dedup_by(|a, b| a[0] == b[0]);
    v
}
#[derive(Clone, Copy)]
struct SrP { buf: f64, tpoff: f64, maker: f64, taker: f64, amb_opt: bool } // amb_opt: 진입 분 손절은 그 분 종가가 손절가 너머일 때만(낙관 · 보조)
/// 거래 (날, 순 bp, 방향, 결과 0 손절·1 익절·2 시간, 무작위 걸음 적중 기대)
type SrT = (i64, f64, f64, u8, f64);
/// 정시 레벨 행 [현재가, S1, S2, S3, R1, R2, R3] → 주문 [아래 방아쇠 D, 위 방아쇠 U, D 손절, D 익절, U 손절, U 익절]
/// mode "1"·"2" = 되돌림(D 에서 롱·U 에서 숏, 손절 레벨 1·2 밖) · "b1"·"b2" = 돌파(D 아래로 뚫리면 숏·U 위로 뚫리면 롱)
fn sr_lv(x: [f64; 7], mode: &str, p: SrP) -> [f64; 6] {
    let [_, s1, s2, s3, r1, r2, r3] = x;
    let (b, t) = (p.buf, p.tpoff);
    match mode {
        "1" => [s1, r1, s1 * (1.0 - b), r1 * (1.0 - t), r1 * (1.0 + b), s1 * (1.0 + t)],
        "2" => [s1, r1, s2 * (1.0 - b), r1 * (1.0 - t), r2 * (1.0 + b), s1 * (1.0 + t)],
        "b1" => [s1 * (1.0 - b), r1 * (1.0 + b), s1 * (1.0 + b), s2 * (1.0 + t), r1 * (1.0 - b), r2 * (1.0 - t)],
        "b2" => [s2 * (1.0 - b), r2 * (1.0 + b), s2 * (1.0 + b), s3 * (1.0 + t), r2 * (1.0 - b), r3 * (1.0 - t)],
        _ => panic!("mode {mode}"),
    }
}
/// lv[j] = 정시 h0 + j시간의 주문(sr_lv) -- 없으면 NaN · brk = 돌파(아래 방아쇠 = 숏 · 진입 시장가)
fn sr_sim(m1: &[[f64; 5]], h0: i64, lv: &[[f64; 6]], t1: i64, p: SrP, brk: bool) -> Vec<SrT> {
    let mut out = vec![];
    let mut pos: Option<(f64, f64, f64, f64, i64)> = None; // 방향, 진입, 손절, 익절, 진입 시각
    // 걸어 둔 주문 (D 걸림, U 걸림, 행) -- 포지션 없을 때 정시에만 새로 건다 · 한쪽 체결되면 둘 다 취소
    let mut armed: Option<(bool, bool, [f64; 6])> = None;
    let (mut cur_j, mut prev_c) = (usize::MAX, f64::NAN);
    let fe = if brk { p.taker } else { p.maker };
    let fin = |side: f64, e: f64, x: f64, fx: f64| side * (x / e - 1.0) * 1e4 - fe - fx;
    for k in m1 {
        let t = k[0] as i64;
        if t < h0 || t >= t1 { prev_c = k[4]; continue }
        let (o, h, l, c) = (k[1], k[2], k[3], k[4]);
        let j = ((t - h0) / 3_600_000) as usize;
        if j != cur_j {
            cur_j = j;
            armed = None;
            if pos.is_none() && prev_c.is_finite() {
                if let Some(&r) = lv.get(j) {
                    let ok = |a: usize, b: usize, c: usize| r[a].is_finite() && r[b].is_finite() && r[c].is_finite();
                    armed = Some((prev_c > r[0] && ok(0, 2, 3), prev_c < r[1] && ok(1, 4, 5), r));
                }
            }
        }
        prev_c = c;
        if let Some((sd, e, sl, tp, te)) = pos {
            let day = te / DAY;
            let gap = if sd > 0.0 { o <= sl } else { o >= sl };
            let hit_sl = if sd > 0.0 { l <= sl } else { h >= sl };
            let hit_tp = if sd > 0.0 { h > tp } else { l < tp };
            let rw = ((e - sl).abs() / ((e - sl).abs() + (tp - e).abs())).abs();
            if gap { out.push((day, fin(sd, e, o, p.taker), sd, 0, rw)); pos = None }
            else if hit_sl { out.push((day, fin(sd, e, sl, p.taker), sd, 0, rw)); pos = None }
            else if hit_tp { out.push((day, fin(sd, e, tp, p.maker), sd, 1, rw)); pos = None }
            else if t - te >= DAY { out.push((day, fin(sd, e, c, p.taker), sd, 2, rw)); pos = None }
            continue; // 청산한 분에는 새로 안 들어감
        }
        let Some((ad, au, r)) = armed else { continue };
        let (dn, up) = (ad && l < r[0], au && h > r[1]);
        if !dn && !up { continue }
        armed = None;
        if dn && up { continue } // 같은 분 양쪽(순서 모름) → 둘 다 취소·건너뜀
        let flip = if brk { -1.0 } else { 1.0 };
        // 아래 방아쇠: 지정가 매수 관통(되돌림) 또는 스탑 매도(돌파) -- 둘 다 D 또는 이미 아래로 열렸으면 시가
        let (sd, e, sl, tp) = if dn { (flip, r[0].min(o), r[2], r[3]) } else { (-flip, r[1].max(o), r[4], r[5]) };
        if sd * (tp - e) <= 0.0 { continue }
        let rw = (e - sl).abs() / ((e - sl).abs() + (tp - e).abs());
        // 진입 분에 손절가도 닿으면 손절(나쁜 쪽, 결과 3) · 진입가가 이미 손절가 너머면 진입가
        let amb = if p.amb_opt { sd * (c - sl) <= 0.0 } else { (sd > 0.0 && l <= sl) || (sd < 0.0 && h >= sl) };
        mark(t + 60_000, sd, e);
        if amb { let x = if sd * (e - sl) <= 0.0 { e } else { sl }; out.push((t / DAY, fin(sd, e, x, p.taker), sd, 3, rw)); continue }
        pos = Some((sd, e, sl, tp, t));
    }
    out
}
fn sr1_selftest() {
    let p = SrP { buf: 0.001, tpoff: 0.0005, maker: 2.0, taker: 5.0, amb_opt: false };
    let n = f64::NAN;
    let lv = |s1: f64, s2: f64, r1: f64, r2: f64, m: &str| vec![sr_lv([n, s1, s2, n, r1, r2, n], m, p)];
    let run = |m: &[[f64; 5]], l: &[[f64; 6]], brk: bool| sr_sim(m, 0, l, 3_600_000, p, brk);
    // 지지 100 · 저항 110: 분 1 저가 99.95 → 롱 100 · 분 3 고가 110 → 익절 109.945
    let m1 = vec![[-60_000.0, 101.0, 101.0, 101.0, 101.0], [0.0, 101.0, 101.0, 100.5, 101.0], [60_000.0, 100.5, 100.6, 99.95, 100.2], [120_000.0, 100.2, 109.5, 100.1, 109.0], [180_000.0, 109.0, 110.0, 108.0, 109.9]];
    let tr = run(&m1, &lv(100.0, n, 110.0, n, "1"), false);
    assert!(tr.len() == 1 && tr[0].3 == 1 && (tr[0].1 - ((110.0 * 0.9995 / 100.0 - 1.0) * 1e4 - 4.0)).abs() < 1e-9);
    // 진입 분에 손절가(99.9)도 닿으면 손절
    let m2 = vec![[-60_000.0, 101.0, 101.0, 101.0, 101.0], [0.0, 100.5, 100.6, 99.8, 100.0]];
    let tr2 = run(&m2, &lv(100.0, n, 110.0, n, "1"), false);
    assert!(tr2.len() == 1 && tr2[0].3 == 3 && (tr2[0].1 - ((99.9 / 100.0 - 1.0) * 1e4 - 7.0)).abs() < 1e-9);
    // 손절 뒤 같은 시간엔 다시 안 들어감(뚫린 레벨 아래 재진입 = 12-09 첫 실행 버그)
    let m3 = vec![[-60_000.0, 101.0, 101.0, 101.0, 101.0], [0.0, 100.5, 100.6, 99.8, 99.85], [60_000.0, 99.85, 99.9, 99.5, 99.6], [120_000.0, 99.6, 99.7, 99.4, 99.5]];
    assert_eq!(run(&m3, &lv(100.0, n, 110.0, n, "1"), false).len(), 1);
    // 정시에 이미 지지1 아래면 매수 안 검
    let m4 = vec![[-60_000.0, 99.0, 99.0, 99.0, 99.0], [0.0, 99.0, 99.2, 98.0, 98.5]];
    assert!(run(&m4, &lv(100.0, n, 110.0, n, "1"), false).is_empty());
    // 손절 = 지지2(95) 밖: 99.8 은 버티고 94.9 에서 손절 · 지지2 없으면 롱 안 검
    let m5 = vec![[-60_000.0, 101.0, 101.0, 101.0, 101.0], [0.0, 100.5, 100.6, 99.8, 100.0], [60_000.0, 100.0, 100.0, 94.0, 94.5]];
    let t5 = run(&m5, &lv(100.0, 95.0, 110.0, 111.0, "2"), false);
    assert!(t5.len() == 1 && t5[0].3 == 0 && (t5[0].1 - ((95.0 * 0.999 / 100.0 - 1.0) * 1e4 - 7.0)).abs() < 1e-9);
    assert!(run(&m5, &lv(100.0, n, 110.0, 111.0, "2"), false).is_empty());
    // 돌파 b1: 99.85 < 99.9 → 숏 99.9 시장가 · 손절 100.1 · 익절 95.0475 지정가 → 다음 분 94.9 에서 익절
    let m6 = vec![[-60_000.0, 101.0, 101.0, 101.0, 101.0], [0.0, 100.0, 100.0, 99.85, 99.9], [60_000.0, 99.9, 99.95, 94.9, 95.0]];
    let t6 = run(&m6, &lv(100.0, 95.0, 110.0, 115.0, "b1"), true);
    assert!(t6.len() == 1 && t6[0].2 < 0.0 && t6[0].3 == 1 && (t6[0].1 - (-(95.0 * 1.0005 / 99.9 - 1.0) * 1e4 - 7.0)).abs() < 1e-9);
    // 돌파 b1: 진입 분 고가 100.5 ≥ 손절 100.1 → 손절 100.1(시가 100.5 는 진입 전이라 아님 · 진입 5 + 손절 5) · 낙관판은 종가 99.9 라 유지
    let m7 = vec![[-60_000.0, 101.0, 101.0, 101.0, 101.0], [0.0, 100.5, 100.5, 99.85, 99.9]];
    let t7 = run(&m7, &lv(100.0, 95.0, 110.0, 115.0, "b1"), true);
    assert!(t7.len() == 1 && t7[0].3 == 3 && (t7[0].1 - (-(100.1 / 99.9 - 1.0) * 1e4 - 10.0)).abs() < 1e-9);
    assert!(sr_sim(&m7, 0, &lv(100.0, 95.0, 110.0, 115.0, "b1"), 3_600_000, SrP { amb_opt: true, ..p }, true).is_empty());
}

/// 매 정시 화면 레벨 [현재가, S1, S2, S3, R1, R2, R3] (rtmodel level_at · 정시 이전 5분봉만)
fn sr_levels(bdir: &str, sym: &str, h0: i64, nh: usize) -> Vec<[f64; 7]> {
    use rtmodel::regime_band::{level_at, Bar};
    let s = load(&format!("{bdir}/b5_{sym}.txt"));
    let bars: Vec<Bar> = (0..s.t.len()).filter(|&i| s.c[i].is_finite()).map(|i| Bar { t: s.t[i] / 1000, h: s.h[i], l: s.l[i], c: s.c[i], qv: s.qv[i], tb: s.tb[i] }).collect();
    let bt: Vec<i64> = bars.iter().map(|b| b.t).collect();
    (0..nh).map(|j| {
        let ts = (h0 + j as i64 * 3_600_000) / 1000;
        let k = bt.partition_point(|&x| x < ts);
        if k < 300 { return [f64::NAN; 7] }
        let (cp, sup, res) = level_at(&bars[k.saturating_sub(2700)..k], ts);
        let g = |v: &Vec<f64>, i: usize| v.get(i).copied().unwrap_or(f64::NAN);
        [cp, g(&sup, 0), g(&sup, 1), g(&sup, 2), g(&res, 0), g(&res, 1), g(&res, 2)]
    }).collect()
}

fn sr1(a: &[String]) {
    let (bdir, mdir) = (&a[0], &a[1]);
    let mut rng = Rng(0x452821e638d01377);
    let main_p = SrP { buf: 0.001, tpoff: 0.0005, maker: 2.0, taker: 5.0, amb_opt: false };
    let t1 = day0(2026, 12, 7);
    // 모드: 없음 = 되돌림 손절 레벨1 · "2" = 되돌림 손절 레벨2 · "b1"·"b2" = 돌파 (docs/prereg/sr_breakout_auto_20261209.md)
    let mode = a.get(2).map(|x| x.as_str()).unwrap_or("1");
    let brk = mode.starts_with('b');
    let (title, out) = match mode {
        "1" => ("# 지지1·저항1 되돌림 자동매매 (사전등록 docs/prereg/sr1_bounce_auto_20261209.md)", "sr1"),
        "2" => ("# 지지1·저항1 되돌림 · 손절 지지2·저항2 밖 (사전등록 docs/prereg/sr2_stop_bounce_auto_20261209.md)", "sr2"),
        "b1" => ("# S1·R1 돌파 방향 (사전등록 docs/prereg/sr_breakout_auto_20261209.md)", "srb1"),
        _ => ("# S2·R2 돌파 방향 (사전등록 docs/prereg/sr_breakout_auto_20261209.md)", "srb2"),
    };
    let mut md = format!("{title}\n\n");
    md.push_str(if brk { "레벨 = 화면 함수 level_at 매 정시 · 레벨 0.1% 밖 스탑 진입(시장가) · 손절 레벨 안 0.1% · 익절 다음 레벨 앞 · 24시간 · 1분봉 체결(애매하면 손절) · 수수료 지정 2bp·시장 5bp · 명목 1배 · 단위 bp/거래\n\n" } else { "\
        레벨 = 화면 함수 level_at 매 정시 · 지정가 진입(관통) · 손절 레벨 밖 · 익절 반대 레벨 앞 · 24시간 · 1분봉 체결(애매하면 손절) · 수수료 지정 2bp·시장 5bp · 명목 1배 · 단위 bp/거래\n\n" });
    let mut res: BTreeMap<&str, [f64; 5]> = BTreeMap::new(); // 평균, 2.5, 97.5, 위약 분위, 양측 p
    for sym in sy() {
        let m1 = load_m1(&format!("{mdir}/m1l_{sym}.txt"));
        let h0 = t0_of(sym);
        let nh = ((t1 - h0) / 3_600_000) as usize;
        let lv_full = sr_levels(bdir, sym, h0, nh);
        let lv: Vec<[f64; 6]> = lv_full.iter().map(|&x| sr_lv(x, mode, main_p)).collect();
        let ok1 = |x: &[f64; 7]| x[1].is_finite() && x[4].is_finite(); // 지지1·저항1 둘 다
        let have = lv_full.iter().filter(|x| ok1(x)).count();
        let ds: Vec<(f64, f64)> = lv_full.iter().filter(|x| ok1(x)).map(|x| ((x[0] - x[1]) / x[0], (x[4] - x[0]) / x[0])).collect();
        let med = |mut v: Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
        writeln!(md, "## {sym}\n\n정시 {nh} 중 지지1·저항1 둘 다 있음 {have} · 현재가 대비 거리 중앙 지지1 {:.2}% · 저항1 {:.2}%\n", 100.0 * med(ds.iter().map(|x| x.0).collect()), 100.0 * med(ds.iter().map(|x| x.1).collect())).unwrap();
        let days: Vec<i64> = (h0 / DAY..t1 / DAY).collect();
        let summary = |tr: &[SrT], rng: &mut Rng| -> (f64, [f64; 4], f64, String) {
            let (m, q, p) = boot(&tr.iter().map(|v| (v.0, v.1)).collect::<Vec<_>>(), &days, rng);
            let n = tr.len() as f64;
            let win = tr.iter().filter(|v| v.3 == 1).count() as f64 / n;
            let tm = tr.iter().filter(|v| v.3 == 2).count();
            let rw = mean(&tr.iter().map(|v| v.4).collect::<Vec<_>>());
            let (mut eq, mut pk, mut dd) = (1.0f64, 1.0f64, 0.0f64);
            for v in tr { eq *= 1.0 + v.1 / 1e4; pk = pk.max(eq); dd = dd.min(eq / pk - 1.0) }
            let lg: Vec<f64> = tr.iter().filter(|v| v.2 > 0.0).map(|v| v.1).collect();
            let sh: Vec<f64> = tr.iter().filter(|v| v.2 < 0.0).map(|v| v.1).collect();
            let e3 = if brk { format!(" · 진입 분 손절 {:.1}%", 100.0 * tr.iter().filter(|v| v.3 == 3).count() as f64 / n) } else { String::new() };
            (m, q, p, format!("{} | 익절 {:.1}% (무작위 걸음 기대 {:.1}%) · 시간 {}{e3} | 누적 {:+.1}% · 최대 낙폭 {:.1}% | 롱 {} {:+.1} · 숏 {} {:+.1}",
                tr.len(), 100.0 * win, 100.0 * rw, tm, 100.0 * (eq - 1.0), 100.0 * dd, lg.len(), mean(&lg), sh.len(), mean(&sh)))
        };
        mcell(sym, &format!("sr:{out}"));
        let tr = sr_sim(&m1, h0, &lv, t1, main_p, brk);
        mcell_off();
        let (m, q, p, txt) = summary(&tr, &mut rng);
        // 위약: 거리만 다른 정시에서 빌린 가짜 레벨
        let idx: Vec<usize> = (0..nh).filter(|&j| ok1(&lv_full[j])).collect();
        let pl: Vec<f64> = (0..200).map(|_| {
            let fake: Vec<[f64; 6]> = (0..nh).map(|j| {
                if !ok1(&lv_full[j]) { return [f64::NAN; 6] }
                let k = idx[rng.next(idx.len())];
                let (cp, x) = (lv_full[j][0], lv_full[k]);
                let f = |lvl: f64| cp * lvl / x[0]; // 거리(비율)만 빌림
                sr_lv([cp, f(x[1]), f(x[2]), f(x[3]), f(x[4]), f(x[5]), f(x[6])], mode, main_p)
            }).collect();
            mean(&sr_sim(&m1, h0, &fake, t1, main_p, brk).iter().map(|v| v.1).collect::<Vec<_>>())
        }).collect();
        let plq = 100.0 * pl.iter().filter(|v| **v < m).count() as f64 / pl.len() as f64;
        let mut ps = pl.clone(); ps.sort_by(f64::total_cmp);
        writeln!(md, "| 판 | 평균 [2.5, 97.5] · 양측 p | 건수 | 적중·시간 | 누적·낙폭 | 롱·숏 |\n|---|---|---|---|---|---|\n| **주** | {m:+.1} [{:+.1}, {:+.1}] · {p:.3} | {} |\n\n위약 200(거리만 빌린 가짜 레벨): 평균 중앙 {:+.1} · 5~95% [{:+.1}, {:+.1}] → 실제 {plq:.1}분위\n",
            q[0], q[1], txt.replace(" | ", " | "), ps[100], ps[10], ps[189]).unwrap();
        // 보조 변형
        writeln!(md, "| 보조 판 | 평균 | 건수 · 적중 · 누적 |\n|---|---|---|").unwrap();
        for (nm, pp) in [("손절 여유 0.05%", SrP { buf: 0.0005, ..main_p }), ("손절 여유 0.2%", SrP { buf: 0.002, ..main_p }), ("손절 여유 0.3%", SrP { buf: 0.003, ..main_p }),
                         ("익절 = 반대 레벨 그대로", SrP { tpoff: 0.0, ..main_p }), ("모두 시장가 5bp", SrP { maker: 5.0, ..main_p }), ("진입 분 애매함 낙관(종가 기준)", SrP { amb_opt: true, ..main_p })].into_iter().filter(|(nm, _)| brk || !nm.starts_with("진입 분")) {
            let lv2: Vec<[f64; 6]> = lv_full.iter().map(|&x| sr_lv(x, mode, pp)).collect();
            let t2 = sr_sim(&m1, h0, &lv2, t1, pp, brk);
            let (m2, _, _, x2) = summary(&t2, &mut rng);
            writeln!(md, "| {nm} | {m2:+.1} | {x2} |").unwrap();
        }
        // 반기
        writeln!(md, "\n| 반기 (주 판) | 평균 | 건수 |\n|---|---|---|").unwrap();
        for (nm, a0, a1) in [("24-H1", day0(2024, 1, 1), day0(2024, 7, 1)), ("24-H2", day0(2024, 7, 1), day0(2025, 1, 1)), ("25-H1", day0(2025, 1, 1), day0(2025, 7, 1)),
                             ("25-H2", day0(2025, 7, 1), day0(2026, 1, 1)), ("26-H1", day0(2026, 1, 1), day0(2026, 7, 1)), ("26-H2", day0(2026, 7, 1), t1)] {
            let w: Vec<f64> = tr.iter().filter(|v| v.0 * DAY >= a0 && v.0 * DAY < a1).map(|v| v.1).collect();
            if !w.is_empty() { writeln!(md, "| {nm} | {:+.1} | {} |", mean(&w), w.len()).unwrap() }
        }
        md.push('\n');
        res.insert(sym, [m, q[0], q[1], plq, p]);
        eprintln!("{sym} 끝");
    }
    let (e, b) = (res["ETHUSDT"], res["BTCUSDT"]);
    // 돌파 판은 주 판정 2칸(b1·b2) 본페로니: 양측 p < .025 · 위약 ≥ 97.5분위
    let strict = if brk { e[0] > 0.0 && e[4] < 0.025 && b[0] > 0.0 && e[3] >= 97.5 } else { e[1] > 0.0 && b[0] > 0.0 && e[3] >= 95.0 };
    let cand = e[0] > 0.0 && b[0] > 0.0 && e[3] >= 90.0;
    writeln!(md, "## 판정 (ETH · BTC 재현 조건)\n\n| | ETH | BTC |\n|---|---|---|\n| 평균 bp [2.5, 97.5] | {:+.1} [{:+.1}, {:+.1}] | {:+.1} [{:+.1}, {:+.1}] |\n| 위약 분위 | {:.1} | {:.1} |\n\n**엄격: {}** · **후보: {}**",
        e[0], e[1], e[2], b[0], b[1], b[2], e[3], b[3], if strict { "통과" } else { "✗" }, if cand { "○" } else { "✗" }).unwrap();
    mflush();
    std::fs::write(format!("{bdir}/zzentry_{out}.md"), &md).unwrap();
    println!("{md}");
}

// ── srflow: 돌파 확정 + 거래량·CVD 거르개 (docs/prereg/sr_breakout_flowfilter_20261209.md) ──
/// 돌파 사건 하나 = 독립 거래
#[derive(Clone, Copy)]
struct SrEv { day: i64, net: f64, fee: f64, sd: f64, out: u8, rw: f64, rv: f64, da: f64, ca: f64, te: i64, e: f64 }
/// m = 1분봉 [t o h l c v 매수체결] · lv = sr_lv(.., "b1"|"b2", ..) · 시간당 첫 종가 돌파 → 다음 분 시가 진입
fn srf_events(m: &[[f64; 7]], h0: i64, lv: &[[f64; 6]], t1: i64, p: SrP) -> Vec<SrEv> {
    let mut out = vec![];
    for (j, r) in lv.iter().enumerate() {
        let ts = h0 + j as i64 * 3_600_000;
        let a = m.partition_point(|x| (x[0] as i64) < ts);
        if a < 61 || a >= m.len() { continue }
        let prev_c = m[a - 1][4];
        let fin3 = |k: usize| r[k].is_finite();
        let (ad, au) = (prev_c > r[0] && fin3(0) && fin3(2) && fin3(3), prev_c < r[1] && fin3(1) && fin3(4) && fin3(5));
        if !ad && !au { continue }
        let mut i = a;
        let ev = loop {
            if i >= m.len() || m[i][0] as i64 >= ts + 3_600_000 || (m[i][0] as i64) >= t1 { break None }
            let c = m[i][4];
            if ad && c < r[0] { break Some(-1.0) }
            if au && c > r[1] { break Some(1.0) }
            i += 1;
        };
        let Some(sd) = ev else { continue };
        if i + 1 >= m.len() || m[i + 1][0] - m[i][0] != 60_000.0 { continue }
        let (sl, tp) = if sd < 0.0 { (r[2], r[3]) } else { (r[4], r[5]) };
        let e = m[i + 1][1];
        if sd * (e - sl) <= 0.0 || sd * (tp - e) <= 0.0 { continue }
        // 거르개 재료: 분 i 까지만
        let vm = mean(&m[i - 60..i].iter().map(|x| x[5]).collect::<Vec<_>>());
        let rv = m[i][5] / vm;
        let d = (2.0 * m[i][6] - m[i][5]) / m[i][5];
        let (dn, vs) = m[i - 14..=i].iter().fold((0.0, 0.0), |(a, b), x| (a + 2.0 * x[6] - x[5], b + x[5]));
        let rw = (e - sl).abs() / ((e - sl).abs() + (tp - e).abs());
        let te = m[i + 1][0] as i64;
        let mut res = None;
        for (q, k) in m[i + 1..].iter().enumerate() {
            let (o, h, l, c) = (k[1], k[2], k[3], k[4]);
            if q > 0 && sd * (o - sl) <= 0.0 { res = Some((o, p.taker, 0)); break }
            if (sd > 0.0 && l <= sl) || (sd < 0.0 && h >= sl) { res = Some((sl, p.taker, 0)); break }
            if (sd > 0.0 && h > tp) || (sd < 0.0 && l < tp) { res = Some((tp, p.maker, 1)); break }
            if k[0] as i64 - te >= DAY { res = Some((c, p.taker, 2)); break }
        }
        let Some((x, fx, oc)) = res else { continue };
        let fee = p.taker + fx;
        out.push(SrEv { day: te / DAY, net: sd * (x / e - 1.0) * 1e4 - fee, fee, sd, out: oc, rw, rv, da: sd * d, ca: sd * dn / vs, te, e });
    }
    out
}
fn srflow_selftest() {
    let p = SrP { buf: 0.001, tpoff: 0.0005, maker: 2.0, taker: 5.0, amb_opt: false };
    let n = f64::NAN;
    let lv = vec![sr_lv([n, 100.0, 95.0, n, 110.0, 115.0, n], "b1", p)];
    // 61분 101 에서 쉼(거래량 1) · 정시 분 0 종가 99.8 < 99.9 (거래량 3, 매도 쏠림) → 분 1 시가 99.7 숏 · 분 2 저가 95 → 익절 95.0475
    let mut m: Vec<[f64; 7]> = (0..61).map(|k| [(k as f64 - 61.0) * 60_000.0, 101.0, 101.0, 101.0, 101.0, 1.0, 0.5]).collect();
    m.push([0.0, 101.0, 101.0, 99.7, 99.8, 3.0, 0.6]);
    m.push([60_000.0, 99.7, 99.9, 99.5, 99.6, 1.0, 0.5]);
    m.push([120_000.0, 99.6, 99.6, 95.0, 95.2, 1.0, 0.5]);
    let ev = srf_events(&m, 0, &lv, 3_600_000, p);
    assert!(ev.len() == 1 && ev[0].sd < 0.0 && ev[0].out == 1);
    assert!((ev[0].net - (-(95.0 * 1.0005 / 99.7 - 1.0) * 1e4 - 7.0)).abs() < 1e-9);
    assert!((ev[0].rv - 3.0).abs() < 1e-12 && (ev[0].da - 0.6).abs() < 1e-12); // d = (1.2−3)/3 = −0.6 → 숏 방향 +0.6
    // 진입 분 고가 100.2 ≥ 손절 100.1 → 손절 100.1 (시가 진입 뒤라 애매함 없음)
    m[62] = [60_000.0, 99.7, 100.2, 99.5, 99.6, 1.0, 0.5];
    let ev2 = srf_events(&m, 0, &lv, 3_600_000, p);
    assert!(ev2.len() == 1 && ev2[0].out == 0 && (ev2[0].net - (-(100.1 / 99.7 - 1.0) * 1e4 - 10.0)).abs() < 1e-9);
}

fn srflow(a: &[String]) {
    let (bdir, mdir) = (&a[0], &a[1]);
    let mut rng = Rng(0x13198a2e03707344);
    let main_p = SrP { buf: 0.001, tpoff: 0.0005, maker: 2.0, taker: 5.0, amb_opt: false };
    let t1 = day0(2026, 12, 7);
    type Flt = (&'static str, fn(&SrEv) -> bool);
    let flts: [Flt; 7] = [("무거르개", |_| true), ("**V** rv≥2", |e| e.rv >= 2.0), ("**C** 쏠림≥.2", |e| e.da >= 0.2), ("**VC**", |e| e.rv >= 2.0 && e.da >= 0.2),
        ("보조 rv≥3", |e| e.rv >= 3.0), ("보조 쏠림≥.4", |e| e.da >= 0.4), ("보조 CVD15 돌파 방향", |e| e.ca > 0.0)];
    let mut md = String::from("# S1·R1 돌파 확정 + 거래량·CVD 거르개 (사전등록 docs/prereg/sr_breakout_flowfilter_20261209.md)\n\n\
        시간당 첫 1분 종가 돌파(레벨 0.1% 밖) → 다음 분 시가 시장가 · 손절 레벨 안 0.1% · 익절 다음 레벨 앞 · 24h · 사건별 독립 거래 · 시장 5bp·지정 2bp · 단위 bp/거래 · 위약 = 무거르개 사건에서 같은 건수 무작위 200\n\n");
    let mut res: BTreeMap<(&str, usize), (f64, f64, f64)> = BTreeMap::new(); // (평균, p, 무작위 분위)
    for sym in sy() {
        let m = load_mn::<7>(&format!("{mdir}/m1t_{sym}.txt"));
        let h0 = t0_of(sym);
        let nh = ((t1 - h0) / 3_600_000) as usize;
        let lf = sr_levels(bdir, sym, h0, nh);
        let days: Vec<i64> = (h0 / DAY..t1 / DAY).collect();
        let row = |nm: &str, ev: &[SrEv], base: &[SrEv], rng: &mut Rng| -> (f64, f64, f64, String) {
            if ev.len() < 20 { return (f64::NAN, f64::NAN, f64::NAN, format!("| {nm} | {} 건 — 너무 적음 |", ev.len())) }
            let (mu, q, pv) = boot(&ev.iter().map(|e| (e.day, e.net)).collect::<Vec<_>>(), &days, rng);
            let nf = ev.len() as f64;
            let win = ev.iter().filter(|e| e.out == 1).count() as f64 / nf;
            let rw = mean(&ev.iter().map(|e| e.rw).collect::<Vec<_>>());
            let gross = mu + mean(&ev.iter().map(|e| e.fee).collect::<Vec<_>>());
            let lg = mean(&ev.iter().filter(|e| e.sd > 0.0).map(|e| e.net).collect::<Vec<_>>());
            let sh = mean(&ev.iter().filter(|e| e.sd < 0.0).map(|e| e.net).collect::<Vec<_>>());
            let plq = if ev.len() < base.len() {
                let pl: Vec<f64> = (0..200).map(|_| {
                    let mut ix: Vec<usize> = (0..base.len()).collect();
                    for k in 0..ev.len() { let r = k + rng.next(base.len() - k); ix.swap(k, r) }
                    mean(&ix[..ev.len()].iter().map(|&k| base[k].net).collect::<Vec<_>>())
                }).collect();
                100.0 * pl.iter().filter(|v| **v < mu).count() as f64 / 200.0
            } else { f64::NAN };
            (mu, pv, plq, format!("| {nm} | {} | {mu:+.1} [{:+.1}, {:+.1}] · p {pv:.3} | {gross:+.1} | {:.1}% / {:.1}% | {lg:+.1} · {sh:+.1} | {plq:.1} |",
                ev.len(), q[0], q[1], 100.0 * win, 100.0 * rw))
        };
        writeln!(md, "## {sym}\n").unwrap();
        for (lab, mode, pp) in [("S1·R1 돌파 (주)", "b1", main_p), ("보조: S2·R2 돌파", "b2", main_p), ("보조: 손절 버퍼 0.2%", "b1", SrP { buf: 0.002, ..main_p }), ("보조: 손절 버퍼 0.3%", "b1", SrP { buf: 0.003, ..main_p })] {
            let lv: Vec<[f64; 6]> = lf.iter().map(|&x| sr_lv(x, mode, pp)).collect();
            let base = srf_events(&m, h0, &lv, t1, pp);
            writeln!(md, "### {lab}\n\n| 거르개 | 건수 | 순익 [2.5, 97.5] · 양측 p | 비용 전 | 익절 적중 / 무작위 걸음 기대 | 롱 · 숏 | 무작위 같은 건수 분위 |\n|---|---|---|---|---|---|---|").unwrap();
            let main = mode == "b1" && pp.buf == main_p.buf;
            for (fi, (nm, f)) in flts.iter().enumerate() {
                if !main && !(fi == 0 || fi == 3) { continue }
                let ev: Vec<SrEv> = base.iter().copied().filter(|e| f(e)).collect();
                if main && fi < 4 { mcell(sym, &format!("srflow:{}", nm.replace("**", ""))); for e in &ev { mark(e.te, e.sd, e.e) } mcell_off() }
                let (mu, pv, plq, line) = row(nm, &ev, &base, &mut rng);
                writeln!(md, "{line}").unwrap();
                if main { res.insert((sym, fi), (mu, pv, plq)); }
            }
            if main {
                let vc: Vec<&SrEv> = base.iter().filter(|e| e.rv >= 2.0 && e.da >= 0.2).collect();
                write!(md, "\nVC 반기: ").unwrap();
                for (nm, a0, a1) in [("24-H1", day0(2024, 1, 1), day0(2024, 7, 1)), ("24-H2", day0(2024, 7, 1), day0(2025, 1, 1)), ("25-H1", day0(2025, 1, 1), day0(2025, 7, 1)),
                                     ("25-H2", day0(2025, 7, 1), day0(2026, 1, 1)), ("26-H1", day0(2026, 1, 1), day0(2026, 7, 1)), ("26-H2", day0(2026, 7, 1), t1)] {
                    let w: Vec<f64> = vc.iter().filter(|e| e.day * DAY >= a0 && e.day * DAY < a1).map(|e| e.net).collect();
                    if !w.is_empty() { write!(md, "{nm} {:+.1}({}) · ", mean(&w), w.len()).unwrap() }
                }
                md.push('\n');
            }
            md.push('\n');
        }
        eprintln!("{sym} 끝");
    }
    writeln!(md, "## 판정 (ETH 칸 · BTC 같은 부호 · 본페로니 p<.0167 · 무작위 ≥98.33분위)\n\n| 칸 | ETH 평균 · p · 분위 | BTC 평균 | 엄격 | 후보 |\n|---|---|---|---|---|").unwrap();
    for fi in 1..4 {
        let (e, b) = (res[&("ETHUSDT", fi)], res[&("BTCUSDT", fi)]);
        let strict = e.0 > 0.0 && e.1 < 0.0167 && b.0 > 0.0 && e.2 >= 98.33;
        let cand = e.0 > 0.0 && b.0 > 0.0 && e.2 >= 90.0;
        writeln!(md, "| {} | {:+.1} · {:.3} · {:.1} | {:+.1} | {} | {} |", flts[fi].0, e.0, e.1, e.2, b.0, if strict { "통과" } else { "✗" }, if cand { "○" } else { "✗" }).unwrap();
    }
    mflush();
    std::fs::write(format!("{bdir}/zzentry_srflow.md"), &md).unwrap();
    println!("{md}");
}

// ── mfe4h: 4시간 안 최고 이익 예측 (docs/prereg/mfe4h_walkforward_20261209.md) ──
/// (MFE_L, MFE_S) -- 봉 t+1..=t+48 고가·저가 vs c[t] (롱 MAE = MFE_S · 숏 MAE = MFE_L)
fn mfe_at(s: &S, t: usize) -> Option<(f64, f64)> {
    if t + 48 >= s.c.len() { return None }
    let (mut hi, mut lo) = (f64::MIN, f64::MAX);
    for k in t + 1..=t + 48 { if !(s.h[k].is_finite() && s.l[k].is_finite()) { return None } hi = hi.max(s.h[k]); lo = lo.min(s.l[k]) }
    Some(((hi / s.c[t] - 1.0).max(0.0), (1.0 - lo / s.c[t]).max(0.0))) // 0 아래 자름: 4시간 내내 고가 < 기준가면 ln(음수) = NaN → 그 달 예측 전부 NaN(주식에서 발생)
}

/// 서빙용 최종 모델(12-09 · A+C): 자산마다 자료 끝까지 최근 365일(주식 = 자료 시작부터) 15분 행으로 롱·숏 ln(MFE+1bp) 부스팅(깊이 3·나무 200 = 전진 판과 같음)
///   zzentry mfe4h-fit <five 폴더(b5_*.txt)> <출력 폴더> → mfe4h_<SYM>.json (rtmodel::mfe4h::Model) · 학습 행 예측을 Model::predict 로 다시 내 같음을 확인
fn mfe4h_fit(a: &[String]) {
    use rtmodel::mfe4h::{Model, Node, Side};
    let (dir, out) = (&a[0], &a[1]);
    std::fs::create_dir_all(out).unwrap();
    let fls: HashMap<&str, Fl> = SYM5.iter().map(|&s| (s, fl_of(load(&format!("{dir}/b5_{s}.txt"))))).collect();
    let lnm = |v: f64| (v + 1e-4).ln();
    for sym in SYM5 {
        let pair = rtmodel::mfe4h::pair_of(sym);
        let (me, ot) = (&fls[sym], &fls[pair]);
        let s = &me.s;
        let n = s.c.len();
        let x = feats4(me, ot);
        let pr2 = pref(&(0..n).map(|i| if i == 0 { f64::NAN } else { (s.c[i] / s.c[i - 1]).ln().powi(2) }).collect::<Vec<_>>());
        let mf: Vec<Option<(f64, f64)>> = (0..n).map(|t| if s.c[t].is_finite() && wmean(&pr2, t, 48).is_finite() { mfe_at(s, t) } else { None }).collect();
        let end = s.t[n - 1] + M5;
        let lo = t0_of(sym).max(end - 365 * DAY);
        let tr: Vec<usize> = (0..n).filter(|&t| t % 3 == 0 && mf[t].is_some() && s.t[t] >= lo && t + 48 < n).collect();
        let cuts: Vec<Vec<f64>> = (0..N4).map(|f| bin_cuts(&tr.iter().map(|&t| x[t][f]).collect::<Vec<_>>())).collect();
        let btr: Vec<[u8; N4]> = tr.iter().map(|&t| { let mut b = [0u8; N4]; for f in 0..N4 { b[f] = bin_of(x[t][f], &cuts[f]) } b }).collect();
        let all: Vec<usize> = (0..N4).collect();
        let side = |k: usize| -> (Side, Vec<f64>) {
            let y: Vec<f64> = tr.iter().map(|&t| { let m = mf[t].unwrap(); lnm(if k == 0 { m.0 } else { m.1 }) }).collect();
            let (o, trees) = boost(&btr, &y, &all, 3, &[200], &[&btr]);
            let conv = |t: &Vec<Nd>| t.iter().map(|d| match *d { Nd::Sp(f, b, l, r) => Node::Sp(f, b, l, r), Nd::Lf(v) => Node::Lf(v) }).collect::<Vec<_>>();
            (Side { base: mean(&y), trees: trees.iter().map(conv).collect() }, o[0][0].clone())
        };
        let ((long, pl), (short, ps)) = (side(0), side(1));
        let m = Model { sym: sym.into(), pair: pair.into(), train_from_ms: s.t[tr[0]], train_to_ms: s.t[*tr.last().unwrap()], rows: tr.len(), lr: LR, cuts, long, short };
        // 파리티: 학습 행 전부 Model::predict == boost 예측
        let worst = tr.iter().enumerate().map(|(i, &t)| { let (a, b) = m.predict(&x[t]); (a - pl[i]).abs().max((b - ps[i]).abs()) }).fold(0.0, f64::max);
        assert!(worst < 1e-9, "{sym} 예측 파리티 깨짐 {worst}");
        std::fs::write(format!("{out}/mfe4h_{sym}.json"), serde_json::to_string(&m).unwrap()).unwrap();
        // 서버 워커 대조용: 전체 역사로 계산한 마지막 봉 예측(rt_mfe4h RT_MFE4H_B5 = 끝 9,300봉만 → 같아야 함)
        let tl = s.c.iter().rposition(|c| c.is_finite()).unwrap();
        let (pl_, ps_) = m.predict(&x[tl]);
        eprintln!("{sym}: 행 {} · {} ~ {} · 파리티 최대 차 {worst:.1e} · 마지막 봉 {} 롱 {} 숏 {}", tr.len(), s.t[tr[0]], s.t[*tr.last().unwrap()], s.t[tl],
                  rtmodel::mfe4h::to_bp(pl_), rtmodel::mfe4h::to_bp(ps_));
    }
}

fn mfe4h(a: &[String]) {
    let dir = &a[0];
    let mut rng = Rng(0xa4093822299f31d0);
    let fls: HashMap<&str, Fl> = sy().into_iter().map(|s| (s, fl_of(load(&format!("{dir}/b5_{s}.txt"))))).collect();
    let mut md = String::from("# 4시간 안 최고 이익(MFE) 예측 — 매달 최근 1년 재학습 전진 (사전등록 docs/prereg/mfe4h_walkforward_20261209.md)\n\n\
        15분마다 · 표적 ln(MFE+1bp) 롱·숏 각각 · 깊이 3·나무 200 · 전진 25-08~26-12-06 · IC = 전진 전체 순위 상관 [5% 하한 · 10% 하한] · 단위 bp\n\n");
    let months: Vec<(i64, i64)> = (0..17).map(|k| {
        let (y, m) = (2025 + (7 + k) / 12, (7 + k) % 12 + 1);
        let (y2, m2) = (2025 + (8 + k) / 12, (8 + k) % 12 + 1);
        (day0(y, m, 1), if (y, m) == (2026, 12) { day0(2026, 12, 7) } else { day0(y2, m2, 1) })
    }).collect();
    let lnm = |v: f64| (v + 1e-4).ln();
    // 자산 → [P1 ic, 5%, 10%, 위약, P2 부분 ic, 5%, 10%, 위약]
    let mut res: BTreeMap<&str, [f64; 8]> = BTreeMap::new();
    for sym in sy() {
        let (me, ot) = (&fls[sym], &fls[match sym { "ETHUSDT" => "BTCUSDT", "BTCUSDT" => "ETHUSDT", "QQQUSDT" => "SPYUSDT", _ => "QQQUSDT" }]);
        let s = &me.s;
        let n = s.c.len();
        let x = feats4(me, ot);
        let pr2 = pref(&(0..n).map(|i| if i == 0 { f64::NAN } else { (s.c[i] / s.c[i - 1]).ln().powi(2) }).collect::<Vec<_>>());
        let sig48: Vec<f64> = (0..n).map(|t| wmean(&pr2, t, 48).sqrt()).collect();
        let t0 = t0_of(sym);
        let mf: Vec<Option<(f64, f64)>> = (0..n).map(|t| if s.c[t].is_finite() && sig48[t].is_finite() { mfe_at(s, t) } else { None }).collect();
        let tt: Vec<usize> = (0..n).filter(|&t| t % 3 == 0 && mf[t].is_some()).collect();
        let all: Vec<usize> = (0..N4).collect();
        let mut oos: Vec<(usize, f64, f64)> = vec![]; // t, 예측 ln L, 예측 ln S
        for (m0, m1) in &months {
            if *m0 - t0 < 60 * DAY { continue } // 주식: 학습 이력 60일 미만 달 건너뜀
            let tr: Vec<usize> = tt.iter().copied().filter(|&t| s.t[t] >= t0.max(m0 - 365 * DAY) && s.t[t + 48] < *m0).collect();
            let ev: Vec<usize> = tt.iter().copied().filter(|&t| s.t[t] >= *m0 && s.t[t] < *m1).collect();
            let cuts: Vec<Vec<f64>> = (0..N4).map(|f| bin_cuts(&tr.iter().map(|&t| x[t][f]).collect::<Vec<_>>())).collect();
            let xb = |ix: &[usize]| -> Vec<[u8; N4]> { ix.iter().map(|&t| { let mut b = [0u8; N4]; for f in 0..N4 { b[f] = bin_of(x[t][f], &cuts[f]) } b }).collect() };
            let (btr, bev) = (xb(&tr), xb(&ev));
            let yl: Vec<f64> = tr.iter().map(|&t| lnm(mf[t].unwrap().0)).collect();
            let ys: Vec<f64> = tr.iter().map(|&t| lnm(mf[t].unwrap().1)).collect();
            let (ol, _) = boost(&btr, &yl, &all, 3, &[200], &[&bev]);
            let (os, _) = boost(&btr, &ys, &all, 3, &[200], &[&bev]);
            for (i, &t) in ev.iter().enumerate() { oos.push((t, ol[0][0][i], os[0][0][i])) }
        }
        // m_mfeasym 사건(docs/prereg/mfe_rescore_all_20261209.md): 정시 · 이전 달까지 예측 비대칭 10·90% 분위 → 큰 쪽
        for &(t, a1, a2) in &oos {
            if (s.t[t] / 300_000) % 12 != 0 { continue } // 예측 행은 15분 간격(t%3) → 정시 시작 봉 · 결정 = 그 봉 마감(:05)
            let m0 = months.iter().find(|m| s.t[t] >= m.0 && s.t[t] < m.1).unwrap().0;
            let mut prior: Vec<f64> = oos.iter().filter(|o| s.t[o.0] < m0).map(|o| o.1 - o.2).collect();
            if prior.len() < 100 { continue }
            prior.sort_by(f64::total_cmp);
            let v = a1 - a2;
            let side = if v >= prior[prior.len() * 9 / 10] { 1.0 } else if v <= prior[prior.len() / 10] { -1.0 } else { continue };
            mcell(sym, "m_mfeasym"); mark(s.t[t] + 300_000, side, f64::NAN); mcell_off();
        }
        let nt = oos.len();
        let (ml, ms): (Vec<f64>, Vec<f64>) = oos.iter().map(|&(t, ..)| mf[t].unwrap()).unzip();
        let aa: Vec<f64> = (0..nt).map(|i| lnm(ml[i]) - lnm(ms[i])).collect();
        let ah: Vec<f64> = oos.iter().map(|o| o.1 - o.2).collect();
        let pl_: Vec<f64> = oos.iter().map(|o| o.1).collect();
        let sg: Vec<f64> = oos.iter().map(|&(t, ..)| sig48[t]).collect();
        let day: Vec<i64> = oos.iter().map(|&(t, ..)| s.t[t] / DAY).collect();
        let q = |v: &mut Vec<f64>, p: f64| { v.sort_by(f64::total_cmp); v[((v.len() as f64 - 1.0) * p).round() as usize] };
        let shifts = |k: usize| 672 + k * (nt - 1344) / 200;
        // P1 비대칭
        let r1: Vec<(i64, f64, f64, f64)> = (0..nt).map(|i| (day[i], ah[i], aa[i], sg[i])).collect();
        let (e1, _, st1) = ic_boot(&r1, &mut rng);
        let mut b1: Vec<f64> = st1.iter().map(|v| v.0).collect();
        let pl1: Vec<f64> = (0..200).map(|k| spear(&ah, &(0..nt).map(|i| aa[(i + shifts(k)) % nt]).collect::<Vec<_>>())).collect();
        let q1 = 100.0 * pl1.iter().filter(|v| **v < e1).count() as f64 / 200.0;
        // P2 크기(σ48 통제)
        let r2: Vec<(i64, f64, f64, f64)> = (0..nt).map(|i| (day[i], pl_[i], ml[i], sg[i])).collect();
        let (raw2, e2, st2) = ic_boot(&r2, &mut rng);
        let mut b2: Vec<f64> = st2.iter().map(|v| v.1).collect();
        let pl2: Vec<f64> = (0..200).map(|k| day_ic(&pl_, &(0..nt).map(|i| ml[(i + shifts(k)) % nt]).collect::<Vec<_>>(), Some(&sg))).collect();
        let q2 = 100.0 * pl2.iter().filter(|v| **v < e2).count() as f64 / 200.0;
        let r = [e1, q(&mut b1, 0.05), q(&mut b1, 0.10), q1, e2, q(&mut b2, 0.05), q(&mut b2, 0.10), q2];
        // 보조
        let r48: Vec<f64> = oos.iter().map(|&(t, ..)| x[t][1]).collect();
        let base_a = spear(&r48, &aa);
        let base_sig = spear(&sg, &ml);
        let ps_: Vec<f64> = oos.iter().map(|o| o.2).collect();
        let (_, e2s, _) = ic_boot(&(0..nt).map(|i| (day[i], ps_[i], ms[i], sg[i])).collect::<Vec<_>>(), &mut rng);
        // 쓰임새: 예측 큰 쪽 고르기
        let (mut ch, mut ot_) = (vec![], vec![]);
        for i in 0..nt { if ah[i] >= 0.0 { ch.push(ml[i]); ot_.push(ms[i]) } else { ch.push(ms[i]); ot_.push(ml[i]) } }
        let tp_hit = (0..nt).filter(|&i| ml[i] >= pl_[i].exp() - 1e-4).count() as f64 / nt as f64;
        let mut ord: Vec<usize> = (0..nt).collect();
        ord.sort_by(|&a, &b| ah[a].total_cmp(&ah[b]));
        let decs: Vec<String> = (0..10).map(|k| { let w = &ord[k * nt / 10..(k + 1) * nt / 10]; format!("{:+.3}", w.iter().map(|&i| aa[i]).sum::<f64>() / w.len() as f64) }).collect();
        let dec_l: Vec<String> = (0..10).map(|k| { let w = &ord[k * nt / 10..(k + 1) * nt / 10]; format!("{:.0}/{:.0}", w.iter().map(|&i| ml[i]).sum::<f64>() / w.len() as f64 * 1e4, w.iter().map(|&i| ms[i]).sum::<f64>() / w.len() as f64 * 1e4) }).collect();
        writeln!(md, "## {sym}\n\n| 항목 | 값 |\n|---|---|\n\
            | **P1 비대칭 IC** (행 {nt}) | {:+.4} [5% {:+.4} · 10% {:+.4}] · 위약 {:.0}분위 |\n\
            | **P2 MFE_L 부분 IC (σ48 통제)** | {:+.4} [5% {:+.4} · 10% {:+.4}] · 위약 {:.0}분위 |\n\
            | 보조: MFE_L 원 IC 모델 · σ48 만 | {raw2:+.4} · {base_sig:+.4} |\n\
            | 보조: MFE_S 부분 IC | {e2s:+.4} |\n\
            | 보조: 기준선 r48 의 비대칭 IC (모델 없음) | {base_a:+.4} |\n\
            | 쓰임새: 예측 큰 쪽 실제 MFE · 반대쪽 MFE (= 고른 쪽 MAE) | {:.1} · {:.1} bp (차 {:+.1}) |\n\
            | 익절 = 예측 MFE_L 중앙에 둘 때 4시간 안 닿음 | {:.1}% (목표 50%) |\n\
            | Â 10분위별 실제 A | {} |\n\
            | Â 10분위별 실제 MFE_L/MFE_S (bp) | {} |\n",
            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], mean(&ch) * 1e4, mean(&ot_) * 1e4, (mean(&ch) - mean(&ot_)) * 1e4, 100.0 * tp_hit, decs.join(" · "), dec_l.join(" · ")).unwrap();
        res.insert(sym, r);
        eprintln!("{sym} 끝");
    }
    let (e, b) = (res["ETHUSDT"], res["BTCUSDT"]);
    let v = |k: usize| (e[k + 1] > 0.0 && b[k] > 0.0 && e[k + 3] >= 90.0, e[k] > 0.0 && e[k + 2] > 0.0 && b[k] > 0.0);
    let (p1, p2) = (v(0), v(4));
    let g = |x: (bool, bool)| if x.0 { "**엄격 통과**" } else if x.1 { "○ 후보" } else { "✗" };
    writeln!(md, "## 판정 (칸당 단측 95% · BTC 같은 부호 · 위약 ≥ 90)\n\n| 칸 | ETH | BTC | 판정 |\n|---|---|---|---|\n\
        | P1 비대칭 | {:+.4} [5% {:+.4}] · 위약 {:.0} | {:+.4} | {} |\n| P2 크기(σ48 위) | {:+.4} [5% {:+.4}] · 위약 {:.0} | {:+.4} | {} |",
        e[0], e[1], e[3], b[0], g(p1), e[4], e[5], e[7], b[4], g(p2)).unwrap();
    mflush();
    std::fs::write(format!("{dir}/zzentry_mfe4h.md"), &md).unwrap();
    println!("{md}");
}

// ── 후보 심층 진단 (docs/prereg/mfe_candidates_deep_20261209.md) ──
/// 종목별 [(날, 값)] → 같은 가중 묶음 평균 · 날 블록 재표집 단측 p(≤ 0). 건수 < mn 인 종목은 뺌.
fn pooled_p(by_sym: &[Vec<(i64, f64)>], mn: usize, rng: &mut Rng) -> (f64, f64, usize) {
    let v: Vec<&Vec<(i64, f64)>> = by_sym.iter().filter(|x| x.len() >= mn).collect();
    let ns = v.len();
    if ns == 0 { return (f64::NAN, f64::NAN, 0) }
    let mut by: BTreeMap<i64, Vec<(f64, f64)>> = BTreeMap::new();
    for (k, rows) in v.iter().enumerate() { for &(d, x) in rows.iter() { let e = by.entry(d).or_insert(vec![(0.0, 0.0); ns]); e[k].0 += x; e[k].1 += 1.0 } }
    let d: Vec<Vec<(f64, f64)>> = by.into_values().collect();
    let pa = v.iter().map(|r| r.iter().map(|x| x.1).sum::<f64>() / r.len() as f64).sum::<f64>() / ns as f64;
    let neg = (0..NB).filter(|_| {
        let mut acc = vec![(0.0, 0.0); ns];
        for _ in 0..d.len() { let x = &d[rng.next(d.len())]; for k in 0..ns { acc[k].0 += x[k].0; acc[k].1 += x[k].1 } }
        acc.iter().map(|q| if q.1 > 0.0 { q.0 / q.1 } else { 0.0 }).sum::<f64>() / ns as f64 <= 0.0
    }).count();
    (pa, neg as f64 / NB as f64, ns)
}
/// v2 (사전등록 덧붙임 v2): 종목 100건 미만 제외 · ETH·BTC 필수 · 7검사
fn mfedeep(a: &[String]) {
    const MIN_EV: usize = 100;
    const MIN_SUB: usize = 30;
    const NLAG: i64 = 40;
    let mdir = &a[0];
    let want: Vec<String> = std::fs::read_to_string(&a[1]).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| l.to_string()).collect();
    let mut rng = Rng(0x5d1c0e7a3b9f2461);
    let m: HashMap<&str, Vec<[f64; 5]>> = SYM5.iter().map(|&s| (s, load_m1(&format!("{mdir}/m1l_{s}.txt")))).collect();
    let mut ev: BTreeMap<String, BTreeMap<&str, Vec<(i64, f64, f64)>>> = BTreeMap::new();
    for f in &a[2..] {
        for l in std::fs::read_to_string(f).unwrap().lines() {
            let w: Vec<&str> = l.split('\t').collect();
            if !want.iter().any(|x| x == w[1]) { continue }
            let Some(&sym) = SYM5.iter().find(|s| **s == w[0]) else { continue };
            let known: i64 = w[2].parse().unwrap();
            if known < t0_of(sym) { continue }
            ev.entry(w[1].to_string()).or_default().entry(sym).or_default().push((known, w[3].parse().unwrap(), w[4].parse().unwrap()));
        }
    }
    let lnm = |v: f64| (v + 1e-4).ln();
    let score = |sym: &str, known: i64, side: f64, rf: f64| -> Option<(i64, f64, f64, f64)> {
        let (ml, ms) = mfe_m1(&m[sym], known, rf)?;
        let (fs, fo) = if side > 0.0 { (ml, ms) } else { (ms, ml) };
        Some((known / DAY, lnm(fs) - lnm(fo), fs * 1e4, fo * 1e4))
    };
    let recent = day0(2026, 9, 1);
    let names = ["반기", "최근", "겹침 제거", "지연 위약", "한 종목 빼기", "이긴 비율", "bp 차"];
    let mut md = format!("# 4시간 MFE 후보 심층 진단 v2 (사전등록 docs/prereg/mfe_candidates_deep_20261209.md 덧붙임 v2)\n\n\
        종목 {MIN_EV}건 미만 제외 · ETH·BTC 필수 · 3종목+ · 부분 표본 {MIN_SUB}건+ · 묶음 = 종목 평균의 같은 가중 · p = 날 블록 재표집 단측 · 지연 {NLAG}벌\n\n\
        | 칸 | 쓴 종목 | 묶음 A (p) | ①반기 양수 · 앞/뒤 | ②09-01~ A (p) | ③겹침 제거 A (p · 건) | ④지연 분위 | ⑤최대 종목 빼고 A (p) · ETH/BTC | ⑥이긴 비율 | ⑦bp 차 | 놓친 검사 | 분류 |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n");
    let mut excl = String::from("\n## 건수 부족 제외\n\n");
    let mut power = String::from("\n## 검정력 (전진 설계용 · 겹침 제거 사건 기준 · 단측 α .10 · 힘 80%)\n\n| 칸 | 겹침 제거 A | 하루 사건(쓴 종목 합) | 필요 날 수(효과 그대로) | 필요 날 수(효과 절반) |\n|---|---|---|---|---|\n");
    let mut detail = String::from("\n## 종목별 (A · 앞 반/뒤 반 · 지연 분위 · 건수 · 100건 미만 = 뺌)\n\n| 칸 | ETH | BTC | SOXL | QQQ | SPY |\n|---|---|---|---|---|---|\n");
    for nm in &want {
        let Some(es) = ev.get(nm) else { excl += &format!("- {nm}: 사건 없음\n"); continue };
        struct Sy { sym: &'static str, all: Vec<(i64, f64)>, h1: Vec<(i64, f64)>, h2: Vec<(i64, f64)>, rc: Vec<(i64, f64)>, dd: Vec<(i64, f64)>, lag: Vec<f64>, win: f64, bp: f64 }
        let mut ss: Vec<Sy> = vec![];
        let mut drow = format!("| {nm} ");
        for sym in SYM5 {
            let rows = es.get(sym).cloned().unwrap_or_default();
            let mut rows = rows;
            rows.sort_by_key(|r| r.0);
            let sc: Vec<(i64, (i64, f64, f64, f64))> = rows.iter().filter_map(|&(k, sd, rf)| score(sym, k, sd, rf).map(|x| (k, x))).collect();
            if sc.len() < MIN_EV { drow += &format!("| 뺌({}) ", sc.len()); continue }
            let med = sc[sc.len() / 2].0;
            let pick = |f: &dyn Fn(i64) -> bool| -> Vec<(i64, f64)> { sc.iter().filter(|x| f(x.0)).map(|x| (x.1 .0, x.1 .1)).collect() };
            let mut last = i64::MIN / 2;
            let dd: Vec<(i64, f64)> = sc.iter().filter(|x| { if x.0 >= last + 240 * 60_000 { last = x.0; true } else { false } }).map(|x| (x.1 .0, x.1 .1)).collect();
            let lag: Vec<f64> = (1..=NLAG).map(|k| { let v: Vec<f64> = rows.iter().filter_map(|&(kn, sd, _)| score(sym, kn + k * DAY, sd, f64::NAN).map(|x| x.1)).collect(); if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 } }).collect();
            let y = Sy { sym, all: pick(&|_| true), h1: pick(&|k| k < med), h2: pick(&|k| k >= med), rc: pick(&|k| k >= recent), dd, lag,
                win: sc.iter().filter(|x| x.1 .2 > x.1 .3).count() as f64 / sc.len() as f64, bp: sc.iter().map(|x| x.1 .2 - x.1 .3).sum::<f64>() / sc.len() as f64 };
            let mean = |v: &[(i64, f64)]| v.iter().map(|x| x.1).sum::<f64>() / v.len().max(1) as f64;
            let ma = mean(&y.all);
            let fin: Vec<f64> = y.lag.iter().copied().filter(|x| x.is_finite()).collect();
            drow += &format!("| {ma:+.3} · {:+.2}/{:+.2} · {:.0} · {} ", mean(&y.h1), mean(&y.h2), 100.0 * fin.iter().filter(|x| **x < ma).count() as f64 / fin.len().max(1) as f64, sc.len());
            ss.push(y);
        }
        detail += &(drow + "|\n");
        let has = |s: &str| ss.iter().any(|y| y.sym == s);
        if !(has("ETHUSDT") && has("BTCUSDT") && ss.len() >= 3) { excl += &format!("- {nm}: 100건+ 종목 {} ({})\n", ss.len(), ss.iter().map(|y| &y.sym[..y.sym.len() - 4]).collect::<Vec<_>>().join("·")); continue }
        let col = |f: &dyn Fn(&Sy) -> Vec<(i64, f64)>| -> Vec<Vec<(i64, f64)>> { ss.iter().map(f).collect() };
        let mean = |v: &[(i64, f64)]| v.iter().map(|x| x.1).sum::<f64>() / v.len().max(1) as f64;
        let (pa, pp, ns) = pooled_p(&col(&|y| y.all.clone()), MIN_EV, &mut rng);
        let (q1, _, _) = pooled_p(&col(&|y| y.h1.clone()), MIN_SUB, &mut rng);
        let (q2, _, _) = pooled_p(&col(&|y| y.h2.clone()), MIN_SUB, &mut rng);
        let halves: Vec<f64> = ss.iter().flat_map(|y| [mean(&y.h1), mean(&y.h2)]).collect();
        let hpos = halves.iter().filter(|x| **x > 0.0).count();
        let (qr, pr, nr) = pooled_p(&col(&|y| y.rc.clone()), MIN_SUB, &mut rng);
        let (qd, pd, _) = pooled_p(&col(&|y| y.dd.clone()), MIN_SUB, &mut rng);
        let nd: usize = ss.iter().map(|y| y.dd.len()).sum();
        let lagm: Vec<f64> = (0..NLAG as usize).map(|k| { let xs: Vec<f64> = ss.iter().map(|y| y.lag[k]).filter(|x| x.is_finite()).collect(); xs.iter().sum::<f64>() / xs.len().max(1) as f64 }).collect();
        let lpct = 100.0 * lagm.iter().filter(|x| **x < pa).count() as f64 / lagm.len() as f64;
        let top = (0..ss.len()).max_by(|&i, &j| mean(&ss[i].all).total_cmp(&mean(&ss[j].all))).unwrap();
        let rest: Vec<Vec<(i64, f64)>> = ss.iter().enumerate().filter(|(i, _)| *i != top).map(|(_, y)| y.all.clone()).collect();
        let (qo, po, _) = pooled_p(&rest, MIN_EV, &mut rng);
        let (ae, ab) = (mean(&ss.iter().find(|y| y.sym == "ETHUSDT").unwrap().all), mean(&ss.iter().find(|y| y.sym == "BTCUSDT").unwrap().all));
        let wr = ss.iter().map(|y| y.win).sum::<f64>() / ss.len() as f64;
        let bd = ss.iter().map(|y| y.bp).sum::<f64>() / ss.len() as f64;
        // 검정력(전진 설계용): 겹침 제거 사건의 종목별 sd·하루 건수 → 묶음(같은 가중) 단측 z ≥ 1.2816+0.8416 에 필요한 날 수(효과 그대로 · 절반)
        let need = |eff: f64| -> f64 {
            let k = ss.len() as f64;
            let v: f64 = ss.iter().map(|y| { let xs: Vec<f64> = y.dd.iter().map(|x| x.1).collect(); let mu = xs.iter().sum::<f64>() / xs.len() as f64; let sd2 = xs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (xs.len() - 1) as f64; let span = (y.all.last().unwrap().0 - y.all[0].0 + 1) as f64; sd2 / (xs.len() as f64 / span) }).sum::<f64>() / (k * k);
            ((1.2816 + 0.8416) / eff).powi(2) * v
        };
        let rate: f64 = ss.iter().map(|y| y.dd.len() as f64 / (y.all.last().unwrap().0 - y.all[0].0 + 1) as f64).sum();
        power += &format!("| {nm} | {qd:+.3} | {rate:.2} | {:.0} | {:.0} |\n", need(qd), need(qd / 2.0));
        let ok = [hpos * 4 >= halves.len() * 3 && q1 > 0.0 && q2 > 0.0, qr > 0.0 && pr < 0.20, pd < 0.10, lpct >= 95.0, qo > 0.0 && po < 0.10 && ae > 0.0 && ab > 0.0, wr > 0.5, bd > 0.0];
        let miss: Vec<&str> = (0..7).filter(|&k| !ok[k]).map(|k| names[k]).collect();
        let c = |b: bool| if b { "✓" } else { "✗" };
        let cls = match miss.len() { 0 => "**견고**", 1 | 2 => "흔들림", _ => "탈락" };
        let used = ss.iter().map(|y| &y.sym[..y.sym.len() - 4]).collect::<Vec<_>>().join("·");
        md += &format!("| {nm} | {used} | {pa:+.3} ({pp:.3}) | {} {hpos}/{} · {q1:+.3}/{q2:+.3} | {} {qr:+.3} ({pr:.2} · {nr}) | {} {qd:+.3} ({pd:.3} · {nd}) | {} {lpct:.0} | {} {qo:+.3} ({po:.3}) −{} · {ae:+.2}/{ab:+.2} | {} {:.1}% | {} {bd:+.1} | {} | {cls} |\n",
            c(ok[0]), halves.len(), c(ok[1]), c(ok[2]), c(ok[3]), c(ok[4]), &ss[top].sym[..ss[top].sym.len() - 4], c(ok[5]), wr * 100.0, c(ok[6]), if miss.is_empty() { "—".into() } else { miss.join("·") });
        let _ = ns;
        eprintln!("{nm} 끝");
    }
    md += &excl;
    md += &power;
    md += &detail;
    std::fs::write(format!("{mdir}/mfe_deep.md"), &md).unwrap();
    println!("{md}");
}

// ── MFE 재채점 (docs/prereg/mfe_rescore_session_20261209.md) ──
// ponytail: 사건 내보내기는 thread_local 통 -- 각 연구 서명을 안 바꾸려고. ZZ_MFE_DUMP 없으면 아무것도 안 쌓음.
thread_local! {
    static MCELL: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    static MBUF: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}
pub(crate) fn mcell(sym: &str, cell: &str) { if std::env::var("ZZ_MFE_DUMP").is_ok() { MCELL.with(|c| *c.borrow_mut() = Some(format!("{sym}\t{cell}"))) } }
pub(crate) fn mcell_off() { MCELL.with(|c| *c.borrow_mut() = None) }
/// 결정 시각 known(ms · 그때까지 마감된 봉만 씀) · 방향 · 기준가(NaN = known 직전 1분 종가)
pub(crate) fn mark(known: i64, side: f64, rf: f64) {
    MCELL.with(|c| if let Some(k) = c.borrow().as_ref() { MBUF.with(|b| b.borrow_mut().push(format!("{k}\t{known}\t{side}\t{rf}"))) })
}
pub(crate) fn mflush() {
    let Ok(p) = std::env::var("ZZ_MFE_DUMP") else { return };
    use std::io::Write as _;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(p).unwrap();
    MBUF.with(|b| { for l in b.borrow_mut().drain(..) { writeln!(f, "{l}").unwrap() } });
}
/// (MFE_L, MFE_S) 240분 · m = 1분봉 [t o h l c] · 없으면 None
pub(crate) fn mfe_m1(m: &[[f64; 5]], known: i64, rf: f64) -> Option<(f64, f64)> {
    let i = m.partition_point(|x| (x[0] as i64) < known);
    if i == 0 || i + 240 > m.len() || m[i][0] as i64 != known || m[i + 239][0] as i64 - known > 300 * 60_000 { return None }
    let r = if rf.is_finite() { rf } else { m[i - 1][4] };
    let (hi, lo) = m[i..i + 240].iter().fold((f64::MIN, f64::MAX), |a, x| (a.0.max(x[2]), a.1.min(x[3])));
    Some(((hi / r - 1.0).max(0.0), (1.0 - lo / r).max(0.0)))
}
fn mfeall(a: &[String]) {
    let mdir = &a[0];
    let mut rng = Rng(0x082efa98ec4e6c89);
    let m: HashMap<&str, Vec<[f64; 5]>> = SYM5.iter().filter(|s| std::path::Path::new(&format!("{mdir}/m1l_{s}.txt")).exists()).map(|&s| (s, load_m1(&format!("{mdir}/m1l_{s}.txt")))).collect();
    // (칸, 자산) → [(날, A, A_롱, MFE 신호, MFE 반대)]
    let mut cells: BTreeMap<(String, String), Vec<(i64, f64, f64, f64, f64)>> = BTreeMap::new();
    let lnm = |v: f64| (v + 1e-4).ln();
    for f in &a[1..] {
        for l in std::fs::read_to_string(f).unwrap().lines() {
            let w: Vec<&str> = l.split('\t').collect();
            let (sym, cell, known, side, rf) = (w[0], w[1], w[2].parse::<i64>().unwrap(), w[3].parse::<f64>().unwrap(), w[4].parse::<f64>().unwrap());
            let t0 = t0_of(sym);
            if known < t0 { continue }
            let Some(mm) = m.get(sym) else { continue };
            let Some((ml, ms)) = mfe_m1(mm, known, rf) else { continue };
            let al = lnm(ml) - lnm(ms);
            let (fs, fo) = if side > 0.0 { (ml, ms) } else { (ms, ml) };
            cells.entry((cell.to_string(), sym.to_string())).or_default().push((known / DAY, side * al, al, fs * 1e4, fo * 1e4));
        }
    }
    // 칸 통계: 날 블록 재표집 → (평균 A, 10% 하한, 단측 p, 평균 A_롱, MFE 신호, MFE 반대, 건수)
    let stat = |v: &[(i64, f64, f64, f64, f64)], rng: &mut Rng| -> [f64; 7] {
        let mut by: BTreeMap<i64, (f64, f64)> = BTreeMap::new();
        for r in v { let e = by.entry(r.0).or_default(); e.0 += r.1; e.1 += 1.0 }
        let d: Vec<(f64, f64)> = by.into_values().collect();
        let mut st: Vec<f64> = (0..NB).map(|_| { let (mut a, mut n) = (0.0, 0.0); for _ in 0..d.len() { let x = d[rng.next(d.len())]; a += x.0; n += x.1 } a / n }).collect();
        st.sort_by(f64::total_cmp);
        let col = |k: usize| mean(&v.iter().map(|r| [r.1, r.2, r.3, r.4][k]).collect::<Vec<_>>());
        [col(0), st[NB / 10], st.iter().filter(|x| **x <= 0.0).count() as f64 / NB as f64, col(1), col(2), col(3), v.len() as f64]
    };
    let names: Vec<String> = cells.keys().map(|k| k.0.clone()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    let mut r: HashMap<(String, &str), [f64; 7]> = HashMap::new();
    for nm in &names { for sym in SYM5 { if let Some(v) = cells.get(&(nm.clone(), sym.to_string())) { if v.len() >= 30 { r.insert((nm.clone(), sym), stat(v, &mut rng)); } } } }
    // Holm: ETH 칸만(주 자산) · 재현 = 나머지 종목(30건+) 중 3/4 이상(4개 미만이면 과반) 같은 부호
    let mut ps: Vec<(usize, f64)> = names.iter().enumerate().filter_map(|(j, nm)| r.get(&(nm.clone(), "ETHUSDT")).map(|x| (j, x[2]))).collect();
    ps.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut holm = vec![false; names.len()];
    let nf = ps.len();
    for (j, (k, p)) in ps.iter().enumerate() { if *p <= 0.10 / (nf - j) as f64 { holm[*k] = true } else { break } }
    let mut md = format!("# 이번 세션 매매 규칙 → 4시간 MFE 재채점 · 5종목 (사전등록 docs/prereg/mfe_rescore_session_20261209.md 덧붙임)\n\n\
        A = ln(MFE 신호 방향+1bp) − ln(MFE 반대+1bp) · 칸 = 평균 A (단측 p · 건수) · Holm = ETH {nf}칸 α .10 · A_롱 = ETH 같은 사건 항상 롱 · 재현 = 나머지 종목 같은 부호 수\n\n\
        | 칸 | ETH | BTC | SOXL | QQQ | SPY | ETH A_롱 | ETH MFE 신호/반대 bp | 재현 | Holm | 엄격 | 후보 |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n");
    let (mut ns, mut nc) = (0, 0);
    let mut sym_pos = [0usize; 5];
    let mut sym_sig = [0usize; 5];
    for (j, nm) in names.iter().enumerate() {
        let cellf = |sym: &str| r.get(&(nm.clone(), sym)).map_or("—".into(), |x| format!("{:+.3} ({:.2} · {:.0})", x[0], x[2], x[6]));
        for (k, sym) in SYM5.iter().enumerate() { if let Some(x) = r.get(&(nm.clone(), *sym)) { if x[0] > 0.0 { sym_pos[k] += 1 } if x[2] < 0.10 && x[0] > 0.0 { sym_sig[k] += 1 } } }
        let Some(e) = r.get(&(nm.clone(), "ETHUSDT")) else {
            writeln!(md, "| {nm} | — | {} | {} | {} | {} | — | — | — | — | — | — |", cellf("BTCUSDT"), cellf("SOXLUSDT"), cellf("QQQUSDT"), cellf("SPYUSDT")).unwrap();
            continue
        };
        let others: Vec<f64> = SYM5[1..].iter().filter_map(|sy| r.get(&(nm.clone(), *sy)).map(|x| x[0])).collect();
        let same = others.iter().filter(|v| **v * e[0] > 0.0).count();
        let need = if others.len() >= 4 { 3 } else { others.len() / 2 + 1 };
        let rep_ok = !others.is_empty() && same >= need;
        let strict = holm[j] && e[0] > 0.0 && e[0] > e[3].abs() && rep_ok;
        let cand = e[2] < 0.10 && e[0] > 0.0 && rep_ok;
        ns += strict as usize; nc += cand as usize;
        writeln!(md, "| {nm} | {} | {} | {} | {} | {} | {:+.3} | {:.0} / {:.0} | {same}/{} | {} | {} | {} |", cellf("ETHUSDT"), cellf("BTCUSDT"), cellf("SOXLUSDT"), cellf("QQQUSDT"), cellf("SPYUSDT"), e[3], e[4], e[5], others.len(),
            if holm[j] { "생존" } else { "—" }, if strict { "**통과**" } else { "✗" }, if cand { "○" } else { "✗" }).unwrap();
    }
    // 5종목 묶음(rsi2_mfe_confirm): 종목별 평균 A 의 단순 평균 · 날짜를 종목 공통으로 함께 재표집
    md.push_str("\n| 칸 | 묶음 평균 A | 10% 하한 | 단측 p | 묶음 A_롱 | 양수 종목 | 묶음 Holm(4/5+) |\n|---|---|---|---|---|---|---|\n");
    let mut pool: Vec<(String, f64, f64, f64, f64, usize, usize)> = vec![]; // (칸, 평균, 하한, p, A_롱, 양수, 종목 수)
    for nm in &names {
        let syms: Vec<&str> = SYM5.iter().copied().filter(|s| r.contains_key(&(nm.clone(), *s))).collect();
        if syms.len() < 2 { continue }
        let ns5 = syms.len();
        let mut by: BTreeMap<i64, Vec<(f64, f64)>> = BTreeMap::new(); // 날 → 종목별 (합 A, 건수)
        for (k, sy) in syms.iter().enumerate() {
            for x in &cells[&(nm.clone(), sy.to_string())] { let e = by.entry(x.0).or_insert(vec![(0.0, 0.0); ns5]); e[k].0 += x.1; e[k].1 += 1.0 }
        }
        let d: Vec<Vec<(f64, f64)>> = by.into_values().collect();
        let mut st: Vec<f64> = (0..NB).map(|_| {
            let mut acc = vec![(0.0, 0.0); ns5];
            for _ in 0..d.len() { let x = &d[rng.next(d.len())]; for k in 0..ns5 { acc[k].0 += x[k].0; acc[k].1 += x[k].1 } }
            acc.iter().map(|q| if q.1 > 0.0 { q.0 / q.1 } else { 0.0 }).sum::<f64>() / ns5 as f64
        }).collect();
        st.sort_by(f64::total_cmp);
        let pa = syms.iter().map(|sy| r[&(nm.clone(), *sy)][0]).sum::<f64>() / ns5 as f64;
        let pl = syms.iter().map(|sy| r[&(nm.clone(), *sy)][3]).sum::<f64>() / ns5 as f64;
        let pos = syms.iter().filter(|sy| r[&(nm.clone(), **sy)][0] > 0.0).count();
        pool.push((nm.clone(), pa, st[NB / 10], st.iter().filter(|x| **x <= 0.0).count() as f64 / NB as f64, pl, pos, ns5));
    }
    // 보조 묶음 판정(docs/prereg/mfe_rescore_all_20261209.md): 묶음 p 에 칸 전체 Holm α .10 · 양수 4/5 이상(5종목 미만이면 전부)
    let mut po: Vec<usize> = (0..pool.len()).collect();
    po.sort_by(|&a, &b| pool[a].3.total_cmp(&pool[b].3));
    let mut ph = vec![false; pool.len()];
    for (j, &k) in po.iter().enumerate() { if pool[k].3 <= 0.10 / (pool.len() - j) as f64 { ph[k] = true } else { break } }
    for (k, (nm, pa, lo, p, pl, pos, ns5)) in pool.iter().enumerate() {
        let ok = ph[k] && *pa > 0.0 && *pos >= if *ns5 >= 5 { 4 } else { *ns5 };
        writeln!(md, "| {nm} | {pa:+.3} | {lo:+.3} | {p:.4} | {pl:+.3} | {pos}/{ns5} | {} |", if ok { "**통과**" } else if ph[k] { "Holm 생존" } else { "—" }).unwrap();
    }
    writeln!(md, "\n엄격 {ns} · 후보 {nc} / ETH {nf}칸 (단측 .10 우연 기대 ≈ {:.1})\n\n종목별 «평균 A > 0» 칸 수 · «단측 p < .10 이고 양수» 칸 수: {}", nf as f64 * 0.10,
        SYM5.iter().enumerate().map(|(k, sy)| format!("{} {}·{}", &sy[..sy.len() - 4], sym_pos[k], sym_sig[k])).collect::<Vec<_>>().join(" · ")).unwrap();
    std::fs::write(format!("{mdir}/mfe_rescore.md"), &md).unwrap();
    println!("{md}");
}

// ── 지금까지 진입 규칙 MFE 재채점 (docs/prereg/mfe_rescore_all_20261209.md) -- zz R1~R4 · 지표 타점(나) 진입 사건만 내보냄 ──
fn mfezz(a: &[String]) {
    use crate::chartune::{signals, C};
    let dir = &a[0];
    std::env::var("ZZ_MFE_DUMP").expect("ZZ_MFE_DUMP");
    let ld: Vec<(&str, S)> = sy().into_iter().map(|sym| (sym, load(&format!("{dir}/b5_{sym}.txt")))).collect();
    let zl3: Vec<(Z, Vec<i8>)> = ld.iter().map(|(_, s)| { let z = zigs(s, Arm::B); let l = leg3_of(s, &z); (z, l) }).collect();
    for (ai, (sym, s)) in ld.iter().enumerate() {
        let (z, leg3) = (&zl3[ai].0, &zl3[ai].1);
        let n = s.c.len();
        let put = |cell: &str, ev: &mut dyn Iterator<Item = (usize, f64)>| { mcell(sym, cell); for (c, sd) in ev { if c < n { mark(s.t[c] + M5, sd, f64::NAN) } } mcell_off() };
        // R1: 꼭지 확정 봉 c = e − 1
        let tr = trades(s, z);
        for (k, nm) in CELL.iter().enumerate() { put(&format!("zz1:{nm}"), &mut tr.iter().filter(|t| t.cell == Some(k)).map(|t| (t.e - 1, t.side))) }
        put("zz1:CVD 다이버전스", &mut tr.iter().filter(|t| t.div).map(|t| (t.e - 1, t.side)));
        for (cn, evs) in r2_cells(s, z) { put(&format!("zz2:{cn}"), &mut evs.iter().map(|e| (e.c, e.side))) }
        for (cn, evs, _) in r3_cells(s, z, leg3) { put(&format!("zz3:{cn}"), &mut evs.into_iter()) }
        // R4 (r4 와 같은 정의)
        let sg = segs(leg3);
        let first = |a: usize, b: usize, sd: f64, ok: &dyn Fn(usize) -> bool| z.price.iter().find(|q| q.c >= a && q.c < b && (if q.hi { -1.0 } else { 1.0 }) == sd && ok(q.c)).map(|q| (q.c, sd));
        let co = |c: usize, sd: f64| z.leg_cvd[c] as f64 == sd && z.leg_oi[c] == 1;
        put("zz4:R4-1 다리 확정 즉시", &mut sg.iter().map(|&(a, _, sd)| (a, sd)));
        put("zz4:R4-2 다리 안 첫 1% 눌림", &mut sg.iter().filter_map(|&(a, b, sd)| first(a, b, sd, &|_| true)));
        put("zz4:R4-3 첫 1% 눌림 ∩ CVD·OI", &mut sg.iter().filter_map(|&(a, b, sd)| first(a, b, sd, &|c| co(c, sd))));
        put("zz4:R4-4 다리 안 VWMA 지정가(체결 봉)", &mut sg.iter().filter_map(|&(a, b, sd)| (a + 1..b.min(n)).find(|&f| z.vw[f - 1].is_some_and(|v| sd * (s.c[f - 1] - v) > 0.0 && touch(s, f, sd, v))).map(|f| (f, sd))));
        if !is_stock(sym) {
            let oi = ld.iter().position(|(o, _)| !is_stock(o) && o != sym).unwrap();
            assert_eq!(s.t, ld[oi].1.t, "ETH·BTC 봉 격자 같아야 함");
            let other = &zl3[oi].1;
            put("zz4:R4-5 R4-2 ∩ 다른 자산 3% 다리 일치", &mut sg.iter().filter_map(|&(a, b, sd)| first(a, b, sd, &|c| other[c] as f64 == sd)));
        }
        // 지표 타점 (나): ETH 화면 값 17칩 · 3% 다리 안 첫 같은 방향 신호(결정 봉)
        let k = crate::chartind::load_file(&format!("{dir}/m1l_{sym}.txt"), s.t[0], s.t[n - 1] + M5);
        let bs: HashMap<usize, crate::chartind::B> = [5usize, 15, 30, 60, 120, 240, 1440].iter().map(|&m| (m, crate::chartind::bars(&k, m))).collect();
        let mut seg_of = vec![usize::MAX; n];
        for (j, &(a0, b0, _)) in sg.iter().enumerate() { for x in &mut seg_of[a0..b0] { *x = j } }
        let cfg: [(&str, C); 17] = [("ORB 45분·창 72", C::Orb(45, 72)), ("ORB 60분·창 144", C::Orb(60, 144)), ("CCI 1h n20 ±100", C::Cci(60, 20, 100.0)), ("RSI2 15m 10/90 SMA200", C::Rsi(15, 2, 10.0, 200)),
            ("RSI 다이버전스 15m", C::Div(15, 5, 60, 14)), ("스윙 돌파 1h N50", C::Sw(60, 50)), ("스윙 돌파 30m N50", C::Sw(30, 50)), ("OB 15m N10", C::Ob(15, 10)), ("OB 5m N10", C::Ob(5, 10)),
            ("FVG 15m", C::Fvg(15, 0.0)), ("EMA 5 교차", C::Ema(5)), ("EMA 20 교차", C::Ema(20)), ("SMMA 21 교차", C::Smma(21)), ("SMMA 50 교차", C::Smma(50)), ("VWMA 100 교차", C::Vwma(100)),
            ("볼린저 20·2σ 되돌림", C::Bb(20, 2.0)), ("일봉 SMA 50 교차", C::Smad(50))];
        for (nm, c) in cfg {
            let mut seen = vec![false; sg.len()];
            let ev: Vec<(usize, f64)> = signals(c, &bs).iter().filter_map(|&(t, d, ..)| { let e = s.t.partition_point(|x| *x < t); (e >= 1 && e < n).then(|| (e - 1, d as f64)) })
                .filter(|&(c, sd)| leg3[c] as f64 == sd && seg_of[c] != usize::MAX && !std::mem::replace(&mut seen[seg_of[c]], true)).collect();
            put(&format!("zzind:{nm}"), &mut ev.into_iter());
        }
        eprintln!("{sym} 끝");
    }
    mflush();
}
