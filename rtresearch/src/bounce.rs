//! «요란한 하락 뒤 되돌림» 새 검정(2026-12-03) — 사전등록 docs/prereg/volatile_downtrend_bounce_20261203.md
//!   bounce <pre2022 1분 CSV 폴더> <data 폴더(5분 CSV)> → tmp/bounce_20261203/results.md
use crate::trendvol::bootn;
use std::collections::BTreeMap;
use std::fmt::Write as _;

const OUT: &str = "tmp/bounce_20261203";

struct S { t: Vec<i64>, c: Vec<f64>, bm: usize }

fn load(sql: &str, bm: usize) -> S {
    let c = duckdb::Connection::open_in_memory().unwrap();
    let mut st = c.prepare(sql).unwrap();
    let mut rows = st.query([]).unwrap();
    let mut s = S { t: vec![], c: vec![], bm };
    while let Some(r) = rows.next().unwrap() {
        let t: i64 = r.get(0).unwrap();
        if s.t.last() == Some(&t) { continue }
        s.t.push(t); s.c.push(r.get(1).unwrap());
    }
    s
}

/// 정시 사건: (날, 변동성 비, 직전 4h 수익 bp, 4h 부호, 24h 부호, [1h·4h·12h 뒤 원 수익 bp])
#[derive(Clone, Copy)]
struct Ev { day: i64, ratio: f64, r4: f64, s4: f64, s24: f64, y: [f64; 3] }

fn events(s: &S) -> Vec<Ev> {
    let (bm, n) = (s.bm, s.c.len());
    let (w24, w4) = (1440 / bm, 240 / bm);
    let span = |a: usize, b: usize, mins: usize| s.t[b] - s.t[a] == (mins * 60_000) as i64;
    let mut rv = vec![f64::NAN; n];
    let mut s2 = 0.0;
    for i in 1..n {
        let r = (s.c[i] / s.c[i - 1]).ln();
        s2 += r * r;
        if i > w24 { let o = (s.c[i - w24] / s.c[i - w24 - 1]).ln(); s2 -= o * o; rv[i] = s2.max(0.0).sqrt() }
    }
    let mut hrv: Vec<f64> = Vec::new();
    let mut out = Vec::new();
    for i in w24 + 1..n {
        if (s.t[i] + (bm * 60_000) as i64) % 3_600_000 != 0 { continue }
        hrv.push(rv[i]);
        if !span(i - w24 - 1, i, 1440 + bm) || hrv.len() < 721 { continue } // 구멍 걸친 RV 는 안 씀
        let mut w: Vec<f64> = hrv[hrv.len() - 721..hrv.len() - 1].iter().cloned().filter(|x| x.is_finite()).collect();
        if w.len() < 600 { continue }
        w.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = w[w.len() / 2];
        let (r4, r24) = (s.c[i] / s.c[i - w4] - 1.0, s.c[i] / s.c[i - w24] - 1.0);
        let mut y = [f64::NAN; 3];
        for (j, mins) in [60usize, 240, 720].iter().enumerate() {
            let k = i + mins / bm;
            if k < n && span(i, k, *mins) { y[j] = (s.c[k] / s.c[i] - 1.0) * 1e4 }
        }
        out.push(Ev { day: s.t[i] / 86_400_000, ratio: rv[i] / med, r4: r4 * 1e4, s4: r4.signum(), s24: r24.signum(), y });
    }
    out
}

fn down(e: &Ev) -> bool { e.s4 < 0.0 && e.s24 < 0.0 }
fn up(e: &Ev) -> bool { e.s4 > 0.0 && e.s24 > 0.0 }
fn loud(e: &Ev) -> bool { e.ratio > 1.25 }
fn mid(e: &Ev) -> bool { e.ratio >= 0.8 && e.ratio <= 1.25 }

/// H1: 평균 y(조건·요란) − 평균 y(조건·보통) — (추정, 단측90, 95% 하, 95% 상, n요란, n보통, 요란 평균, 보통 평균, 요란 적중, 보통 적중)
fn h1(ev: &[Ev], cond: fn(&Ev) -> bool, j: usize, plant: f64) -> [f64; 10] {
    let mut days: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
    let mut a = [0.0; 6]; // n요란, n보통, 합 요란, 합 보통, 적중 요란, 적중 보통
    for e in ev.iter().filter(|e| cond(e) && e.y[j].is_finite()) {
        let (l, m) = (loud(e), mid(e));
        if !l && !m { continue }
        let y = e.y[j] + if l { plant } else { 0.0 };
        let d = days.entry(e.day).or_insert(vec![0.0; 4]);
        let k = if l { 0 } else { 1 };
        d[2 * k] += y; d[2 * k + 1] += 1.0;
        a[k] += 1.0; a[2 + k] += y; if y > 0.0 { a[4 + k] += 1.0 }
    }
    let b = bootn(&days, &|s| s[0] / s[1] - s[2] / s[3]);
    [b.0, b.1, b.2, b.3, a[0], a[1], a[2] / a[0], a[3] / a[1], a[4] / a[0], a[5] / a[1]]
}

/// H2: 하락 사건을 직전 4h 수익 5분위로 나눠 분위마다 Δ, 요란 건수 가중 평균 — (추정, 단측90, 분위별 Δ 문자열)
fn h2(ev: &[Ev], plant: f64) -> (f64, f64, String) {
    let mut r: Vec<f64> = ev.iter().filter(|e| down(e) && e.y[1].is_finite()).map(|e| e.r4).collect();
    r.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let edge: Vec<f64> = (1..5).map(|q| r[r.len() * q / 5]).collect();
    let qof = |x: f64| edge.iter().filter(|&&e| x >= e).count();
    let mut days: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
    for e in ev.iter().filter(|e| down(e) && e.y[1].is_finite()) {
        let (l, m) = (loud(e), mid(e));
        if !l && !m { continue }
        let q = qof(e.r4);
        let d = days.entry(e.day).or_insert(vec![0.0; 20]);
        let k = 4 * q + if l { 0 } else { 2 };
        d[k] += e.y[1] + if l { plant } else { 0.0 }; d[k + 1] += 1.0;
    }
    let stat = |s: &[f64]| {
        let (mut num, mut den) = (0.0, 0.0);
        for q in 0..5 {
            let b = &s[4 * q..4 * q + 4];
            if b[1] > 0.0 && b[3] > 0.0 { num += b[1] * (b[0] / b[1] - b[2] / b[3]); den += b[1] }
        }
        num / den
    };
    let (est, lo, _, _) = bootn(&days, &stat);
    let mut tot = vec![0.0; 20];
    for v in days.values() { for k in 0..20 { tot[k] += v[k] } }
    let per = (0..5).map(|q| { let b = &tot[4 * q..4 * q + 4]; format!("분위{}(요란 {}) {:+.1}", q + 1, b[1], b[0] / b[1] - b[2] / b[3]) }).collect::<Vec<_>>().join(" · ");
    (est, lo, per)
}

pub fn run(a: &[String]) {
    std::fs::create_dir_all(OUT).unwrap();
    let pre = &a[0];
    let data = &a[1];
    let samples: Vec<(&str, Vec<(String, S)>)> = vec![
        ("A 과거 구간(2020~2021 · ETH·BTC·XRP·SOL · 1분)", ["ETHUSDT", "BTCUSDT", "XRPUSDT", "SOLUSDT"].iter().map(|s| (s.to_string(),
            load(&format!("select column00::BIGINT, column04::DOUBLE from read_csv('{pre}/{s}-1m-20*.csv', header=false) order by 1"), 1))).collect()),
        ("B 다른 코인(2022~2026-08 · ADA·AVAX·BNB·DOGE·LINK · 5분)", ["ada", "avax", "bnb", "doge", "link"].iter().map(|s| (s.to_string(),
            load(&format!("select ts::BIGINT, close::DOUBLE from read_csv('{data}/{s}_5m_202*.csv', header=true, union_by_name=true) order by 1"), 5))).collect()),
    ];
    let mut o = String::new();
    writeln!(o, "# 결과 원표 — 요란한 하락 뒤 되돌림 (rtresearch bounce)\n").unwrap();
    for (name, coins) in &samples {
        let mut ev: Vec<Ev> = Vec::new();
        let mut per = String::new();
        for (sym, s) in coins {
            let e = events(s);
            let d = h1(&e, down, 1, 0.0);
            write!(per, "{sym} Δ {:+.1}(요란 {}) · ", d[0], d[4]).unwrap();
            ev.extend(e);
        }
        let r1 = h1(&ev, down, 1, 0.0);
        let (e2, lo2, per2) = h2(&ev, 0.0);
        let p1 = h1(&ev, down, 1, 5.0);
        let (pe2, plo2, _) = h2(&ev, 5.0);
        let pass1 = r1[1] > 0.0;
        let pass2 = lo2 > 0.0;
        writeln!(o, "## {name}\n\n정시 사건 {} · 하락 추세 요란 {} · 보통 {}\n", ev.len(), r1[4], r1[5]).unwrap();
        writeln!(o, "- **H1** Δ(4h, 원 수익) **{:+.2}bp** (단측90 하한 {:+.2} · 95% [{:+.2}, {:+.2}]) → {} · 요란 평균 {:+.2} · 보통 평균 {:+.2} · 적중 {:.1}% vs {:.1}%",
            r1[0], r1[1], r1[2], r1[3], if pass1 { "통과" } else { "불통과" }, r1[6], r1[7], 100.0 * r1[8], 100.0 * r1[9]).unwrap();
        writeln!(o, "- **H2** 직전 4h 하락 크기 5분위 통제 Δ **{e2:+.2}bp** (단측90 하한 {lo2:+.2}) → {} · {per2}", if pass2 { "통과" } else { "불통과" }).unwrap();
        writeln!(o, "- 코인별 H1: {per}").unwrap();
        writeln!(o, "- 양성 대조(요란 y 에 5bp): H1 {:+.2} (하한 {:+.2}) · H2 {pe2:+.2} (하한 {plo2:+.2})", p1[0], p1[1]).unwrap();
        // 보조
        let mut dd: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
        let mut all: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
        for e in &ev {
            if !e.y[1].is_finite() { continue }
            let d = all.entry(e.day).or_insert(vec![0.0; 2]); d[0] += e.y[1]; d[1] += 1.0;
            if down(e) && loud(e) { let d = dd.entry(e.day).or_insert(vec![0.0; 2]); d[0] += e.y[1] - 10.0; d[1] += 1.0 }
        }
        let tv = bootn(&dd, &|s| s[0] / s[1]);
        let dr = bootn(&all, &|s| s[0] / s[1]);
        writeln!(o, "- 보조 매매 가치: 요란 하락 뒤 4h 롱 − 10bp = {:+.2} [95% {:+.2}, {:+.2}] · 전체 정시 평균 4h {:+.2}bp(흐름)", tv.0, tv.2, tv.3, dr.0).unwrap();
        let u = h1(&ev, up, 1, 0.0);
        let s1 = h1(&ev, down, 0, 0.0);
        let s12 = h1(&ev, down, 2, 0.0);
        writeln!(o, "- 보조 대칭: 상승 추세 안 요란 vs 보통 Δ {:+.2} (95% [{:+.2}, {:+.2}]) · 지평 1h {:+.2} (하한 {:+.2}) · 12h {:+.2} (하한 {:+.2})\n", u[0], u[2], u[3], s1[0], s1[1], s12[0], s12[1]).unwrap();
        writeln!(o, "판정({name}): H1 {} · H2 {}\n", if pass1 { "통과" } else { "불통과" }, if pass2 { "통과" } else { "불통과" }).unwrap();
    }
    std::fs::write(format!("{OUT}/results.md"), &o).unwrap();
    print!("{o}");
}

pub fn selftest() {
    // 5분봉 합성: 정시 사건이 1시간 간격으로 잡히고 4h 뒤 수익을 맞게 읽는지
    let n = 288 * 40;
    let t: Vec<i64> = (0..n as i64).map(|i| i * 300_000).collect();
    let c: Vec<f64> = (0..n).map(|i| 100.0 * (1e-4 * i as f64).exp()).collect();
    let s = S { t, c, bm: 5 };
    let e = events(&s);
    assert!(!e.is_empty());
    let x = e[0];
    assert!((x.y[1] - ((48.0 * 1e-4f64).exp() - 1.0) * 1e4).abs() < 1e-6, "{}", x.y[1]);
    assert!((x.ratio - 1.0).abs() < 1e-6 && x.s4 > 0.0);
    // H1·H2: 요란 +10 · 보통 −10 → Δ 20, 하락 크기 분위 통제도 20
    let mk = |d: i64, ratio: f64, r4: f64, y: f64| Ev { day: d, ratio, r4, s4: -1.0, s24: -1.0, y: [y, y, y] };
    let ev: Vec<Ev> = (0..30).flat_map(|d| (0..5).flat_map(move |q| [mk(d, 2.0, -100.0 + q as f64 * 20.0, 10.0), mk(d, 1.0, -100.0 + q as f64 * 20.0, -10.0)])).collect();
    let r = h1(&ev, down, 1, 0.0);
    assert!((r[0] - 20.0).abs() < 1e-9 && (r[1] - 20.0).abs() < 1e-9);
    let (e2, lo2, _) = h2(&ev, 0.0);
    assert!((e2 - 20.0).abs() < 1e-9 && (lo2 - 20.0).abs() < 1e-9);
    // 하락 크기 몫만 있는 경우: 요란이 큰 하락 분위에만 있고 y 는 분위로만 정해짐 → H1 > 0 이지만 H2 = 0
    let ev2: Vec<Ev> = (0..30).flat_map(|d| (0..5).flat_map(move |q| {
        let r4 = -100.0 + q as f64 * 20.0;
        let y = -r4 / 10.0; // 큰 하락일수록 되오름
        [mk(d, if q == 0 { 2.0 } else { 1.0 }, r4, y), mk(d, 1.0, r4, y)]
    })).collect();
    assert!(h1(&ev2, down, 1, 0.0)[0] > 0.0);
    assert!(h2(&ev2, 0.0).0.abs() < 1e-9);
    println!("bounce selftest ok");
}
