//! «추세 × 낮은 변동성» 심층 검정(2026-12-03) — 사전등록 docs/prereg/trend_lowvol_deep_20261203.md
//!   trendvol <klines1m parquet 폴더> <2026-10·11 CSV 폴더> <원장.jsonl> → tmp/trendvol_20261203/results.md
use crate::Rng;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt::Write as _;

const OUT: &str = "tmp/trendvol_20261203";
const HOLD0: i64 = 1_790_812_800_000; // 2026-10-01 UTC ms — 본보기 밖 시작
const HS: [usize; 4] = [60, 240, 720, 1440];

struct K { t: Vec<i64>, c: Vec<f64> }

fn load(pq: &str, csv: &str, sym: &str) -> K {
    let c = duckdb::Connection::open_in_memory().unwrap();
    let q = format!("select t, c from (select t, c from read_parquet('{pq}/{sym}-1m-202[2-6]-*.parquet') \
        union all select open_time as t, close as c from read_csv('{csv}/{sym}-1m-2026-1[01].csv', header=true)) order by t");
    let mut st = c.prepare(&q).unwrap();
    let mut rows = st.query([]).unwrap();
    let mut k = K { t: vec![], c: vec![] };
    while let Some(r) = rows.next().unwrap() {
        let t: i64 = r.get(0).unwrap();
        if k.t.last() == Some(&t) { continue }
        k.t.push(t); k.c.push(r.get(1).unwrap());
    }
    k
}

/// 사건: (날, 시각 ms, 쪽, 변동성 비, 4h·24h 부호 각각, [h 별 정렬 수익])
#[derive(Clone)]
struct Ev { day: i64, t: i64, ratio: f64, s4: f64, s24: f64, r: [f64; 4] }

/// 1분 종가 → RV24(직전 1440분 로그수익 제곱합 제곱근)
fn rv24(c: &[f64]) -> Vec<f64> {
    let n = c.len();
    let mut rv = vec![f64::NAN; n];
    let mut s2 = 0.0;
    for i in 1..n {
        let r = (c[i] / c[i - 1]).ln();
        s2 += r * r;
        if i > 1440 { let o = (c[i - 1440] / c[i - 1441]).ln(); s2 -= o * o; rv[i] = s2.max(0.0).sqrt() }
    }
    rv
}

/// 정시 사건 — 쪽 규칙은 trend(s4, s24) 로 바꿔 끼운다(보조 정의용)
fn events(k: &K) -> Vec<Ev> {
    let n = k.c.len();
    let rv = rv24(&k.c);
    let mut hrv: Vec<f64> = Vec::new();
    let mut out = Vec::new();
    for i in 1441..n {
        if (k.t[i] + 60_000) % 3_600_000 != 0 { continue }
        if k.t[i] - k.t[i - 1440] != 1440 * 60_000 { hrv.push(rv[i]); continue } // 구멍 걸침
        hrv.push(rv[i]);
        if hrv.len() < 721 { continue }
        let mut w: Vec<f64> = hrv[hrv.len() - 721..hrv.len() - 1].to_vec();
        w.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (r4, r24) = (k.c[i] / k.c[i - 240] - 1.0, k.c[i] / k.c[i - 1440] - 1.0);
        let mut r = [f64::NAN; 4];
        for (j, &h) in HS.iter().enumerate() { if i + h < n && k.t[i + h] - k.t[i] == h as i64 * 60_000 { r[j] = (k.c[i + h] / k.c[i] - 1.0) * 1e4 } }
        out.push(Ev { day: k.t[i] / 86_400_000, t: k.t[i], ratio: rv[i] / w[360], s4: r4.signum(), s24: r24.signum(), r });
    }
    out
}

/// 날짜 블록 부트스트랩: 날마다 합 벡터 → stat(합) · (추정, 단측90 하한, 95% 하한, 95% 상한)
pub(crate) fn bootn(days: &BTreeMap<i64, Vec<f64>>, stat: &dyn Fn(&[f64]) -> f64) -> (f64, f64, f64, f64) {
    let v: Vec<&Vec<f64>> = days.values().collect();
    if v.is_empty() { return (f64::NAN, f64::NAN, f64::NAN, f64::NAN) }
    let m = v[0].len();
    let sum = |pick: &mut dyn FnMut() -> usize| { let mut s = vec![0.0; m]; for _ in 0..v.len() { let d = v[pick()]; for k in 0..m { s[k] += d[k] } } s };
    let mut i = 0;
    let est = stat(&sum(&mut || { i += 1; i - 1 }));
    let mut r = Rng(0x7E_ED_12_03);
    let mut bs: Vec<f64> = (0..2000).map(|_| stat(&sum(&mut || r.next(v.len())))).filter(|x| x.is_finite()).collect();
    bs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| bs[((bs.len() - 1) as f64 * p) as usize];
    (est, q(0.10), q(0.025), q(0.975))
}

/// Δ = 평균(낮음) − 평균(나머지) 를 날짜 블록으로 · 사건 선택 sel · 쪽 규칙 side · 문턱 th · 지평 j · 낮음에 심을 bp
fn delta(evs: &[(usize, Ev)], sel: &dyn Fn(&Ev) -> bool, side: &dyn Fn(&Ev) -> f64, th: f64, j: usize, plant: f64) -> ((f64, f64, f64, f64), usize, usize, f64, f64, f64, f64) {
    let mut days: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
    let (mut nl, mut no, mut hl, mut ho, mut sl, mut so) = (0, 0, 0, 0, 0.0, 0.0);
    for (_, e) in evs {
        let s = side(e);
        if s == 0.0 || !sel(e) || !e.r[j].is_finite() { continue }
        let low = e.ratio < th;
        let x = s * e.r[j] + if low { plant } else { 0.0 };
        let d = days.entry(e.day).or_insert(vec![0.0; 4]);
        if low { d[0] += x; d[1] += 1.0; nl += 1; sl += x; if x > 0.0 { hl += 1 } } else { d[2] += x; d[3] += 1.0; no += 1; so += x; if x > 0.0 { ho += 1 } }
    }
    let b = bootn(&days, &|s| s[0] / s[1] - s[2] / s[3]);
    (b, nl, no, sl / nl as f64, so / no as f64, hl as f64 / nl as f64, ho as f64 / no as f64)
}

pub fn run(a: &[String]) {
    std::fs::create_dir_all(OUT).unwrap();
    let syms = ["ETHUSDT", "BTCUSDT", "SOLUSDT", "XRPUSDT"];
    let mut all: Vec<(usize, Ev)> = Vec::new();
    let mut eth: Option<K> = None;
    for (ci, s) in syms.iter().enumerate() {
        let k = load(&a[0], &a[1], s);
        for e in events(&k) { all.push((ci, e)) }
        if ci == 0 { eth = Some(k) }
    }
    let eth = eth.unwrap();
    let des: Vec<(usize, Ev)> = all.iter().filter(|x| x.1.t < HOLD0).cloned().collect();
    let hol: Vec<(usize, Ev)> = all.iter().filter(|x| x.1.t >= HOLD0).cloned().collect();
    let both = |e: &Ev| if e.s4 == e.s24 { e.s4 } else { 0.0 };
    let any = |_: &Ev| true;
    let mut o = String::new();
    writeln!(o, "# 결과 원표 — 추세 × 낮은 변동성 (rtresearch trendvol)\n\n설계 사건 {} · 본보기 밖 사건 {} (정시, 4코인)\n", des.len(), hol.len()).unwrap();
    let row = |o: &mut String, nm: &str, r: ((f64, f64, f64, f64), usize, usize, f64, f64, f64, f64)| {
        let ((d, lo, l95, u95), nl, no, ml, mo, hl, ho) = r;
        writeln!(o, "| {nm} | {nl} | {no} | {ml:+.2} | {mo:+.2} | **{d:+.2}** | {lo:+.2} | [{l95:+.2}, {u95:+.2}] | {:.1}% | {:.1}% |", 100.0 * hl, 100.0 * ho).unwrap();
    };
    let hdr = "| 구분 | 낮음 n | 나머지 n | 낮음 평균 | 나머지 평균 | Δ | 단측90 하한 | 95% | 낮음 적중 | 나머지 적중 |\n|---|---|---|---|---|---|---|---|---|---|";

    // J1
    writeln!(o, "## J1 재현 (설계 2022-01~2026-09, 4h 정렬 bp)\n\n{hdr}").unwrap();
    row(&mut o, "4코인 합", delta(&des, &any, &both, 0.8, 1, 0.0));
    let mut pos = 0;
    for (ci, s) in syms.iter().enumerate() {
        let sub: Vec<(usize, Ev)> = des.iter().filter(|x| x.0 == ci).cloned().collect();
        let r = delta(&sub, &any, &both, 0.8, 1, 0.0);
        if r.0 .0 > 0.0 { pos += 1 }
        row(&mut o, s, r);
    }
    writeln!(o, "\n코인 양수 {pos}/4").unwrap();

    // J2
    writeln!(o, "\n## J2 교란 통제 — 상승/하락 추세 안 (설계)\n\n{hdr}").unwrap();
    row(&mut o, "상승 추세 안", delta(&des, &|e| both(e) > 0.0, &both, 0.8, 1, 0.0));
    row(&mut o, "하락 추세 안", delta(&des, &|e| both(e) < 0.0, &both, 0.8, 1, 0.0));
    let mut days: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
    for (_, e) in &des {
        let s = both(e);
        if s == 0.0 || !e.r[1].is_finite() { continue }
        let k = if s > 0.0 { 0 } else { 4 } + if e.ratio < 0.8 { 0 } else { 2 };
        let d = days.entry(e.day).or_insert(vec![0.0; 8]);
        d[k] += s * e.r[1]; d[k + 1] += 1.0;
    }
    let (d2, lo2, _, _) = bootn(&days, &|s| ((s[0] / s[1] - s[2] / s[3]) + (s[4] / s[5] - s[6] / s[7])) / 2.0);
    writeln!(o, "\n두 Δ 같은 무게 평균 **{d2:+.2}** (단측90 하한 {lo2:+.2})").unwrap();
    // 낮음이 상승 추세에 몰렸나
    let share = |up: bool| { let v: Vec<&Ev> = des.iter().map(|x| &x.1).filter(|e| both(e) != 0.0 && (both(e) > 0.0) == up).collect(); v.iter().filter(|e| e.ratio < 0.8).count() as f64 / v.len() as f64 };
    writeln!(o, "낮음 비율: 상승 추세 {:.1}% · 하락 추세 {:.1}%", 100.0 * share(true), 100.0 * share(false)).unwrap();

    // J3
    writeln!(o, "\n## J3 본보기 밖 (2026-10-01~11-30, 처음 쓰는 구간)\n\n{hdr}").unwrap();
    row(&mut o, "4코인 합", delta(&hol, &any, &both, 0.8, 1, 0.0));
    row(&mut o, "4코인 합 + 3bp 심음(양성 대조)", delta(&hol, &any, &both, 0.8, 1, 3.0));
    for (ci, s) in syms.iter().enumerate() {
        let sub: Vec<(usize, Ev)> = hol.iter().filter(|x| x.0 == ci).cloned().collect();
        row(&mut o, s, delta(&sub, &any, &both, 0.8, 1, 0.0));
    }

    // 보조
    writeln!(o, "\n## 보조 (설계, 4코인 합)\n\n### 양성 대조 · 지평 · 문턱 · 추세 정의\n\n{hdr}").unwrap();
    row(&mut o, "설계 + 3bp 심음", delta(&des, &any, &both, 0.8, 1, 3.0));
    for (j, h) in HS.iter().enumerate() { if j != 1 { row(&mut o, &format!("지평 {}h", h / 60), delta(&des, &any, &both, 0.8, j, 0.0)) } }
    for th in [0.6, 1.0] { row(&mut o, &format!("문턱 {th}"), delta(&des, &any, &both, th, 1, 0.0)) }
    row(&mut o, "추세 = 4h 부호만", delta(&des, &any, &|e: &Ev| e.s4, 0.8, 1, 0.0));
    row(&mut o, "추세 = 24h 부호만", delta(&des, &any, &|e: &Ev| e.s24, 0.8, 1, 0.0));

    writeln!(o, "\n### 사후 분해(사전등록 밖): 보통(0.8~1.25) 기준 — 낮음 몫 vs 높음 몫\n\n{hdr}").unwrap();
    row(&mut o, "낮음(<0.8) vs 보통", delta(&des, &|e: &Ev| e.ratio < 1.25, &both, 0.8, 1, 0.0));
    row(&mut o, "보통 vs 높음(>1.25) [보통을 «낮음» 칸에]", delta(&des, &|e: &Ev| e.ratio >= 0.8, &both, 1.25, 1, 0.0));
    row(&mut o, "낮음 vs 보통 · 상승 추세", delta(&des, &|e: &Ev| e.ratio < 1.25 && both(e) > 0.0, &both, 0.8, 1, 0.0));
    row(&mut o, "낮음 vs 보통 · 하락 추세", delta(&des, &|e: &Ev| e.ratio < 1.25 && both(e) < 0.0, &both, 0.8, 1, 0.0));
    row(&mut o, "보통 vs 높음 · 상승 추세", delta(&des, &|e: &Ev| e.ratio >= 0.8 && both(e) > 0.0, &both, 1.25, 1, 0.0));
    row(&mut o, "보통 vs 높음 · 하락 추세", delta(&des, &|e: &Ev| e.ratio >= 0.8 && both(e) < 0.0, &both, 1.25, 1, 0.0));
    writeln!(o, "\n### 변동성 비 구간별 4h 추세 정렬 수익 (용량-반응)\n\n| 비 구간 | n | 평균 bp | 적중 |\n|---|---|---|---|").unwrap();
    for (lo, hi) in [(0.0, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.25), (1.25, 1.6), (1.6, 99.0)] {
        let v: Vec<f64> = des.iter().map(|x| &x.1).filter(|e| both(e) != 0.0 && e.ratio >= lo && e.ratio < hi && e.r[1].is_finite()).map(|e| both(e) * e.r[1]).collect();
        writeln!(o, "| {lo}~{hi} | {} | {:+.2} | {:.1}% |", v.len(), v.iter().sum::<f64>() / v.len() as f64, 100.0 * v.iter().filter(|&&x| x > 0.0).count() as f64 / v.len() as f64).unwrap();
    }
    writeln!(o, "\n### 연도별 Δ (4코인 합)\n\n{hdr}").unwrap();
    for y in 2022..=2026 {
        let (a0, b0) = (((y - 1970) as f64 * 365.2425 * 86_400_000.0) as i64, ((y - 1969) as f64 * 365.2425 * 86_400_000.0) as i64);
        let sub: Vec<(usize, Ev)> = all.iter().filter(|x| x.1.t >= a0 && x.1.t < b0).cloned().collect();
        row(&mut o, &format!("{y}"), delta(&sub, &any, &both, 0.8, 1, 0.0));
    }

    // 실원장 ETH 진입: 진입 직전 마감 분의 상태
    writeln!(o, "\n### 실원장 ETH 진입(09-15~11-30) — 진입 직전 마감 분 상태별 (서술)\n\n| 칸 | n | 실현 bp 평균 | 고정 60분 정렬 | 고정 240분 정렬 | 승 |\n|---|---|---|---|---|---|").unwrap();
    let rv = rv24(&eth.c);
    let txt = std::fs::read_to_string(&a[2]).unwrap();
    let mut cells: BTreeMap<&str, Vec<(f64, f64, f64)>> = BTreeMap::new();
    for line in txt.lines().filter(|l| !l.trim().is_empty()) {
        let j: Value = serde_json::from_str(line).unwrap();
        if !j["symbol"].as_str().unwrap_or("").starts_with("ETH") { continue }
        let ms = j["entry_time"].as_i64().unwrap();
        if ms < 1_789_430_400_000 { continue }
        let tau = ms / 60_000 * 60_000 - 60_000;
        let Ok(i) = eth.t.binary_search(&tau) else { continue };
        if i < 1440 + 720 * 60 || i + 240 >= eth.t.len() { continue }
        let side = if j["side"] == "LONG" { 1.0 } else { -1.0 };
        let (r4, r24) = (eth.c[i] / eth.c[i - 240] - 1.0, eth.c[i] / eth.c[i - 1440] - 1.0);
        // 직전 720 정시 RV24 중앙
        let mut w: Vec<f64> = (1..=720).map(|h| { let mut x = i; while (eth.t[x] + 60_000) % 3_600_000 != 0 { x -= 1 } rv[x.saturating_sub((h - 1) * 60)] }).collect();
        w.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let low = rv[i] < 0.8 * w[360];
        let tr = if r4.signum() == r24.signum() { r4.signum() } else { 0.0 };
        let with = if tr == 0.0 { "추세 없음" } else if tr == side { "추세 같은 쪽" } else { "추세 반대" };
        let key: &str = match (with, low) {
            ("추세 같은 쪽", true) => "같은 쪽 · 낮음", ("추세 같은 쪽", false) => "같은 쪽 · 나머지",
            ("추세 반대", true) => "반대 · 낮음", ("추세 반대", false) => "반대 · 나머지",
            (_, true) => "추세 없음 · 낮음", _ => "추세 없음 · 나머지",
        };
        let (ep, xp) = (j["entry_price"].as_f64().unwrap_or(f64::NAN), j["exit_price"].as_f64().unwrap_or(f64::NAN));
        cells.entry(key).or_default().push(((xp / ep - 1.0) * side * 1e4, (eth.c[i + 60] / eth.c[i] - 1.0) * side * 1e4, (eth.c[i + 240] / eth.c[i] - 1.0) * side * 1e4));
    }
    for (k, v) in &cells {
        let m = |f: &dyn Fn(&(f64, f64, f64)) -> f64| v.iter().map(f).filter(|x| x.is_finite()).sum::<f64>() / v.len() as f64;
        writeln!(o, "| {k} | {} | {:+.1} | {:+.1} | {:+.1} | {}/{} |", v.len(), m(&|x| x.0), m(&|x| x.1), m(&|x| x.2), v.iter().filter(|x| x.0 > 0.0).count(), v.len()).unwrap();
    }
    std::fs::write(format!("{OUT}/results.md"), &o).unwrap();
    print!("{o}");
}

pub fn selftest() {
    // RV24: 일정한 1분 수익 g → RV24 = g·√1440
    let g = 1e-4f64;
    let c: Vec<f64> = (0..3000).map(|i| (g * i as f64).exp()).collect();
    let rv = rv24(&c);
    assert!((rv[2000] - g * 1440f64.sqrt()).abs() < 1e-9, "{}", rv[2000]);
    // delta: 낮음 +10·나머지 −10 → Δ 20 · 심은 3bp → 23
    let mk = |day: i64, ratio: f64, r: f64| (0usize, Ev { day, t: day * 86_400_000, ratio, s4: 1.0, s24: 1.0, r: [r, r, r, r] });
    let ev: Vec<(usize, Ev)> = (0..20).flat_map(|d| [mk(d, 0.5, 10.0), mk(d, 1.0, -10.0)]).collect();
    let both = |e: &Ev| if e.s4 == e.s24 { e.s4 } else { 0.0 };
    let r = delta(&ev, &|_| true, &both, 0.8, 1, 0.0);
    assert!((r.0 .0 - 20.0).abs() < 1e-9 && (r.0 .1 - 20.0).abs() < 1e-9);
    assert!((delta(&ev, &|_| true, &both, 0.8, 1, 3.0).0 .0 - 23.0).abs() < 1e-9);
    // 쪽 정렬: 하락 추세(s=−1)에서 가격 하락(r=−10) → 정렬 +10
    let dn: Vec<(usize, Ev)> = (0..20).flat_map(|d| { let (_, mut a) = mk(d, 0.5, -10.0); a.s4 = -1.0; a.s24 = -1.0; let (_, mut b) = mk(d, 1.0, 10.0); b.s4 = -1.0; b.s24 = -1.0; [(0, a), (0, b)] }).collect();
    assert!((delta(&dn, &|_| true, &both, 0.8, 1, 0.0).0 .0 - 20.0).abs() < 1e-9);
    println!("trendvol selftest ok");
}

/// 시안용: ETH 최근 정시 상태(하락 추세·변동성 비) 출력 — trendvol now <klines1m parquet> <CSV 폴더>
pub fn now(a: &[String]) {
    let c = duckdb::Connection::open_in_memory().unwrap();
    let q = format!("select t, c from (select t, c from read_parquet('{}/ETHUSDT-1m-2026-0[89].parquet') \
        union all select column00::BIGINT as t, column04::DOUBLE as c from read_csv('{}/ETHUSDT-1m-2026-1*.csv', header=false, skip=1)) order by t", a[0], a[1]);
    let mut st = c.prepare(&q).unwrap();
    let mut rows = st.query([]).unwrap();
    let mut k = K { t: vec![], c: vec![] };
    while let Some(r) = rows.next().unwrap() { let t: i64 = r.get(0).unwrap(); if k.t.last() != Some(&t) { k.t.push(t); k.c.push(r.get(1).unwrap()) } }
    let ev = events(&k);
    // 5분 판(서버 /api/trend-tex 와 같은 정의): 5분 종가만 뽑아 RV(288) · 직전 720 정시 중앙
    let five: Vec<usize> = (0..k.t.len()).filter(|&i| (k.t[i] + 60_000) % 300_000 == 0).collect();
    let c5: Vec<f64> = five.iter().map(|&i| k.c[i]).collect();
    let t5: Vec<i64> = five.iter().map(|&i| k.t[i] + 60_000).collect(); // 5분봉 닫힌 시각
    let rv5 = |j: usize| (j - 287..=j).map(|q| (c5[q] / c5[q - 1]).ln().powi(2)).sum::<f64>().sqrt();
    let ratio5 = |tclose: i64| -> f64 {
        let Ok(j) = t5.binary_search(&tclose) else { return f64::NAN };
        if j < 12 * 720 + 289 { return f64::NAN }
        let mut w: Vec<f64> = (1..=720).map(|q| rv5(j - 12 * q)).collect();
        w.sort_by(f64::total_cmp);
        rv5(j) / w[360]
    };
    println!("ts_utc,price_idx,ratio,r4,r24,state,ratio5");
    for e in ev.iter().filter(|e| e.t >= 1_790_812_800_000) {
        let i = k.t.binary_search(&e.t).unwrap();
        let (r4, r24) = ((k.c[i] / k.c[i - 240] - 1.0) * 1e4, (k.c[i] / k.c[i - 1440] - 1.0) * 1e4);
        let st = if r4 < 0.0 && r24 < 0.0 { if e.ratio > 1.25 { "요란한하락" } else if e.ratio < 0.8 { "조용한하락" } else { "보통하락" } } else if r4 > 0.0 && r24 > 0.0 { "상승" } else { "-" };
        println!("{},{:.2},{:.2},{:.0},{:.0},{},{:.2}", e.t + 60_000, k.c[i], e.ratio, r4, r24, st, ratio5(e.t + 60_000));
    }
}
