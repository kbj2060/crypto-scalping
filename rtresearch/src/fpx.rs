//! ETH 풋프린트 지표 9종 → BTC·SOXL·QQQ·SPY(+ETH 재확인) 재검정(2026-12-08) — 사전등록 docs/prereg/fp_indicators_cross_asset_20261208.md (1b96a7fe)
//!   fpx build <폴더> <심볼> : <폴더>/raw/<심볼>/*-aggTrades-*.zip → <폴더>/bars_<심볼>.txt(5분봉 · 화면 기본 칸 q)
//!   fpx run <폴더>          : bars_*.txt + raw metrics → <폴더>/results.md
//! 결정 = 봉 i 마감 · 라벨 = c_i(봉 i 마지막 체결가)부터.
use crate::optfree::{boot, et_ms, pearson, qt, ranks, ymd, LAST};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::io::{BufRead, BufReader};

const M5: i64 = 300_000;
const NB_BLOCK: usize = 5; // 일 블록 길이
const HOLM_A: f64 = 0.10;
/// (심볼, 화면 칸 q, 리테일 상한, 고래 하한) -- rtcore footprint.rs SPECS · supply.rs SIZE_BANDS_USD(ETH = 기본 1만/10만)
const SYMS: [(&str, f64, f64, f64); 5] = [
    ("ETHUSDT", 0.1, 10_000.0, 100_000.0),
    ("BTCUSDT", 3.0, 13_000.0, 160_000.0),
    ("SOXLUSDT", 0.01, 3_900.0, 36_000.0),
    ("QQQUSDT", 0.05, 7_700.0, 51_000.0),
    ("SPYUSDT", 0.05, 3_800.0, 26_000.0),
];
fn day0() -> i64 { rtbase::days_from_civil(2026, 4, 7) }
fn day1() -> i64 { rtbase::days_from_civil(2026, 12, 7) } // 배타

#[derive(Clone, Default)]
struct Bar { o: f64, h: f64, l: f64, c: f64, n: u32, b: f64, s: f64, wb: f64, ws: f64, rb: f64, rs: f64, cells: Vec<(i64, f64, f64)> }

// ── build ────────────────────────────────────────────────────────────────────
fn day_bars(path: &str, q: f64, rmax: f64, wmin: f64) -> BTreeMap<i64, Bar> {
    let mut ch = std::process::Command::new("unzip").args(["-p", path]).stdout(std::process::Stdio::piped()).spawn().expect("unzip");
    let rd = BufReader::with_capacity(1 << 20, ch.stdout.take().unwrap());
    let mut m: BTreeMap<i64, (Bar, HashMap<i64, (f64, f64)>)> = BTreeMap::new();
    for line in rd.lines() {
        let line = line.unwrap();
        if !line.as_bytes().first().is_some_and(u8::is_ascii_digit) { continue } // 머리 줄
        let f: Vec<&str> = line.split(',').collect();
        let (p, qty, t): (f64, f64, i64) = (f[1].parse().unwrap(), f[2].parse().unwrap(), f[5].parse().unwrap());
        let sell = f[6] == "true"; // is_buyer_maker = 테이커 매도
        let (bar, cells) = m.entry(t - t.rem_euclid(M5)).or_insert_with(|| (Bar { o: p, h: p, l: p, ..Default::default() }, HashMap::new()));
        bar.h = bar.h.max(p); bar.l = bar.l.min(p); bar.c = p; bar.n += 1;
        let usd = p * qty;
        let (x, w, r) = if sell { (&mut bar.s, &mut bar.ws, &mut bar.rs) } else { (&mut bar.b, &mut bar.wb, &mut bar.rb) };
        *x += qty;
        if usd >= wmin { *w += usd }
        if usd < rmax { *r += usd }
        let e = cells.entry((p / q + 1e-9).floor() as i64).or_insert((0.0, 0.0));
        if sell { e.1 += qty } else { e.0 += qty }
    }
    ch.wait().unwrap();
    m.into_iter().map(|(t, (mut b, c))| { b.cells = c.into_iter().map(|(k, (x, y))| (k, x, y)).collect(); b.cells.sort_by_key(|c| c.0); (t, b) }).collect()
}

fn build(dir: &str, sym: &str) {
    let &(_, q, rmax, wmin) = SYMS.iter().find(|s| s.0 == sym).expect("심볼");
    let mut files: Vec<String> = std::fs::read_dir(format!("{dir}/raw/{sym}")).unwrap().filter_map(|e| e.ok())
        .map(|e| e.path().to_string_lossy().into_owned()).filter(|p| p.contains("-aggTrades-")).collect();
    files.sort();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut all: Vec<BTreeMap<i64, Bar>> = vec![];
    std::thread::scope(|sc| {
        let hs: Vec<_> = (0..8).map(|_| sc.spawn(|| {
            let mut out = vec![];
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= files.len() { break out }
                out.push(day_bars(&files[i], q, rmax, wmin));
            }
        })).collect();
        for h in hs { all.extend(h.join().unwrap()) }
    });
    let mut s = String::new();
    let mut n = 0;
    let mut merged: BTreeMap<i64, Bar> = BTreeMap::new();
    for m in all { merged.extend(m) }
    for (t, b) in &merged {
        write!(s, "{t} {} {} {} {} {} {} {} {} {} {} {}|", b.o, b.h, b.l, b.c, b.n, b.b, b.s, b.wb, b.ws, b.rb, b.rs).unwrap();
        for (k, x, y) in &b.cells { write!(s, "{k}:{x}:{y},").unwrap() }
        s.push('\n');
        n += 1;
    }
    std::fs::write(format!("{dir}/bars_{sym}.txt"), s).unwrap();
    eprintln!("{sym}: 파일 {} · 봉 {n}", files.len());
}

fn load_bars(dir: &str, sym: &str) -> BTreeMap<i64, Bar> {
    let s = std::fs::read_to_string(format!("{dir}/bars_{sym}.txt")).unwrap();
    s.lines().map(|l| {
        let (a, c) = l.split_once('|').unwrap();
        let v: Vec<f64> = a.split(' ').map(|x| x.parse().unwrap()).collect();
        let cells = c.split(',').filter(|x| !x.is_empty()).map(|x| { let w: Vec<&str> = x.split(':').collect(); (w[0].parse().unwrap(), w[1].parse().unwrap(), w[2].parse().unwrap()) }).collect();
        (v[0] as i64, Bar { o: v[1], h: v[2], l: v[3], c: v[4], n: v[5] as u32, b: v[6], s: v[7], wb: v[8], ws: v[9], rb: v[10], rs: v[11], cells })
    }).collect()
}

/// metrics sum_open_interest: 스탬프(ms) → 값
fn load_oi(dir: &str, sym: &str) -> HashMap<i64, f64> {
    let mut m = HashMap::new();
    for e in std::fs::read_dir(format!("{dir}/raw/{sym}")).unwrap().filter_map(|e| e.ok()) {
        let p = e.path().to_string_lossy().into_owned();
        if !p.contains("-metrics-") { continue }
        let out = std::process::Command::new("unzip").args(["-p", &p]).output().unwrap();
        for l in String::from_utf8_lossy(&out.stdout).lines().skip(1) {
            let f: Vec<&str> = l.split(',').collect();
            if f.len() < 3 { continue }
            let (d, tm) = f[0].split_once(' ').unwrap();
            let dd: Vec<i64> = d.split('-').map(|x| x.parse().unwrap()).collect();
            let hm: Vec<i64> = tm.split(':').map(|x| x.parse().unwrap()).collect();
            let t = (rtbase::days_from_civil(dd[0], dd[1], dd[2]) * 86_400 + hm[0] * 3600 + hm[1] * 60 + hm[2]) * 1000;
            if let Ok(v) = f[2].parse::<f64>() { m.insert(t, v); }
        }
    }
    m
}

// ── 화면 계산(rtui marks.rs · profile.rs 같은 규칙) ─────────────────────────────
/// 화면 행 크기: max(q, ⌈(R36/50)/q⌉·q) -- fp.rs 9048 «행 ≥ 11px» 근사
fn screen_row(r36: f64, q: f64) -> f64 { q.max(((r36 / 50.0) / q).ceil() * q) }
/// 칸(키·매수·매도 at q) → 화면 행(키 = ⌊칸 가운데/row⌋)
fn regroup(cells: &[(i64, f64, f64)], q: f64, row: f64, out: &mut BTreeMap<i64, [f64; 2]>) {
    for &(k, b, s) in cells {
        let e = out.entry(((k as f64 + 0.5) * q / row).floor() as i64).or_insert([0.0, 0.0]);
        e[0] += b; e[1] += s;
    }
}
/// marks.rs stack: 반대편 3배 넘는 행이 같은 쪽으로 3행 이상 이어짐 → (매수 스택, 매도 스택)
fn stacks(rows: &BTreeMap<i64, [f64; 2]>) -> (bool, bool) {
    let mut res = [false, false];
    for (s, o) in [(0, 1), (1, 0)] {
        let (mut run, mut last) = (0, i64::MIN);
        for (&k, c) in rows {
            let imb = c[s] > 0.0 && c[s] > c[o] * 3.0;
            if imb { run = if run > 0 && k == last + 1 { run + 1 } else { 1 }; last = k; if run >= 3 { res[s] = true } } else { run = 0 }
        }
    }
    (res[0], res[1])
}
/// profile.rs 가치 영역: TPO 최다 행(같으면 낮은 키)에서 위·아래 큰 쪽을 붙여 70% → (최다 행, 아래 끝, 위 끝)
fn value_area(tpo: &BTreeMap<i64, f64>) -> Option<(i64, i64, i64)> {
    let tot: f64 = tpo.values().sum();
    let (&k_lo, &k_hi) = (tpo.keys().next()?, tpo.keys().next_back()?);
    let (mut tk, mut tm) = (k_lo, -1.0);
    for (&k, &v) in tpo { if v > tm { tm = v; tk = k } }
    let g = |k: i64| tpo.get(&k).copied().unwrap_or(0.0);
    let (mut up, mut dn, mut acc) = (tk, tk, tm);
    while acc < 0.7 * tot && (up < k_hi || dn > k_lo) {
        let u = if up < k_hi { g(up + 1) } else { -1.0 };
        let d = if dn > k_lo { g(dn - 1) } else { -1.0 };
        if u >= d { up += 1; acc += u.max(0.0) } else { dn -= 1; acc += d.max(0.0) }
    }
    Some((tk, dn, up))
}

// ── 통계: 사건마다 (날, 그룹, 값) → 날별 누적 → 일 블록 붓스트랩 ───────────────
#[derive(Clone, Copy, PartialEq)]
enum K { Mean, Diff, Corr, Two } // Two = 평균 · 양측
#[derive(Default, Clone, Copy)]
struct Acc { s1: f64, n1: f64, s2: f64, n2: f64, sxx: f64, syy: f64 } // Corr: s1=Σxy n1=n s2=Σx n2=Σy
fn stat(k: K, a: &Acc) -> f64 {
    match k {
        K::Mean | K::Two => a.s1 / a.n1,
        K::Diff => a.s1 / a.n1 - a.s2 / a.n2,
        K::Corr => { let n = a.n1; let (mx, my) = (a.s2 / n, a.n2 / n); (a.s1 / n - mx * my) / ((a.sxx / n - mx * mx) * (a.syy / n - my * my)).sqrt() }
    }
}
struct T { k: K, days: Vec<Acc>, n: [usize; 2] }
impl T {
    fn new(k: K, nd: usize) -> T { T { k, days: vec![Acc::default(); nd], n: [0, 0] } }
    fn add(&mut self, d: usize, g2: bool, v: f64) {
        let a = &mut self.days[d];
        if g2 { a.s2 += v; a.n2 += 1.0; self.n[1] += 1 } else { a.s1 += v; a.n1 += 1.0; self.n[0] += 1 }
    }
    fn xy(&mut self, d: usize, x: f64, y: f64) {
        let a = &mut self.days[d];
        a.s1 += x * y; a.n1 += 1.0; a.s2 += x; a.n2 += y; a.sxx += x * x; a.syy += y * y; self.n[0] += 1;
    }
    fn sum(&self, ix: impl Iterator<Item = usize>) -> Acc {
        ix.fold(Acc::default(), |mut s, i| { let a = &self.days[i]; s.s1 += a.s1; s.n1 += a.n1; s.s2 += a.s2; s.n2 += a.n2; s.sxx += a.sxx; s.syy += a.syy; s })
    }
    /// (점추정, 앞 반, 뒤 반, p(주장 쪽 아님), 90% 구간)
    fn eval(&self, seed: u64) -> (f64, f64, f64, f64, [f64; 2]) {
        let nd = self.days.len();
        let act: Vec<usize> = (0..nd).filter(|&i| self.days[i].n1 + self.days[i].n2 > 0.0).collect();
        let mid = act.get(act.len() / 2).copied().unwrap_or(0);
        let (e, q) = boot(act.len(), NB_BLOCK, seed, &|ix| stat(self.k, &self.sum(ix.iter().map(|&j| act[j]))));
        let p0 = LAST.with(|c| c.get());
        let p = if self.k == K::Two { 2.0 * p0.min(1.0 - p0) } else { p0 };
        (e, stat(self.k, &self.sum(act.iter().copied().filter(|&i| i < mid))), stat(self.k, &self.sum(act.iter().copied().filter(|&i| i >= mid))), p, [q[0], q[4]])
    }
}
fn decile_edges(v: &[f64]) -> Vec<f64> { let mut s = v.to_vec(); (1..10).map(|i| qt(&mut s, i as f64 / 10.0)).collect() }
fn dec(e: &[f64], x: f64) -> usize { e.iter().filter(|&&b| x > b).count() }
fn sg(x: f64) -> f64 { if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 } }

struct Out { name: &'static str, unit: &'static str, t: T }

/// 자산 하나: 9검정 + 장치 대조 + 보조
fn asset(dir: &str, sym: &str, q: f64, rep: &mut String) -> Vec<(&'static str, String)> {
    let raw = load_bars(dir, sym);
    let (t0, t1) = (day0() * 86_400_000, day1() * 86_400_000);
    let n = ((t1 - t0) / M5) as usize;
    let first = raw.keys().copied().find(|&t| t >= t0).unwrap_or(t0);
    let mut bars: Vec<Option<Bar>> = (0..n).map(|i| raw.get(&(t0 + i as i64 * M5)).cloned()).collect();
    let i_start = ((first - t0) / M5) as usize; // SOXL 은 보관소 첫날부터
    for b in bars.iter_mut().take(i_start) { *b = None }
    let have: Vec<bool> = bars.iter().map(|b| b.as_ref().is_some_and(|b| b.n > 0)).collect();
    let mut c = vec![f64::NAN; n];
    let mut last = f64::NAN;
    for i in 0..n { if let Some(b) = &bars[i] { last = b.c } c[i] = last }
    let tm = |i: usize| t0 + i as i64 * M5;
    // MFE 재채점(docs/prereg/mfe_rescore_all_20261209.md): 각 검정의 사건 시각·주장 방향 · ZZ_MFE_DUMP 없으면 무동작
    let mk = |cell: &str, i: usize, sd: f64| { crate::zzentry::mcell(sym, cell); crate::zzentry::mark(tm(i) + M5, sd, f64::NAN) };
    let day = |i: usize| (i as i64 * M5 / 86_400_000) as usize;
    let nd = day(n - 1) + 1;
    let ok = |i: usize| i < n && c[i].is_finite();
    let r = |i: usize| if i >= 1 && ok(i) && ok(i - 1) { (c[i] / c[i - 1]).ln() } else { f64::NAN };
    let fw = |i: usize, h: usize| if ok(i) && ok(i + h) { (c[i + h] / c[i]).ln() * 1e4 } else { f64::NAN };
    let delta = |i: usize| bars[i].as_ref().map_or(0.0, |b| b.b - b.s);
    let hl = |i: usize| bars[i].as_ref().filter(|b| b.n > 0).map(|b| (b.h, b.l));
    // R36 → 화면 행
    let row_at = |i: usize| -> Option<f64> {
        if i < 35 { return None }
        let (mut h, mut l) = (f64::MIN, f64::MAX);
        for j in i - 35..=i { if let Some((a, b)) = hl(j) { h = h.max(a); l = l.min(b) } }
        (h > l).then(|| screen_row(h - l, q))
    };

    // OI 정렬 스캔: A = 스탬프가 그 시각 스냅숏 → 봉 i 끝 = 스탬프 tm(i)+5분 · B = 스탬프 +5분 스냅숏 → 봉 i 끝 = 스탬프 tm(i)
    let oi = load_oi(dir, sym);
    let end_a: Vec<f64> = (0..n).map(|i| oi.get(&(tm(i) + M5)).copied().unwrap_or(f64::NAN)).collect();
    let end_b: Vec<f64> = (0..n).map(|i| oi.get(&tm(i)).copied().unwrap_or(f64::NAN)).collect();
    let scan = |e: &[f64]| -> (f64, f64) {
        let (mut x, mut y, mut xa, mut ya) = (vec![], vec![], vec![], vec![]);
        for i in 1..n { let (d, rr) = (e[i] - e[i - 1], r(i)); if have[i] && d.is_finite() && rr.is_finite() { x.push(d); y.push(rr); xa.push(d.abs()); ya.push(rr.abs()) } }
        (pearson(&ranks(&x), &ranks(&y)), pearson(&ranks(&xa), &ranks(&ya)))
    };
    let (sa, sb) = (scan(&end_a), scan(&end_b));
    let use_b = sb.1 >= sa.1;
    let oi_end = if use_b { end_b } else { end_a };
    let doi = |i: usize, lag: usize| if i >= lag + 1 { oi_end[i - lag] - oi_end[i - lag - 1] } else { f64::NAN };
    writeln!(rep, "- OI 정렬 스캔(같은 봉 순위 상관 부호·절대): A(스탬프=스냅숏) {:+.3}·{:+.3} · B(+5분) {:+.3}·{:+.3} → **{}** 사용 · OI 스탬프 {}개", sa.0, sa.1, sb.0, sb.1, if use_b { "B" } else { "A" }, oi.len()).unwrap();

    let mut outs: Vec<Out> = vec![];
    let mut sup = String::new();
    let rth = |i: usize| -> bool {
        let t = tm(i); let d = t.div_euclid(86_400_000);
        let wd = (d + 4).rem_euclid(7); // 1970-01-01 목요일 → 0 = 일요일
        (1..=5).contains(&wd) && t >= et_ms(d, 9, 30) && t < et_ms(d, 16, 0)
    };
    let eq = sym == "QQQUSDT" || sym == "SPYUSDT";

    // T1 봉 델타 편 스피어만 + PC1
    {
        let (mut x, mut y, mut rr, mut ix) = (vec![], vec![], vec![], vec![]);
        for i in 1..n {
            let Some(b) = &bars[i] else { continue };
            let (v, yy, r0) = (b.b + b.s, fw(i, 6), r(i));
            if b.n == 0 || v <= 0.0 || !yy.is_finite() || !r0.is_finite() { continue }
            x.push((b.b - b.s) / v); y.push(yy); rr.push(r0); ix.push(i);
        }
        let (rx, ry, rz) = (ranks(&x), ranks(&y), ranks(&rr));
        let res = |a: &[f64]| { let s = crate::optfree::mean(&rz); let m = crate::optfree::mean(a);
            let (sxy, sxx) = a.iter().zip(&rz).fold((0.0, 0.0), |s0, (p, z)| (s0.0 + (p - m) * (z - s), s0.1 + (z - s) * (z - s)));
            let bb = sxy / sxx; a.iter().zip(&rz).map(|(p, z)| p - m - bb * (z - s)).collect::<Vec<f64>>() };
        let (ex, ey) = (res(&rx), res(&ry));
        let pc1 = pearson(&rx, &rz);
        writeln!(rep, "- PC1 같은 봉 델타–수익 순위 상관 {pc1:+.3} (기준 > 0.3) → {}", if pc1 > 0.3 { "장치 정상" } else { "**장치 이상**" }).unwrap();
        let mut t = T::new(K::Corr, nd);
        let (mut ta, mut tb) = (T::new(K::Corr, nd), T::new(K::Corr, nd));
        for k in 0..ix.len() { t.xy(day(ix[k]), ex[k], ey[k]); if eq { if rth(ix[k]) { ta.xy(day(ix[k]), ex[k], ey[k]) } else { tb.xy(day(ix[k]), ex[k], ey[k]) } } }
        if eq { for (nm, tt) in [("정규장", &ta), ("그 밖", &tb)] { let e = tt.eval(11); writeln!(sup, "  - T1 {nm}: {:+.4} p {:.3} (n {})", e.0, e.3, tt.n[0]).unwrap(); } }
        outs.push(Out { name: "T1 봉 델타 → 30분 지속(편 IC)", unit: "IC", t });
    }
    // 십분위 대조(r_i) -- T2
    let mut rv = vec![];
    for i in 1..n { if have[i] && r(i).is_finite() && fw(i, 6).is_finite() { rv.push(r(i)) } }
    let edges_r = decile_edges(&rv);
    // T2 스택 · T3 POC 자석 · T4 가치 영역 · (화면 행)
    {
        let mut st: Vec<i8> = vec![0; n];
        let mut ctrl = [(0.0, 0.0); 10];
        for i in 36..n {
            let (Some(b), Some(row)) = (&bars[i], row_at(i)) else { continue };
            if b.n == 0 { continue }
            let mut rows = BTreeMap::new();
            regroup(&b.cells, q, row, &mut rows);
            let (bs, ss) = stacks(&rows);
            st[i] = if bs && !ss { 1 } else if ss && !bs { -1 } else if bs && ss { 2 } else { 0 };
            let (yy, r0) = (fw(i, 6), r(i));
            if st[i] == 0 && yy.is_finite() && r0.is_finite() { let d = dec(&edges_r, r0); ctrl[d].0 += yy; ctrl[d].1 += 1.0 }
        }
        let m: Vec<f64> = ctrl.iter().map(|c| c.0 / c.1).collect();
        let mut t = T::new(K::Mean, nd);
        let (mut ta, mut tb) = (T::new(K::Mean, nd), T::new(K::Mean, nd));
        let mut nst = 0;
        for i in 0..n {
            if st[i] != 0 { nst += 1 }
            if st[i].abs() != 1 { continue }
            mk("fp:T2 스택 쪽", i, st[i] as f64);
            let (yy, r0) = (fw(i, 6), r(i));
            if !yy.is_finite() || !r0.is_finite() { continue }
            let s = st[i] as f64;
            let v = s * (yy - m[dec(&edges_r, r0)]);
            t.add(day(i), false, v);
            if eq { if rth(i) { ta.add(day(i), false, v) } else { tb.add(day(i), false, v) } }
        }
        writeln!(sup, "  - T2 스택 있는 봉 {nst}/{} ({:.1}%)", have.iter().filter(|&&h| h).count(), 100.0 * nst as f64 / have.iter().filter(|&&h| h).count() as f64).unwrap();
        if eq { for (nm, tt) in [("정규장", &ta), ("그 밖", &tb)] { let e = tt.eval(12); writeln!(sup, "  - T2 {nm}: {:+.2}bp p {:.3} (n {})", e.0, e.3, tt.n[0]).unwrap(); } }
        outs.push(Out { name: "T2 스택 불균형 → 스택 쪽 30분(짝 대조)", unit: "bp", t });

        // T3 POC 자석(봉 i 포함 36봉) · PC2(거울 자리에 POC)
        let mut t3 = T::new(K::Mean, nd);
        let (mut ta, mut tb) = (T::new(K::Mean, nd), T::new(K::Mean, nd));
        let mut pc2 = 0.0f64;
        let mut touch = [0.0f64; 3]; // POC 닿음 · 거울 닿음 · 건수
        // T4 가치 영역(봉 i 제외 36봉 · 행 = 봉 i−1 기준)
        let mut t4 = T::new(K::Diff, nd);
        for i in 37..n.saturating_sub(24) {
            if !have[i] { continue }
            let prof = |a: usize, b: usize, row: f64| -> (BTreeMap<i64, f64>, BTreeMap<i64, f64>) {
                let (mut vol, mut tpo) = (BTreeMap::new(), BTreeMap::new());
                for j in a..=b {
                    let Some(bj) = &bars[j] else { continue };
                    let mut rows = BTreeMap::new();
                    regroup(&bj.cells, q, row, &mut rows);
                    for (k, v) in rows { *vol.entry(k).or_insert(0.0) += v[0] + v[1]; *tpo.entry(k).or_insert(0.0) += 1.0 }
                }
                (vol, tpo)
            };
            let hmax = |a: usize, b: usize| (a..=b).filter_map(hl).map(|x| x.0).fold(f64::MIN, f64::max);
            let lmin = |a: usize, b: usize| (a..=b).filter_map(hl).map(|x| x.1).fold(f64::MAX, f64::min);
            if let Some(row) = row_at(i) {
                let (vol, _) = prof(i - 35, i, row);
                let mut pk = None; let mut pv = -1.0;
                for (&k, &v) in &vol { if v > pv { pv = v; pk = Some(k) } }
                if let Some(pk) = pk {
                    let poc = (pk as f64 + 0.5) * row;
                    let d = poc - c[i];
                    if d.abs() >= row && i + 12 < n {
                        mk("fp:T3 POC 쪽", i, sg(d));
                        let (hm, lm) = (hmax(i + 1, i + 12), lmin(i + 1, i + 12));
                        if hm > f64::MIN {
                            let mir = c[i] - d;
                            let (tp, tmr) = if d > 0.0 { (hm >= poc, lm <= mir) } else { (lm <= poc, hm >= mir) };
                            let v = 100.0 * (tp as i32 - tmr as i32) as f64;
                            t3.add(day(i), false, v);
                            touch[0] += tp as i32 as f64; touch[1] += tmr as i32 as f64; touch[2] += 1.0;
                            if eq { if rth(i) { ta.add(day(i), false, v) } else { tb.add(day(i), false, v) } }
                            let tself = if d > 0.0 { hm >= poc } else { lm <= poc };
                            pc2 = pc2.max((tp as i32 - tself as i32).abs() as f64);
                        }
                    }
                }
            }
            if let (Some(row), true) = (row_at(i - 1), have[i - 1]) {
                let (_, tpo) = prof(i - 36, i - 1, row);
                let atr: f64 = { let v: Vec<f64> = (i - 12..i).filter_map(hl).map(|x| x.0 - x.1).collect(); v.iter().sum::<f64>() / v.len().max(1) as f64 };
                let Some((_, lo, hi)) = value_area(&tpo) else { continue };
                if !(atr > 0.0) { continue }
                let k = 0.5 * atr;
                let (vah, val) = ((hi + 1) as f64 * row, lo as f64 * row);
                let (h_i, l_i) = hl(i).unwrap();
                for (lv, up, fake) in [(vah, true, false), (vah + atr, true, true), (val, false, false), (val - atr, false, true)] {
                    let fired = if up { c[i - 1] < lv && h_i >= lv && c[i] < lv + k } else { c[i - 1] > lv && l_i <= lv && c[i] > lv - k };
                    if !fired { continue }
                    if !fake { mk("fp:T4 가치영역 끝 되밀림", i, if up { -1.0 } else { 1.0 }) }
                    let mut res = None;
                    for j in i + 1..=i + 24 {
                        let Some((hj, lj)) = hl(j) else { continue };
                        let (rej, brk) = if up { (lj <= lv - k, hj >= lv + k) } else { (hj >= lv + k, lj <= lv - k) };
                        if rej && brk { break }
                        if rej { res = Some(1.0); break }
                        if brk { res = Some(0.0); break }
                    }
                    if let Some(v) = res { t4.add(day(i), fake, 100.0 * v) }
                }
            }
        }
        writeln!(sup, "  - T3 1시간 안 닿음률: POC {:.1}% · 거울 {:.1}%", 100.0 * touch[0] / touch[2], 100.0 * touch[1] / touch[2]).unwrap();
        writeln!(rep, "- PC2 거울 대신 POC 자신 → 최대 차 {pc2} (기준 0) → {}", if pc2 == 0.0 { "장치 정상" } else { "**장치 이상**" }).unwrap();
        if eq { for (nm, tt) in [("정규장", &ta), ("그 밖", &tb)] { let e = tt.eval(13); writeln!(sup, "  - T3 {nm}: {:+.2}pp p {:.3} (n {})", e.0, e.3, tt.n[0]).unwrap(); } }
        outs.push(Out { name: "T3 POC 자석(1시간 닿음 − 거울)", unit: "pp", t: t3 });
        outs.push(Out { name: "T4 가치 영역 끝 되밀림(진짜 − 1 ATR 바깥)", unit: "pp", t: t4 });
    }
    // T5 리본 델타×ΔOI (보조: OI 한 봉 더 늦춤)
    for lag in [0usize, 1] {
        let (mut z, mut ix) = (vec![], vec![]);
        for i in 2..n {
            let (dd, yy, r0, o) = (delta(i), fw(i, 6), r(i), doi(i, lag));
            if !have[i] || dd == 0.0 || !yy.is_finite() || !r0.is_finite() || !o.is_finite() || o == 0.0 { continue }
            if lag == 0 && o > 0.0 { mk("fp:T5 OI↑ 델타 쪽", i, sg(dd)) }
            z.push(sg(dd) * r0); ix.push(i);
        }
        let e = decile_edges(&z);
        let mut m = [(0.0, 0.0); 10];
        for (k, &i) in ix.iter().enumerate() { let d = dec(&e, z[k]); m[d].0 += sg(delta(i)) * fw(i, 6); m[d].1 += 1.0 }
        let mut t = T::new(K::Diff, nd);
        for (k, &i) in ix.iter().enumerate() { let d = dec(&e, z[k]); let u = sg(delta(i)) * fw(i, 6) - m[d].0 / m[d].1; t.add(day(i), doi(i, lag) < 0.0, u) }
        if lag == 0 { outs.push(Out { name: "T5 리본: 새 계약(OI↑) − 정리(OI↓) 델타 지속", unit: "bp", t }) } else { let e = t.eval(15); writeln!(sup, "  - T5 OI 한 봉 더 늦춤: {:+.2}bp p {:.3}", e.0, e.3).unwrap(); }
    }
    // 정시 끝 봉
    let hours: Vec<usize> = (12..n.saturating_sub(12)).filter(|&i| (tm(i) + M5) % 3_600_000 == 0).collect();
    // T6 1h 하락 × OI
    for lag in [0usize, 1] {
        let mut dp = vec![];
        for &i in &hours { let a = (c[i] / c[i - 12]).ln(); if a.is_finite() && have[i] { dp.push(a) } }
        let q25 = qt(&mut dp.clone(), 0.25);
        let mut t = T::new(K::Diff, nd);
        for &i in &hours {
            let (a, y, o) = ((c[i] / c[i - 12]).ln(), fw(i, 12), oi_end[i - lag] - oi_end[i - 12 - lag]);
            if !have[i] || !a.is_finite() || !y.is_finite() || !o.is_finite() || o == 0.0 || a > q25 { continue }
            if lag == 0 && o < 0.0 { mk("fp:T6 1h 하락+OI↓ 롱", i, 1.0) }
            t.add(day(i), o > 0.0, y);
        }
        if lag == 0 { outs.push(Out { name: "T6 1시간 하락: OI↓ − OI↑ 다음 1시간", unit: "bp", t }) } else { let e = t.eval(16); writeln!(sup, "  - T6 OI 한 봉 더 늦춤: {:+.2}bp p {:.3}", e.0, e.3).unwrap(); }
    }
    // T7 체결·가격 불일치(양측)
    {
        let mut ar = vec![];
        for i in 1..n { if have[i] && r(i).is_finite() && r(i) != 0.0 && delta(i) != 0.0 && fw(i, 6).is_finite() { ar.push(r(i).abs()) } }
        let e = decile_edges(&ar);
        let mut m = [(0.0, 0.0); 10];
        for i in 1..n {
            let (r0, dd, y) = (r(i), delta(i), fw(i, 6));
            if !have[i] || !r0.is_finite() || r0 == 0.0 || dd == 0.0 || !y.is_finite() || sg(dd) != sg(r0) { continue }
            let d = dec(&e, r0.abs()); m[d].0 += sg(r0) * y; m[d].1 += 1.0;
        }
        let mut t = T::new(K::Two, nd);
        let (mut ta, mut tb) = (T::new(K::Two, nd), T::new(K::Two, nd));
        for i in 1..n {
            let (r0, dd, y) = (r(i), delta(i), fw(i, 6));
            if !have[i] || !r0.is_finite() || r0 == 0.0 || dd == 0.0 || !y.is_finite() || sg(dd) == sg(r0) { continue }
            mk("fp:T7 불일치 → 가격 쪽", i, sg(r0));
            let d = dec(&e, r0.abs()); let v = sg(r0) * y - m[d].0 / m[d].1;
            t.add(day(i), false, v);
            if eq { if rth(i) { ta.add(day(i), false, v) } else { tb.add(day(i), false, v) } }
        }
        if eq { for (nm, tt) in [("정규장", &ta), ("그 밖", &tb)] { let e = tt.eval(17); writeln!(sup, "  - T7 {nm}: {:+.2}bp p(양측) {:.3} (n {})", e.0, e.3, tt.n[0]).unwrap(); } }
        outs.push(Out { name: "T7 체결·가격 불일치 → 가격 쪽 30분(양측)", unit: "bp", t });
    }
    // T8 고래·리테일 맞대결
    {
        let net = |i: usize, w: bool| (i - 11..=i).filter_map(|j| bars[j].as_ref()).map(|b| if w { b.wb - b.ws } else { b.rb - b.rs }).sum::<f64>();
        let (wv, rv2): (Vec<f64>, Vec<f64>) = hours.iter().map(|&i| (net(i, true), net(i, false))).unzip();
        let mut t = T::new(K::Mean, nd);
        let z = |v: &[f64], k: usize| -> f64 {
            let a = k.saturating_sub(720);
            if k - a < 240 { return f64::NAN }
            let s = &v[a..k]; let m = crate::optfree::mean(s);
            let sd = (s.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (s.len() - 1) as f64).sqrt();
            (v[k] - m) / sd
        };
        for (k, &i) in hours.iter().enumerate() {
            let (zw, zr, y) = (z(&wv, k), z(&rv2, k), fw(i, 12));
            if !have[i] || !zw.is_finite() || !zr.is_finite() || !y.is_finite() || sg(zw) == sg(zr) || zw.abs() < 0.5 || zr.abs() < 0.5 { continue }
            mk("fp:T8 고래 쪽", i, sg(zw));
            t.add(day(i), false, sg(zw) * y);
        }
        outs.push(Out { name: "T8 고래·리테일 갈림 → 고래 쪽 1시간", unit: "bp", t });
    }
    // T9 구간 흡수(λ)
    {
        let mut t = T::new(K::Diff, nd);
        let mut nab = [0usize; 2];
        for &i in &hours {
            if i < 35 { continue }
            let (mut sxy, mut sxx) = (0.0, 0.0);
            for j in i - 35..=i { if let Some(b) = &bars[j] { if b.n > 0 { sxy += (b.c - b.o) * (b.b - b.s); sxx += (b.b - b.s).powi(2) } } }
            let lam = if sxx > 0.0 { sxy / sxx } else { continue };
            let (mut dw, mut bb, mut vv) = (0.0, 0.0, 0.0);
            let mut op = f64::NAN;
            for j in i - 11..=i { if let Some(b) = &bars[j] { if b.n > 0 { if op.is_nan() { op = b.o } dw += b.b - b.s; bb += b.b; vv += b.b + b.s } } }
            let y = fw(i, 12);
            if !have[i] || vv <= 0.0 || op.is_nan() || !y.is_finite() { continue }
            let sh = bb / vv;
            if (0.45..=0.55).contains(&sh) { continue }
            let ex = lam * dw;
            if ex.abs() < 1e-12 { continue }
            let k = (c[i] - op) / ex;
            let ab = k < 0.5;
            nab[ab as usize] += 1;
            if ab { mk("fp:T9 흡수 → 델타 반대", i, -sg(dw)) }
            t.add(day(i), !ab, -sg(dw) * y);
        }
        writeln!(sup, "  - T9 흡수 창 {} · 아님 {}", nab[1], nab[0]).unwrap();
        outs.push(Out { name: "T9 구간 «흡수»(k<0.5) → 델타 반대 1시간", unit: "bp", t });
    }

    // 표 · Holm
    let ev: Vec<(f64, f64, f64, f64, [f64; 2])> = outs.iter().enumerate().map(|(k, o)| o.t.eval(0xF0 + k as u64)).collect();
    let mut order: Vec<usize> = (0..ev.len()).collect();
    order.sort_by(|&a, &b| ev[a].3.partial_cmp(&ev[b].3).unwrap());
    let m = ev.len();
    let mut holm = vec![false; m];
    for (rank, &k) in order.iter().enumerate() { if ev[k].3 < HOLM_A / (m - rank) as f64 { holm[k] = true } else { break } }
    writeln!(rep, "\n| 검정 | 값 | 90% 구간 | p | 앞 반 · 뒤 반 | 사건(그룹1/그룹2) | 판정 |\n|---|---|---|---|---|---|---|").unwrap();
    let mut verdicts = vec![];
    for (k, o) in outs.iter().enumerate() {
        let (e, a, b, p, ci) = ev[k];
        let halves = if o.t.k == K::Two { sg(a) == sg(b) && a != 0.0 } else { a > 0.0 && b > 0.0 };
        let v = if p < 0.10 && halves && holm[k] { "**엄격 통과**" } else if p < 0.10 { "통과 후보" } else { "불통과" };
        let dir = if o.t.k == K::Two && p < 0.10 { if e > 0.0 { " (가격 쪽)" } else { " (델타 쪽)" } } else { "" };
        let f = |x: f64| if o.unit == "IC" { format!("{x:+.4}") } else { format!("{x:+.2}") };
        let g = if o.t.k == K::Diff { let s = o.t.sum(0..o.t.days.len()); format!(" (평균 {:+.1} / {:+.1})", s.s1 / s.n1, s.s2 / s.n2) } else { String::new() };
        writeln!(rep, "| {} | {} {}{} | [{}, {}] | {:.3} | {} · {} | {}/{}{g} | {v} |", o.name, f(e), o.unit, dir, f(ci[0]), f(ci[1]), p, f(a), f(b), o.t.n[0], o.t.n[1]).unwrap();
        verdicts.push((o.name, format!("{} {}{}", f(e), if v.contains("엄격") { "✓✓" } else if v == "통과 후보" { "✓" } else { "✗" }, dir)));
    }
    writeln!(rep, "\n보조(판정에 안 씀):\n{sup}").unwrap();
    verdicts
}

pub fn run(a: &[String]) {
    match a.first().map(String::as_str) {
        Some("build") => return build(&a[1], &a[2]),
        Some("run") => {}
        _ => { eprintln!("fpx build <폴더> <심볼> | fpx run <폴더>"); return }
    }
    let dir = &a[1];
    let mut rep = format!("# 풋프린트 지표 9종 자산 간 재검정 결과 (사전등록 1b96a7fe)\n\n기간 {} ~ {} UTC · 5분봉(aggTrades) · 일 블록 {NB_BLOCK}일 붓스트랩 · ✓✓ 엄격 통과 · ✓ 통과 후보 · ✗ 불통과\n", ymd(day0()), ymd(day1() - 1));
    let mut summary: Vec<(&str, Vec<(&'static str, String)>)> = vec![];
    for &(sym, q, _, _) in &SYMS {
        writeln!(rep, "\n## {sym} (칸 {q})\n").unwrap();
        let v = asset(dir, sym, q, &mut rep);
        summary.push((sym, v));
        eprintln!("{sym} 끝");
    }
    crate::zzentry::mflush();
    let mut s = String::from("\n## 한눈 표(값 · 판정)\n\n| 검정 |");
    for (sym, _) in &summary { write!(s, " {} |", sym.trim_end_matches("USDT")).unwrap() }
    s.push_str("\n|---|");
    for _ in &summary { s.push_str("---|") }
    for k in 0..summary[0].1.len() {
        write!(s, "\n| {} |", summary[0].1[k].0).unwrap();
        for (_, v) in &summary { write!(s, " {} |", v[k].1).unwrap() }
    }
    rep.push_str(&s);
    rep.push('\n');
    std::fs::write(format!("{dir}/results.md"), &rep).unwrap();
    println!("{rep}");
}

pub fn selftest() {
    // 스택: 매수 3행 연속 3배 넘음 → 매수 스택만
    let mut rows = BTreeMap::new();
    for (k, b, s) in [(1, 4.0, 1.0), (2, 7.0, 2.0), (3, 10.0, 3.0), (4, 1.0, 1.0)] { rows.insert(k, [b, s]); }
    assert_eq!(stacks(&rows), (true, false));
    rows.insert(2, [5.0, 2.0]); // 2.5배 → 끊김
    assert_eq!(stacks(&rows), (false, false));
    // 가치 영역: TPO 1 5 2 9 3 6 1(합 27 · 70% 18.9) → 최다 3 · 위 4(3)·5(6) 붙여 18 → 아래 2(2) 20 ≥ 18.9 → 2..5
    let tpo: BTreeMap<i64, f64> = [1.0, 5.0, 2.0, 9.0, 3.0, 6.0, 1.0].iter().enumerate().map(|(i, &v)| (i as i64, v)).collect();
    assert_eq!(value_area(&tpo), Some((3, 2, 5)));
    // 화면 행: 범위 10 · q 0.05 → 10/50 = 0.2 · 범위 1 → 0.02 < q → q
    assert!((screen_row(10.0, 0.05) - 0.2).abs() < 1e-12 && (screen_row(1.0, 0.05) - 0.05).abs() < 1e-12);
    // 재묶기: q 0.1 칸 20(2.0~2.1) · 21 → 행 0.5 에서 같은 행 4
    let mut out = BTreeMap::new();
    regroup(&[(20, 1.0, 0.0), (21, 0.0, 2.0)], 0.1, 0.5, &mut out);
    assert_eq!(out.get(&4), Some(&[1.0, 2.0]));
    // 붓스트랩 통계: 상관 누적 = 피어슨
    let mut t = T::new(K::Corr, 2);
    let (x, y) = ([1.0, 2.0, 3.0, 4.0], [1.0, 3.0, 2.0, 5.0]);
    for k in 0..4 { t.xy(k / 2, x[k], y[k]) }
    assert!((stat(K::Corr, &t.sum(0..2)) - pearson(&x, &y)).abs() < 1e-12);
    eprintln!("fpx selftest OK");
}
