//! 다단계 OFI 60분 누적 → 다음 60분 수익(2026-12-15) — 사전등록 docs/prereg/mlofi_60m_20261215.md (88165f62)
//!   mlofi panel <SYM> [depthdiff 폴더] : 시 파일 재생(rtcollect::ob5m::replay, 라이브 워커와 같은 북) → tmp/mlofi/<SYM>.csv(분 행)
//!   mlofi ana                          : tmp/mlofi/*.csv → 주 판정·보조 → tmp/mlofi/results.md
//!   mlofi selftest
use crate::chartind::phi;
use crate::optfree::{pearson, ranks};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

const L: usize = 10;
const DD: &str = "/home/kbj20/crypto-scalping/data/live/orderflow/depthdiff";
const OUT: &str = "tmp/mlofi";
const END_H: &str = "2026-12-14T00"; // 이 이름보다 앞 시 파일만(사전등록 끝)
const SPLIT_MIN: i64 = 1_794_700_800 / 60; // 2026-11-15 00:00 UTC
const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];

type Lv = [(i64, f64); L];

#[derive(Clone, Default)]
struct Min { e: [f64; L], dep: f64, n: u32, drop: u32, mid: f64, imb1: f64 }

/// 최우선 칸부터 잔량 있는 가격 L개 (칸, 수량). 모자라면 (-1, 0).
fn lv(arr: &[f64], from: i64, down: bool) -> Lv {
    let mut out = [(-1i64, 0.0); L];
    let (mut k, mut i, mut steps) = (0, from, 0);
    while k < L && i >= 0 && (i as usize) < arr.len() && steps < 50_000 {
        if arr[i as usize] > 0.0 {
            out[k] = (i, arr[i as usize]);
            k += 1;
        }
        i += if down { -1 } else { 1 };
        steps += 1;
    }
    out
}

/// Cont·Kukanov·Stoikov e_n 을 단계 하나에: (매수 가격·수량, 매도 가격·수량) 앞 → 뒤.
fn e_lvl(b0: (i64, f64), a0: (i64, f64), b1: (i64, f64), a1: (i64, f64)) -> f64 {
    let mut e = 0.0;
    if b1.0 >= b0.0 { e += b1.1 }
    if b1.0 <= b0.0 { e -= b0.1 }
    if a1.0 <= a0.0 { e -= a1.1 }
    if a1.0 >= a0.0 { e += a0.1 }
    e
}

/// 초 상태를 분 버킷에 쌓는다(사전등록 «분 버킷 k»).
struct Acc { tick: f64, mins: BTreeMap<i64, Min>, prev: Option<(i64, Lv, Lv)> }

impl Acc {
    fn sec(&mut self, t: i64, bid: &[f64], ask: &[f64], bb: i64, ba: i64) {
        let s = t.div_euclid(1000);
        let (b, a) = (lv(bid, bb, true), lv(ask, ba, false));
        let m = self.mins.entry(s.div_euclid(60)).or_default();
        m.n += 1;
        m.dep += b.iter().chain(a.iter()).map(|x| x.1).sum::<f64>() / (2 * L) as f64;
        let mid = (bb + ba) as f64 / 2.0;
        m.mid = mid / self.tick;
        let w = (mid * 0.01) as i64;
        let sb: f64 = bid[(bb - w).max(0) as usize..=bb as usize].iter().sum();
        let sa: f64 = ask[ba as usize..=((ba + w) as usize).min(ask.len() - 1)].iter().sum();
        m.imb1 = (sb - sa) / (sb + sa);
        if let Some((s0, b0, a0)) = self.prev {
            if s - s0 <= 2 {
                for k in 0..L {
                    if b0[k].0 >= 0 && a0[k].0 >= 0 && b[k].0 >= 0 && a[k].0 >= 0 {
                        m.e[k] += e_lvl(b0[k], a0[k], b[k], a[k]);
                    }
                }
            } else {
                m.drop += 1;
            }
        }
        self.prev = Some((s, b, a));
    }
}

fn one_file(path: &Path, sym: &str) -> (BTreeMap<i64, Min>, &'static str) {
    let (tick, _, ks, idx_max) = rtcollect::ob5m::coin(sym).expect("코인");
    let f = std::fs::File::open(path).unwrap();
    let mut lines = BufReader::new(flate2::read::GzDecoder::new(f)).split(b'\n').map_while(Result::ok);
    let mut acc = Acc { tick, mins: BTreeMap::new(), prev: None };
    let st = rtcollect::ob5m::replay(&mut lines, tick, ks, idx_max, &mut |t, b, a, bb, ba| acc.sec(t, b, a, bb, ba), &mut |_| {});
    (acc.mins, st)
}

fn panel(sym: &str, dir: &str) {
    let d = Path::new(dir).join(sym);
    let mut files: Vec<_> = std::fs::read_dir(&d).unwrap().filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.to_string_lossy().ends_with(".jsonl.gz") && p.file_name().unwrap().to_string_lossy().as_ref() < END_H).collect();
    files.sort();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let res = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..10 {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= files.len() { break }
                let r = one_file(&files[i], sym);
                res.lock().unwrap().push((i, r));
            });
        }
    });
    let mut res = res.into_inner().unwrap();
    res.sort_by_key(|r| r.0);
    let mut all: BTreeMap<i64, Min> = BTreeMap::new();
    let mut stc: BTreeMap<&str, usize> = BTreeMap::new();
    for (_, (mins, st)) in res {
        *stc.entry(st).or_default() += 1;
        for (k, m) in mins {
            let o = all.entry(k).or_default();
            for j in 0..L { o.e[j] += m.e[j] }
            (o.dep, o.n, o.drop, o.mid, o.imb1) = (o.dep + m.dep, o.n + m.n, o.drop + m.drop, m.mid, m.imb1);
        }
    }
    std::fs::create_dir_all(OUT).unwrap();
    let mut w = std::io::BufWriter::new(std::fs::File::create(format!("{OUT}/{sym}.csv")).unwrap());
    writeln!(w, "min,n,drop,dep,mid,imb1,{}", (1..=L).map(|k| format!("e{k}")).collect::<Vec<_>>().join(",")).unwrap();
    for (k, m) in &all {
        writeln!(w, "{k},{},{},{},{},{},{}", m.n, m.drop, m.dep, m.mid, m.imb1, m.e.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")).unwrap();
    }
    eprintln!("{sym}: 파일 {} · 분 {} · 끝 상태 {stc:?}", files.len(), all.len());
}

// ---------- 분석 ----------

struct Row { t: i64, x60: f64, x15: f64, x5: f64, x1: f64, ofi: [f64; L], y: f64, y15: f64, z: f64, imb: f64 }

fn load(sym: &str) -> Option<Vec<Row>> {
    let txt = std::fs::read_to_string(format!("{OUT}/{sym}.csv")).ok()?;
    let mut mins: BTreeMap<i64, Min> = BTreeMap::new();
    for l in txt.lines().skip(1) {
        let v: Vec<f64> = l.split(',').map(|s| s.parse().unwrap()).collect();
        let mut m = Min { n: v[1] as u32, drop: v[2] as u32, dep: v[3], mid: v[4], imb1: v[5], ..Default::default() };
        m.e.copy_from_slice(&v[6..6 + L]);
        mins.insert(v[0] as i64, m);
    }
    let (k0, k1) = (*mins.keys().next()?, *mins.keys().last()?);
    let nk = (k1 - k0 + 1) as usize;
    // 누적합(앞 0): e·dep·n
    let mut pe = vec![[0.0; L]; nk + 1];
    let (mut pd, mut pn) = (vec![0.0; nk + 1], vec![0.0; nk + 1]);
    let mut mid = vec![f64::NAN; nk];
    let mut imb = vec![f64::NAN; nk];
    for i in 0..nk {
        let m = mins.get(&(k0 + i as i64));
        pe[i + 1] = pe[i];
        if let Some(m) = m {
            for j in 0..L { pe[i + 1][j] += m.e[j] }
            mid[i] = m.mid;
            imb[i] = m.imb1;
        }
        pd[i + 1] = pd[i] + m.map_or(0.0, |m| m.dep);
        pn[i + 1] = pn[i] + m.map_or(0.0, |m| m.n as f64);
    }
    let at = |v: &Vec<f64>, k: i64| if k < k0 || k > k1 { f64::NAN } else { v[(k - k0) as usize] };
    // 창 [T−W, T−1] → (같은 가중 ofi_I, 단계 ofi_m)
    let win = |t: i64, w: i64| -> Option<(f64, [f64; L])> {
        let (lo, hi) = (t - w - k0, t - k0); // 누적합 색인 [lo, hi)
        if lo < 0 || hi > nk as i64 { return None }
        let (lo, hi) = (lo as usize, hi as usize);
        let n = pn[hi] - pn[lo];
        if n < 0.9 * (w * 60) as f64 { return None }
        let dav = (pd[hi] - pd[lo]) / n;
        let mut o = [0.0; L];
        for j in 0..L { o[j] = (pe[hi][j] - pe[lo][j]) / dav }
        Some((o.iter().sum::<f64>() / L as f64, o))
    };
    let mut rows = vec![];
    let mut t = (k0 + 14).div_euclid(15) * 15;
    while t <= k1 {
        let (m0, mp, mf, mf15) = (at(&mid, t - 1), at(&mid, t - 61), at(&mid, t + 59), at(&mid, t + 14));
        if let (Some((x60, ofi)), true) = (win(t, 60), m0.is_finite() && mp.is_finite() && mf.is_finite()) {
            let x15 = win(t, 15).map_or(f64::NAN, |r| r.0);
            let x5 = win(t, 5).map_or(f64::NAN, |r| r.0);
            rows.push(Row { t, x60, x15, x5, x1: ofi[0], ofi, y: (mf / m0).ln(), y15: (mf15 / m0).ln(), z: (m0 / mp).ln(), imb: at(&imb, t - 1) });
        }
        t += 15;
    }
    Some(rows)
}

/// OLS 잔차: v 를 [1, zs…] 에 회귀(정규방정식 · 작은 가우스 소거).
fn resid(v: &[f64], zs: &[Vec<f64>]) -> Vec<f64> {
    let p = zs.len() + 1;
    let n = v.len();
    let col = |j: usize, i: usize| if j == 0 { 1.0 } else { zs[j - 1][i] };
    let mut a = vec![vec![0.0; p + 1]; p];
    for i in 0..n {
        for r in 0..p {
            for c in 0..p { a[r][c] += col(r, i) * col(c, i) }
            a[r][p] += col(r, i) * v[i];
        }
    }
    for c in 0..p {
        let piv = (c..p).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs())).unwrap();
        a.swap(c, piv);
        for r in 0..p {
            if r != c {
                let f = a[r][c] / a[c][c];
                for k in c..=p { a[r][k] -= f * a[c][k] }
            }
        }
    }
    let beta: Vec<f64> = (0..p).map(|r| a[r][p] / a[r][r]).collect();
    (0..n).map(|i| v[i] - (0..p).map(|j| beta[j] * col(j, i)).sum::<f64>()).collect()
}

/// 편 Spearman IC: (IC, 순위 x 잔차, 순위 y 잔차). 결측 행은 부르는 쪽이 뺀다.
fn pic(x: &[f64], y: &[f64], zs: &[&[f64]]) -> (f64, Vec<f64>, Vec<f64>) {
    let zr: Vec<Vec<f64>> = zs.iter().map(|z| ranks(z)).collect();
    let (rx, ry) = (resid(&ranks(x), &zr), resid(&ranks(y), &zr));
    (pearson(&rx, &ry), rx, ry)
}

/// 날짜 블록 부트스트랩: 종목별 (날, 잔차 a, b) → 종목 평균 IC 의 표준오차.
fn boot_se(sets: &[(Vec<i64>, Vec<f64>, Vec<f64>)], b: usize, seed: u64) -> f64 {
    let mut days: Vec<i64> = sets.iter().flat_map(|s| s.0.iter().copied()).collect();
    days.sort();
    days.dedup();
    // 종목 × 날 합 (n, Σa, Σb, Σab, Σaa, Σbb)
    let sums: Vec<BTreeMap<i64, [f64; 6]>> = sets.iter().map(|(d, a, bb)| {
        let mut m: BTreeMap<i64, [f64; 6]> = BTreeMap::new();
        for i in 0..d.len() {
            let s = m.entry(d[i]).or_default();
            let (x, y) = (a[i], bb[i]);
            for (k, v) in [1.0, x, y, x * y, x * x, y * y].into_iter().enumerate() { s[k] += v }
        }
        m
    }).collect();
    let mut st = seed;
    let mut next = || { st = st.wrapping_add(0x9E3779B97F4A7C15); let mut z = st; z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB); z ^ (z >> 31) };
    let mut out = Vec::with_capacity(b);
    for _ in 0..b {
        let mut tot = vec![[0.0; 6]; sets.len()];
        for _ in 0..days.len() {
            let d = days[(next() % days.len() as u64) as usize];
            for (k, m) in sums.iter().enumerate() {
                if let Some(s) = m.get(&d) { for j in 0..6 { tot[k][j] += s[j] } }
            }
        }
        let ics: Vec<f64> = tot.iter().map(|s| {
            let n = s[0];
            let cov = s[3] - s[1] * s[2] / n;
            cov / ((s[4] - s[1] * s[1] / n) * (s[5] - s[2] * s[2] / n)).sqrt()
        }).collect();
        out.push(ics.iter().sum::<f64>() / ics.len() as f64);
    }
    let m = out.iter().sum::<f64>() / b as f64;
    (out.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (b - 1) as f64).sqrt()
}

fn pick<'a>(rows: &'a [Row], f: impl Fn(&Row) -> bool) -> Vec<&'a Row> { rows.iter().filter(|r| f(r)).collect() }
fn col(rs: &[&Row], f: impl Fn(&Row) -> f64) -> Vec<f64> { rs.iter().map(|r| f(r)).collect() }

/// 행 묶음의 편 IC(x, y | zs) — 결측 x 행은 뺀다.
fn ic_of(rs: &[&Row], fx: &dyn Fn(&Row) -> f64, fy: &dyn Fn(&Row) -> f64, fz: &[&dyn Fn(&Row) -> f64]) -> (f64, usize) {
    let rs: Vec<&Row> = rs.iter().copied().filter(|r| fx(r).is_finite() && fy(r).is_finite() && fz.iter().all(|f| f(r).is_finite())).collect();
    if rs.len() < 30 { return (f64::NAN, rs.len()) }
    let zs: Vec<Vec<f64>> = fz.iter().map(|f| col(&rs, f)).collect();
    let zr: Vec<&[f64]> = zs.iter().map(|v| v.as_slice()).collect();
    (pic(&col(&rs, fx), &col(&rs, fy), &zr).0, rs.len())
}

fn pc1_weights(rs: &[&Row]) -> [f64; L] {
    let n = rs.len() as f64;
    let mut mu = [0.0; L];
    let mut sd = [0.0; L];
    for r in rs { for j in 0..L { mu[j] += r.ofi[j] / n } }
    for r in rs { for j in 0..L { sd[j] += (r.ofi[j] - mu[j]).powi(2) / n } }
    for v in sd.iter_mut() { *v = v.sqrt() }
    let mut c = [[0.0; L]; L];
    for r in rs { for i in 0..L { for j in 0..L { c[i][j] += (r.ofi[i] - mu[i]) / sd[i] * (r.ofi[j] - mu[j]) / sd[j] / n } } }
    let mut v = [1.0; L];
    for _ in 0..500 {
        let mut w = [0.0; L];
        for i in 0..L { for j in 0..L { w[i] += c[i][j] * v[j] } }
        let nn = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        for i in 0..L { v[i] = w[i] / nn }
    }
    let s: f64 = v.iter().sum();
    v.map(|x| x / s)
}

fn ana() {
    let mut md = String::from("# 다단계 OFI 60분 → 다음 60분 결과 원표 (rtresearch mlofi ana)\n\n사전등록 docs/prereg/mlofi_60m_20261215.md (88165f62)\n\n");
    let data: Vec<(&str, Vec<Row>)> = SYMS.iter().filter_map(|s| load(s).map(|r| (*s, r))).collect();
    let fx60 = |r: &Row| r.x60;
    let fy = |r: &Row| r.y;
    let fz = |r: &Row| r.z;
    // ---- 주 판정 ----
    let main: Vec<&(&str, Vec<Row>)> = data.iter().filter(|d| d.0 == "ETHUSDT" || d.0 == "BTCUSDT").collect();
    let mut sets = vec![];
    md += "## 주 판정 (ETH·BTC 전 구간 · 편 IC | 직전 60분 수익)\n\n| 종목 | 유효 τ | 날 | 편 IC | 앞 반 | 뒤 반 | 날별 IC 양수 |\n|---|---|---|---|---|---|---|\n";
    let (mut s_all, mut s_h1, mut s_h2, mut signs_ok) = (0.0, 0.0, 0.0, true);
    for (sym, rows) in &main {
        let all: Vec<&Row> = pick(rows, |_| true);
        let (ic, rx, ry) = pic(&col(&all, fx60), &col(&all, fy), &[&col(&all, fz)]);
        let days: Vec<i64> = all.iter().map(|r| r.t.div_euclid(1440)).collect();
        let h1 = ic_of(&pick(rows, |r| r.t < SPLIT_MIN), &fx60, &fy, &[&fz]).0;
        let h2 = ic_of(&pick(rows, |r| r.t >= SPLIT_MIN), &fx60, &fy, &[&fz]).0;
        // 날별 IC(전체 잔차)
        let mut by: BTreeMap<i64, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
        for i in 0..days.len() { let e = by.entry(days[i]).or_default(); e.0.push(rx[i]); e.1.push(ry[i]); }
        let dd: Vec<f64> = by.values().filter(|v| v.0.len() >= 20).map(|v| pearson(&v.0, &v.1)).collect();
        let nd = by.len();
        md += &format!("| {sym} | {} | {nd} | {ic:+.4} | {h1:+.4} | {h2:+.4} | {}/{} |\n", all.len(), dd.iter().filter(|v| **v > 0.0).count(), dd.len());
        s_all += ic / 2.0;
        s_h1 += h1 / 2.0;
        s_h2 += h2 / 2.0;
        signs_ok &= ic > 0.0;
        sets.push((days, rx, ry));
    }
    let se = boot_se(&sets, 2000, 20261215);
    let p = 1.0 - phi(s_all / se);
    let pass = p < 0.10 && signs_ok && s_h1 > 0.0 && s_h2 > 0.0;
    let pw = |d: f64| phi(d / se - 1.2816);
    md += &format!("\nS = {s_all:+.4} · se {se:.4} · 단측 p {p:.4} · 앞 반 S {s_h1:+.4} · 뒤 반 S {s_h2:+.4} · 두 종목 양수 {signs_ok}\n\n검정력(단측 90%): δ=.02 {:.0}% · δ=.03 {:.0}% · δ=.05 {:.0}%\n\n",
        pw(0.02) * 100.0, pw(0.03) * 100.0, pw(0.05) * 100.0);
    let verdict = if pass { "통과(예측 · 전진 확인 전 후보)" } else if pw(0.03) < 0.8 { "불통과·판정 불가(작은 효과)" } else { "불통과" };
    md += &format!("**판정: {verdict}**\n\n");
    // 위약: 원형 날짜 밀기
    {
        let per: Vec<(BTreeMap<i64, f64>, Vec<i64>)> = main.iter().map(|(_, rows)| {
            let m: BTreeMap<i64, f64> = rows.iter().map(|r| (r.t, r.x60)).collect();
            let mut d: Vec<i64> = rows.iter().map(|r| r.t.div_euclid(1440)).collect();
            d.dedup();
            (m, d)
        }).collect();
        let nd = per.iter().map(|p| p.1.len()).min().unwrap();
        let mut sk = vec![];
        for k in 1..nd {
            let mut s = 0.0;
            for ((_, rows), (xm, dl)) in main.iter().zip(&per) {
                let di: BTreeMap<i64, usize> = dl.iter().enumerate().map(|(i, d)| (*d, i)).collect();
                let sh: Vec<(f64, &Row)> = rows.iter().filter_map(|r| {
                    let (d, tod) = (r.t.div_euclid(1440), r.t.rem_euclid(1440));
                    let d2 = dl[(di[&d] + k) % dl.len()];
                    xm.get(&(d2 * 1440 + tod)).map(|x| (*x, r))
                }).collect();
                let x: Vec<f64> = sh.iter().map(|s| s.0).collect();
                let y: Vec<f64> = sh.iter().map(|s| s.1.y).collect();
                let z: Vec<f64> = sh.iter().map(|s| s.1.z).collect();
                s += pic(&x, &y, &[&z]).0 / 2.0;
            }
            sk.push(s);
        }
        let below = sk.iter().filter(|v| **v < s_all).count();
        md += &format!("위약(원형 날짜 밀기 {}개): S 분위 {:.1}%\n\n", sk.len(), below as f64 / sk.len() as f64 * 100.0);
    }
    // ---- 보조 ----
    md += "## 보조 (판정에 안 씀)\n\n| 종목 | 유효 τ | 편 IC 60분 | 통제 없음 | 창 15분 | 창 5분 | 1단계만 | ±1% 불균형 통제 추가 | 지평 15분 | 같은 창 상관(x,z) |\n|---|---|---|---|---|---|---|---|---|---|\n";
    for (sym, rows) in &data {
        let all = pick(rows, |_| true);
        let g = |fx: &dyn Fn(&Row) -> f64, fyy: &dyn Fn(&Row) -> f64, zs: &[&dyn Fn(&Row) -> f64]| ic_of(&all, fx, fyy, zs).0;
        let raw = { let x = col(&all, fx60); let y = col(&all, fy); pearson(&ranks(&x), &ranks(&y)) };
        let same = { let x = col(&all, fx60); let z = col(&all, fz); pearson(&ranks(&x), &ranks(&z)) };
        md += &format!("| {sym} | {} | {:+.4} | {raw:+.4} | {:+.4} | {:+.4} | {:+.4} | {:+.4} | {:+.4} | {same:+.3} |\n", all.len(),
            g(&fx60, &fy, &[&fz]), g(&|r: &Row| r.x15, &fy, &[&fz]), g(&|r: &Row| r.x5, &fy, &[&fz]), g(&|r: &Row| r.x1, &fy, &[&fz]),
            g(&fx60, &fy, &[&fz, &|r: &Row| r.imb]), g(&fx60, &|r: &Row| r.y15, &[&fz]));
    }
    md += "\n### 종목별 부트스트랩 se(편 IC 60분) · 주식 선물 검정력\n\n| 종목 | 편 IC | se | 단측 p | δ=.03 검정력 |\n|---|---|---|---|---|\n";
    for (sym, rows) in &data {
        let all = pick(rows, |_| true);
        let (ic, rx, ry) = pic(&col(&all, fx60), &col(&all, fy), &[&col(&all, fz)]);
        let se1 = boot_se(&[(all.iter().map(|r| r.t.div_euclid(1440)).collect(), rx, ry)], 2000, 20261215);
        md += &format!("| {sym} | {ic:+.4} | {se1:.4} | {:.3} | {:.0}% |\n", 1.0 - phi(ic / se1), phi(0.03 / se1 - 1.2816) * 100.0);
    }
    md += "\n### PC1 가중(앞 반 적합 → 뒤 반 채점)\n\n| 종목 | 가중 w1..w10 | 뒤 반 편 IC (PC1) | 뒤 반 편 IC (같은 가중) |\n|---|---|---|---|\n";
    for (sym, rows) in &main {
        let w = pc1_weights(&pick(rows, |r| r.t < SPLIT_MIN));
        let h2 = pick(rows, |r| r.t >= SPLIT_MIN);
        let fpc = move |r: &Row| (0..L).map(|j| w[j] * r.ofi[j]).sum::<f64>();
        md += &format!("| {sym} | {} | {:+.4} | {:+.4} |\n", w.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(" "),
            ic_of(&h2, &fpc, &fy, &[&fz]).0, ic_of(&h2, &fx60, &fy, &[&fz]).0);
    }
    md += "\n### 부호(x) 60분 보유 — 비용 전 · 겹치지 않는 정시 τ\n\n| 종목 | 건수 | 부호 매매 bp/건 | 롱만 | 모델−롱 | 모델−숏 |\n|---|---|---|---|---|---|\n";
    for (sym, rows) in &data {
        let h = pick(rows, |r| r.t.rem_euclid(60) == 0);
        let n = h.len() as f64;
        let g = h.iter().map(|r| r.x60.signum() * r.y * 1e4).sum::<f64>() / n;
        let lo = h.iter().map(|r| r.y * 1e4).sum::<f64>() / n;
        md += &format!("| {sym} | {} | {g:+.2} | {lo:+.2} | {:+.2} | {:+.2} |\n", h.len(), g - lo, g + lo);
    }
    md += "\n보조 분석 수: 통제 없음·창 15·창 5·1단계·불균형 통제·지평 15·같은 창 상관·종목별 se·PC1·부호 매매·날별 IC·위약 = 12종(종목별).\n";
    std::fs::create_dir_all(OUT).unwrap();
    std::fs::write(format!("{OUT}/results.md"), &md).unwrap();
    println!("{md}");
}

pub fn selftest() {
    // e_lvl: 가격 그대로 매수 10→12 = +2 · 매수 가격 오름 = 새 수량 전부 · 매도 가격 내림 = −새 수량
    assert_eq!(e_lvl((100, 10.0), (101, 5.0), (100, 12.0), (101, 5.0)), 2.0);
    assert_eq!(e_lvl((100, 10.0), (101, 5.0), (101, 7.0), (102, 5.0)), 7.0 + 5.0); // 매수 오름 +7 · 매도 오름 +이전 5
    assert_eq!(e_lvl((100, 10.0), (101, 5.0), (100, 10.0), (100, 3.0)), -3.0); // 매도 내림 −3
    // lv: 빈 칸 건너뛰기
    let mut arr = vec![0.0; 20];
    arr[10] = 1.0; arr[8] = 2.0; arr[3] = 4.0;
    let b = lv(&arr, 10, true);
    assert_eq!((b[0], b[1], b[2], b[3].0), ((10, 1.0), (8, 2.0), (3, 4.0), -1));
    // Acc: 두 초 상태 → 분 버킷 e1 = +2, 다른 단계 0
    let (mut bid, mut ask) = (vec![0.0; 300], vec![0.0; 300]);
    for i in 90..=100 { bid[i] = 1.0 }
    for i in 101..=111 { ask[i] = 1.0 }
    let mut acc = Acc { tick: 1.0, mins: BTreeMap::new(), prev: None };
    acc.sec(60_000, &bid, &ask, 100, 101);
    bid[100] = 3.0;
    acc.sec(61_000, &bid, &ask, 100, 101);
    let m = &acc.mins[&1];
    assert_eq!((m.n, m.e[0], m.e[1..].iter().sum::<f64>()), (2, 2.0, 0.0));
    // 3초 넘는 간격은 버림
    acc.sec(65_000, &bid, &ask, 100, 101);
    assert_eq!(acc.mins[&1].drop, 1);
    // pic: y = x + z, z 통제하면 x 와 거의 완전 상관 · 잔차는 z 와 직교
    let n = 500;
    let x: Vec<f64> = (0..n).map(|i| ((i * 7919) % 501) as f64).collect();
    let z: Vec<f64> = (0..n).map(|i| ((i * 104729) % 499) as f64).collect();
    let y: Vec<f64> = (0..n).map(|i| x[i] + 0.0001 * z[i]).collect();
    let (ic, rx, _) = pic(&x, &y, &[&z]);
    assert!(ic > 0.99, "{ic}");
    assert!(pearson(&rx, &ranks(&z)).abs() < 1e-9);
    // boot_se: 독립 무작위 잔차 → se ≈ 1/√n
    let d: Vec<i64> = (0..2000).map(|i| i / 20).collect();
    let a: Vec<f64> = (0..2000).map(|i| ((i * 7919 % 2003) as f64).sin()).collect();
    let bb: Vec<f64> = (0..2000).map(|i| ((i * 104729 % 1999) as f64).cos()).collect();
    let se = boot_se(&[(d, a, bb)], 400, 1);
    assert!((0.012..0.04).contains(&se), "{se}");
    eprintln!("mlofi selftest ok");
}

pub fn run(a: &[String]) {
    match a.first().map(String::as_str) {
        Some("panel") => panel(&a[1], a.get(2).map_or(DD, String::as_str)),
        Some("ana") => ana(),
        Some("selftest") => selftest(),
        _ => eprintln!("mlofi panel <SYM> [폴더] | ana | selftest"),
    }
}
