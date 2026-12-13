//! 안 해 본 지표 6종 의미 검정(2026-12-03) — 사전등록 docs/prereg/new_indicator_candidates_20261203.md
//!   ind <lake coin=ETH> <klines1m 폴더> → tmp/ind_20261203/results.md
use crate::ledger::{self, day, logit, mean, Bars, D0, D1, NF, SPLIT};
use crate::{boot, Rng};
use std::collections::HashMap;
use std::fmt::Write as _;

const OUT: &str = "tmp/ind_20261203";

/// 일 블록 «두 평균의 차» — 반환 (차, 단측 90% 하한, n1, n2)
fn diff(a: &[(usize, f64)], b: &[(usize, f64)]) -> (f64, f64, usize, usize) {
    let mut agg: HashMap<usize, [f64; 4]> = HashMap::new();
    for &(d, x) in a { let e = agg.entry(d).or_default(); e[0] += x; e[1] += 1.0 }
    for &(d, x) in b { let e = agg.entry(d).or_default(); e[2] += x; e[3] += 1.0 }
    let mut kv: Vec<(usize, [f64; 4])> = agg.into_iter().collect();
    kv.sort_by_key(|x| x.0); // 날짜 순서 고정 → 부트스트랩 결정적
    let v: Vec<[f64; 4]> = kv.into_iter().map(|x| x.1).collect();
    let (est, lo, _, _) = boot(&v);
    (est, lo, a.len(), b.len())
}

/// 단측 p(부트스트랩 근사): 하한들로 Holm 을 하려고 분포 비율을 돌려준다.
fn pval(a: &[(usize, f64)], b: &[(usize, f64)]) -> f64 {
    let mut agg: HashMap<usize, [f64; 4]> = HashMap::new();
    for &(d, x) in a { let e = agg.entry(d).or_default(); e[0] += x; e[1] += 1.0 }
    for &(d, x) in b { let e = agg.entry(d).or_default(); e[2] += x; e[3] += 1.0 }
    let mut kv: Vec<(usize, [f64; 4])> = agg.into_iter().collect();
    kv.sort_by_key(|x| x.0);
    let v: Vec<[f64; 4]> = kv.into_iter().map(|x| x.1).collect();
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let mut le = 0;
    for _ in 0..2000 {
        let mut s = [0.0; 4];
        for _ in 0..v.len() { let d = v[r.next(v.len())]; for k in 0..4 { s[k] += d[k] } }
        if s[0] / s[1] - s[2] / s[3] <= 0.0 { le += 1 }
    }
    (le as f64 + 1.0) / 2001.0
}

fn rank(v: &[f64]) -> Vec<f64> {
    let mut ix: Vec<usize> = (0..v.len()).collect();
    ix.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap());
    let mut r = vec![0.0; v.len()];
    for (k, &i) in ix.iter().enumerate() { r[i] = k as f64 }
    r
}
fn corr(x: &[f64], y: &[f64]) -> f64 {
    let (mx, my) = (mean(x), mean(y));
    let (mut a, mut b, mut c) = (0.0, 0.0, 0.0);
    for i in 0..x.len() { a += (x[i] - mx) * (y[i] - my); b += (x[i] - mx).powi(2); c += (y[i] - my).powi(2) }
    a / (b * c).sqrt()
}
/// 순위 편상관 corr(x,y | z)
fn pcorr(x: &[f64], y: &[f64], z: &[f64]) -> f64 {
    let (x, y, z) = (rank(x), rank(y), rank(z));
    let (rxy, rxz, ryz) = (corr(&x, &y), corr(&x, &z), corr(&y, &z));
    (rxy - rxz * ryz) / ((1.0 - rxz * rxz) * (1.0 - ryz * ryz)).sqrt()
}

fn auc(pos: &[f64], neg: &[f64]) -> f64 {
    let mut n = neg.to_vec();
    n.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let s: f64 = pos.iter().map(|&p| { let lt = n.partition_point(|&q| q < p) as f64; let le = n.partition_point(|&q| q <= p) as f64; (lt + le) / 2.0 }).sum();
    s / (pos.len() as f64 * n.len() as f64)
}

/// 5분봉 칸 풋프린트: 봉 → (칸, 매수, 매도)
fn load5(lake: &str) -> HashMap<i64, Vec<(i64, f64, f64)>> {
    let c = duckdb::Connection::open_in_memory().unwrap();
    let mut st = c.prepare(&format!("select ts_sec//300, price_bin, sum(buy_qty), sum(sell_qty) from read_parquet('{lake}/date=*/*.parquet') where buy_qty+sell_qty>0 group by 1,2")).unwrap();
    let mut rows = st.query([]).unwrap();
    let mut m: HashMap<i64, Vec<(i64, f64, f64)>> = HashMap::new();
    while let Some(r) = rows.next().unwrap() { m.entry(r.get(0).unwrap()).or_default().push((r.get(1).unwrap(), r.get(2).unwrap(), r.get(3).unwrap())) }
    m
}

/// 초 격자 (가격, 매수−매도) — 체결 없는 초는 직전 가격·0
fn load1s(lake: &str) -> (Vec<f64>, Vec<f64>) {
    let n = ((D1 - D0) * 60) as usize;
    let (mut p, mut q) = (vec![f64::NAN; n], vec![0.0; n]);
    let c = duckdb::Connection::open_in_memory().unwrap();
    let mut st = c.prepare(&format!("select ts_sec, sum(price_bin*(buy_qty+sell_qty))/sum(buy_qty+sell_qty)*0.1, sum(buy_qty)-sum(sell_qty) from read_parquet('{lake}/date=*/*.parquet') where buy_qty+sell_qty>0 group by 1")).unwrap();
    let mut rows = st.query([]).unwrap();
    while let Some(r) = rows.next().unwrap() {
        let t = r.get::<_, i64>(0).unwrap() - D0 * 60;
        if t >= 0 && (t as usize) < n { p[t as usize] = r.get(1).unwrap(); q[t as usize] = r.get(2).unwrap() }
    }
    for i in 1..n { if p[i].is_nan() { p[i] = p[i - 1] } }
    (p, q)
}

/// 초 e(배제) 직전 900초 충격 비대칭
fn asym(p: &[f64], q: &[f64], e: usize) -> f64 {
    let (mut nb, mut db, mut ns, mut ds) = (0.0, 0.0, 0.0, 0.0);
    for t in e.saturating_sub(900).max(1)..e {
        let r = (p[t] / p[t - 1]).ln() * 1e4;
        if !r.is_finite() { continue }
        if q[t] > 0.0 { nb += r * q[t]; db += q[t] * q[t] } else if q[t] < 0.0 { ns += r * q[t]; ds += q[t] * q[t] }
    }
    if db == 0.0 || ds == 0.0 { return 0.0 }
    let (lb, ls) = (nb / db, ns / ds);
    if lb.abs() + ls.abs() == 0.0 { 0.0 } else { (lb - ls) / (lb.abs() + ls.abs()) }
}


/// T1: 5분봉 칸 → None(범위 < $1) | Some((갇힘?, 쪽)) — 아래 절반 마감 = 갇힌 매수 후보(−1), 위 절반 = 갇힌 매도 후보(+1)
fn trapped(v: &[(i64, f64, f64)], close_bin: f64) -> Option<(bool, f64)> {
    let hi = v.iter().map(|x| x.0).max()? as f64;
    let lo = v.iter().map(|x| x.0).min()? as f64;
    let r = hi - lo;
    if r < 10.0 { return None }
    let tb: f64 = v.iter().map(|x| x.1).sum();
    let ts: f64 = v.iter().map(|x| x.2).sum();
    let (mut bz, mut sz, mut bz2, mut sz2) = (0.0, 0.0, 0.0, 0.0);
    for &(k, b, s) in v {
        if k as f64 >= hi - 0.25 * r { bz += b; sz += s }
        if k as f64 <= lo + 0.25 * r { bz2 += b; sz2 += s }
    }
    Some(if close_bin <= lo + 0.5 * r { (bz - sz > 0.0 && bz >= 0.35 * tb, -1.0) } else { (sz2 - bz2 > 0.0 && sz2 >= 0.35 * ts, 1.0) })
}

/// T2: 끝 칸 거래량 → Some(true) 소진(≤ 칸당 평균 10%) | Some(false) 미완(≥ 평균) | None 사이
fn exhaustion(v: &[(i64, f64, f64)], ext: i64) -> Option<bool> {
    let mean_bin = v.iter().map(|x| x.1 + x.2).sum::<f64>() / v.len() as f64;
    let vt: f64 = v.iter().filter(|x| x.0 == ext).map(|x| x.1 + x.2).sum();
    if vt <= 0.1 * mean_bin { Some(true) } else if vt >= mean_bin { Some(false) } else { None }
}

/// T4: 거래량 프로파일 → (VAL 칸, VAH 칸) 70%
pub(crate) fn value_area(prof: &HashMap<i64, f64>) -> Option<(i64, i64)> {
    let tot: f64 = prof.values().sum();
    if tot <= 0.0 { return None }
    let (&poc, _) = prof.iter().max_by(|a, b| a.1.partial_cmp(b.1).unwrap().then(b.0.cmp(a.0)))?;
    let (mut lo, mut hi, mut acc) = (poc, poc, prof[&poc]);
    while acc < 0.7 * tot - 1e-12 {
        let up = prof.get(&(hi + 1)).copied().unwrap_or(0.0);
        let dn = prof.get(&(lo - 1)).copied().unwrap_or(0.0);
        if up == 0.0 && dn == 0.0 {
            let (nu, nd) = (prof.keys().filter(|&&b| b > hi).min().copied(), prof.keys().filter(|&&b| b < lo).max().copied());
            match (nu, nd) { (Some(u), _) if nd.is_none() || prof[&u] >= prof[&nd.unwrap()] => { hi = u; acc += prof[&u] } (_, Some(d)) => { lo = d; acc += prof[&d] } _ => break }
        } else if up >= dn { hi += 1; acc += up } else { lo -= 1; acc += dn }
    }
    Some((lo, hi))
}

/// T4: [a, e) 안 첫 이탈 뒤 첫 재진입 → Some((재진입 분, 깊이)) · side +1 = VAH 위 이탈
fn va_event(c: &[f64], h: &[f64], l: &[f64], a: usize, e: usize, vah: f64, val: f64, side: f64) -> Option<(usize, f64)> {
    let wid = vah - val;
    let mut out = false;
    let mut ext = 0.0;
    for i in a..e {
        if !out {
            if (side > 0.0 && c[i] > vah) || (side < 0.0 && c[i] < val) { out = true; ext = if side > 0.0 { l[i] } else { h[i] } }
            continue;
        }
        ext = if side > 0.0 { ext.min(l[i]) } else { ext.max(h[i]) };
        if (side > 0.0 && c[i] < vah) || (side < 0.0 && c[i] > val) {
            return Some((i, if side > 0.0 { (vah - ext) / wid } else { (ext - val) / wid }));
        }
    }
    None
}

/// T6: 분 고·저 경로에서 d 쪽 x 먼저 = 1 · 반대 x 먼저 = 0 · 같은 분 둘 다/없음 = None
fn first_touch(c0: f64, hi: &[f64], lo: &[f64], d: f64, x: f64) -> Option<f64> {
    for i in 0..hi.len() {
        let (up, dn) = (hi[i] / c0 - 1.0, lo[i] / c0 - 1.0);
        let (go, back) = if d > 0.0 { (up >= x, dn <= -x) } else { (dn <= -x, up >= x) };
        if go && back { return None }
        if go { return Some(1.0) }
        if back { return Some(0.0) }
    }
    None
}

struct K { c: Vec<f64>, h: Vec<f64>, l: Vec<f64>, v: Vec<f64>, t: Vec<i64> }
fn load1m(dir: &str) -> K {
    let c = duckdb::Connection::open_in_memory().unwrap();
    let mut st = c.prepare(&format!("select t, h, l, c, v from read_parquet('{dir}/ETHUSDT-1m-202[2-6]-*.parquet') order by t")).unwrap();
    let mut rows = st.query([]).unwrap();
    let mut k = K { c: vec![], h: vec![], l: vec![], v: vec![], t: vec![] };
    while let Some(r) = rows.next().unwrap() { k.t.push(r.get(0).unwrap()); k.h.push(r.get(1).unwrap()); k.l.push(r.get(2).unwrap()); k.c.push(r.get(3).unwrap()); k.v.push(r.get(4).unwrap()) }
    k
}

pub fn run(a: &[String]) {
    std::fs::create_dir_all(OUT).unwrap();
    // 양성 대조: IND_PLANT=bp 면 각 T 의 «신호» 쪽 라벨에 그만큼 심는다(T3 = asym 1 당 bp · T6 = 델타5 자리에 라벨+잡음)
    let plant: f64 = std::env::var("IND_PLANT").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let bars: Bars = ledger::load(&a[0]);
    let fp = load5(&a[0]);
    let (sp, sq) = load1s(&a[0]);
    let mut o = String::new();
    let mut ps: Vec<(&str, f64)> = Vec::new();
    writeln!(o, "# 결과 원표 — 안 해 본 지표 6종 (rtresearch ind){}\n", if plant != 0.0 { format!(" · 🧪양성 대조: 심은 효과 {plant}bp") } else { String::new() }).unwrap();
    let half = (SPLIT - D0) as usize; // 앞/뒤 반 경계(분)

    // ── T1·T2 (5분봉) ──
    let (mut t1s, mut t1n, mut t2s, mut t2n) = (vec![vec![]; 2], vec![vec![]; 2], vec![vec![]; 2], vec![vec![]; 2]); // [h15, h60]
    let (mut t1h, mut t2h): (Vec<(usize, f64, bool)>, Vec<(usize, f64, bool)>) = (vec![], vec![]); // (분, 60분 정렬, 신호?) 앞/뒤 반용
    let nb5 = (D1 - D0) / 5;
    let mut hist: Vec<f64> = Vec::new(); // 봉 고점(칸) 이력
    let mut lhist: Vec<f64> = Vec::new();
    for j in 0..nb5 {
        let key = D0 / 5 + j;
        let m = (j * 5 + 4) as usize; // 봉 마지막 분
        let Some(v) = fp.get(&key) else { hist.push(f64::NAN); lhist.push(f64::NAN); continue };
        let hi = v.iter().map(|x| x.0).max().unwrap();
        let lo = v.iter().map(|x| x.0).min().unwrap();
        let (hh, ll) = (hi as f64, lo as f64);
        let prev_hi = hist.iter().rev().take(12).cloned().fold(f64::MIN, f64::max);
        let prev_lo = lhist.iter().rev().take(12).cloned().fold(f64::MAX, f64::min);
        hist.push(hh); lhist.push(ll);
        if !bars.ok(m, 60) { continue }
        let close = bars.c[m] / 0.1;
        let lab = |s: f64| [bars.lab(m, 15, s), bars.lab(m, 60, s)];
        let dd = day(m);
        if let Some((sig, s)) = trapped(v, close) {
            let l = lab(s);
            let l = [l[0] + if sig { plant } else { 0.0 }, l[1] + if sig { plant } else { 0.0 }];
            for h in 0..2 { if sig { t1s[h].push((dd, l[h])) } else { t1n[h].push((dd, l[h])) } }
            t1h.push((m, l[1], sig));
        }
        // 소진 프린트: 새 60분 고점/저점
        for (newx, ext, s) in [(hh > prev_hi && prev_hi > f64::MIN, hi, -1.0), (ll < prev_lo && prev_lo < f64::MAX, lo, 1.0)] {
            if !newx { continue }
            let l = lab(s);
            match exhaustion(v, ext) {
                Some(true) => { for h in 0..2 { t2s[h].push((dd, l[h] + plant)) } t2h.push((m, l[1] + plant, true)) }
                Some(false) => { for h in 0..2 { t2n[h].push((dd, l[h])) } t2h.push((m, l[1], false)) }
                None => {}
            }
        }
    }
    let halves = |v: &[(usize, f64, bool)]| -> String {
        let f = |lo: usize, hi: usize| {
            let s: Vec<(usize, f64)> = v.iter().filter(|x| x.0 >= lo && x.0 < hi && x.2).map(|x| (day(x.0), x.1)).collect();
            let n: Vec<(usize, f64)> = v.iter().filter(|x| x.0 >= lo && x.0 < hi && !x.2).map(|x| (day(x.0), x.1)).collect();
            mean(&s.iter().map(|x| x.1).collect::<Vec<_>>()) - mean(&n.iter().map(|x| x.1).collect::<Vec<_>>())
        };
        format!("앞 {:+.1} · 뒤 {:+.1}", f(0, half), f(half, usize::MAX))
    };
    writeln!(o, "## T1 갇힌 트레이더 · T2 소진 프린트 (5분봉, 정렬 bp: 신호 − 사건 맞춤 귀무)\n\n| 지표 | h | 신호 n | 귀무 n | 신호 평균 | 귀무 평균 | 차 | 단측90 하한 | 앞/뒤 반(60분 차) |\n|---|---|---|---|---|---|---|---|---|").unwrap();
    for (nm, s, n, hh) in [("T1 갇힌 트레이더", &t1s, &t1n, &t1h), ("T2 소진 프린트", &t2s, &t2n, &t2h)] {
        for (h, hz) in [(0, 15), (1, 60)] {
            let (d, lo, a1, b1) = diff(&s[h], &n[h]);
            writeln!(o, "| {nm} | {hz} | {a1} | {b1} | {:+.2} | {:+.2} | {d:+.2} | {lo:+.2} | {} |", mean(&s[h].iter().map(|x| x.1).collect::<Vec<_>>()), mean(&n[h].iter().map(|x| x.1).collect::<Vec<_>>()), if h == 1 { halves(hh) } else { String::new() }).unwrap();
        }
        ps.push((nm, pval(&s[1], &n[1])));
    }

    // ── T3 충격 비대칭 ──
    let (mut xs, mut ys, mut zs, mut ds, mut y15) = (vec![], vec![], vec![], vec![], vec![]);
    for j in 0..nb5 as usize {
        let m = j * 5 + 4;
        if !bars.ok(m, 60) { continue }
        let e = (m + 1) * 60;
        let x0 = asym(&sp, &sq, e);
        xs.push(x0); ys.push(bars.lab(m, 60, 1.0) + plant * x0); y15.push(bars.lab(m, 15, 1.0)); zs.push(-bars.lab(m - 15, 15, 1.0)); ds.push(day(m));
    }
    let est = pcorr(&xs, &ys, &zs);
    let est15 = pcorr(&xs, &y15, &zs);
    let days: Vec<usize> = { let mut d = ds.clone(); d.sort(); d.dedup(); d };
    let byd: HashMap<usize, Vec<usize>> = { let mut m: HashMap<usize, Vec<usize>> = HashMap::new(); for (i, &d) in ds.iter().enumerate() { m.entry(d).or_default().push(i) } m };
    let mut r = Rng(0x7A3);
    let mut bs: Vec<f64> = (0..1000).map(|_| {
        let ix: Vec<usize> = (0..days.len()).flat_map(|_| byd[&days[r.next(days.len())]].clone()).collect();
        pcorr(&ix.iter().map(|&i| xs[i]).collect::<Vec<_>>(), &ix.iter().map(|&i| ys[i]).collect::<Vec<_>>(), &ix.iter().map(|&i| zs[i]).collect::<Vec<_>>())
    }).collect();
    bs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p3 = (bs.iter().filter(|&&v| v <= 0.0).count() as f64 + 1.0) / 1001.0;
    let hix: Vec<usize> = (0..xs.len()).filter(|&i| ds[i] * 1440 < half).collect();
    let tix: Vec<usize> = (0..xs.len()).filter(|&i| ds[i] * 1440 >= half).collect();
    let sub = |ix: &[usize]| pcorr(&ix.iter().map(|&i| xs[i]).collect::<Vec<_>>(), &ix.iter().map(|&i| ys[i]).collect::<Vec<_>>(), &ix.iter().map(|&i| zs[i]).collect::<Vec<_>>());
    let mut srt: Vec<usize> = (0..xs.len()).collect();
    srt.sort_by(|&a, &b| xs[a].partial_cmp(&xs[b]).unwrap());
    let dec = srt.len() / 10;
    let top = mean(&srt[srt.len() - dec..].iter().map(|&i| ys[i]).collect::<Vec<_>>());
    let bot = mean(&srt[..dec].iter().map(|&i| ys[i]).collect::<Vec<_>>());
    writeln!(o, "\n## T3 충격 비대칭 (5분봉 마감 n {} · 직전 15분 수익 통제 순위 편상관)\n\n60분 {est:+.4} (단측90 하한 {:+.4}) · 15분 {est15:+.4} · 앞 반 {:+.4} · 뒤 반 {:+.4} · 위 10% 60분 {top:+.2}bp vs 아래 10% {bot:+.2}bp", xs.len(), bs[100], sub(&hix), sub(&tix)).unwrap();
    ps.push(("T3 충격 비대칭", p3));

    // ── T4·T5 (1분봉 2022~2026) ──
    let k = load1m(&a[1]);
    let n = k.c.len();
    let dk = |i: usize| (k.t[i] / 86_400_000) as usize;
    let lbin = |p: f64| (p.ln() / 1.001f64.ln()).floor() as i64;
    // 날짜별 시작 인덱스
    let mut starts: Vec<usize> = vec![0];
    for i in 1..n { if dk(i) != dk(i - 1) { starts.push(i) } }
    starts.push(n);
    let (mut sh, mut dp): (Vec<(usize, f64)>, Vec<(usize, f64)>) = (vec![], vec![]);
    let (mut sh_h, mut dp_h): (Vec<(usize, f64)>, Vec<(usize, f64)>) = (vec![], vec![]); // 연도 반 표시용 (연도, 값)
    for w in 1..starts.len() - 1 {
        let (p0, p1, e) = (starts[w - 1], starts[w], starts[w + 1]);
        let mut prof: HashMap<i64, f64> = HashMap::new();
        for i in p0..p1 { *prof.entry(lbin(k.c[i])).or_default() += k.v[i] }
        let Some((lo, hi)) = value_area(&prof) else { continue };
        let vah = 1.001f64.powi(hi as i32 + 1);
        let val = 1.001f64.powi(lo as i32);
        for side in [1.0f64, -1.0] {
            let Some((i, depth)) = va_event(&k.c, &k.h, &k.l, p1 + 30, e, vah, val, side) else { continue };
            if i + 240 >= n { continue }
            let ret = (k.c[i + 240] / k.c[i] - 1.0) * side * 1e4;
            let yr = 1970 + (k.t[i] / 31_556_952_000) as usize;
            if depth <= 0.25 { sh.push((dk(i), ret + plant)); sh_h.push((yr, ret + plant)) } else { dp.push((dk(i), ret)); dp_h.push((yr, ret)) }
        }
    }
    let (d4, lo4, a4, b4) = diff(&sh, &dp);
    let yr = |v: &[(usize, f64)], a: usize, b: usize| mean(&v.iter().filter(|x| x.0 >= a && x.0 <= b).map(|x| x.1).collect::<Vec<_>>());
    writeln!(o, "\n## T4 가치영역 얕은 되돌림 (1분봉 2022~2026, 240분 이탈 쪽 정렬 bp)\n\n얕음 n {a4} 평균 {:+.1} · 깊음 n {b4} 평균 {:+.1} · 차 {d4:+.1} (단측90 하한 {lo4:+.1}) · 2022-23 차 {:+.1} · 2024-26 차 {:+.1}",
        mean(&sh.iter().map(|x| x.1).collect::<Vec<_>>()), mean(&dp.iter().map(|x| x.1).collect::<Vec<_>>()),
        yr(&sh_h, 2022, 2023) - yr(&dp_h, 2022, 2023), yr(&sh_h, 2024, 2026) - yr(&dp_h, 2024, 2026)).unwrap();
    ps.push(("T4 가치영역 얕은 되돌림", pval(&sh, &dp)));

    // T5: 매 시 마감 분
    let mut rv = vec![f64::NAN; n];
    let mut s2 = 0.0;
    for i in 1..n {
        let r = (k.c[i] / k.c[i - 1]).ln();
        s2 += r * r;
        if i > 1440 { let o2 = (k.c[i - 1440] / k.c[i - 1441]).ln(); s2 -= o2 * o2; rv[i] = s2.max(0.0).sqrt() }
    }
    let (mut lowv, mut oth): (Vec<(usize, f64)>, Vec<(usize, f64)>) = (vec![], vec![]);
    let mut lowy: Vec<(usize, f64, bool)> = vec![];
    let mut hrv: Vec<f64> = Vec::new();
    for i in 1441..n.saturating_sub(241) {
        if (k.t[i] + 60_000) % 3_600_000 != 0 { continue }
        hrv.push(rv[i]);
        if hrv.len() < 721 { continue }
        let mut w: Vec<f64> = hrv[hrv.len() - 721..hrv.len() - 1].to_vec();
        w.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (r4, r24) = (k.c[i] / k.c[i - 240] - 1.0, k.c[i] / k.c[i - 1440] - 1.0);
        if r4.signum() != r24.signum() || r4 == 0.0 { continue }
        let s = r4.signum();
        let ret = (k.c[i + 240] / k.c[i] - 1.0) * s * 1e4;
        let low = rv[i] < 0.8 * w[360];
        let ret = ret + if low { plant } else { 0.0 };
        if low { lowv.push((dk(i), ret)) } else { oth.push((dk(i), ret)) }
        lowy.push((1970 + (k.t[i] / 31_556_952_000) as usize, ret, low));
    }
    let (d5, lo5, a5, b5) = diff(&lowv, &oth);
    let yh = |a: usize, b: usize| { let f = |l: bool| mean(&lowy.iter().filter(|x| x.0 >= a && x.0 <= b && x.2 == l).map(|x| x.1).collect::<Vec<_>>()); f(true) - f(false) };
    writeln!(o, "\n## T5 추세 × 낮은 변동성 (1분봉, 매 시 4h 추세 정렬 bp)\n\n낮음 n {a5} 평균 {:+.1} · 나머지 n {b5} 평균 {:+.1} · 차 {d5:+.1} (단측90 하한 {lo5:+.1}) · 2022-23 차 {:+.1} · 2024-26 차 {:+.1}",
        mean(&lowv.iter().map(|x| x.1).collect::<Vec<_>>()), mean(&oth.iter().map(|x| x.1).collect::<Vec<_>>()), yh(2022, 2023), yh(2024, 2026)).unwrap();
    ps.push(("T5 추세×낮은 변동성", pval(&lowv, &oth)));

    // ── T6 역행 지속 «물타기 신호등» ──
    let mut pr = Rng(0x91A7);
    let mut ev: Vec<(usize, [f64; NF], f64)> = Vec::new(); // (분, 피쳐, 라벨)
    let mut last = [-100_000i64; 2];
    for m in 1440..bars.n() - 121 {
        if !bars.ok(m, 120) { continue }
        let r30 = bars.c[m] / bars.c[m - 30] - 1.0;
        if r30.abs() < 0.004 { continue }
        let d = r30.signum();
        let ki = (d < 0.0) as usize;
        if (m as i64) - last[ki] < 60 { continue }
        last[ki] = m as i64;
        let c0 = bars.c[m];
        let Some(y) = first_touch(c0, &bars.hi[m + 1..=m + 120], &bars.lo[m + 1..=m + 120], d, 0.004) else { continue };
        let (wb, ws): (f64, f64) = (bars.wb[m - 14..=m].iter().sum(), bars.ws[m - 14..=m].iter().sum());
        let n5: f64 = bars.n[m - 4..=m].iter().sum::<f64>() / 5.0;
        let n25: f64 = bars.n[m - 29..=m - 5].iter().sum::<f64>() / 25.0;
        let ff = bars.feat(m, d); // [.., 10]=vol5
        let d15 = bars.dlt(m, 15) * d;
        let r5 = (bars.c[m] / bars.c[m - 5] - 1.0) * d;
        let mut x = [0.0; NF];
        x[0] = bars.dlt(m, 5) * d; x[1] = d15;
        x[2] = if wb + ws > 0.0 { (wb - ws) / (wb + ws) * d } else { 0.0 };
        x[3] = ((n5 + 1.0) / (n25 + 1.0)).ln(); x[4] = ff[10];
        x[5] = if r5 <= 0.0 { d15 } else { 0.0 };
        x[6] = asym(&sp, &sq, (m + 1) * 60) * d;
        if plant != 0.0 { let (u1, u2) = ((pr.next(1_000_000) as f64 + 0.5) / 1e6, (pr.next(1_000_000) as f64 + 0.5) / 1e6); x[0] = 0.36 * y + (-2.0 * u1.ln()).sqrt() * (6.283_185_307 * u2).cos() }
        ev.push((m, x, y));
    }
    let split = (SPLIT - D0) as usize;
    let des: Vec<&(usize, [f64; NF], f64)> = ev.iter().filter(|e| e.0 < split).collect();
    let tst: Vec<&(usize, [f64; NF], f64)> = ev.iter().filter(|e| e.0 >= split).collect();
    let (mut mu, mut sd) = ([0.0; NF], [1.0; NF]);
    for j in 0..7 {
        mu[j] = mean(&des.iter().map(|e| e.1[j]).collect::<Vec<_>>());
        sd[j] = (des.iter().map(|e| (e.1[j] - mu[j]).powi(2)).sum::<f64>() / des.len() as f64).sqrt().max(1e-9);
    }
    let z = |x: &[f64; NF], only: Option<usize>| { let mut v = [0.0; NF]; for j in 0..7 { if only.map_or(true, |o| o == j) { v[j] = (x[j] - mu[j]) / sd[j] } } v };
    let fit = |only: Option<usize>| logit(&des.iter().map(|e| z(&e.1, only)).collect::<Vec<_>>(), &des.iter().map(|e| e.2).collect::<Vec<_>>(), 1.0);
    let (wf, wv) = (fit(None), fit(Some(4)));
    let sc = |w: &[f64; NF + 1], x: &[f64; NF]| w[0] + (0..NF).map(|j| w[j + 1] * x[j]).sum::<f64>();
    let aucs = |set: &[&&(usize, [f64; NF], f64)]| -> (f64, f64) {
        let f = |w: &[f64; NF + 1], only: Option<usize>| {
            let p: Vec<f64> = set.iter().filter(|e| e.2 == 1.0).map(|e| sc(w, &z(&e.1, only))).collect();
            let q: Vec<f64> = set.iter().filter(|e| e.2 == 0.0).map(|e| sc(w, &z(&e.1, only))).collect();
            auc(&p, &q)
        };
        (f(&wf, None), f(&wv, Some(4)))
    };
    let tref: Vec<&&(usize, [f64; NF], f64)> = tst.iter().collect();
    let (af, av) = aucs(&tref);
    let tdays: Vec<usize> = { let mut d: Vec<usize> = tst.iter().map(|e| day(e.0)).collect(); d.dedup(); d };
    let mut r6 = Rng(0x7E6);
    let mut bd: Vec<f64> = (0..1000).map(|_| {
        let pick: Vec<usize> = (0..tdays.len()).map(|_| tdays[r6.next(tdays.len())]).collect();
        let set: Vec<&&(usize, [f64; NF], f64)> = pick.iter().flat_map(|&d| tst.iter().filter(move |e| day(e.0) == d)).collect();
        let (x, y) = aucs(&set);
        x - y
    }).filter(|v| v.is_finite()).collect();
    bd.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p6 = (bd.iter().filter(|&&v| v <= 0.0).count() as f64 + 1.0) / (bd.len() as f64 + 1.0);
    let dref: Vec<&&(usize, [f64; NF], f64)> = des.iter().collect();
    let (adf, adv) = aucs(&dref);
    let fnm = ["델타5", "델타15", "고래15", "체결가속", "거래량5", "흡수", "충격비대칭"];
    writeln!(o, "\n## T6 역행 지속 «물타기 신호등» (30분 ≥40bp 뒤 120분 안 40bp 더 vs 40bp 되돌림)\n\n사건 설계 {} (지속 {}) · 시험 {} (지속 {}) · 설계 AUC 전체 {adf:.3} / 거래량만 {adv:.3} · **시험 AUC 전체 {af:.3} / 거래량만 {av:.3} · 차 {:+.3} (단측90 하한 {:+.3})**\n\n계수(표준화): {}",
        des.len(), des.iter().filter(|e| e.2 == 1.0).count(), tst.len(), tst.iter().filter(|e| e.2 == 1.0).count(), af - av, bd[bd.len() / 10],
        (0..7).map(|j| format!("{} {:+.3}", fnm[j], wf[j + 1])).collect::<Vec<_>>().join(" · ")).unwrap();
    ps.push(("T6 물타기 신호등", p6));

    // Holm (단측 α .10)
    ps.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    writeln!(o, "\n## Holm (단측 α=0.10, 6개)\n\n| 순위 | 지표 | p | 문턱 | 통과 |\n|---|---|---|---|---|").unwrap();
    let mut stop = false;
    for (i, (nm, p)) in ps.iter().enumerate() {
        let th = 0.10 / (ps.len() - i) as f64;
        let pass = !stop && *p <= th;
        if !pass { stop = true }
        writeln!(o, "| {} | {nm} | {p:.4} | {th:.4} | {} |", i + 1, if pass { "통과" } else { "—" }).unwrap();
    }
    std::fs::write(if plant != 0.0 { format!("{OUT}/results_plant{plant}.md") } else { format!("{OUT}/results.md") }, &o).unwrap();
    print!("{o}");
}

pub fn selftest() {
    // 충격 비대칭: 매수 초엔 +2bp/단위, 매도 초엔 −1bp/단위 → λb=2, λs=1 → asym = 1/3
    let n = 2000;
    let mut p = vec![100.0f64];
    let mut q = vec![0.0];
    for i in 1..n {
        let b = if i % 2 == 0 { 1.0 } else { -1.0 };
        let r: f64 = if b > 0.0 { 2e-4 } else { 1e-4 } * b;
        p.push(p[i - 1] * r.exp()); q.push(b);
    }
    let a = asym(&p, &q, n);
    assert!((a - 1.0 / 3.0).abs() < 1e-6, "asym {a}");
    assert!((auc(&[2.0, 3.0], &[1.0, 2.0]) - 0.875).abs() < 1e-12);
    let x = [1.0, 2.0, 3.0, 4.0, 5.0];
    assert!((pcorr(&x, &x, &[5.0, 3.0, 1.0, 2.0, 4.0]) - 1.0).abs() < 1e-9);
    // T1 갇힌 트레이더: 범위 100~120 칸, 위 1/4(≥115)에 매수 몰림 + 아래 절반 마감 → (갇힘, −1)
    let v = vec![(100, 2.0, 3.0), (104, 3.0, 2.0), (118, 10.0, 1.0), (120, 0.0, 1.0)];
    assert_eq!(trapped(&v, 104.0), Some((true, -1.0)));
    let v2 = vec![(100, 2.0, 3.0), (104, 13.0, 2.0), (118, 1.0, 5.0), (120, 0.0, 1.0)]; // 위 구간 순매도 → 갇힘 아님
    assert_eq!(trapped(&v2, 104.0), Some((false, -1.0)));
    let v3 = vec![(100, 1.0, 10.0), (102, 1.0, 0.5), (116, 2.0, 2.0), (120, 3.0, 1.0)]; // 아래 1/4 매도 몰림 + 위 절반 마감 → (갇힘, +1)
    assert_eq!(trapped(&v3, 116.0), Some((true, 1.0)));
    assert_eq!(trapped(&[(100, 1.0, 1.0), (105, 1.0, 1.0)], 101.0), None); // 범위 < $1
    // T2 소진 프린트
    let v = vec![(100, 5.0, 5.0), (101, 5.0, 5.0), (102, 0.1, 0.2)];
    assert_eq!(exhaustion(&v, 102), Some(true));
    assert_eq!(exhaustion(&v, 100), Some(false));
    // T4 가치영역
    let pf: HashMap<i64, f64> = [(0, 10.0), (1, 50.0), (2, 30.0), (3, 10.0)].into_iter().collect();
    assert_eq!(value_area(&pf), Some((1, 2)));
    let pf: HashMap<i64, f64> = [(0, 40.0), (5, 60.0)].into_iter().collect();
    assert_eq!(value_area(&pf), Some((0, 5)));
    let c = [100.0, 102.0, 101.5, 99.0, 99.0];
    let l: Vec<f64> = c.iter().map(|x| x - 0.5).collect();
    let h: Vec<f64> = c.iter().map(|x| x + 0.5).collect();
    let (i, dpt) = va_event(&c, &h, &l, 0, 5, 101.0, 95.0, 1.0).unwrap();
    assert_eq!(i, 3);
    assert!((dpt - 2.5 / 6.0).abs() < 1e-12);
    let cm: Vec<f64> = c.iter().map(|x| 200.0 - x).collect(); // 거울: VAL 아래 이탈
    let (lm, hm): (Vec<f64>, Vec<f64>) = (cm.iter().map(|x| x - 0.5).collect(), cm.iter().map(|x| x + 0.5).collect());
    let (i, dpt) = va_event(&cm, &hm, &lm, 0, 5, 105.0, 99.0, -1.0).unwrap();
    assert_eq!(i, 3);
    assert!((dpt - 2.5 / 6.0).abs() < 1e-12);
    // T6 첫 닿음
    assert_eq!(first_touch(100.0, &[100.1, 100.5], &[99.9, 99.9], 1.0, 0.004), Some(1.0));
    assert_eq!(first_touch(100.0, &[100.1, 100.5], &[99.9, 99.9], -1.0, 0.004), Some(0.0));
    assert_eq!(first_touch(100.0, &[100.5], &[99.5], 1.0, 0.004), None);
    assert_eq!(first_touch(100.0, &[100.1], &[99.9], 1.0, 0.004), None);
    println!("ind selftest ok");
}
