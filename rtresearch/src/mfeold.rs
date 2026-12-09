//! 10-29~12-03 OHLCV 진입 규칙 재구성 → 4시간 MFE 사건 (docs/prereg/mfe_rescore_all_20261209.md «old» 31칸)
//!   ZZ_MFE_DUMP=<파일> rtresearch mfeold <m1l 폴더>  → 채점은 `zzentry mfeall`
//! 결정 = tf 봉 마감(그 봉까지 값만) · 방향 = 원 연구의 주장 방향. 원 파이썬과 세부가 다를 수 있는 «재구성»이다.
use crate::chartind::{bars, cross, load_file, pivots, structure, B, DAY, MIN};
use crate::zzentry::{mark, mcell, mcell_off, mflush};

const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
const NAN: f64 = f64::NAN;

fn sgn(x: f64) -> i8 { if x > 0.0 { 1 } else if x < 0.0 { -1 } else { 0 } }
/// 앞쪽 NaN 을 건너뛰는 EMA(첫 n 개 평균에서 시작) · wilder = 1/n
fn em(x: &[f64], n: usize, wilder: bool) -> Vec<f64> {
    let a = if wilder { 1.0 / n as f64 } else { 2.0 / (n as f64 + 1.0) };
    let mut out = vec![NAN; x.len()];
    let Some(s) = x.iter().position(|v| v.is_finite()) else { return out };
    if s + n > x.len() { return out }
    let mut e = x[s..s + n].iter().sum::<f64>() / n as f64;
    out[s + n - 1] = e;
    for i in s + n..x.len() { e += a * (x[i] - e); out[i] = e }
    out
}
fn sma(x: &[f64], n: usize) -> Vec<f64> { (0..x.len()).map(|i| if i + 1 >= n { x[i + 1 - n..=i].iter().sum::<f64>() / n as f64 } else { NAN }).collect() }
fn wma(x: &[f64], n: usize) -> Vec<f64> {
    let w = (n * (n + 1) / 2) as f64;
    (0..x.len()).map(|i| if i + 1 >= n { (0..n).map(|k| x[i + 1 - n + k] * (k + 1) as f64).sum::<f64>() / w } else { NAN }).collect()
}
fn hh(x: &[f64], i: usize, n: usize) -> f64 { x[i + 1 - n..=i].iter().copied().fold(f64::MIN, f64::max) }
fn ll(x: &[f64], i: usize, n: usize) -> f64 { x[i + 1 - n..=i].iter().copied().fold(f64::MAX, f64::min) }
/// 선 x 가 수준 lv 를 위로(+1)·아래로(−1)
fn lvx(x: &[f64], i: usize, lv: f64) -> i8 { if x[i - 1] <= lv && x[i] > lv { 1 } else if x[i - 1] >= lv && x[i] < lv { -1 } else { 0 } }
/// 되돌림 오실레이터: 아래 문턱 위로 다시 → 롱 · 위 문턱 아래로 다시 → 숏
fn revert(x: &[f64], i: usize, lo: f64, hi: f64) -> i8 { if lvx(x, i, lo) == 1 { 1 } else if lvx(x, i, hi) == -1 { -1 } else { 0 } }
/// 두 선 교차(따르기) · NaN 이면 0
fn xs(a: &[f64], b: &[f64], i: usize) -> i8 { if [a[i], a[i - 1], b[i], b[i - 1]].iter().all(|v| v.is_finite()) { cross(a, b, i) } else { 0 } }

fn put(sym: &str, cell: &str, b: &B, ev: impl IntoIterator<Item = (usize, i8)>) {
    mcell(sym, &format!("old:{cell}"));
    for (i, d) in ev { if d != 0 { mark(b.t[i] + b.ms, d as f64, NAN) } }
    mcell_off();
}
/// 봉마다 규칙 f(i) → (i, 방향) · 앞 60봉 건너뜀
fn each(b: &B, f: impl Fn(usize) -> i8) -> Vec<(usize, i8)> { (60.min(b.c.len())..b.c.len()).map(|i| (i, f(i))).filter(|e| e.1 != 0).collect() }

/// 쌍봉·쌍바닥: 스윙 n · 간격 ≤ gap · 높이 차 ≤ tol·ATR · 확정 뒤 목선 첫 종가 돌파 → 깬 쪽(gap 봉 안 · 꼭지 너머 종가면 무효)
fn dtop(b: &B, n: usize, gap: usize, tol: f64) -> Vec<(usize, i8)> {
    let (ph, pl) = (pivots(&b.h, n, true), pivots(&b.l, n, false));
    let (mut lh, mut lo): (Option<usize>, Option<usize>) = (None, None);
    let (mut arm_s, mut arm_l): (Option<(f64, f64, usize)>, Option<(f64, f64, usize)>) = (None, None);
    let mut out = vec![];
    for t in n..b.c.len() {
        if let Some((neck, inv, dl)) = arm_s { if t > dl || b.c[t] > inv { arm_s = None } else if b.c[t] < neck { out.push((t, -1)); arm_s = None } }
        if let Some((neck, inv, dl)) = arm_l { if t > dl || b.c[t] < inv { arm_l = None } else if b.c[t] > neck { out.push((t, 1)); arm_l = None } }
        let p = t - n;
        if ph[p] {
            if let Some(p1) = lh { if p - p1 <= gap && (b.h[p] - b.h[p1]).abs() <= tol * b.atr[p] { arm_s = Some((ll(&b.l, p, p - p1 + 1), b.h[p].max(b.h[p1]), t + gap)) } }
            lh = Some(p);
        }
        if pl[p] {
            if let Some(p1) = lo { if p - p1 <= gap && (b.l[p] - b.l[p1]).abs() <= tol * b.atr[p] { arm_l = Some((hh(&b.h, p, p - p1 + 1), b.l[p].min(b.l[p1]), t + gap)) } }
            lo = Some(p);
        }
    }
    out
}
/// 터틀 수프(고전 = 반전 쪽): 직전 20봉 저점을 꼬리로 깨고 그 위 마감 → 롱 · 거울 숏
fn soup(b: &B) -> Vec<(usize, i8)> {
    each(b, |i| { let (pl, ph) = (ll(&b.l, i - 1, 20), hh(&b.h, i - 1, 20)); if b.l[i] < pl && b.c[i] > pl { 1 } else if b.h[i] > ph && b.c[i] < ph { -1 } else { 0 } })
}
/// 추세 속 EMA20 첫 터치(직전 5봉 안 닿음): 상승 = ema20>ema50·종가>ema50 → 롱 · 거울 · ok = 추가 조건
fn touch20(b: &B, e20: &[f64], e50: &[f64], ok: &dyn Fn(usize, i8) -> bool) -> Vec<(usize, i8)> {
    each(b, |i| {
        if !(e20[i].is_finite() && e50[i].is_finite()) { return 0 }
        if e20[i] > e50[i] && b.c[i] > e50[i] && b.l[i] <= e20[i] && (i - 5..i).all(|j| b.l[j] > e20[j]) && ok(i, 1) { 1 }
        else if e20[i] < e50[i] && b.c[i] < e50[i] && b.h[i] >= e20[i] && (i - 5..i).all(|j| b.h[j] < e20[j]) && ok(i, -1) { -1 } else { 0 }
    })
}
fn kst(c: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let roc = |n: usize| -> Vec<f64> { (0..c.len()).map(|i| if i >= n { 100.0 * (c[i] / c[i - n] - 1.0) } else { NAN }).collect() };
    let (a, b2, c3, d) = (sma(&roc(10), 10), sma(&roc(15), 10), sma(&roc(20), 10), sma(&roc(30), 15));
    let k: Vec<f64> = (0..c.len()).map(|i| a[i] + 2.0 * b2[i] + 3.0 * c3[i] + 4.0 * d[i]).collect();
    let s = sma(&k, 9);
    (k, s)
}

fn asset(sym: &str, k: &crate::chartind::K) {
    let (m5, m15, h, h4, d) = (bars(k, 5), bars(k, 15), bars(k, 60), bars(k, 240), bars(k, 1440));
    let n = h.c.len();
    // 추세 × 변동성(1h)
    let lr: Vec<f64> = (0..n).map(|i| if i > 0 { (h.c[i] / h.c[i - 1]).ln() } else { 0.0 }).collect();
    let rv: Vec<f64> = (0..n).map(|i| if i >= 24 { lr[i - 23..=i].iter().map(|x| x * x).sum::<f64>().sqrt() } else { NAN }).collect();
    let ratio: Vec<f64> = (0..n).map(|i| {
        if i < 744 { return NAN }
        let mut w: Vec<f64> = rv[i - 720..i].to_vec();
        let m = w.len() / 2;
        let med = *w.select_nth_unstable_by(m, f64::total_cmp).1;
        rv[i] / med
    }).collect();
    let tr = |i: usize| { let (a, b2) = (sgn(h.c[i] - h.c[i - 4]), sgn(h.c[i] - h.c[i - 24])); if a == b2 { a } else { 0 } };
    put(sym, "tv_low 추세×낮은 변동성 → 추세 쪽", &h, each(&h, |i| if i >= 24 && ratio[i] < 0.8 { tr(i) } else { 0 }));
    put(sym, "tv_loud_down_long 요란한 하락 → 롱", &h, each(&h, |i| if i >= 24 && tr(i) == -1 && ratio[i] > 1.25 { 1 } else { 0 }));
    // 저빈도 일봉 추세
    let f1 = |i: usize| -> f64 { if i < 28 { return 0.0 } [7, 14, 21, 28].iter().map(|&l| sgn(d.c[i] - d.c[i - l]) as f64).sum::<f64>() / 4.0 };
    put(sym, "lf_f1 일봉 추세 부호 평균", &d, (28..d.c.len()).map(|i| (i, sgn(f1(i)))));
    put(sym, "lf_long 일봉 추세 롱만", &d, (28..d.c.len()).map(|i| (i, if f1(i) > 0.0 { 1 } else { 0 })));
    // 패턴 묶음
    put(sym, "dtop15 쌍봉·쌍바닥 15분", &m15, dtop(&m15, 10, 50, 0.25));
    put(sym, "dtop60 쌍봉·쌍바닥 1시간", &h, dtop(&h, 10, 50, 0.25));
    let up3 = |b: &B, i: usize, s: f64| (0..3).all(|k| { let j = i - k; s * (b.c[j] - b.o[j]) >= 0.3 * b.atr[j] && if s > 0.0 { b.c[j] - b.l[j] >= 0.5 * (b.h[j] - b.l[j]) } else { b.h[j] - b.c[j] >= 0.5 * (b.h[j] - b.l[j]) } });
    put(sym, "soldiers60 적삼병·흑삼병", &h, each(&h, |i| if up3(&h, i, 1.0) && !up3(&h, i - 1, 1.0) { 1 } else if up3(&h, i, -1.0) && !up3(&h, i - 1, -1.0) { -1 } else { 0 }));
    put(sym, "soup15 터틀 수프(반전) 15분", &m15, soup(&m15));
    put(sym, "soup60 터틀 수프(반전) 1시간", &h, soup(&h));
    let ar = |i: usize, hi: bool| -> f64 { let w = &(if hi { &h.h } else { &h.l })[i - 25..=i]; let j = (0..26).max_by(|&a, &b2| { let o = w[a].total_cmp(&w[b2]); if hi { o } else { o.reverse() } }.then(a.cmp(&b2))).unwrap(); 100.0 * j as f64 / 25.0 };
    let (aup, adn): (Vec<f64>, Vec<f64>) = (0..n).map(|i| if i >= 25 { (ar(i, true), ar(i, false)) } else { (NAN, NAN) }).unzip();
    put(sym, "aroon60 Aroon 25 교차", &h, each(&h, |i| xs(&aup, &adn, i)));
    let (e20, e50) = (em(&h.c, 20, false), em(&h.c, 50, false));
    put(sym, "ema20touch60 추세 속 EMA20 첫 터치", &h, touch20(&h, &e20, &e50, &|_, _| true));
    let rawk: Vec<f64> = (0..n).map(|i| if i >= 13 { let (a, b2) = (hh(&h.h, i, 14), ll(&h.l, i, 14)); if a > b2 { 100.0 * (h.c[i] - b2) / (a - b2) } else { 50.0 } } else { NAN }).collect();
    let sk = sma(&rawk, 3);
    put(sym, "stoch60 스토캐스틱 눌림", &h, each(&h, |i| if e20[i] > e50[i] && lvx(&sk, i, 20.0) == 1 { 1 } else if e20[i] < e50[i] && lvx(&sk, i, 80.0) == -1 { -1 } else { 0 }));
    // ADX14 (Wilder)
    let (mut pdm, mut mdm, mut trv) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 1..n {
        let (u, w) = (h.h[i] - h.h[i - 1], h.l[i - 1] - h.l[i]);
        pdm[i] = if u > w && u > 0.0 { u } else { 0.0 }; mdm[i] = if w > u && w > 0.0 { w } else { 0.0 };
        trv[i] = (h.h[i] - h.l[i]).max((h.h[i] - h.c[i - 1]).abs()).max((h.l[i] - h.c[i - 1]).abs());
    }
    let (sp, sm, st) = (em(&pdm, 14, true), em(&mdm, 14, true), em(&trv, 14, true));
    let (pdi, mdi): (Vec<f64>, Vec<f64>) = (0..n).map(|i| (100.0 * sp[i] / st[i], 100.0 * sm[i] / st[i])).unzip();
    let dx: Vec<f64> = (0..n).map(|i| { let s = pdi[i] + mdi[i]; if s > 0.0 { 100.0 * (pdi[i] - mdi[i]).abs() / s } else { NAN } }).collect();
    let adx = em(&dx, 14, true);
    put(sym, "grail60 홀리 그레일 ADX>30", &h, touch20(&h, &e20, &e50, &|i, s| adx[i] > 30.0 && (s as f64) * (pdi[i] - mdi[i]) > 0.0));
    // 되돌림형 오실레이터
    let tp: Vec<f64> = (0..n).map(|i| (h.h[i] + h.l[i] + h.c[i]) / 3.0).collect();
    let mfi: Vec<f64> = (0..n).map(|i| if i >= 14 { let (mut p, mut q) = (0.0, 0.0); for j in i - 13..=i { let f = tp[j] * h.v[j]; if tp[j] > tp[j - 1] { p += f } else if tp[j] < tp[j - 1] { q += f } } if q > 0.0 { 100.0 - 100.0 / (1.0 + p / q) } else { 100.0 } } else { NAN }).collect();
    put(sym, "mfi60 MFI 80/20 되돌림", &h, each(&h, |i| revert(&mfi, i, 20.0, 80.0)));
    let wr: Vec<f64> = (0..n).map(|i| if i >= 13 { let (a, b2) = (hh(&h.h, i, 14), ll(&h.l, i, 14)); if a > b2 { -100.0 * (a - h.c[i]) / (a - b2) } else { -50.0 } } else { NAN }).collect();
    put(sym, "wr60 %R 되돌림", &h, each(&h, |i| revert(&wr, i, -80.0, -20.0)));
    let (bp, tr2): (Vec<f64>, Vec<f64>) = (0..n).map(|i| if i > 0 { let lo = h.l[i].min(h.c[i - 1]); (h.c[i] - lo, h.h[i].max(h.c[i - 1]) - lo) } else { (0.0, 0.0) }).unzip();
    let avg = |i: usize, w: usize| { let t: f64 = tr2[i + 1 - w..=i].iter().sum(); if t > 0.0 { bp[i + 1 - w..=i].iter().sum::<f64>() / t } else { 0.5 } };
    let uo: Vec<f64> = (0..n).map(|i| if i >= 28 { 100.0 * (4.0 * avg(i, 7) + 2.0 * avg(i, 14) + avg(i, 28)) / 7.0 } else { NAN }).collect();
    put(sym, "uo60 UO 30/70 되돌림", &h, each(&h, |i| revert(&uo, i, 30.0, 70.0)));
    let cmo: Vec<f64> = (0..n).map(|i| if i >= 14 { let (mut u, mut w) = (0.0, 0.0); for j in i - 13..=i { let x = h.c[j] - h.c[j - 1]; if x > 0.0 { u += x } else { w -= x } } if u + w > 0.0 { 100.0 * (u - w) / (u + w) } else { 0.0 } } else { NAN }).collect();
    put(sym, "cmo60 CMO ±50 되돌림", &h, each(&h, |i| revert(&cmo, i, -50.0, 50.0)));
    // 추세 교차형
    let e3 = em(&em(&em(&h.c, 15, false), 15, false), 15, false);
    let trix: Vec<f64> = (0..n).map(|i| if i > 0 { 100.0 * (e3[i] / e3[i - 1] - 1.0) } else { NAN }).collect();
    let tsig = em(&trix, 9, false);
    put(sym, "trix60 TRIX 15·9 교차", &h, each(&h, |i| xs(&trix, &tsig, i)));
    let (k1, s1) = kst(&h.c);
    put(sym, "kst60 KST 교차 1시간", &h, each(&h, |i| xs(&k1, &s1, i)));
    let (k4, s4) = kst(&h4.c);
    put(sym, "kst240 KST 교차 4시간", &h4, each(&h4, |i| xs(&k4, &s4, i)));
    let mid = |i: usize, w: usize| if i + 1 >= w { (hh(&h.h, i, w) + ll(&h.l, i, w)) / 2.0 } else { NAN };
    let (tk, kj): (Vec<f64>, Vec<f64>) = (0..n).map(|i| (mid(i, 9), mid(i, 26))).unzip();
    put(sym, "tk60 일목 전환·기준 교차", &h, each(&h, |i| xs(&tk, &kj, i)));
    let (w10, w21) = (wma(&h.c, 10), wma(&h.c, 21));
    let hma = wma(&(0..n).map(|i| 2.0 * w10[i] - w21[i]).collect::<Vec<_>>(), 4);
    put(sym, "hma60 HMA21 기울기 전환", &h, each(&h, |i| { let (a, b2) = (sgn(hma[i] - hma[i - 1]), sgn(hma[i - 1] - hma[i - 2])); if a != 0 && b2 != 0 && a != b2 { a } else { 0 } }));
    let mut ch = vec![];
    let mut dir = 0i8;
    for i in 23..n {
        let (ls, ss) = (hh(&h.h, i - 1, 22) - 3.0 * h.atr[i - 1], ll(&h.l, i - 1, 22) + 3.0 * h.atr[i - 1]);
        let nd = if h.c[i] > ss { 1 } else if h.c[i] < ls { -1 } else { dir };
        if nd != dir && dir != 0 { ch.push((i, nd)) }
        dir = nd;
    }
    put(sym, "chand60 샹들리에 22·3 뒤집힘", &h, ch);
    let (mut fu, mut fd, mut fr) = (NAN, NAN, vec![]);
    for i in 5..n {
        let p = i - 2;
        if (1..=2).all(|k| h.h[p] > h.h[p - k] && h.h[p] > h.h[p + k]) { fu = h.h[p] }
        if (1..=2).all(|k| h.l[p] < h.l[p - k] && h.l[p] < h.l[p + k]) { fd = h.l[p] }
        if fu.is_finite() && h.c[i] > fu && h.c[i - 1] <= fu { fr.push((i, 1)); fu = NAN } else if fd.is_finite() && h.c[i] < fd && h.c[i - 1] >= fd { fr.push((i, -1)); fd = NAN }
    }
    put(sym, "fractal60 프랙탈 돌파", &h, fr);
    // 일별 레벨: 카마릴라(1h) · 전일 고저 · 아시아 범위(5분)
    let day_of = |t: i64| t.div_euclid(DAY);
    let d0 = day_of(d.t[0]);
    let prev = |t: i64| -> Option<(f64, f64, f64)> { let j = (day_of(t) - d0) as usize; (j >= 1 && j - 1 < d.c.len()).then(|| (d.h[j - 1], d.l[j - 1], d.c[j - 1])) };
    let mut cam = vec![];
    let mut done = (i64::MIN, false, false);
    for i in 0..n {
        let Some((ph, pl, pc)) = prev(h.t[i]) else { continue };
        if done.0 != day_of(h.t[i]) { done = (day_of(h.t[i]), false, false) }
        let (r3, s3) = (pc + (ph - pl) * 1.1 / 4.0, pc - (ph - pl) * 1.1 / 4.0);
        if !done.1 && h.h[i] >= r3 { cam.push((i, -1)); done.1 = true }
        if !done.2 && h.l[i] <= s3 { cam.push((i, 1)); done.2 = true }
    }
    put(sym, "camarilla60 R3 숏·S3 롱", &h, cam);
    let (mut pd, mut sw, mut br) = (vec![], vec![], vec![]);
    let per = (DAY / m5.ms) as usize;
    for s0 in (0..m5.c.len()).step_by(per) {
        if s0 + per > m5.c.len() { break }
        if let Some((ph, pl, _)) = prev(m5.t[s0]) {
            if let Some(i) = (s0..s0 + per).find(|&i| m5.c[i] > ph || m5.c[i] < pl) { pd.push((i, if m5.c[i] > ph { 1 } else { -1 })) }
        }
        let (a0, a1) = (s0, s0 + 96); // 00~08 UTC
        let (hi, lo) = (hh(&m5.h, a1 - 1, 96), ll(&m5.l, a1 - 1, 96));
        if m5.c[a1 - 1] > hi || m5.c[a1 - 1] < lo || a0 == 0 { continue }
        let hunt = a1..s0 + 252; // 08~21 UTC
        if let Some(i) = hunt.clone().find(|&i| (m5.h[i] > hi && m5.c[i] <= hi) || (m5.l[i] < lo && m5.c[i] >= lo)) { sw.push((i, if m5.h[i] > hi { -1 } else { 1 })) }
        if let Some(i) = hunt.clone().find(|&i| m5.c[i] > hi || m5.c[i] < lo) { br.push((i, if m5.c[i] > hi { -1 } else { 1 })) }
    }
    put(sym, "asia_sweep 아시아 범위 꼬리 → 안쪽", &m5, sw);
    put(sym, "asia_break_rev 아시아 첫 돌파 → 반대", &m5, br);
    put(sym, "pdhl 전일 고저 첫 돌파 → 돌파 쪽", &m5, pd);
    let (mut cv, mut cq, mut vw) = (0.0, 0.0, vec![NAN; m5.c.len()]);
    for i in 0..m5.c.len() {
        if i % per == 0 { cv = 0.0; cq = 0.0 }
        cv += m5.tpv[i]; cq += m5.v[i];
        if cq > 0.0 { vw[i] = cv / cq }
    }
    put(sym, "vwap5 세션 VWAP 교차", &m5, each(&m5, |i| if i % per != 0 { xs(&m5.c, &vw, i) } else { 0 }));
    let stv = structure(&m15, 10);
    let mut pdir = 0i8;
    let (mut bos, mut choch) = (vec![], vec![]);
    for &(t, dd, ..) in &stv { if pdir != 0 { if dd == pdir { bos.push((t, dd)) } else { choch.push((t, dd)) } } pdir = dd }
    put(sym, "bos15 구조 돌파 같은 방향(BOS)", &m15, bos);
    put(sym, "choch15 구조 돌파 반대 방향(CHoCH)", &m15, choch);
}

pub fn run(a: &[String]) {
    std::env::var("ZZ_MFE_DUMP").expect("ZZ_MFE_DUMP");
    for sym in SYMS {
        let p = format!("{}/m1l_{sym}.txt", a[0]);
        let Ok(s) = std::fs::read_to_string(&p) else { continue };
        let last: i64 = s.lines().last().unwrap().split(' ').next().unwrap().parse::<f64>().unwrap() as i64;
        drop(s);
        let k = load_file(&p, 0, last + MIN);
        asset(sym, &k);
        mflush();
        eprintln!("{sym} 끝 ({} 분)", k.c.len());
    }
}

pub fn selftest() {
    assert_eq!(sma(&[1.0, 2.0, 3.0], 2)[2], 2.5);
    assert!((em(&[NAN, 1.0, 1.0, 1.0, 1.0], 2, false)[4] - 1.0).abs() < 1e-12);
    assert_eq!(revert(&[10.0, 25.0], 1, 20.0, 80.0), 1);
    assert_eq!(revert(&[85.0, 75.0], 1, 20.0, 80.0), -1);
    assert_eq!(wma(&[1.0, 2.0, 3.0], 3)[2], (1.0 + 4.0 + 9.0) / 6.0);
    eprintln!("mfeold selftest OK");
}
