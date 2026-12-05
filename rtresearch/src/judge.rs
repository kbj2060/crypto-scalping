//! «Claude 판단» 규칙 과거 정확도(2026-12-05) — 사전등록 docs/prereg/claude_judge_rule_accuracy_20261205.md
//!   judge <binance_vision 폴더> <metrics csv> → tmp/judge_20261205/results.md
//! 규칙·문턱은 사전등록 «규칙 (동결)» 절 그대로. 결정 = 봉 t 마감 · 재료 = 봉 ≤ t · 라벨 = c[t+h]/c[t].
use crate::{boot, Rng};
use std::collections::BTreeMap;
use std::fmt::Write as _;

const OUT: &str = "tmp/judge_20261205";
const WARM: usize = 300; // SMA144·VWMA100 준비 + 여유
const PER: [(&str, i64, i64); 4] = [
    ("과거 2024~25", 1_704_067_200, 1_767_225_600),
    ("검증 26-01~05", 1_767_225_600, 1_780_272_000),
    ("시험 26-06~08", 1_780_272_000, 1_787_443_200),
    ("전체", 1_704_067_200, 1_787_443_200),
];
const VOTE: [&str; 5] = ["추세", "VWMA", "CVD", "호가", "헛힘"];

/// 5분봉(색인 i = 봉 번호 − b0). oi[i] = 봉 i 시작 시각의 OI(길이 n+1) · imb[i] = 봉 i 안 마지막 호가 스냅숏 · 누적 칸은 길이 n+1.
struct B { b0: i64, c: Vec<f64>, hi: Vec<f64>, lo: Vec<f64>, d: Vec<f64>, oi: Vec<f64>, imb: Vec<f64>, bad: Vec<u32>, rp: Vec<f64>, vp: Vec<f64>, dp: Vec<f64>, veto: Vec<f64>, w: Vec<f64> }

impl B {
    /// ok[i] = 1분봉 5개가 다 있다. 빈 봉은 앞 종가로 메우고 bad 로 센다(그 봉을 창에 둔 결정은 빠진다).
    fn new(b0: i64, mut c: Vec<f64>, mut hi: Vec<f64>, mut lo: Vec<f64>, mut v: Vec<f64>, mut tb: Vec<f64>, ok: &[bool], oi: Vec<f64>, imb: Vec<f64>) -> Self {
        let n = c.len();
        let (mut bad, mut rp, mut vp, mut dp, mut pv) = (vec![0u32; n + 1], vec![0.0; n + 1], vec![0.0; n + 1], vec![0.0; n + 1], vec![0.0; n + 1]);
        for i in 0..n {
            if !ok[i] { let p = if i > 0 { c[i - 1] } else { f64::NAN }; (c[i], hi[i], lo[i], v[i], tb[i]) = (p, p, p, 0.0, 0.0); }
            bad[i + 1] = bad[i] + !ok[i] as u32;
            rp[i + 1] = rp[i] + hi[i] - lo[i];
            vp[i + 1] = vp[i] + v[i];
            dp[i + 1] = dp[i] + 2.0 * tb[i] - v[i];
            pv[i + 1] = pv[i] + v[i] * c[i];
        }
        let d: Vec<f64> = (0..n).map(|i| 2.0 * tb[i] - v[i]).collect();
        // 추세 veto: rtserve/src/mhist.rs trend_veto_rows (SMA144 · ATR = TR 의 ewm α 1/144(adjust) · K 1 · 히스테리시스). 값 = 부호 × (|종가−SMA|/ATR < 1 이면 0.5)
        let (nn, mut cs, mut num, mut den, mut cur, mut veto) = (144usize, 0.0, 0.0, 0.0, 0.0, vec![0.0; n]);
        for i in 0..n {
            cs += c[i]; if i >= nn { cs -= c[i - nn]; }
            let tr = if i == 0 { hi[i] - lo[i] } else { (hi[i] - lo[i]).max((hi[i] - c[i - 1]).abs()).max((lo[i] - c[i - 1]).abs()) };
            if tr.is_finite() { num = num * (1.0 - 1.0 / nn as f64) + tr; den = den * (1.0 - 1.0 / nn as f64) + 1.0; }
            if i + 1 < nn || !cs.is_finite() { continue; }
            let (sma, atr) = (cs / nn as f64, num / den);
            let (dev, eps) = ((c[i] - sma) / sma, atr / c[i]);
            if dev > eps { cur = 1.0 } else if dev < -eps { cur = -1.0 }
            veto[i] = cur * if (c[i] - sma).abs() / atr < 1.0 { 0.5 } else { 1.0 };
        }
        let w: Vec<f64> = (0..n).map(|i| if i >= 99 { (pv[i + 1] - pv[i - 99]) / (vp[i + 1] - vp[i - 99]) } else { f64::NAN }).collect();
        B { b0, c, hi, lo, d, oi, imb, bad, rp, vp, dp, veto, w }
    }
    fn n(&self) -> usize { self.c.len() }
    fn clean(&self, a: usize, b: usize) -> bool { self.bad[b + 1] == self.bad[a] }
    fn rng(&self, a: usize, b: usize) -> f64 { (self.rp[b + 1] - self.rp[a]) / (b - a + 1) as f64 }
    fn vol(&self, a: usize, b: usize) -> f64 { (self.vp[b + 1] - self.vp[a]) / (b - a + 1) as f64 }
    fn doi(&self, k: usize) -> f64 { self.oi[k + 1] - self.oi[k] }
    fn ret(&self, t: usize, h: usize) -> f64 { (self.c[t + h] / self.c[t] - 1.0) * 1e4 }
    /// 결정 가능: 준비 끝 · 창·라벨 봉 다 온전 · OI(24봉 전 ~ t 마감)·호가 있음
    fn ok(&self, t: usize) -> bool {
        t >= WARM && t + 12 < self.n() && self.clean(t - WARM, t + 12) && self.imb[t].is_finite() && self.oi[t - 23..=t + 1].iter().all(|x| x.is_finite())
    }
    /// 방향 5표(추세 · VWMA · CVD 회복률 · 호가 · 헛힘)
    fn votes(&self, t: usize) -> [f64; 5] {
        let (c, r24) = (&self.c, self.rng(t - 23, t));
        let s = self.w[t] - self.w[t - 6];
        let vw = if s < 0.0 && c[t] <= self.w[t] + 0.5 * r24 { -1.0 } else if s > 0.0 && c[t] >= self.w[t] - 0.5 * r24 { 1.0 } else { 0.0 };
        // CVD: sg = +1 이면 «급락 뒤 가격만 되돌림»(아래 표), −1 이면 거울상(위 표). 값을 sg 로 뒤집어 같은 식을 쓴다.
        let cvd = |sg: f64| {
            let (a, x, dq) = (t - 23, |k: usize| sg * c[k], |k: usize| sg * self.dp[k + 1]);
            let m = (a..t).fold(a, |m, k| if x(k) < x(m) { k } else { m });
            if m == a { return false; }
            let p = (a..m).fold(a, |p, k| if x(k) > x(p) { k } else { p });
            let (drop, cd) = (x(p) - x(m), dq(p) - dq(m));
            drop >= 2.0 * r24 && cd > 0.0 && (x(t) - x(m)) / drop > 0.5 && (dq(t) - dq(m)) / cd < 0.5
        };
        let cv = cvd(-1.0) as i8 as f64 - cvd(1.0) as i8 as f64;
        let bk = if self.imb[t] < -0.1 { -1.0 } else if self.imb[t] > 0.1 { 1.0 } else { 0.0 };
        let three = |sg: f64| (t - 2..=t).all(|k| sg * (c[k] - c[k - 1]) > 0.0 && self.doi(k) > 0.0) && sg * (c[t] - c[t - 3]) < 0.25 * r24;
        let hf = three(-1.0) as i8 as f64 - three(1.0) as i8 as f64;
        [self.veto[t], vw, cv, bk, hf]
    }
    /// (압축, 쌓임)
    fn regime(&self, t: usize) -> (bool, bool) {
        let comp = self.rng(t - 5, t) / self.rng(t - 29, t - 6) < 0.6 && self.vol(t - 5, t) / self.vol(t - 29, t - 6) < 0.6;
        (comp, self.oi[t + 1] / self.oi[t - 23] - 1.0 > 0.005)
    }
    /// 이탈 (발동 방향, «밖 마감만» 방향)
    fn brk(&self, t: usize) -> (f64, f64) {
        let (hh, ll) = ((t - 12..t).fold(f64::MIN, |m, k| m.max(self.hi[k])), (t - 12..t).fold(f64::MAX, |m, k| m.min(self.lo[k])));
        let out = if self.c[t] > hh { 1.0 } else if self.c[t] < ll { -1.0 } else { 0.0 };
        let mut a: Vec<f64> = (t - 12..t).map(|k| self.d[k].abs()).collect();
        a.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let med = (a[5] + a[6]) / 2.0;
        (if out != 0.0 && out * self.d[t] >= 3.0 * med && self.doi(t) > 0.0 { out } else { 0.0 }, out)
    }
    /// 다음 30분 고저가 직전 2시간 고저 범위 안
    fn stay(&self, t: usize) -> bool {
        let f = |a: usize, b: usize| ((a..=b).fold(f64::MIN, |m, k| m.max(self.hi[k])), (a..=b).fold(f64::MAX, |m, k| m.min(self.lo[k])));
        let ((h0, l0), (h1, l1)) = (f(t - 23, t), f(t + 1, t + 6));
        h1 <= h0 && l1 >= l0
    }
}

fn load(kl: &str, met: &str) -> B {
    let con = duckdb::Connection::open_in_memory().unwrap();
    let q = |sql: String, nc: usize| -> Vec<Vec<f64>> {
        let mut st = con.prepare(&sql).unwrap();
        let mut rows = st.query([]).unwrap();
        let mut out = vec![];
        while let Some(r) = rows.next().unwrap() { out.push((0..nc).map(|k| r.get::<_, Option<f64>>(k).unwrap().unwrap_or(f64::NAN)).collect()); }
        out
    };
    let k = q(format!("select (t//300000)::DOUBLE, max(h), min(l), arg_max(c, t), sum(v), sum(tb), count(*)::DOUBLE from read_parquet('{kl}/klines1m/ETHUSDT-1m-202[4-6]-*.parquet') group by 1 order by 1"), 7);
    let (b0, n) = (k[0][0] as i64, (k[k.len() - 1][0] - k[0][0]) as usize + 1);
    let mut col = vec![vec![f64::NAN; n]; 5];
    let mut ok = vec![false; n];
    for r in &k { let i = (r[0] as i64 - b0) as usize; for j in 0..5 { col[j][i] = r[j + 1]; } ok[i] = r[6] == 5.0; }
    let (mut oi, mut imb) = (vec![f64::NAN; n + 1], vec![f64::NAN; n]);
    for r in q(format!("select (epoch(create_time)//300)::DOUBLE, sum_open_interest from read_csv('{met}', header=true)"), 2) {
        let i = r[0] as i64 - b0; if i >= 0 && i as usize <= n { oi[i as usize] = r[1]; }
    }
    for r in q(format!("select b::DOUBLE, arg_max((bid - ask) / (bid + ask), ts) from (select epoch(timestamp)::BIGINT as ts, epoch(timestamp)::BIGINT // 300 as b, \"n-1\" as bid, n1 as ask from read_parquet('{kl}/ETHUSDT_bookDepth_*.parquet')) group by 1"), 2) {
        let i = r[0] as i64 - b0; if i >= 0 && (i as usize) < n { imb[i as usize] = r[1]; }
    }
    let mut it = col.into_iter();
    let (hi, lo, c, v, tb) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
    B::new(b0, c, hi, lo, v, tb, &ok, oi, imb)
}

/// 날짜 블록 통계: rows = (날, 값1) · rows2 = 비교 쪽(없으면 빈 것). 반환 (점추정, 단측 90% 하한, n1, n2, 합1)
fn stat(a: &[(i64, f64)], b: &[(i64, f64)]) -> (f64, f64, usize, usize, f64) {
    let mut agg: BTreeMap<i64, [f64; 4]> = BTreeMap::new();
    for &(d, x) in a { let e = agg.entry(d).or_default(); e[0] += x; e[1] += 1.0 }
    for &(d, x) in b { let e = agg.entry(d).or_default(); e[2] += x; e[3] += 1.0 }
    if a.is_empty() || agg.len() < 2 { return (f64::NAN, f64::NAN, a.len(), b.len(), 0.0); }
    let v: Vec<[f64; 4]> = agg.into_values().collect();
    let (est, lo, _, _) = boot(&v);
    (est, lo, a.len(), b.len(), a.iter().map(|x| x.1).sum())
}
/// 적중 줄: «맞은 수/건수 = xx.x% (하한 yy.y) · 평균 +z.zz bp (하한 w.ww)» — dir·ret 쌍에서 ret = 0 은 적중 분모에서 뺀다
pub(crate) fn hit(rows: &[(i64, f64, f64)]) -> String {
    let h: Vec<(i64, f64)> = rows.iter().filter(|r| r.2 != 0.0).map(|r| (r.0, (r.1 * r.2 > 0.0) as i8 as f64)).collect();
    let m: Vec<(i64, f64)> = rows.iter().map(|r| (r.0, r.1.signum() * r.2)).collect();
    let (a, b) = (stat(&h, &[]), stat(&m, &[]));
    if a.2 == 0 { return "0건".into(); }
    format!("{:.0}/{} = {:.1}% (하한 {:.1}) · 평균 {:+.2}bp (하한 {:+.2})", a.4, a.2, a.0 * 100.0, a.1 * 100.0, b.0, b.1)
}

struct Rec { day: i64, sec: i64, s: f64, v: [f64; 5], r3: f64, r6: f64, r12: f64, mom: f64, comp: bool, pile: bool, stay: bool, brk: f64, out: f64 }

pub fn run(a: &[String]) {
    std::fs::create_dir_all(OUT).unwrap();
    let b = load(&a[0], &a[1]);
    let n = b.n();
    let mut sv = vec![f64::NAN; n]; // 위약용 점수열
    let mut rec = vec![];
    for t in WARM..n.saturating_sub(12) {
        if !b.ok(t) { continue; }
        let v = b.votes(t);
        let s: f64 = v.iter().sum();
        sv[t] = s;
        let (comp, pile) = b.regime(t);
        let (brk, out) = b.brk(t);
        let sec = (b.b0 + t as i64) * 300;
        rec.push(Rec { day: sec.div_euclid(86400), sec, s, v, r3: b.ret(t, 3), r6: b.ret(t, 6), r12: b.ret(t, 12), mom: b.c[t] - b.c[t - 6], comp, pile, stay: b.stay(t), brk, out });
    }
    let mut o = String::new();
    writeln!(o, "# «Claude 판단» 규칙 과거 정확도 — 결과\n\n사전등록 docs/prereg/claude_judge_rule_accuracy_20261205.md · 5분봉 {} · 결정 가능 {} · 하한 = 달력일 블록 단측 90%\n", n, rec.len()).unwrap();
    for (name, p0, p1) in PER {
        let r: Vec<&Rec> = rec.iter().filter(|r| r.sec >= p0 && r.sec < p1).collect();
        let days = r.iter().map(|x| x.day).collect::<std::collections::BTreeSet<_>>().len();
        writeln!(o, "## {name} — 결정 {}봉 · {}일\n", r.len(), days).unwrap();
        // H1
        let sel = |f: &dyn Fn(&Rec) -> f64, h: u8| -> Vec<(i64, f64, f64)> { r.iter().filter(|x| f(x) != 0.0).map(|x| (x.day, f(x), if h == 3 { x.r3 } else { x.r6 })).collect() };
        let g2 = |x: &Rec| if x.s.abs() >= 2.0 { x.s } else { 0.0 };
        writeln!(o, "**H1 방향 |S|≥2 · 30분**: {}", hit(&sel(&g2, 6))).unwrap();
        writeln!(o, "- 15분: {}", hit(&sel(&g2, 3))).unwrap();
        for th in [1.0, 2.0, 3.0, 4.0] { writeln!(o, "- |S|≥{th} 30분: {}", hit(&sel(&|x: &Rec| if x.s.abs() >= th { x.s } else { 0.0 }, 6))).unwrap(); }
        for (k, nm) in VOTE.iter().enumerate() { writeln!(o, "- 표 단독 {nm} 30분: {}", hit(&sel(&|x: &Rec| x.v[k], 6))).unwrap(); }
        writeln!(o, "- 같은 봉 늘 롱: {}", hit(&sel(&|x: &Rec| if g2(x) != 0.0 { 1.0 } else { 0.0 }, 6))).unwrap();
        writeln!(o, "- 같은 봉 늘 숏: {}", hit(&sel(&|x: &Rec| if g2(x) != 0.0 { -1.0 } else { 0.0 }, 6))).unwrap();
        writeln!(o, "- 같은 봉 직전 30분 따라가기: {}", hit(&sel(&|x: &Rec| if g2(x) != 0.0 { x.mom } else { 0.0 }, 6))).unwrap();
        writeln!(o, "- 같은 봉 직전 30분 거스르기: {}", hit(&sel(&|x: &Rec| if g2(x) != 0.0 { -x.mom } else { 0.0 }, 6))).unwrap();
        // H2
        let ab = |f: &dyn Fn(&Rec) -> bool, y: &dyn Fn(&Rec) -> f64| -> Vec<(i64, f64)> { r.iter().filter(|x| f(x)).map(|x| (x.day, y(x))).collect() };
        let (x1, x0) = (ab(&|x| x.comp && x.pile, &|x| x.r12.abs()), ab(&|x| x.comp && !x.pile, &|x| x.r12.abs()));
        let (d, m1, m0) = (stat(&x1, &x0), stat(&x1, &[]), stat(&x0, &[]));
        writeln!(o, "\n**H2 압축 안에서 쌓임 대 아님 · 다음 60분 |수익|**: 쌓임 {:.1}bp({}봉) 대 아님 {:.1}bp({}봉) · 차 {:+.2}bp (하한 {:+.2})", m1.0, d.2, m0.0, d.3, d.0, d.1).unwrap();
        let (s1, s0) = (ab(&|x| x.comp, &|x| x.stay as i8 as f64), ab(&|x| !x.comp, &|x| x.stay as i8 as f64));
        let (d, m1, m0) = (stat(&s1, &s0), stat(&s1, &[]), stat(&s0, &[]));
        writeln!(o, "- 보조 «다음 30분이 직전 2시간 범위 안»: 압축 {:.0}/{} = {:.1}% 대 비압축 {:.0}/{} = {:.1}% · 차 {:+.1}%p (하한 {:+.1})", m1.4, m1.2, m1.0 * 100.0, m0.4, m0.2, m0.0 * 100.0, d.0 * 100.0, d.1 * 100.0).unwrap();
        // H3
        writeln!(o, "\n**H3 이탈 발동 · 30분**: {}", hit(&sel(&|x: &Rec| x.brk, 6))).unwrap();
        writeln!(o, "- 대조 «밖 마감만»: {}\n", hit(&sel(&|x: &Rec| x.out, 6))).unwrap();
    }
    // H1 위약: 점수열 원형 이동(하루 이상) 200번 · 시험 구간 |S|≥2 30분 적중률
    let (p0, p1) = (PER[2].1, PER[2].2);
    let ts: Vec<usize> = (WARM..n - 12).filter(|&t| sv[t].is_finite() && { let s = (b.b0 + t as i64) * 300; s >= p0 && s < p1 } && b.ret(t, 6) != 0.0).collect();
    let rate = |k: usize| -> f64 { let (mut h, mut m) = (0.0f64, 0.0f64); for &t in &ts { let s = sv[(t + k) % n]; if s.is_finite() && s.abs() >= 2.0 { m += 1.0; if s * b.ret(t, 6) > 0.0 { h += 1.0 } } } h / m };
    let mut rg = Rng(0x9E37_79B9_7F4A_7C15);
    let mut pl: Vec<f64> = (0..200).map(|_| rate(288 + rg.next(n - 576))).filter(|x| x.is_finite()).collect();
    pl.sort_by(|x, y| x.partial_cmp(y).unwrap());
    writeln!(o, "## H1 위약(시험 구간 · 원형 이동 {}번)\n실제 {:.2}% · 위약 중앙 {:.2}% · 95분위 {:.2}% · 실제보다 큰 위약 {}개", pl.len(), rate(0) * 100.0, pl[pl.len() / 2] * 100.0, pl[pl.len() * 95 / 100] * 100.0, pl.iter().filter(|&&x| x >= rate(0)).count()).unwrap();
    std::fs::write(format!("{OUT}/results.md"), &o).unwrap();
    print!("{o}");
}

pub fn selftest() {
    // 합성 400봉: 평평 → 급락(매도 델타) → 가격만 되돌림(델타 0) ⇒ CVD 표 −1 · 마지막 3봉 종가 상승 + OI 증가 + 진전 작음 ⇒ 헛힘 −1
    let n = 400;
    let mut c = vec![100.0; n];
    let mut tb = vec![50.0; n]; // 거래량 100 · 테이커 매수 50 = 델타 0
    for i in 380..385 { c[i] = c[i - 1] - 1.0; tb[i] = 0.0; } // −5 · 델타 −500
    for i in 385..397 { c[i] = c[i - 1] + 0.3; } // +3.6 되돌림(>50%) · 델타 0
    for i in 397..400 { c[i] = c[i - 1] + 0.01; }
    let (hi, lo): (Vec<f64>, Vec<f64>) = c.iter().map(|x| (x + 0.2, x - 0.2)).unzip();
    let oi: Vec<f64> = (0..=n).map(|i| 1000.0 + i as f64).collect();
    let mut imb = vec![0.0; n]; imb[386] = -0.3;
    let b = B::new(0, c.clone(), hi, lo, vec![100.0; n], tb, &vec![true; n], oi, imb);
    let v = b.votes(386);
    assert_eq!((v[2], v[3], v[4]), (0.0, -1.0, 0.0), "{v:?}"); // 되돌림 0.3/5 < 50% → CVD 0 · 호가 −1
    let v = b.votes(399);
    assert_eq!((v[2], v[4]), (-1.0, -1.0), "{v:?}");
    assert!(v[1] == 0.0 || v[1] == -1.0);
    // 거울: 가격·델타를 뒤집으면 표 부호도 뒤집힌다
    let c2: Vec<f64> = c.iter().map(|x| 200.0 - x).collect();
    let tb2: Vec<f64> = (0..n).map(|i| if (380..385).contains(&i) { 100.0 } else { 50.0 }).collect();
    let (hi2, lo2): (Vec<f64>, Vec<f64>) = c2.iter().map(|x| (x + 0.2, x - 0.2)).unzip();
    let b2 = B::new(0, c2, hi2, lo2, vec![100.0; n], tb2, &vec![true; n], (0..=n).map(|i| 1000.0 + i as f64).collect(), vec![0.0; n]);
    let w = b2.votes(399);
    assert_eq!((w[0], w[2], w[4]), (-v[0], 1.0, 1.0), "{w:?}");
    // 추세: 급락 뒤 SMA 아래 ATR 넘게 → 숏(−) · 이탈: 급락 첫 봉 = 1시간 저점 밖 + 델타 −100 ≥ 3×중앙 0 + OI 증가 ⇒ 아래 발동
    assert!(v[0] < 0.0, "{v:?}");
    assert_eq!(b.brk(380), (-1.0, -1.0));
    assert_eq!(b.brk(370), (0.0, 0.0));
    // 압축: 폭·거래량이 그대로면 아님 · 쌓임: OI 24봉 +24/1376 = 1.7% > 0.5%
    assert_eq!(b.regime(370), (false, true));
    // 빈 봉이 창에 있으면 결정 불가
    let mut okv = vec![true; n]; okv[350] = false;
    let b3 = B::new(0, c.clone(), c.iter().map(|x| x + 0.2).collect(), c.iter().map(|x| x - 0.2).collect(), vec![100.0; n], vec![50.0; n], &okv, (0..=n).map(|i| 1000.0 + i as f64).collect(), vec![0.0; n]);
    assert!(!b3.ok(380) && b.ok(380) && !b.ok(390)); // 390 + 12 ≥ n
    println!("judge selftest ok");
}
