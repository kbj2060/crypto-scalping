//! «격전 자리»(20초 넘게 버틴 1분 극값 · docs/experiments/absorb_break5m_20261215.md)와 «방어»(큰 공격 뒤 10초 지정가 물러남·보강) 공용 계산
//! -- rtresearch absorb(연구·표 만들기)와 rtserve /api/fight(화면)가 같은 함수를 쓴다.
use std::collections::BTreeMap;

pub const W: usize = 60;
pub const HOLD: usize = 20;
pub const HITS: usize = 5;
pub const H5: usize = 300;
pub const GAP: i64 = 15;
pub const OFFS: [f64; 4] = [2.0, 5.0, 10.0, 20.0];
/// 초 행: (ts_sec, price_bin, buy, sell) -- ts 오름차순.
pub type Rows = Vec<(i64, i64, f64, f64)>;

#[derive(Clone, Debug)]
pub struct Ev { pub t: i64, pub h: i64, pub ask: bool, pub v: f64, pub vol: f64, pub brk: [bool; 4], pub ttb: i64 }

/// 미닫이 최댓값(창 길이 w, 뒤쪽 = 지난 w 초 · 앞쪽 = 다음 w 초 [i+1, i+w]). NaN = 체결 없음.
pub fn roll(x: &[f64], w: usize, max: bool, fwd: bool) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    let mut dq: std::collections::VecDeque<usize> = Default::default();
    let better = |a: f64, b: f64| if max { a >= b } else { a <= b };
    let order: Box<dyn Iterator<Item = usize>> = if fwd { Box::new((0..n).rev()) } else { Box::new(0..n) };
    for i in order {
        // 앞쪽: i 의 답 = [i+1, i+w] 이므로 i 를 넣기 전에 낸다
        if fwd {
            while dq.front().is_some_and(|&j| j > i + w) { dq.pop_front(); }
            out[i] = dq.front().map_or(f64::NAN, |&j| x[j]);
        }
        if !x[i].is_nan() {
            while dq.back().is_some_and(|&j| better(x[i], x[j])) { dq.pop_back(); }
            dq.push_back(i);
        }
        if !fwd {
            while dq.front().is_some_and(|&j| j + w <= i) { dq.pop_front(); }
            out[i] = dq.front().map_or(f64::NAN, |&j| x[j]);
        }
    }
    out
}

/// 사건 후보(«버팀» 초 전부, 쪽별) -- 초 t 가 끝난 뒤 아는 것만 · 라벨 t+1..t+300(fwd = 0 이면 라벨 없이 끝 초까지 = 실시간).
pub fn build(rows: &Rows, bucket: f64, fwd: usize) -> Vec<Ev> {
    if rows.is_empty() { return vec![]; }
    let (t0, t1) = (rows[0].0, rows[rows.len() - 1].0);
    let n = (t1 - t0 + 1) as usize;
    let (mut start, mut end) = (vec![0usize; n], vec![0usize; n]);
    let (mut hi, mut lo, mut cs, mut cw) = (vec![f64::NAN; n], vec![f64::NAN; n], vec![0.0; n], vec![0.0; n]);
    let mut k = 0;
    for i in 0..n {
        start[i] = k;
        while k < rows.len() && rows[k].0 == t0 + i as i64 {
            let (b, q) = (rows[k].1 as f64, rows[k].2 + rows[k].3);
            hi[i] = if hi[i].is_nan() { b } else { hi[i].max(b) };
            lo[i] = if lo[i].is_nan() { b } else { lo[i].min(b) };
            cs[i] += b * q;
            cw[i] += q;
            k += 1;
        }
        end[i] = k;
    }
    // 빈 구간: 연속 체결 초 간격 > 15 의 안쪽 초 → 누적합
    let mut inside = vec![0u32; n + 1];
    let mut last: Option<usize> = None;
    for i in 0..n {
        if end[i] > start[i] {
            if let Some(p) = last { if (i - p) as i64 > GAP { for j in p + 1..i { inside[j + 1] = 1; } } }
            last = Some(i);
        }
    }
    for i in 0..n { inside[i + 1] += inside[i]; }
    let (rhi, rlo) = (roll(&hi, W, true, false), roll(&lo, W, false, false));
    let (vhi, vlo) = (roll(&hi, H5, true, false), roll(&lo, H5, false, false));
    let mut out = vec![];
    for i in W + 1..n.saturating_sub(fwd + 1).max(if fwd == 0 { n } else { 0 }) {
        if cw[i] <= 0.0 || inside[i + fwd + 1] - inside[i - W] > 0 { continue; }
        let cpx = cs[i] / cw[i];
        let (s, e) = (start[i + 1 - W], end[i]);
        let vol = (vhi[i] - vlo[i]) / cpx * 1e4;
        for ask in [true, false] {
            let h = if ask { rhi[i] } else { rlo[i] };
            if if ask { cpx < h - 2.0 } else { cpx > h + 2.0 } { continue; }
            let hb = h as i64;
            let first = rows[s..e].iter().find(|r| r.1 == hb).unwrap().0;
            if t0 + i as i64 - first < HOLD as i64 { continue; }
            let zone = |r: &(i64, i64, f64, f64)| if ask { r.1 >= hb - 1 } else { r.1 <= hb + 1 };
            let q = |r: &(i64, i64, f64, f64)| if ask { r.2 } else { r.3 };
            let mut secs: Vec<i64> = rows[s..e].iter().filter(|r| zone(r) && q(r) > 0.0).map(|r| r.0).collect();
            secs.dedup();
            if secs.len() < HITS { continue; }
            let v: f64 = rows[s..e].iter().filter(|r| zone(r)).map(q).sum();
            let mut brk = [false; 4];
            let mut ttb = -1;
            for (o, off) in OFFS.iter().enumerate().take(if fwd == 0 { 0 } else { 4 }) {
                // 위: 칸 하단 ≥ 라인 상단 × (1+off) · 아래: 칸 상단 ≤ 라인 하단 × (1−off)
                let hit = |j: usize| if ask { hi[j] * bucket >= (h + 1.0) * bucket * (1.0 + off / 1e4) } else { (lo[j] + 1.0) * bucket <= h * bucket * (1.0 - off / 1e4) };
                if let Some(j) = (i + 1..=i + H5).find(|&j| !hi[j].is_nan() && hit(j)) {
                    brk[o] = true;
                    if o == 0 { ttb = (j - i) as i64; }
                } else { break; } // 더 먼 손절은 더 안 걸린다
            }
            out.push(Ev { t: t0 + i as i64, h: hb, ask, v, vol, brk, ttb });
        }
    }
    out
}

/// 변동성 층(5분위 문턱 4개 → 0..4)
pub fn layer(cut: &[f64; 4], vol: f64) -> usize { cut.iter().filter(|&&c| vol > c).count() }

/// 방어: 초마다 그 초 시작 북의 mid ±30bp 칸(가격 칸 = 1/tick) 잔량을 30초 남짓 들고 있다가, 큰 공격 초 s 를 s+11 북이 오면 판정한다.
/// 공격받은 쪽 ±10bp 띠는 s+1 의 mid 에 고정(mid 따라 옮기면 이긴 공격 쪽 띠가 더 깊은 잔량으로 들어가 «보강»처럼 보인다 -- 12-13 하루 대조에서 부호 뒤집힘).
/// 순변화 = 띠 잔량(s+11) − 띠 잔량(s+1) + 그 사이(s+1..s+10) 그쪽이 체결로 먹힌 양 · < 0 = 물러남.
#[derive(Default)]
pub struct Def { ring: BTreeMap<i64, (f64, i64, Vec<f32>, Vec<f32>)> }
/// 큰 공격 판정: (초, 매수 공격?, 물러남?, 10초 공격 방향 mid 변화 bp)
pub type Burst = (i64, bool, bool, f64);
impl Def {
    /// replay on_sec 그대로(t = ms · 그 초 시작 북)
    pub fn snap(&mut self, t: i64, b: &[f64], a: &[f64], bb: i64, ba: i64) {
        let mid = (bb + ba) as f64 / 2.0;
        let w = (mid * 3e-3) as i64;
        let (lo, hi) = ((mid as i64 - w).max(0), (mid as i64 + w).min(a.len() as i64 - 1));
        let sl = |x: &[f64]| x[lo as usize..=hi as usize].iter().map(|&v| v as f32).collect::<Vec<f32>>();
        let s = t.div_euclid(1000);
        self.ring.insert(s, (mid, lo, sl(a), sl(b)));
        while self.ring.len() > 40 { self.ring.pop_first(); }
    }
    /// 초 s 의 순공격 net(매수 − 매도 체결) · fills(k) = 초 k 의 (매수, 매도) 체결 · thr = 큰 공격 문턱 -- s+11 북이 아직 없으면 None
    pub fn eval(&self, s: i64, net: f64, thr: f64, fills: &dyn Fn(i64) -> (f64, f64)) -> Option<Burst> {
        if net.abs() < thr { return None; }
        let (b1, b11) = (self.ring.get(&(s + 1))?, self.ring.get(&(s + 11))?);
        let ask = net > 0.0;
        let f: f64 = (s + 1..=s + 10).map(|k| { let x = fills(k); if ask { x.0 } else { x.1 } }).sum();
        let (m1, w) = (b1.0 as i64, (b1.0 * 1e-3) as i64);
        let (x0, x1) = if ask { (m1, m1 + w) } else { (m1 - w, m1) };
        let dep = |b: &(f64, i64, Vec<f32>, Vec<f32>)| { let v = if ask { &b.2 } else { &b.3 }; (x0..=x1).filter_map(|x| v.get((x - b.1) as usize)).map(|&q| q as f64).sum::<f64>() };
        let d = dep(b11) - dep(b1) + f;
        Some((s, ask, d < 0.0, net.signum() * (b11.0 / b1.0 - 1.0) * 1e4))
    }
}

#[cfg(test)]
mod t {
    use super::*;
    #[test]
    fn def_retreat_vs_reinforce() {
        // 매수 공격(net +100) 뒤 매도 띠(mid 1000 칸 위 10bp = 1칸) 잔량 50 → 10(체결 5) = 물러남 · 50 → 80 = 보강
        let mk = |ask_q: f64| { let mut a = vec![0.0; 2000]; a[1001] = ask_q; let mut b = vec![0.0; 2000]; b[999] = 5.0; (a, b) };
        for (later, retreat) in [(10.0, true), (80.0, false)] {
            let mut d = Def::default();
            for s in 0..13 { let (a, b) = mk(if s >= 11 { later } else { 50.0 }); d.snap(s * 1000, &b, &a, 999, 1001); }
            let r = d.eval(0, 100.0, 50.0, &|_| (0.5, 0.0)).unwrap();
            assert_eq!((r.1, r.2), (true, retreat));
            assert!(d.eval(0, 10.0, 50.0, &|_| (0.0, 0.0)).is_none()); // 문턱 아래
            assert!(d.eval(5, 100.0, 50.0, &|_| (0.0, 0.0)).is_none()); // s+11 북 없음
        }
    }
}
