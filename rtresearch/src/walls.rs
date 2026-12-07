//! ETH 호가벽 «나이»·«깜빡이» 지표(2026-12-06) — 사전등록 docs/prereg/eth_wall_age_flicker_20261206.md(정의·문턱 그대로, 튜닝 0)
//!   walls panel <from> <to> : 호가 원본 재생 + lake 체결 → tmp/walls/w_<날>.bin(1초 행 f64×NW) · touch_<날>.csv · ends_<날>.csv
//!   walls ana               : → tmp/walls/results.md
//!   walls selftest          : 벽 상태기계(켜짐·나이·뺌/먹힘/넘어감·깜빡이 수·다가옴) · OLS
use crate::{bin_of, corr, day_add, load_tape, qt, Book, Rng, Tape, N};
use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};

const OUT: &str = "tmp/walls";
const NW: usize = 8; // t valid mid DEP OLD YNG FLK FLKR
const BAND: f64 = 50.0; // ±bp
const OLD_S: i64 = 1800;
const YNG_S: i64 = 300;
const FLK_LIFE: i64 = 60;
const FLK_WIN: i64 = 300;
const TOUCH_BP: f64 = 3.0;
pub(crate) const T_DES: i64 = 1_790_812_800; // 2026-10-01 00:00 UTC
pub(crate) const T_TEST: i64 = 1_793_491_200; // 2026-11-01
pub(crate) const T_LATE: i64 = 1_795_910_400; // 2026-11-29
pub(crate) const T_END: i64 = 1_796_515_200; // 2026-12-06
pub(crate) const DAY: i64 = 86_400;

/// 칸($0.1) → [매수 잔량, 매도 잔량]
type Bins = HashMap<i64, [f64; 2]>;
fn px(bin: i64) -> f64 { bin as f64 * 0.1 }
fn dist_bp(bin: i64, mid: f64) -> f64 { (px(bin) - mid).abs() / mid * 1e4 }
fn imb(x: [f64; 2]) -> f64 { if x[0] + x[1] > 0.0 { (x[0] - x[1]) / (x[0] + x[1]) } else { 0.0 } }

struct W { on: i64, q: f64, far: bool, touched: bool }

/// 벽 상태기계(쪽 0 = 매수 · 1 = 매도). ends = 짧게 살다 «뺌»인 벽 (초, 쪽, 칸, 같은 칸 반복?)
#[derive(Default)]
struct Walls { on: HashMap<(usize, i64), W>, ends: VecDeque<(i64, usize, i64, bool)> }

impl Walls {
    /// 초 s 끝 상태로 한 걸음. fills[칸] = [매수벽을 친 테이커 매도, 매도벽을 친 테이커 매수](s−2..s). 반환 [OLD, YNG, FLK, FLKR].
    #[allow(clippy::too_many_arguments)]
    fn step(&mut self, s: i64, mid: f64, cur: &Bins, prev3: Option<&Bins>, fills: &HashMap<i64, [f64; 2]>, thr: [f64; 2], ends_log: &mut Vec<String>, touch_log: &mut Vec<String>) -> [f64; 4] {
        let inb = |b: i64| dist_bp(b, mid) <= BAND;
        let keys: Vec<(usize, i64)> = self.on.keys().copied().collect();
        for k in keys {
            let (side, bin) = k;
            let q = if inb(bin) { cur.get(&bin).map_or(0.0, |v| v[side]) } else { 0.0 };
            if inb(bin) && q >= thr[side] * 0.5 {
                self.on.get_mut(&k).unwrap().q = q;
                continue;
            }
            let w = self.on.remove(&k).unwrap();
            let crossed = if side == 0 { mid < px(bin) } else { mid > px(bin) };
            let d = prev3.and_then(|m| m.get(&bin)).map_or(0.0, |v| v[side]) - q;
            let e = fills.get(&bin).map_or(0.0, |v| v[side]);
            let pulled = inb(bin) && !crossed && d > 0.0 && (d - e) / d >= 0.7;
            let life = s - w.on;
            ends_log.push(format!("{s},{side},{life},{},{}", pulled as u8, crossed as u8));
            if pulled && life < FLK_LIFE {
                let rep = self.ends.iter().any(|&(_, sd, b, _)| sd == side && (b - bin).abs() <= 2);
                self.ends.push_back((s, side, bin, rep));
            }
        }
        for (&bin, v) in cur {
            for side in 0..2 {
                if v[side] >= thr[side] && inb(bin) && !self.on.contains_key(&(side, bin)) {
                    self.on.insert((side, bin), W { on: s, q: v[side], far: false, touched: false });
                }
            }
        }
        while self.ends.front().is_some_and(|e| e.0 <= s - FLK_WIN) {
            self.ends.pop_front();
        }
        let (mut old, mut yng) = ([0.0; 2], [0.0; 2]);
        for (&(side, bin), w) in self.on.iter_mut() {
            let (age, v, d) = (s - w.on, w.q * px(bin), dist_bp(bin, mid));
            if age >= OLD_S { old[side] += v }
            if age < YNG_S { yng[side] += v }
            // 다가옴: 켜진 뒤 3bp 밖에 있던 벽에 mid 가 처음 3bp 안으로 들어온 초(처음부터 가격 옆에 깔린 벽은 «다가옴»이 아니다)
            if d > TOUCH_BP { w.far = true } else if w.far && !w.touched {
                w.touched = true;
                touch_log.push(format!("{s},{side},{bin},{age},{:.4}", w.q / thr[side]));
            }
        }
        let (mut f, mut fr) = ([0.0; 2], [0.0; 2]);
        for &(_, side, _, rep) in &self.ends {
            f[side] += 1.0;
            if rep { fr[side] += 1.0 }
        }
        [imb(old), imb(yng), imb(f), imb(fr)]
    }
}

struct P { book: Book, cur: Option<i64>, walls: Walls, maps: VecDeque<(i64, Bins)>, samp: [Vec<f64>; 2], thr: [f64; 2], hk: i64,
           rows: Vec<[f64; NW]>, touch: Vec<String>, ends: Vec<String>, out: bool }

impl P {
    /// 시각 파일 하나 재생(main.rs State::hour 와 같은 규칙: _gap·동기화 실패 = 그 시 나머지 무효 · 5초 넘게 빈 초는 낡은 북으로 안 채움)
    fn hour(&mut self, path: &str, tape: &Tape) {
        let Ok(f) = std::fs::File::open(path) else { return eprintln!("없음 {path}") };
        for line in BufReader::new(flate2::read::MultiGzDecoder::new(f)).split(b'\n') {
            let Ok(line) = line else { self.book.ok = false; break };
            if line.starts_with(b"{\"_gap\"") { self.book.ok = false; continue }
            let Ok(v) = serde_json::from_slice::<serde_json::Value>(&line) else { self.book.ok = false; continue };
            if line.starts_with(b"{\"_snapshot\"") { self.book.reset(&v["_snapshot"]); continue }
            if v["e"].as_str() != Some("depthUpdate") { continue }
            let sec = v["T"].as_i64().or(v["E"].as_i64()).unwrap_or(0).div_euclid(1000);
            match self.cur {
                Some(c) if sec - c > 5 => { self.cur = Some(sec); self.reset_walls() }
                None => self.cur = Some(sec),
                _ => {}
            }
            while self.cur.unwrap() < sec {
                let c = self.cur.unwrap();
                self.emit(c, tape);
                self.cur = Some(c + 1);
            }
            self.book.apply(&v);
        }
        if let Some(c) = self.cur { self.emit(c, tape); self.cur = Some(c + 1); }
    }
    /// 북이 끊기면 벽 나이·깜빡이 이력을 버린다(모르는 나이를 지어내지 않음 -- 나이를 줄여 잡는 쪽)
    fn reset_walls(&mut self) { self.walls = Walls::default(); self.maps.clear(); }

    fn emit(&mut self, s: i64, tape: &Tape) {
        let hk = s.div_euclid(3600);
        if hk != self.hk {
            for k in 0..2 {
                self.thr[k] = if self.samp[k].len() > 1000 { qt(&mut self.samp[k], 0.99) } else { f64::INFINITY };
                self.samp[k].clear();
            }
            self.hk = hk;
        }
        let b = &self.book;
        let mut row = [f64::NAN; NW];
        row[0] = s as f64;
        if !(b.ok && b.synced && b.bb < b.ba) {
            row[1] = 0.0;
            if self.out { self.rows.push(row) }
            return self.reset_walls();
        }
        let mid = (b.bb + b.ba) as f64 / 200.0;
        let (lo, hi) = (((mid * (1.0 - BAND * 1e-4)) * 100.0).ceil() as usize, (((mid * (1.0 + BAND * 1e-4)) * 100.0) as usize).min(N - 1));
        let (mut cur, mut dep) = (Bins::new(), [0.0; 2]);
        for i in lo..=hi {
            for (side, q) in [(0, b.bid[i]), (1, b.ask[i])] {
                if q > 0.0 {
                    cur.entry(bin_of(i)).or_default()[side] += q;
                    dep[side] += q * i as f64 / 100.0;
                }
            }
        }
        if s % 10 == 0 {
            for v in cur.values() { for k in 0..2 { if v[k] > 0.0 { self.samp[k].push(v[k]) } } }
        }
        let mut fills: HashMap<i64, [f64; 2]> = HashMap::new();
        for t in s - 2..=s {
            for &(bin, qb, qs) in tape.get(&t).into_iter().flatten() {
                let e = fills.entry(bin).or_default();
                e[0] += qs; // 테이커 매도 → 매수벽을 친다
                e[1] += qb;
            }
        }
        let prev3 = self.maps.iter().find(|m| m.0 == s - 3).map(|m| &m.1);
        let (mut el, mut tl) = (vec![], vec![]);
        let f = self.walls.step(s, mid, &cur, prev3, &fills, self.thr, &mut el, &mut tl);
        if self.out {
            self.ends.extend(el);
            self.touch.extend(tl);
            self.rows.push([s as f64, 1.0, mid, imb(dep), f[0], f[1], f[2], f[3]]);
        }
        self.maps.push_back((s, cur));
        while self.maps.len() > 4 { self.maps.pop_front(); }
    }
}

fn run_day(dd: &str, day: &str) {
    let prev = day_add(day, -1);
    let mut p = P { book: Book::new(), cur: None, walls: Walls::default(), maps: VecDeque::new(), samp: [vec![], vec![]], thr: [f64::INFINITY; 2], hk: i64::MIN,
                    rows: vec![], touch: vec![], ends: vec![], out: false };
    let tp = load_tape(&prev);
    for h in [22, 23] { p.hour(&format!("{dd}/{prev}T{h:02}.jsonl.gz"), &tp); } // 워밍업 2시간: 문턱 + 나이(최대 2시간까지 앎 -- 30분 문턱엔 충분)
    drop(tp);
    let tape = load_tape(day);
    p.out = true;
    for h in 0..24 { p.hour(&format!("{dd}/{day}T{h:02}.jsonl.gz"), &tape); }
    let t0 = crate::walls::day_sec(day);
    p.rows.retain(|r| r[0] >= t0 as f64 && r[0] < (t0 + DAY) as f64);
    let mut w = std::io::BufWriter::new(std::fs::File::create(format!("{OUT}/w_{day}.bin")).unwrap());
    for r in &p.rows { for v in r { w.write_all(&v.to_le_bytes()).unwrap(); } }
    std::fs::write(format!("{OUT}/touch_{day}.csv"), p.touch.join("\n")).unwrap();
    std::fs::write(format!("{OUT}/ends_{day}.csv"), p.ends.join("\n")).unwrap();
    println!("{day}: 초 {} · 유효 {} · 벽 끝 {} · 다가옴 {}", p.rows.len(), p.rows.iter().filter(|r| r[1] == 1.0).count(), p.ends.len(), p.touch.len());
}

/// "YYYY-MM-DD" 00:00 UTC 초 (2026 안)
pub(crate) fn day_sec(day: &str) -> i64 {
    let mut t = T_DES;
    let mut d = "2026-10-01".to_string();
    while d.as_str() < day { d = day_add(&d, 1); t += DAY; }
    while d.as_str() > day { d = day_add(&d, -1); t -= DAY; }
    t
}

// ───────────────────────────── 분석 ─────────────────────────────

/// 최소제곱(정규방정식 · 부분 피벗 가우스). x[0] = 1 상수항.
pub(crate) struct Ols { xtx: Vec<Vec<f64>>, xty: Vec<f64>, b: Vec<f64> }
impl Ols {
    pub(crate) fn new(k: usize) -> Self { Ols { xtx: vec![vec![0.0; k]; k], xty: vec![0.0; k], b: vec![0.0; k] } }
    pub(crate) fn add(&mut self, x: &[f64], y: f64) {
        for i in 0..x.len() { self.xty[i] += x[i] * y; for j in 0..x.len() { self.xtx[i][j] += x[i] * x[j] } }
    }
    pub(crate) fn solve(&mut self) {
        let k = self.b.len();
        let (mut a, mut y) = (self.xtx.clone(), self.xty.clone());
        for c in 0..k {
            let p = (c..k).max_by(|&i, &j| a[i][c].abs().partial_cmp(&a[j][c].abs()).unwrap()).unwrap();
            a.swap(c, p);
            y.swap(c, p);
            for r in 0..k {
                if r != c && a[c][c] != 0.0 {
                    let f = a[r][c] / a[c][c];
                    for q in 0..k { a[r][q] -= f * a[c][q] }
                    y[r] -= f * y[c];
                }
            }
        }
        for i in 0..k { self.b[i] = if a[i][i] != 0.0 { y[i] / a[i][i] } else { 0.0 } }
    }
    pub(crate) fn pred(&self, x: &[f64]) -> f64 { x.iter().zip(&self.b).map(|(a, b)| a * b).sum() }
}

/// 열: 0 mid · 1 DEP · 2 OLD · 3 YNG · 4 FLK · 5 FLKR (색인 = T_DES 부터 초)
struct Dt { c: Vec<Vec<f64>> }
const MID: usize = 0;
const DEP: usize = 1;
const OLD: usize = 2;
const YNG: usize = 3;
const FLK: usize = 4;
const FLKR: usize = 5;
const NAMES: [&str; 6] = ["mid", "DEP", "OLD", "YNG", "FLK", "FLKR"];

impl Dt {
    fn load() -> Dt {
        let n = (T_END - T_DES) as usize;
        let mut c = vec![vec![f64::NAN; n]; 6];
        let mut files: Vec<_> = std::fs::read_dir(OUT).unwrap().filter_map(|e| e.ok()).map(|e| e.path())
            .filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with("w_")).collect();
        files.sort();
        for f in files {
            let mut buf = vec![];
            std::fs::File::open(f).unwrap().read_to_end(&mut buf).unwrap();
            for ch in buf.chunks_exact(8 * NW) {
                let r: Vec<f64> = (0..NW).map(|k| f64::from_le_bytes(ch[k * 8..k * 8 + 8].try_into().unwrap())).collect();
                let i = r[0] as i64 - T_DES;
                if r[1] != 1.0 || i < 0 || i as usize >= n { continue }
                for k in 0..6 { c[k][i as usize] = r[k + 2] }
            }
        }
        Dt { c }
    }
    fn n(&self) -> usize { self.c[0].len() }
    fn ret(&self, i: usize, k: i64) -> f64 {
        let j = i as i64 + k;
        if j < 0 || j as usize >= self.n() { return f64::NAN }
        let (a, b) = if k < 0 { (self.c[MID][j as usize], self.c[MID][i]) } else { (self.c[MID][i], self.c[MID][j as usize]) };
        (b / a - 1.0) * 1e4
    }
    /// 통제 행 [1, 직전 1·5·15·60·300초 수익, 추가 열…]
    fn x(&self, i: usize, extra: &[usize]) -> Option<Vec<f64>> {
        let mut x = vec![1.0];
        for k in [1, 5, 15, 60, 300] { x.push(self.ret(i, -k)) }
        for &e in extra { x.push(self.c[e][i]) }
        x.iter().all(|v| v.is_finite()).then_some(x)
    }
    /// 잔차 열: y(i) 를 통제로 회귀(설계 구간에서만 적합) → 전 구간 y − ŷ
    fn resid(&self, y: &dyn Fn(usize) -> f64, extra: &[usize]) -> Vec<f32> {
        let des = (T_TEST - T_DES) as usize;
        let mut o = Ols::new(6 + extra.len());
        for i in 0..des {
            if let (Some(x), v) = (self.x(i, extra), y(i)) { if v.is_finite() { o.add(&x, v) } }
        }
        o.solve();
        (0..self.n()).map(|i| match (self.x(i, extra), y(i)) { (Some(x), v) if v.is_finite() => (v - o.pred(&x)) as f32, _ => f32::NAN }).collect()
    }
}

/// 날짜별 상관(초 정렬). fx 날 a 와 fy 날 b(위약 = 다른 날) · 유효 1000초 미만 날 = NaN
fn day_corr(fx: &[f32], fy: &[f32], a: usize, b: usize) -> f64 {
    let (oa, ob) = (a * DAY as usize, b * DAY as usize);
    let v: Vec<(f64, f64)> = (0..DAY as usize).filter_map(|k| {
        let (x, y) = (fx[oa + k], fy[ob + k]);
        (x.is_finite() && y.is_finite()).then_some((x as f64, y as f64))
    }).collect();
    if v.len() < 1000 { f64::NAN } else { corr(&v) }
}

fn mean(v: &[f64]) -> f64 { let f: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect(); f.iter().sum::<f64>() / f.len() as f64 }

/// 날짜 붓스트랩 2000회 분위 (5%, 10%, 90%, 95%)
fn boot_days(v: &[f64]) -> [f64; 4] {
    let f: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut bs: Vec<f64> = (0..2000).map(|_| (0..f.len()).map(|_| f[rng.next(f.len())]).sum::<f64>() / f.len() as f64).collect();
    [qt(&mut bs, 0.05), qt(&mut bs, 0.10), qt(&mut bs, 0.90), qt(&mut bs, 0.95)]
}

pub(crate) struct Pc { pub des: f64, pub test: f64, pub b: [f64; 4], pub pos: f64, pub nd: usize, pub plc: f64, pub late: f64 }

/// 편상관 판정 묶음: 피쳐 열 f · 지평 h · 통제 추가 열 extra
fn pcorr(d: &Dt, f: usize, h: i64, extra: &[usize]) -> Pc {
    pc_stats(&d.resid(&|i| d.c[f][i], extra), &d.resid(&|i| d.ret(i, h), extra))
}

/// 잔차 열 두 개(색인 = T_DES 부터 초) → 설계·시험 날짜별 상관 평균 · 붓스트랩 · 같은 부호 날 · 원형 밀기 위약 · 늦은 창
pub(crate) fn pc_stats(fx: &[f32], fy: &[f32]) -> Pc {
    let (dd, dt, dl) = (((T_TEST - T_DES) / DAY) as usize, ((T_END - T_DES) / DAY) as usize, ((T_LATE - T_DES) / DAY) as usize);
    let des: Vec<f64> = (0..dd).map(|a| day_corr(fx, fy, a, a)).collect();
    let tst: Vec<f64> = (dd..dt).map(|a| day_corr(fx, fy, a, a)).collect();
    let test = mean(&tst);
    let sg = test.signum();
    let ok: Vec<f64> = tst.iter().copied().filter(|x| x.is_finite()).collect();
    let pos = ok.iter().filter(|x| x.signum() == sg).count() as f64 / ok.len() as f64;
    // 위약: 시험 날 a 의 피쳐 ↔ 날 (a+k) 의 라벨(원형 · k = 1..n−1)
    let nt = dt - dd;
    let plc: Vec<f64> = (1..nt).map(|k| mean(&(0..nt).map(|a| day_corr(fx, fy, dd + a, dd + (a + k) % nt)).collect::<Vec<_>>())).collect();
    let below = plc.iter().filter(|p| p.abs() < test.abs()).count() as f64 / plc.len() as f64;
    let late = mean(&(dl..dt).map(|a| day_corr(fx, fy, a, a)).collect::<Vec<_>>());
    Pc { des: mean(&des), test, b: boot_days(&tst), pos, nd: ok.len(), plc: below, late }
}

pub(crate) fn pc_line(name: &str, h: i64, p: &Pc) -> String {
    format!("| {name} | {h}초 | {:+.4} | **{:+.4}** | [{:+.4}, {:+.4}] · 하한10% {:+.4} | {:.0}% ({}일) | {:.0}분위 | {:+.4} |",
            p.des, p.test, p.b[0], p.b[3], p.b[1], p.pos * 100.0, p.nd, p.plc * 100.0, p.late)
}

/// 상·하위 10% (시험, 원 피쳐 값) 의 r300 평균 차 bp -- 경제적 크기(보조)
fn decile_gap(d: &Dt, f: usize) -> (f64, usize) {
    let (a, b) = ((T_TEST - T_DES) as usize, d.n());
    let v: Vec<(f64, f64)> = (a..b).step_by(5).filter_map(|i| { let (x, y) = (d.c[f][i], d.ret(i, 300)); (x.is_finite() && y.is_finite()).then_some((x, y)) }).collect();
    let mut xs: Vec<f64> = v.iter().map(|p| p.0).collect();
    let (lo, hi) = (qt(&mut xs, 0.10), qt(&mut xs, 0.90));
    if lo >= hi { return (f64::NAN, 0) }
    let m = |s: &dyn Fn(f64) -> bool| { let q: Vec<f64> = v.iter().filter(|p| s(p.0)).map(|p| p.1).collect(); (q.iter().sum::<f64>() / q.len() as f64, q.len()) };
    let ((t, n1), (bm, _)) = (m(&|x| x >= hi), m(&|x| x <= lo));
    (t - bm, n1)
}

fn read_csv(prefix: &str) -> Vec<Vec<f64>> {
    let mut files: Vec<_> = std::fs::read_dir(OUT).unwrap().filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with(prefix)).collect();
    files.sort();
    files.iter().flat_map(|f| std::fs::read_to_string(f).unwrap().lines().filter(|l| !l.is_empty()).map(|l| l.split(',').map(|x| x.parse().unwrap()).collect()).collect::<Vec<Vec<f64>>>()).collect()
}

/// H3: 다가옴 사건 → 300초 안 1bp 넘게 넘어가지 않으면 «버팀». 반환 날짜별 [층 k][버팀 늙음, 수 늙음, 버팀 젊음, 수 젊음] · 층 = strat(사건 줄, 초 색인)(None = 제외)
fn h3_days(d: &Dt, t: &[Vec<f64>], nk: usize, strat: &dyn Fn(&[f64], usize) -> Option<usize>) -> Vec<Vec<[f64; 4]>> {
    let nd = ((T_END - T_DES) / DAY) as usize;
    let mut out = vec![vec![[0.0; 4]; nk]; nd];
    for r in t {
        let (s, side, bin, age) = (r[0] as i64, r[1] as usize, r[2] as i64, r[3] as i64);
        let g = if age >= OLD_S { 0 } else if age < YNG_S { 2 } else { continue };
        let i = (s - T_DES) as usize;
        if i + 300 >= d.n() { continue }
        let p = px(bin);
        let w = &d.c[MID][i + 1..=i + 300];
        if w.iter().filter(|m| m.is_finite()).count() < 270 { continue }
        let broke = w.iter().any(|&m| if side == 0 { m < p * (1.0 - 1e-4) } else { m > p * (1.0 + 1e-4) });
        let Some(k) = strat(r, i) else { continue };
        let o = &mut out[i / DAY as usize][k];
        o[g] += (!broke) as u8 as f64;
        o[g + 1] += 1.0;
    }
    out
}
/// 층 가중 버팀률 차(늙음 − 젊음) · 가중 = 층 사건 수(두 쪽 다 있는 층만)
fn h3_stat(days: &[Vec<[f64; 4]>]) -> f64 {
    let mut s = vec![[0.0; 4]; days[0].len()];
    for dd in days { for k in 0..s.len() { for j in 0..4 { s[k][j] += dd[k][j] } } }
    let (mut num, mut den) = (0.0, 0.0);
    for v in s {
        if v[1] > 0.0 && v[3] > 0.0 { let w = v[1] + v[3]; num += w * (v[0] / v[1] - v[2] / v[3]); den += w; }
    }
    num / den
}

fn ana() {
    let d = Dt::load();
    let mut md = String::from("# ETH 호가벽 나이·깜빡이 — 결과(자동 생성 · walls ana)\n\n사전등록 docs/prereg/eth_wall_age_flicker_20261206.md · 설계 10-01~10-31 · 시험 11-01~12-05 · 늦은 창 11-29~12-05\n\n");
    let cov = |a: i64, b: i64| (a - T_DES..b - T_DES).filter(|&i| d.c[MID][i as usize].is_finite()).count() as f64 / (b - a) as f64;
    let _ = writeln!(md, "유효 초: 설계 {:.1}% · 시험 {:.1}%\n", cov(T_DES, T_TEST) * 100.0, cov(T_TEST, T_END) * 100.0);
    md += "## 편상관(날짜별 평균) — 통제 = 직전 1·5·15·60·300초 수익 + 추가\n\n| 지표 | 지평 | 설계 | 시험 | 시험 90%·하한 | 같은 부호 날 | 위약(|값|) | 11-29~ |\n|---|---|---|---|---|---|---|---|\n";
    let runs: [(&str, usize, &[usize]); 5] = [("양성 대조 DEP(가격만)", DEP, &[]), ("H1 OLD(+YNG·DEP)", OLD, &[YNG, DEP]), ("H2 FLK(+DEP·OLD)", FLK, &[DEP, OLD]),
                                             ("보조 FLKR(+DEP·OLD)", FLKR, &[DEP, OLD]), ("보조 YNG(+DEP)", YNG, &[DEP])];
    let mut main = HashMap::new();
    for (name, f, ex) in runs {
        for h in [60, 300, 900] {
            let p = pcorr(&d, f, h, ex);
            md += &pc_line(name, h, &p);
            md.push('\n');
            if h == 300 { main.insert(f, p); }
            eprintln!("{name} {h} 끝");
        }
    }
    // 판정
    let pc = &main[&DEP];
    let ctrl = pc.b[1] > 0.0;
    let o = &main[&OLD];
    let h1 = o.b[1] > 0.0 && o.des > 0.0 && o.test > 0.0 && o.pos >= 0.55 && o.plc >= 0.90;
    let h1c = !h1 && o.test > 0.0 && o.des > 0.0 && o.pos >= 0.55;
    let f = &main[&FLK];
    let h2 = (f.b[0] > 0.0 || f.b[3] < 0.0) && f.des.signum() == f.test.signum() && f.pos >= 0.55 && f.plc >= 0.90;
    let h2c = !h2 && f.des.signum() == f.test.signum() && f.pos >= 0.55;
    // H3
    let t = read_csv("touch_");
    let mut des_ratio: Vec<f64> = t.iter().filter(|r| (r[0] as i64) < T_TEST).map(|r| r[4]).collect();
    let cuts = [qt(&mut des_ratio, 0.2), qt(&mut des_ratio, 0.4), qt(&mut des_ratio, 0.6), qt(&mut des_ratio, 0.8)];
    let hd = h3_days(&d, &t, 5, &|r, _| Some(cuts.iter().filter(|&&c| r[4] > c).count()));
    let dd = ((T_TEST - T_DES) / DAY) as usize;
    let (hdes, htest) = (h3_stat(&hd[..dd]), h3_stat(&hd[dd..]));
    let tdays = &hd[dd..];
    let h3lo = h3_lo(tdays);
    let cnt = |g: usize, a: usize, b: usize| hd[a..b].iter().map(|x| x.iter().map(|v| v[g + 1]).sum::<f64>()).sum::<f64>();
    let rate = |g: usize, a: usize, b: usize| hd[a..b].iter().map(|x| x.iter().map(|v| v[g]).sum::<f64>()).sum::<f64>() / cnt(g, a, b);
    let nt = hd.len();
    let h3 = h3lo > 0.0 && hdes > 0.0;
    let h3c = !h3 && htest > 0.0 && hdes > 0.0;
    let _ = writeln!(md, "\n## H3 다가옴 → 300초 버팀(크기 5분위 층 가중 차 = 늙음 − 젊음)\n\n| 구간 | 늙음(≥30분) 버팀 | 젊음(<5분) 버팀 | 층 가중 차 |\n|---|---|---|---|\n| 설계 | {:.1}% ({:.0}/{:.0}) | {:.1}% ({:.0}/{:.0}) | {:+.2}pp |\n| 시험 | {:.1}% ({:.0}/{:.0}) | {:.1}% ({:.0}/{:.0}) | **{:+.2}pp** · 단측 90% 하한 {:+.2}pp |",
        rate(0, 0, dd) * 100.0, rate(0, 0, dd) * cnt(0, 0, dd), cnt(0, 0, dd), rate(2, 0, dd) * 100.0, rate(2, 0, dd) * cnt(2, 0, dd), cnt(2, 0, dd), hdes * 100.0,
        rate(0, dd, nt) * 100.0, rate(0, dd, nt) * cnt(0, dd, nt), cnt(0, dd, nt), rate(2, dd, nt) * 100.0, rate(2, dd, nt) * cnt(2, dd, nt), cnt(2, dd, nt), htest * 100.0, h3lo * 100.0);
    let v = |b: bool, c: bool| if !ctrl { "판정 불가(양성 대조 실패)" } else if b { "통과" } else if c { "통과 후보" } else { "불통과" };
    let _ = writeln!(md, "\n## 판정\n\n- 양성 대조 DEP → 300초: {} (시험 {:+.4} · 하한 {:+.4})\n- **H1 오래 버틴 벽 → 그쪽으로**: {}\n- **H2 깜빡이 → 방향(부호 미정)**: {} (시험 부호 {})\n- **H3 오래 버틴 벽이 더 잘 버팀**: {}",
        if ctrl { "통과" } else { "실패" }, pc.test, pc.b[1], v(h1, h1c), v(h2, h2c), if f.test > 0.0 { "+ = 매수 쪽 깜빡임 뒤 상승" } else { "− = 매수 쪽 깜빡임 뒤 하락" }, v(h3, h3c));
    // 보조: 경제적 크기 · 벽 통계
    md += "\n## 보조\n\n";
    for c in [OLD, FLK, FLKR, DEP] {
        let (g, n) = decile_gap(&d, c);
        let _ = writeln!(md, "- {} 상위 10% − 하위 10% 의 300초 수익 차: {g:+.2}bp (상위 표본 {n}행 · 5초 간격) · 메이커 왕복 1.41bp", NAMES[c]);
    }
    let e = read_csv("ends_");
    let n = e.len() as f64;
    let pulled = e.iter().filter(|r| r[3] == 1.0).count() as f64;
    let short = e.iter().filter(|r| r[3] == 1.0 && r[2] < FLK_LIFE as f64).count() as f64;
    let crossed = e.iter().filter(|r| r[4] == 1.0).count() as f64;
    let mut life: Vec<f64> = e.iter().map(|r| r[2]).collect();
    let days = (T_END - T_DES) as f64 / DAY as f64;
    let _ = writeln!(md, "- 벽 끝 {n:.0}건(하루 {:.0}) · 뺌 {:.1}% · 넘어감 {:.1}% · 60초 안 뺌(깜빡이) {:.1}% · 수명 중앙 {:.0}초 · 90분위 {:.0}초 · 30분 넘게 산 벽 {:.1}%",
        n / days, pulled / n * 100.0, crossed / n * 100.0, short / n * 100.0, qt(&mut life, 0.5), qt(&mut life, 0.9), e.iter().filter(|r| r[2] >= OLD_S as f64).count() as f64 / n * 100.0);
    let _ = writeln!(md, "- 다가옴 사건 {}건 · 크기 층 경계(문턱 배수) {:.2}/{:.2}/{:.2}/{:.2}", t.len(), cuts[0], cuts[1], cuts[2], cuts[3]);
    std::fs::write(format!("{OUT}/results.md"), &md).unwrap();
    println!("{md}");
}

/// 날짜 붓스트랩 2000회 단측 90% 하한
fn h3_lo(days: &[Vec<[f64; 4]>]) -> f64 {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut bs: Vec<f64> = (0..2000).map(|_| { let s: Vec<_> = (0..days.len()).map(|_| days[rng.next(days.len())].clone()).collect(); h3_stat(&s) }).filter(|x| x.is_finite()).collect();
    qt(&mut bs, 0.10)
}

/// 직전 30분(i−1799..=i) 1초 mid 수익(bp) 표준편차 · 유효 1500초 미만 = NaN
fn vol30(d: &Dt, i: usize) -> f64 {
    if i < 1800 { return f64::NAN }
    let r: Vec<f64> = (i - 1799..=i).map(|j| (d.c[MID][j] / d.c[MID][j - 1] - 1.0) * 1e4).filter(|x| x.is_finite()).collect();
    if r.len() < 1500 { return f64::NAN }
    let m = r.iter().sum::<f64>() / r.len() as f64;
    (r.iter().map(|x| (x - m).powi(2)).sum::<f64>() / r.len() as f64).sqrt()
}

/// 부록 A: H3 를 크기 5분위 × 직전 30분 변동성 3분위(15층)로 재분석 → tmp/walls/results_h3vol.md
fn ana3() {
    let d = Dt::load();
    let t = read_csv("touch_");
    let dd = ((T_TEST - T_DES) / DAY) as usize;
    let des: Vec<&Vec<f64>> = t.iter().filter(|r| (r[0] as i64) < T_TEST).collect();
    let mut sr: Vec<f64> = des.iter().map(|r| r[4]).collect();
    let sc = [qt(&mut sr, 0.2), qt(&mut sr, 0.4), qt(&mut sr, 0.6), qt(&mut sr, 0.8)];
    let vol: HashMap<i64, f64> = t.iter().map(|r| (r[0] as i64, vol30(&d, (r[0] as i64 - T_DES) as usize))).collect();
    let mut vr: Vec<f64> = des.iter().map(|r| vol[&(r[0] as i64)]).filter(|v| v.is_finite()).collect();
    let vc = [qt(&mut vr, 1.0 / 3.0), qt(&mut vr, 2.0 / 3.0)];
    let szk = |r: &[f64]| sc.iter().filter(|&&c| r[4] > c).count();
    let vk = |r: &[f64]| { let v = vol[&(r[0] as i64)]; v.is_finite().then(|| vc.iter().filter(|&&c| v > c).count()) };
    let base = h3_days(&d, &t, 5, &|r, _| Some(szk(r)));
    let base_v = h3_days(&d, &t, 5, &|r, _| vk(r).map(|_| szk(r))); // 같은 사건(변동성 있는 것만) · 크기 층만
    let both = h3_days(&d, &t, 15, &|r, _| vk(r).map(|v| szk(r) * 3 + v));
    let mut md = String::from("# H3 변동성 통제 재분석(부록 A · 사후 재분석 · walls ana3)\n\n");
    let _ = writeln!(md, "변동성 3분위 경계(직전 30분 1초 수익 표준편차 bp, 설계): {:.3} / {:.3}\n", vc[0], vc[1]);
    md += "| 층 | 설계 차 | 시험 차 | 시험 단측 90% 하한 |\n|---|---|---|---|\n";
    for (name, h) in [("크기 5층(원 H3 재현)", &base), ("크기 5층 · 변동성 있는 사건만", &base_v), ("크기 5 × 변동성 3 = 15층", &both)] {
        let _ = writeln!(md, "| {name} | {:+.2}pp | **{:+.2}pp** | {:+.2}pp |", h3_stat(&h[..dd]) * 100.0, h3_stat(&h[dd..]) * 100.0, h3_lo(&h[dd..]) * 100.0);
    }
    // 보조: 늙은·젊은 벽 변동성 중앙값 · 변동성 3분위별 버팀률(설계+시험 따로)
    let med = |old: bool, a: i64, b: i64| { let mut v: Vec<f64> = t.iter().filter(|r| (r[0] as i64) >= a && (r[0] as i64) < b && if old { r[3] >= OLD_S as f64 } else { r[3] < YNG_S as f64 })
        .map(|r| vol[&(r[0] as i64)]).filter(|x| x.is_finite()).collect(); if v.is_empty() { f64::NAN } else { qt(&mut v, 0.5) } };
    let _ = writeln!(md, "\n변동성 중앙값(bp/초): 설계 늙음 {:.3} · 젊음 {:.3} | 시험 늙음 {:.3} · 젊음 {:.3}\n", med(true, T_DES, T_TEST), med(false, T_DES, T_TEST), med(true, T_TEST, T_END), med(false, T_TEST, T_END));
    md += "| 변동성 층 | 구간 | 늙음 버팀 | 젊음 버팀 |\n|---|---|---|---|\n";
    let byv = h3_days(&d, &t, 3, &|r, _| vk(r));
    for v in 0..3 {
        for (nm, a, b) in [("설계", 0, dd), ("시험", dd, byv.len())] {
            let s = byv[a..b].iter().fold([0.0; 4], |mut acc, x| { for j in 0..4 { acc[j] += x[v][j] } acc });
            let _ = writeln!(md, "| {} | {nm} | {:.1}% ({:.0}/{:.0}) | {:.1}% ({:.0}/{:.0}) |", ["낮음", "중간", "높음"][v], s[0] / s[1] * 100.0, s[0], s[1], s[2] / s[3] * 100.0, s[2], s[3]);
        }
    }
    std::fs::write(format!("{OUT}/results_h3vol.md"), &md).unwrap();
    println!("{md}");
}

pub fn run(a: &[String]) {
    match a.first().map(String::as_str) {
        Some("panel") => {
            std::fs::create_dir_all(OUT).unwrap();
            let dd = std::env::var("WALLS_DD").unwrap_or(crate::DD.to_string());
            let mut days = vec![a[1].clone()];
            while days.last().unwrap() < &a[2] { let nx = day_add(days.last().unwrap(), 1); days.push(nx); }
            let next = std::sync::atomic::AtomicUsize::new(0);
            let workers: usize = std::env::var("OFV_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(6);
            std::thread::scope(|sc| {
                for _ in 0..workers {
                    sc.spawn(|| loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if k >= days.len() { break }
                        run_day(&dd, &days[k]);
                    });
                }
            });
        }
        Some("ana") => ana(),
        Some("ana3") => ana3(),
        Some("selftest") => selftest(),
        _ => eprintln!("walls panel <from> <to> | ana | selftest"),
    }
}

pub fn selftest() {
    // 벽 상태기계: 문턱 10 · mid 3000.5
    let thr = [10.0, 10.0];
    let (mut w, mut el, mut tl) = (Walls::default(), vec![], vec![]);
    let nofill = HashMap::new();
    let bins = |v: &[(i64, f64, f64)]| -> Bins { v.iter().map(|&(b, q0, q1)| (b, [q0, q1])).collect() };
    let full = bins(&[(29990, 20.0, 0.0), (30020, 0.0, 20.0), (29995, 20.0, 0.0)]);
    for s in 0..10 { w.step(s, 3000.5, &full, Some(&full), &nofill, thr, &mut el, &mut tl); }
    assert_eq!(w.on.len(), 3);
    // s=10: 29990 매수벽 체결 없이 사라짐(뺌) · 30020 매도벽 테이커 매수 20 에 먹힘 · 29995 매수벽은 mid 가 2999.0 으로 넘어감
    let after = bins(&[(29995, 20.0, 0.0)]);
    let mut fills = HashMap::new();
    fills.insert(30020, [0.0, 20.0]);
    let f = w.step(10, 3000.5, &after, Some(&full), &fills, thr, &mut el, &mut tl);
    let after = Bins::new();
    assert_eq!(el.len(), 2, "{el:?}");
    assert!(el.contains(&"10,0,10,1,0".to_string()) && el.contains(&"10,1,10,0,0".to_string()), "{el:?}");
    assert_eq!(f[2], 1.0, "깜빡이: 매수 쪽 1 · 매도 0");
    let f = w.step(11, 2999.0, &after, Some(&full), &nofill, thr, &mut el, &mut tl);
    assert_eq!(el.last().unwrap(), "11,0,11,0,1", "넘어감 = 뺌 아님");
    assert_eq!(f[2], 1.0);
    let f = w.step(10 + FLK_WIN, 2999.0, &after, None, &nofill, thr, &mut el, &mut tl);
    assert_eq!(f[2], 0.0, "300초 지나면 깜빡이 창에서 빠짐");
    // 나이: 30분 넘게 버틴 매수벽 → OLD = +1 · 다가옴은 3bp 밖에 있다 들어올 때만
    let (mut w, mut tl) = (Walls::default(), vec![]);
    let b = bins(&[(29900, 30.0, 0.0), (30001, 30.0, 0.0)]);
    let mut f = [0.0; 4];
    for s in 0..=OLD_S { f = w.step(s, 3000.2, &b, Some(&b), &nofill, thr, &mut el, &mut tl); }
    assert_eq!((f[0], f[1]), (1.0, 0.0), "두 벽 다 늙음 · 젊은 벽 없음");
    assert!(tl.is_empty(), "처음부터 가격 옆(30001)은 다가옴 아님 · 29900 은 33bp 밖 {tl:?}");
    w.step(OLD_S + 1, 2990.5, &b, Some(&b), &nofill, thr, &mut el, &mut tl);
    assert_eq!(tl.len(), 1, "{tl:?}");
    assert!(tl[0].starts_with(&format!("{},0,29900,{},", OLD_S + 1, OLD_S + 1)), "{tl:?}");
    // OLS 복원
    let mut o = Ols::new(3);
    let mut r = Rng(7);
    for _ in 0..1000 { let (a, b) = (r.next(1000) as f64 / 100.0, r.next(1000) as f64 / 100.0); o.add(&[1.0, a, b], 2.0 + 3.0 * a - b); }
    o.solve();
    assert!((o.b[0] - 2.0).abs() < 1e-6 && (o.b[1] - 3.0).abs() < 1e-6 && (o.b[2] + 1.0).abs() < 1e-6, "{:?}", o.b);
    let mut dv = Dt { c: vec![vec![f64::NAN; 4000]; 6] };
    for j in 0..4000 { dv.c[MID][j] = 3000.0 * if j % 2 == 0 { 1.0 } else { 1.0001 } }
    assert!((vol30(&dv, 3000) - 1.0).abs() < 1e-3, "±1bp 번갈아 = 표준편차 1bp {}", vol30(&dv, 3000));
    for j in 1500..2000 { dv.c[MID][j] = f64::NAN }
    assert!(vol30(&dv, 2500).is_nan(), "유효 1500초 미만 = NaN");
    assert_eq!(day_sec("2026-11-01"), T_TEST);
    assert_eq!(day_sec("2026-12-06"), T_END);
    assert_eq!(day_sec("2026-11-29"), T_LATE);
    println!("walls selftest ok");
}
