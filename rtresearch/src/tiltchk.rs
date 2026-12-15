//! 호가 기울기 OBI-25 검증(12-15 사용자 «BTC 호가 기울기가 계속 위/아래로 바뀌는데 제대로 되고 있나»):
//!   tiltchk <SYM> <api json 폴더> <depthdiff 시 파일..>
//!   ① 서버 /api/tilt 이력(rtcore 실시간 북)을 수집기 depthdiff 재생 북(rtcollect replay · 공식 따로 구현)과 초마다 대조
//!   ② 재생 값으로 부호 지속(지연별) · 분당 뒤집힘 · 화면 칩 «5분 봉 표식»(2초 표본 중 봉의 마지막 |OBI|≥.1 부호)이 봉마다 바뀌는 비율
use std::collections::BTreeMap;

/// 거리 가중 OBI-25(rtcore tilt.rs 와 같은 정의: ±25bp · exp(−d/5bp) · 명목 P·Q) -- 배열 북(칸 i = 가격 i/tick)에서 따로 구현
fn obi25(b: &[f64], a: &[f64], bb: i64, ba: i64, tick: f64) -> f64 {
    let mid = (bb + ba) as f64 / 2.0 / tick;
    let mut acc = [0.0f64; 2];
    for (s, step) in [(0usize, -1i64), (1, 1)] {
        let (arr, mut i) = if s == 0 { (b, bb) } else { (a, ba) };
        while i >= 0 && (i as usize) < arr.len() {
            let p = i as f64 / tick;
            let d = (p - mid).abs() / mid * 1e4;
            if d > 25.0 { break; }
            acc[s] += p * arr[i as usize] * (-d / 5.0).exp();
            i += step;
        }
    }
    if acc[0] + acc[1] > 0.0 { (acc[0] - acc[1]) / (acc[0] + acc[1]) } else { 0.0 }
}

fn corr(v: &[(f64, f64)]) -> f64 {
    let n = v.len() as f64;
    let (mx, my) = (v.iter().map(|x| x.0).sum::<f64>() / n, v.iter().map(|x| x.1).sum::<f64>() / n);
    let (mut sxy, mut sx, mut sy) = (0.0, 0.0, 0.0);
    for (x, y) in v { sxy += (x - mx) * (y - my); sx += (x - mx).powi(2); sy += (y - my).powi(2); }
    sxy / (sx * sy).sqrt()
}

/// 5분 봉마다 «마지막 |x|≥.1 부호»(2초 표본) → 앞 봉과 다른 비율(중립 봉 건너뜀 = sg.rs flips 와 같음)
fn bar_flip_rate(s: &BTreeMap<i64, f64>, step: i64) -> (usize, usize) {
    let mut bars: BTreeMap<i64, i8> = BTreeMap::new();
    for (&t, &x) in s.iter().filter(|(t, _)| *t % step == 0) { if x.abs() >= 0.1 { bars.insert(t / 300, x.signum() as i8); } }
    let v: Vec<i8> = bars.values().copied().collect();
    (v.windows(2).filter(|w| w[0] != w[1]).count(), v.len().saturating_sub(1))
}

pub fn run(a: &[String]) {
    let (sym, dir, files) = (a[0].as_str(), &a[1], &a[2..]);
    let (tick, _, ks, idx_max) = rtcollect::ob5m::coin(sym).unwrap();
    // 재생: on_sec(t) = 초 t/1000 의 첫 diff 전 북 = 앞 초 끝 상태 → 도장 t/1000 − 1
    let mut rep: BTreeMap<i64, f64> = BTreeMap::new();
    for f in files {
        let rd: Box<dyn std::io::Read> = if f.ends_with(".gz") { Box::new(flate2::read::GzDecoder::new(std::fs::File::open(f).unwrap())) } else { Box::new(std::fs::File::open(f).unwrap()) };
        let mut lines = std::io::BufRead::split(std::io::BufReader::new(rd), b'\n').map_while(Result::ok);
        let st = rtcollect::ob5m::replay(&mut lines, tick, ks, idx_max, &mut |t, b, a, bb, ba| { rep.insert(t.div_euclid(1000) - 1, obi25(b, a, bb, ba, tick)); }, &mut |_| {});
        eprintln!("{f}: {st}");
    }
    // 서버 이력(여러 번 받은 hist 합침)
    let mut api: BTreeMap<i64, f64> = BTreeMap::new();
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let Ok(j) = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(e.path()).unwrap_or_default()) else { continue };
        for r in j["hist"].as_array().into_iter().flatten() { if let (Some(t), Some(x)) = (r[0].as_i64(), r[1].as_f64()) { api.insert(t, x); } }
    }
    println!("# {sym} · 재생 {} 초({}~{}) · 서버 이력 {} 건({}~{})", rep.len(), rep.keys().next().unwrap_or(&0), rep.keys().last().unwrap_or(&0), api.len(), api.keys().next().unwrap_or(&0), api.keys().last().unwrap_or(&0));
    println!("## ① 서버 값 vs 재생 값(같은 초 + 지연)");
    for lag in -2..=2i64 {
        let v: Vec<(f64, f64)> = api.iter().filter_map(|(t, x)| Some((*x, *rep.get(&(t + lag))?))).collect();
        let big: Vec<&(f64, f64)> = v.iter().filter(|p| p.0.abs() >= 0.1 && p.1.abs() >= 0.1).collect();
        let agree = big.iter().filter(|p| p.0.signum() == p.1.signum()).count();
        let mad = v.iter().map(|p| (p.0 - p.1).abs()).sum::<f64>() / v.len().max(1) as f64;
        println!("지연 {lag:+}초: 짝 {} · 상관 {:.3} · 평균 |차| {:.3} · 둘 다 |x|≥.1 부호 일치 {agree}/{}", v.len(), corr(&v), mad, big.len());
    }
    println!("## ② 재생 값 성질(수집기 북 · 서버와 독립)");
    let n = rep.len() as f64;
    println!("|OBI|≥.1 인 초 {:.0}% · 평균 |OBI| {:.3}", rep.values().filter(|x| x.abs() >= 0.1).count() as f64 / n * 100.0, rep.values().map(|x| x.abs()).sum::<f64>() / n);
    for lag in [1i64, 2, 5, 10, 30, 60, 120, 300] {
        let v: Vec<(f64, f64)> = rep.iter().filter_map(|(t, x)| Some((*x, *rep.get(&(t + lag))?))).collect();
        let big: Vec<&(f64, f64)> = v.iter().filter(|p| p.0.abs() >= 0.1 && p.1.abs() >= 0.1).collect();
        println!("{lag:>3}초 뒤: 자기상관 {:+.3} · 부호 같음 {:.0}% ({} 짝)", corr(&v), big.iter().filter(|p| p.0.signum() == p.1.signum()).count() as f64 / big.len().max(1) as f64 * 100.0, big.len());
    }
    // 분당 뒤집힘: |x|≥.1 상태의 부호가 바뀐 횟수(중립 건너뜀)
    let mut last = 0.0f64; let mut fl = 0usize;
    for x in rep.values().filter(|x| x.abs() >= 0.1) { if last != 0.0 && x.signum() != last { fl += 1; } last = x.signum(); }
    println!("부호 뒤집힘(|x|≥.1 끼리) {fl} 번 = 분당 {:.1} 번", fl as f64 / (n / 60.0));
    let (f2, b2) = bar_flip_rate(&rep, 2);
    println!("화면 칩 5분 봉 표식(2초 표본 · 봉 마지막 부호): 봉 {b2} 개 중 바뀜 {f2} = {:.0}%", f2 as f64 / b2.max(1) as f64 * 100.0);
    // 대조: 5분 평균 부호로 바꾼다면
    let mut m: BTreeMap<i64, (f64, usize)> = BTreeMap::new();
    for (t, x) in &rep { let e = m.entry(t / 300).or_default(); e.0 += x; e.1 += 1; }
    let v: Vec<i8> = m.values().filter(|e| e.1 >= 200).map(|e| (e.0 / e.1 as f64).signum() as i8).collect();
    println!("대조 5분 평균 부호: 봉 {} 개 중 바뀜 {} = {:.0}%", v.len().saturating_sub(1), v.windows(2).filter(|w| w[0] != w[1]).count(), v.windows(2).filter(|w| w[0] != w[1]).count() as f64 / v.len().saturating_sub(1).max(1) as f64 * 100.0);
}

#[cfg(test)]
mod t {
    /// 칸 거리 같으면 명목 비 · 25bp 밖 벽은 안 셈(rtcore tilt.rs sync_and_obi 와 같은 숫자)
    #[test]
    fn obi() {
        let tick = 100.0;
        let (mut b, mut a) = (vec![0.0; 200_000], vec![0.0; 200_000]);
        b[170_000] = 3.0; a[170_001] = 1.0; a[170_600] = 500.0; // 1700.00 매수 3 · 1700.01 매도 1 · 1706(35bp) 매도 500
        let x = super::obi25(&b, &a, 170_000, 170_001, tick);
        assert!((x - 0.5).abs() < 1e-4, "{x}");
    }
}
