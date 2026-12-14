//! 구간 분석(12-05 사용자 «드래그 박스 안 시간 봉들만 체결/델타/CVD/OI 분석» · 시안 2a): 카드 머리 단추 또는 A 로 켜고, 플롯을 끌어 시간 구간을 고른다.
//! 상자 안 왼쪽에서 자라는 매수/매도 프로파일(화면 행) · POC·HVN·LVN 이름표 · 상자 위 요약 표 · 아래 레인은 고른 구간 밖을 어둡게.
//! 지우기 = Esc · 표의 × · 단추로 끄기. 원본 app.js 에 없는 기능(rtui 데스크톱 전용).
//! 12-15 사용자 «구간분석도 이런 식으로»: 카드에 «매수 vs 매도 힘» 다섯 줄(force::rows_of -- 화면 봉으로 공격·격전·연료 · 호가 ±1%·방어는 서버가 든 기간만).
use crate::fp::{Anchor, Clip, Col, Prim, Scene};
use std::cell::Cell;

thread_local! { static ON: Cell<bool> = const { Cell::new(false) }; }
/// 단추·A 키가 켜고 끈다(page.rs 머리 단추와 lib.rs 입력이 같은 값을 본다)
pub fn on() -> bool { ON.with(|c| c.get()) }
pub fn set(v: bool) { ON.with(|c| c.set(v)); }

pub struct Sel { pub asset: String, pub t0: i64, pub t1: i64 }
struct Last { ml: f64, slot: f64, x0b: f64, times: Vec<i64> }

#[derive(Default)]
pub struct St { pub s: Option<Sel>, drag: Option<i64>, last: Option<Last>, x_hit: Option<[f64; 4]> }

pub struct Stats { pub n: usize, pub vol: f64, pub usd: f64, pub buy: f64, pub d_oi: Option<f64>, pub oi0: Option<f64>, pub hi: f64, pub lo: f64, pub op: f64, pub cl: f64, pub vbar: f64, pub half: Option<f64>,
    pub poc: i64, pub va: (i64, i64), pub hvn: Vec<i64>, pub lvn: Option<i64>, pub rows: Vec<(i64, [f64; 2])> }

/// 행(오름차순 키 → [매수, 매도]) → POC · 가치 영역 70%(POC 에서 큰 쪽으로 넓힘) · HVN 2(POC 빼고 이웃보다 큰 칸) · LVN(가치 영역 안 가장 얇은 칸)
pub fn profile(rows: &[(i64, [f64; 2])]) -> Option<(i64, (i64, i64), Vec<i64>, Option<i64>)> {
    if rows.is_empty() { return None; }
    let tv = |i: usize| rows[i].1[0] + rows[i].1[1];
    let pi = (0..rows.len()).fold(0, |a, i| if tv(i) > tv(a) { i } else { a });
    let all: f64 = (0..rows.len()).map(tv).sum();
    let (mut lo, mut hi, mut acc) = (pi, pi, tv(pi));
    while acc < all * 0.7 && (lo > 0 || hi + 1 < rows.len()) {
        let up = if hi + 1 < rows.len() { tv(hi + 1) } else { -1.0 };
        let dn = if lo > 0 { tv(lo - 1) } else { -1.0 };
        if up >= dn { hi += 1; acc += up; } else { lo -= 1; acc += dn; }
    }
    let mut peaks: Vec<usize> = (1..rows.len().saturating_sub(1)).filter(|&i| i != pi && tv(i) >= tv(i - 1) && tv(i) >= tv(i + 1)).collect();
    peaks.sort_by(|a, b| tv(*b).total_cmp(&tv(*a)));
    let lvn = (lo + 1..hi).min_by(|a, b| tv(*a).total_cmp(&tv(*b)));
    Some((rows[pi].0, (rows[lo].0, rows[hi].0), peaks.into_iter().take(2).map(|i| rows[i].0).collect(), lvn.map(|i| rows[i].0)))
}

/// 구간 읽기(12-10 사용자 «체결/가격·OI·거래량 해석이 모호 -- 어느 포지션이 우세이고 추세가 어떤지»): 이 구간에서 «일어난 일»을 시장 관행대로 이름 붙인다 -- 다음 방향 예측 아님.
/// (12-08 «판단 제거»를 사용자가 12-10 뒤집음 · 저장소 검정: 구간 고정점 레벨·사분면의 미래 예측력은 확인 못 함 -- 화면 각주로 남긴다)
/// mv = 시작→끝 %, rg = 고저폭 % · buy = 시장가 매수 몫(0~1) · oi = (ΔOI 부호 ±0.1% 안 = 0, %) · vr = 봉당 체결 ÷ 보이는 봉 평균 · half = 후반 ÷ 전반 체결(봉 2개 미만 = None)
/// 반환 = (머리 한 줄, 색) + [추세 · 체결 · 포지션 · 거래량]
pub fn judge(mv: f64, rg: f64, buy: f64, oi: Option<(i8, f64)>, vr: f64, half: Option<f64>) -> ((String, Col), [(&'static str, String, Col); 4]) {
    let p = |x: f64| format!("{}{}%", if x >= 0.0 { "+" } else { "−" }, crate::data::to_fixed(x.abs(), 2));
    let dir: i8 = if mv.abs() < 0.25 * rg { 0 } else if mv > 0.0 { 1 } else { -1 };
    let dc = |d: i8| match d { 1 => Col::Good, -1 => Col::Bad, _ => Col::Muted };
    let side: i8 = if buy >= 0.55 { 1 } else if buy <= 0.45 { -1 } else { 0 };
    let bs = (buy * 100.0).round();
    let trend = format!("{} · 시작→끝 {} · 고저폭 {}", ["하락", "횡보", "상승"][(dir + 1) as usize], p(mv), crate::data::to_fixed(rg, 2) + "%");
    let (flow, fc): (String, i8) = match (dir, side) {
        (1, 1) => (format!("시장가 매수 {bs}% 우세 → 사는 쪽이 끌어올림"), 1),
        (1, -1) => (format!("시장가 매도 {}% 우세인데 올라감 → 지정가 매수가 받아냄", 100.0 - bs), 1),
        (-1, -1) => (format!("시장가 매도 {}% 우세 → 파는 쪽이 끌어내림", 100.0 - bs), -1),
        (-1, 1) => (format!("시장가 매수 {bs}% 우세인데 내려감 → 지정가 매도가 받아냄"), -1),
        (0, 1) => (format!("시장가 매수 {bs}% 우세인데 제자리 → 지정가 매도가 막음"), -1),
        (0, -1) => (format!("시장가 매도 {}% 우세인데 제자리 → 지정가 매수가 막음", 100.0 - bs), 1),
        (d, _) => (format!("매수 {bs}% · 매도 {} 팽팽{}", 100.0 - bs, match d { 1 => " → 매도 호가가 비켜 올라감", -1 => " → 매수 호가가 비켜 내려감", _ => " · 제자리" }), d),
    };
    // 가격 × OI(시장 관행 사분면 · 학술 검정 없음) -- 제자리면 체결 우세 쪽으로
    let (pos, who, pc): (String, &str, i8) = match oi {
        None => ("OI 모름".into(), "", 0),
        Some((0, x)) => (format!("OI {} 거의 그대로 → 새 포지션 없이 기존끼리 주고받음", p(x)), "", 0),
        Some((o, x)) => {
            let (w, c): (&str, i8) = match (dir, o > 0) {
                (1, true) => ("신규 롱 우세", 1), (-1, true) => ("신규 숏 우세", -1),
                (1, false) => ("숏 청산(되사기) 우세", 1), (-1, false) => ("롱 청산(손절·정리) 우세", -1),
                (_, true) => match side { 1 => ("신규 롱 쌓임 · 값은 못 올림", 1), -1 => ("신규 숏 쌓임 · 값은 못 내림", -1), _ => ("롱·숏 함께 새로 쌓임", 0) },
                _ => ("양쪽 포지션 정리 · 관망", 0),
            };
            (format!("OI {} {} + 가격 {} → {w}", p(x), if o > 0 { "증가" } else { "감소" }, ["↓", "제자리", "↑"][(dir + 1) as usize]), w, c)
        }
    };
    let (hv, hs, hc) = match half {
        Some(h) if h >= 1.3 => (format!(" · 후반 {}배로 늘어남", crate::data::to_fixed(h, 1)), "힘 붙는 중", dir),
        Some(h) if h <= 0.77 => (format!(" · 후반 {}배로 줄어듦", crate::data::to_fixed(h, 1)), "힘 빠지는 중", 0),
        Some(_) => (" · 전·후반 고름".into(), "힘 유지", dir),
        None => (String::new(), "", dir),
    };
    let vol = format!("봉당 체결 평소의 {}배{hv}{}", crate::data::to_fixed(vr, 1), if hs.is_empty() { String::new() } else { format!(" → {hs}") });
    let lead = if !who.is_empty() { who.to_string() } else { match fc { 1 => "매수 우세".into(), -1 => "매도 우세".into(), _ => "매수·매도 팽팽".into() } };
    let mut head = format!("{} · {lead}", ["하락 추세", "횡보", "상승 추세"][(dir + 1) as usize]);
    if !hs.is_empty() && dir != 0 { head += &format!(" · {hs}"); }
    ((head, dc(dir)), [("추세", trend, dc(dir)), ("체결", flow, dc(fc)), ("포지션", pos, dc(pc)), ("거래량", vol, dc(hc))])
}

impl St {
    fn idx(&self, x: f64) -> Option<i64> {
        let l = self.last.as_ref().filter(|l| !l.times.is_empty())?;
        let i = ((x - l.ml) / l.slot - 0.5 - l.x0b).round().clamp(0.0, (l.times.len() - 1) as f64) as usize;
        Some(l.times[i])
    }
    /// 누르기(svg 좌표): × 위면 지우고 true · 켜져 있고 플롯 안이면 고르기 시작하고 true(차트 이동 안 함)
    pub fn press(&mut self, x: f64, y: f64, in_plot: bool, asset: &str) -> bool {
        if self.x_hit.is_some_and(|r| x >= r[0] && x < r[0] + r[2] && y >= r[1] && y < r[1] + r[3]) { self.s = None; return true; }
        if !on() || !in_plot { return false; }
        let Some(t) = self.idx(x) else { return false };
        self.drag = Some(t);
        self.s = Some(Sel { asset: asset.into(), t0: t, t1: t });
        true
    }
    pub fn moved(&mut self, x: f64, down: bool) -> bool {
        let Some(t0) = self.drag else { return false };
        if !down { self.drag = None; return true; }
        if let (Some(t), Some(s)) = (self.idx(x), self.s.as_mut()) { s.t0 = t0.min(t); s.t1 = t0.max(t); }
        true
    }
    pub fn release(&mut self) -> bool { self.drag.take().is_some() }
    pub fn clear(&mut self) { self.s = None; self.drag = None; }

    /// 고른 구간 중 보이는 봉의 값 -- ponytail: 화면 밖으로 나간 봉은 빼고 센다(장면이 보이는 봉만 든다 · 표의 «봉 n개»가 실제 센 수)
    pub fn stats(&self, sc: &Scene) -> Option<(usize, usize, Stats)> {
        let s = self.s.as_ref()?;
        let ix: Vec<usize> = (0..sc.candles.len()).filter(|&i| sc.candles[i].time >= s.t0 && sc.candles[i].time <= s.t1).collect();
        let (&i0, &i1) = (ix.first()?, ix.last()?);
        let g = &sc.g;
        let mut m: std::collections::BTreeMap<i64, [f64; 2]> = Default::default();
        let (mut vol, mut usd, mut buy) = (0.0, 0.0, 0.0);
        for &i in &ix {
            for (&k, c) in &sc.bar_rows[i] {
                let e = m.entry(k).or_insert([0.0, 0.0]); e[0] += c[0]; e[1] += c[1];
                vol += c[0] + c[1]; buy += c[0]; usd += (c[0] + c[1]) * (g.row_lo(k) + g.row_size / 2.0);
            }
        }
        // 봉당 체결 평균(보이는 봉 전부) · 후반 ÷ 전반 체결(홀수면 가운데 봉 뺌)
        let bv = |i: usize| sc.bar_rows[i].values().map(|c| c[0] + c[1]).sum::<f64>();
        let vbar = (0..sc.candles.len()).map(bv).sum::<f64>() / sc.candles.len() as f64;
        let h = ix.len() / 2;
        let (v1, v2) = (ix[..h].iter().map(|&i| bv(i)).sum::<f64>(), ix[ix.len() - h..].iter().map(|&i| bv(i)).sum::<f64>());
        let half = (h > 0 && v1 > 0.0).then(|| v2 / v1);
        let rows: Vec<(i64, [f64; 2])> = m.into_iter().collect();
        let (poc, va, hvn, lvn) = profile(&rows)?;
        let lane = |i: usize| sc.lane.get(i).and_then(|r| r.as_ref());
        let d_oi = ix.iter().map(|&i| lane(i).and_then(|r| r.oi)).sum::<Option<f64>>();
        let oi0 = (if i0 > 0 { lane(i0 - 1) } else { None }).or(lane(i0)).and_then(|r| r.lvl);
        let (hi, lo) = ix.iter().fold((f64::MIN, f64::MAX), |a, &i| (a.0.max(sc.candles[i].high), a.1.min(sc.candles[i].low)));
        Some((i0, i1, Stats { n: ix.len(), vol, usd, buy, d_oi, oi0, hi, lo, op: sc.candles[i0].open, cl: sc.candles[i1].close, vbar, half, poc, va, hvn, lvn, rows }))
    }

    /// 그림 -- 장면 위(측정 박스처럼 맨 위 선 층) · mono = 10px 700 고정폭 글자 폭
    pub fn prims(&mut self, sc: &Scene, asset: &str, tz_off_min: i64, mono: &dyn Fn(&str) -> f64, prop: &dyn Fn(&str, f64, u16) -> f64) -> Vec<Prim> {
        let g = &sc.g;
        self.last = Some(Last { ml: g.ml, slot: g.slot, x0b: g.x0b, times: sc.candles.iter().map(|c| c.time).collect() });
        self.x_hit = None;
        if !on() || self.s.as_ref().is_some_and(|s| s.asset != asset) { self.s = None; }
        let Some((i0, i1, st)) = self.stats(sc) else { return vec![] };
        let (bx0, bx1) = (g.x_at(i0) - (g.slot - g.bw) / 2.0, g.x_at(i1) + g.bw + (g.slot - g.bw) / 2.0);
        let (top, pb) = (g.mt, g.pb_price());
        let (by0, by1) = ((g.y_at(st.hi) - 24.0).max(top), (g.y_at(st.lo) + 34.0).min(pb));
        let amber = Col::Amber;
        let mut v = vec![
            Prim::Rect { x: bx0, y: by0, w: bx1 - bx0, h: by1 - by0, c: Col::ChartBg, a: 0.55, rx: 0.0, clip: Clip::No },
            Prim::Rect { x: bx0, y: by0, w: bx1 - bx0, h: by1 - by0, c: Col::Accent, a: 0.04, rx: 0.0, clip: Clip::No },
            Prim::Dashed { pts: vec![[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1], [bx0, by0]], c: amber, a: 0.75, lw: 1.2, on: 5.0, off: 3.0, clip: Clip::No },
        ];
        // 프로파일(상자 왼쪽에서 · 상자 폭의 62%)
        let vmax = st.rows.iter().map(|r| r.1[0] + r.1[1]).fold(1e-9, f64::max);
        let pw = (bx1 - bx0) * 0.62;
        let h = (g.row_px - 1.0).max(1.0);
        for (k, c) in &st.rows {
            let y = g.y_at(g.row_lo(k + 1)) + 0.5;
            if y + h < by0 || y > by1 { continue; }
            let (wb, ws) = (c[0] / vmax * pw, c[1] / vmax * pw);
            v.push(Prim::Rect { x: bx0 + 1.0, y, w: wb, h, c: Col::Good, a: 0.88, rx: 0.0, clip: Clip::No });
            v.push(Prim::Rect { x: bx0 + 1.0 + wb, y, w: ws, h, c: Col::Bad, a: 0.88, rx: 0.0, clip: Clip::No });
        }
        let mid = |k: i64| g.row_lo(k) + g.row_size / 2.0;
        let dp = sc.dp;
        let mut tag = |k: i64, s: String, c: Col| {
            let y = g.y_at(mid(k));
            if y < by0 || y > by1 { return; }
            v.push(Prim::Dashed { pts: vec![[bx0, y], [bx1, y]], c, a: 0.55, lw: 1.0, on: 2.0, off: 3.0, clip: Clip::No });
            let tw = mono(&s) + 12.0;
            v.push(Prim::Rect { x: bx1 - tw - 4.0, y: y - 8.0, w: tw, h: 16.0, c: Col::ChartBg, a: 0.92, rx: 4.0, clip: Clip::No });
            v.push(Prim::StrokeRect { x: bx1 - tw - 4.0, y: y - 8.0, w: tw, h: 16.0, c, a: 1.0, lw: 1.0, clip: Clip::No });
            v.push(Prim::Mono { x: bx1 - 10.0, y: y + 3.5, s, size: 10.0, wt: 700, c, a: 1.0, anchor: Anchor::End, halo: false, clip: Clip::No });
        };
        tag(st.poc, format!("POC {}", crate::data::to_fixed(mid(st.poc), dp)), Col::Rgb(230, 211, 110));
        for &k in &st.hvn { tag(k, format!("HVN {}", crate::data::to_fixed(mid(k), dp)), Col::Rgb(184, 166, 255)); }
        if let Some(k) = st.lvn { tag(k, format!("LVN {}", crate::data::to_fixed(mid(k), dp)), Col::Muted); }
        // 아래 레인: 고른 구간 밖을 어둡게 + 구간 테
        if g.lin() {
            let (ly0, ly1) = (g.quad_y - 8.0, g.plot_bottom);
            v.push(Prim::Rect { x: g.ml, y: ly0, w: (bx0 - g.ml).max(0.0), h: ly1 - ly0, c: Col::ChartBg, a: 0.55, rx: 0.0, clip: Clip::No });
            v.push(Prim::Rect { x: bx1, y: ly0, w: (g.ml + g.cw - bx1).max(0.0), h: ly1 - ly0, c: Col::ChartBg, a: 0.55, rx: 0.0, clip: Clip::No });
            v.push(Prim::Dashed { pts: vec![[bx0, ly0], [bx1, ly0], [bx1, ly1], [bx0, ly1], [bx0, ly0]], c: amber, a: 0.5, lw: 1.0, on: 4.0, off: 3.0, clip: Clip::No });
        }
        // 요약 표(상자 위 · 자리 없으면 아래)
        let tz = tz_off_min * 60;
        let hm = |t: i64| { let t = t - tz; format!("{:02}:{:02}", t.rem_euclid(86_400) / 3600, t.rem_euclid(3600) / 60) };
        let bar_s = if sc.candles.len() > 1 { sc.candles[1].time - sc.candles[0].time } else { 300 };
        let sg = |x: f64| if x >= 0.0 { "+" } else { "−" };
        let q = |x: f64| crate::data::fmt_qty(x.abs());
        let d = 2.0 * st.buy - st.vol;
        let oi = match (st.d_oi, st.oi0) {
            (Some(x), Some(o)) if o > 0.0 => format!("{}{} ({}{}%)", sg(x), q(x), sg(x), crate::data::to_fixed((x / o * 100.0).abs(), 2)),
            (Some(x), _) => format!("{}{}", sg(x), q(x)),
            _ => "모름".into(),
        };
        let unit = sc.unit.to_uppercase();
        let cells = [
            ("봉", format!("{}개 · {}~{}", st.n, hm(sc.candles[i0].time), hm(sc.candles[i1].time + bar_s)), Col::Text),
            ("체결", format!("{} {unit} · ${}M", q(st.vol), crate::data::to_fixed(st.usd / 1e6, 1)), Col::Text),
            ("델타", format!("{}{} (매수 {}%)", sg(d), q(d), (st.buy / st.vol.max(1e-9) * 100.0).round()), if d >= 0.0 { Col::Good } else { Col::Bad }),
            ("CVD 변화", format!("{}{}", sg(d), q(d)), if d >= 0.0 { Col::Good } else { Col::Bad }),
            ("OI 변화", oi, match st.d_oi { Some(x) if x < 0.0 => Col::Bad, Some(_) => Col::Good, None => Col::Muted }),
            ("고저", format!("{} / {}", crate::data::to_fixed(st.hi, dp), crate::data::to_fixed(st.lo, dp)), Col::Text),
            ("POC", crate::data::to_fixed(mid(st.poc), dp), Col::Text),
            ("가치 영역", format!("{}~{}", crate::data::to_fixed(g.row_lo(st.va.0), dp), crate::data::to_fixed(g.row_lo(st.va.1) + g.row_size, dp)), Col::Text),
        ];
        let oi_s = match (st.d_oi, st.oi0) {
            (Some(x), Some(o)) if o > 0.0 => { let q = x / o * 100.0; Some((if q.abs() < 0.1 { 0 } else if q > 0.0 { 1 } else { -1 }, q)) }
            _ => None, // 수준 모르면 %도 «거의 그대로»도 못 정한다
        };
        let pc = 100.0 / st.op.max(1e-9);
        let ((head, hcol), lines) = judge((st.cl - st.op) * pc, (st.hi - st.lo) * pc, st.buy / st.vol.max(1e-9), oi_s, st.vol / st.n as f64 / st.vbar.max(1e-9), st.half);
        // «매수 vs 매도 힘»(force.rs 와 같은 다섯 줄) -- 봉 = 화면 봉(λ 는 보이는 봉 전부로)
        let m1: Vec<crate::force::M1> = (0..sc.candles.len()).map(|i| {
            let (b, s) = sc.bar_rows[i].values().fold((0.0, 0.0), |a, c| (a.0 + c[0], a.1 + c[1]));
            (sc.candles[i].time, sc.candles[i].open, sc.candles[i].close, b, s)
        }).collect();
        let lv: Vec<Option<f64>> = (0..sc.candles.len()).map(|i| sc.lane.get(i).and_then(|r| r.as_ref()).and_then(|r| r.lvl)).collect();
        let n = st.n.max(1);
        let ch: Vec<f64> = (n..lv.len()).filter_map(|i| Some(lv[i]? - lv[i - n]?)).collect();
        let oi_in = match (st.d_oi, lv.get(i1).copied().flatten()) {
            (Some(d), Some(last)) if ch.len() >= 3 => { let m = ch.iter().sum::<f64>() / ch.len() as f64; Some((d, last, (ch.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (ch.len() - 1) as f64).sqrt())) }
            _ => None,
        };
        let (bd, def) = crate::force::range_extra(sc.candles[i0].time, sc.candles[i1].time + bar_s);
        let fw = crate::force::rows_of(crate::force::In { all: &m1, win: &m1[i0..=i1], bd, oi: oi_in, def });
        let note = "이 구간에서 일어난 일 요약 · 다음 방향 예측 아님";
        let txt = |v: &mut Vec<Prim>, x: f64, y: f64, s: String, size: f64, wt: u16, c: Col, anchor: Anchor| v.push(Prim::Text { x, y, s, size, wt, c, a: 1.0, anchor, halo: false, clip: Clip::No });
        let frame = |v: &mut Vec<Prim>, x: f64, y: f64, w: f64, h: f64| {
            v.push(Prim::Rect { x, y, w, h, c: Col::ChartBg, a: 0.97, rx: 9.0, clip: Clip::No });
            v.push(Prim::StrokeRect { x, y, w, h, c: amber, a: 0.45, lw: 1.0, clip: Clip::No });
        };
        let span = format!("{}~{} · 봉 {}개", hm(sc.candles[i0].time), hm(sc.candles[i1].time + bar_s), st.n);
        // 12-10 사용자 시안 B: 오른쪽 호가 띠 위 세로 카드(풋프린트를 안 가림) · 글은 폭에 맞춰 줄바꿈
        // 띠가 없거나 좁으면(휴대폰 등) 플롯 위 고른 상자 반대편에 폭 320 이하로
        let (x, w) = if g.x_rr - (g.ml + g.cw) >= 150.0 { (g.ml + g.cw + 3.0, g.x_rr - (g.ml + g.cw) - 3.0) } else {
            let w = (g.cw - 8.0).min(320.0);
            (if (bx0 + bx1) / 2.0 > g.ml + g.cw / 2.0 { g.ml + 4.0 } else { g.ml + g.cw - w - 4.0 }, w)
        };
        {
            let wrap = |s: &str, size: f64, wt: u16| -> Vec<String> {
                let mut out: Vec<String> = vec![];
                for word in s.split(' ') {
                    match out.last_mut() { Some(l) if prop(&format!("{l} {word}"), size, wt) <= w - 22.0 => { l.push(' '); l.push_str(word); } _ => out.push(word.to_string()) }
                }
                out
            };
            let mut body: Vec<(String, f64, u16, Col, f64)> = vec![]; // 글 · 크기 · 굵기 · 색 · 위 여백
            let head_nb = head.split(" · ").map(|q| q.replace(' ', "\u{a0}")).collect::<Vec<_>>().join(" · "); // 머리는 « · » 마디에서만 끊는다
            for (i, l) in wrap(&head_nb, 13.0, 800).into_iter().enumerate() { body.push((l, 13.0, 800, hcol, if i == 0 { 8.0 } else { 0.0 })); }
            for (k, s, c) in lines {
                body.push((k.to_string(), 10.5, 400, Col::Muted, 9.0));
                for l in wrap(&s, 11.0, 500) { body.push((l, 11.0, 500, c, 0.0)); }
            }
            if let Some(t) = fw.total {
                let b = (50.0 + 50.0 * t).round();
                body.push((format!("매수 vs 매도 힘 · 매수 {b:.0} : {:.0} 매도", 100.0 - b), 11.5, 800, crate::force::tone_of(t), 11.0));
                for (r, c) in fw.rows.iter().enumerate() {
                    let Some(c) = c else { continue };
                    for (j, l) in wrap(&format!("{}  {}", crate::force::ROW_NAMES[r], c.long), 11.0, 500).into_iter().enumerate() { body.push((l, 11.0, 500, crate::force::tone_of(c.v), if j == 0 { 2.0 } else { 0.0 })); }
                }
            }
            body.push((String::new(), 4.0, 400, Col::Muted, 6.0));
            for (k, s, c) in cells.iter() { body.push((format!("{k}  {s}"), 10.5, 500, *c, 0.0)); }
            for l in wrap(note, 10.0, 400) { body.push((l, 10.0, 400, Col::Muted, 0.0)); }
            let h = 52.0 + body.iter().map(|b| b.1 + 6.0 + b.4).sum::<f64>();
            let y = top;
            frame(&mut v, x, y, w, h);
            txt(&mut v, x + 11.0, y + 18.0, "구간 분석".into(), 12.0, 700, amber, Anchor::Start);
            txt(&mut v, x + w - 13.0, y + 18.0, "×".into(), 14.0, 700, Col::Muted, Anchor::Middle);
            self.x_hit = Some([x + w - 25.0, y + 4.0, 24.0, 20.0]);
            txt(&mut v, x + 11.0, y + 35.0, span.clone(), 10.5, 400, Col::Muted, Anchor::Start);
            let mut yy = y + 44.0;
            for (s, size, wt, c, gap) in body { yy += gap + size + 6.0; if !s.is_empty() { txt(&mut v, x + 11.0, yy, s, size, wt, c, Anchor::Start); } else { v.push(Prim::Line { pts: vec![[x + 11.0, yy - 5.0], [x + w - 11.0, yy - 5.0]], c: Col::SoftLine, a: 1.0, lw: 1.0, dash: None, clip: Clip::No }); } }
        }
        v.push(Prim::Circle { x: bx1, y: by1, r: 4.5, c: amber, a: 1.0, clip: Clip::No });
        v
    }
}

#[cfg(test)]
mod t {
    use super::*;
    #[test]
    fn profile_and_drag() {
        // 행 0..6 거래량 1 5 2 9 3 6 1 → POC 3 · 가치 영역 70%(27 중 18.9+: 4·5 위 → 2 아래) = 2..5 · HVN = 5, 1 · LVN(안쪽 3·4) = 4
        let rows: Vec<(i64, [f64; 2])> = [1.0, 5.0, 2.0, 9.0, 3.0, 6.0, 1.0].iter().enumerate().map(|(i, &v)| (i as i64, [v * 0.5, v * 0.5])).collect();
        let (poc, va, hvn, lvn) = profile(&rows).unwrap();
        assert_eq!((poc, va, hvn, lvn), (3, (2, 5), vec![5, 1], Some(4)));
        assert!(profile(&[]).is_none());
        set(true);
        let mut s = St { last: Some(Last { ml: 0.0, slot: 10.0, x0b: 0.0, times: vec![0, 300, 600, 900] }), ..Default::default() };
        assert!(!s.press(25.0, 5.0, false, "eth")); // 플롯 밖 = 차트 몫
        assert!(s.press(25.0, 5.0, true, "eth"));
        assert!(s.moved(5.0, true)); // 왼쪽으로 끌어도 t0 ≤ t1
        let x = s.s.as_ref().unwrap();
        assert_eq!((x.t0, x.t1), (0, 600));
        assert!(s.release() && s.s.is_some());
        set(false);
        assert!(!s.press(25.0, 5.0, true, "eth")); // 꺼지면 차트 몫
    }
    #[test]
    fn judge_lines() {
        // 상승 + 매수 우세 + OI↑ + 후반 거래량↑ = 상승 추세 · 신규 롱 우세 · 힘 붙는 중
        let ((h, c), l) = judge(0.5, 0.6, 0.6, Some((1, 0.9)), 1.2, Some(1.5));
        assert_eq!((h.as_str(), c), ("상승 추세 · 신규 롱 우세 · 힘 붙는 중", Col::Good));
        assert!(l[1].1.contains("사는 쪽이 끌어올림") && l[2].1.ends_with("신규 롱 우세") && l[3].1.contains("힘 붙는 중"));
        // 하락 + 매수 우세(흡수) + OI↓ = 롱 청산
        let ((h, c), l) = judge(-0.5, 0.6, 0.6, Some((-1, -0.4)), 1.0, Some(1.0));
        assert_eq!((h.as_str(), c), ("하락 추세 · 롱 청산(손절·정리) 우세 · 힘 유지", Col::Bad));
        assert!(l[1].1.contains("지정가 매도가 받아냄") && l[1].2 == Col::Bad);
        // 상승 + OI↓ = 숏 청산 · 하락 + OI↑ = 신규 숏
        assert!(judge(0.5, 0.6, 0.5, Some((-1, -0.3)), 1.0, None).0 .0.contains("숏 청산(되사기) 우세"));
        assert!(judge(-0.5, 0.6, 0.4, Some((1, 0.3)), 1.0, None).0 .0.contains("신규 숏 우세"));
        // 횡보 + 매도 우세 + OI↑ = 신규 숏 쌓임 · 체결은 매수 막음(지정가 매수) · 거래량 후반 줄어듦
        let ((h, _), l) = judge(0.05, 0.6, 0.4, Some((1, 0.3)), 0.8, Some(0.5));
        assert_eq!(h, "횡보 · 신규 숏 쌓임 · 값은 못 내림");
        assert!(l[1].1.contains("지정가 매수가 막음") && l[3].1.contains("힘 빠지는 중"));
        // OI 모름 · 팽팽 = 체결 쪽으로 머리
        assert_eq!(judge(0.5, 0.6, 0.5, None, 1.0, None).0 .0, "상승 추세 · 매수 우세");
        assert_eq!(judge(0.5, 0.6, 0.5, Some((0, 0.05)), 1.0, None).1[2].1, "OI +0.05% 거의 그대로 → 새 포지션 없이 기존끼리 주고받음");
    }
}
