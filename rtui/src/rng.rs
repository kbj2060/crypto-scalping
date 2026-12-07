//! 구간 분석(12-05 사용자 «드래그 박스 안 시간 봉들만 체결/델타/CVD/OI 분석» · 시안 2a): 카드 머리 단추 또는 A 로 켜고, 플롯을 끌어 시간 구간을 고른다.
//! 상자 안 왼쪽에서 자라는 매수/매도 프로파일(화면 행) · POC·HVN·LVN 이름표 · 상자 위 요약 표 · 아래 레인은 고른 구간 밖을 어둡게.
//! 지우기 = Esc · 표의 × · 단추로 끄기. 원본 app.js 에 없는 기능(rtui 데스크톱 전용).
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

pub struct Stats { pub n: usize, pub vol: f64, pub usd: f64, pub buy: f64, pub d_oi: Option<f64>, pub oi0: Option<f64>, pub hi: f64, pub lo: f64, pub op: f64, pub cl: f64, pub lam: f64, pub vbar: f64,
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

/// 구간 읽기 3줄 -- 문헌 근거만(12-08 사용자 «판단 제거 -- 저장소 측정은 ETH 만이라 QQQ·SPY 엔 다를 수 있음»)(docs/dashboard_material_interpretation_20261120.md 3장 A·C · 12-08 원문 서지 재확인):
/// 체결·가격 = Kyle 1985 λ · Cont–Kukanov–Stoikov 2014(가격 변화 ≈ λ × 주문 불균형, 같은 구간에서만) -- 기대보다 덜 = 흡수(Patzelt–Bouchaud 2018), 더 = 얇은 호가·다른 거래소(Makarov–Schoar 2020)
/// OI = 정의상 롱 = 숏이라 방향 없음 · 거래량 = 예상 밖 거래량 → 변동성↑(Bessembinder–Seguin 1993) · 가격×OI 사분면은 학술 검정 0건이라 안 씀
/// mv·ex = 실제 변화·체결 몫(%) · flat = |mv| < 고저폭 25% · bal = 매수 45~55% · oi = (ΔOI 부호 ±0.1% 안 = 0, %) · vr = 봉당 체결 ÷ 보이는 봉 평균
pub fn read(mv: f64, ex: f64, flat: bool, bal: bool, oi: Option<(i8, f64)>, vr: f64) -> [(&'static str, String, Col); 3] {
    let p = |x: f64| format!("{}{}%", if x >= 0.0 { "+" } else { "−" }, crate::data::to_fixed(x.abs(), 2));
    let k = if bal || ex.abs() < 1e-9 { f64::NAN } else { mv / ex };
    let absorbed = k < 0.5;
    let pf = format!("가격 {} · 체결 몫 {} → ", p(mv), p(ex));
    let pf = pf + if k.is_nan() { if flat { "체결·가격 다 잠잠" } else { "체결 없이 움직임: 호가 철수·다른 거래소" } }
        else if absorbed { "덜 움직임: 지정가가 받아냄(흡수)" } else if k > 1.5 { "더 움직임: 얇은 호가·다른 거래소" } else { "체결만큼: 시장가가 끈 이동" };
    let po = match oi {
        None => "OI 모름".into(),
        Some((0, x)) => format!("OI {} 거의 그대로 → 새 계약도 정리도 적음", p(x)),
        Some((1, x)) => format!("OI {} → 새 계약 증가 · 롱 = 숏이라 방향은 없음", p(x)),
        Some((_, x)) => format!("OI {} → 계약 정리(손절·익절·청산)", p(x)),
    };
    let big = vr >= 1.5;
    // Bessembinder–Seguin 1993 = 같은 기간 관계(예상 밖 거래량 ↔ 변동성↑) -- «다음»은 말하지 않는다
    let pv = format!("봉당 체결 평소의 {}배 → {}", crate::data::to_fixed(vr, 1),
        if big { "예상 밖 거래량: 변동성이 큰 구간" } else if vr <= 0.67 { "평소보다 조용한 구간" } else { "평소 수준" });
    [("체결·가격", pf, Col::Text), ("OI", po, Col::Text), ("거래량", pv, Col::Text)]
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
        // 보이는 봉 전부로 λ(봉 변화 = λ × 봉 델타, 원점 지나는 최소제곱) · 봉당 체결 평균
        // ponytail: 창 하나로 맞춘 선형 λ -- 큰 구간은 제곱근 충격이라 «덜 움직임» 쪽으로 기운다(Cont 등 2014), 고정 λ 가 필요하면 서버 쪽 일간 추정
        let (mut sxy, mut sxx, mut va) = (0.0, 0.0, 0.0);
        for (i, c) in sc.candles.iter().enumerate() {
            let (b, a) = sc.bar_rows[i].values().fold((0.0, 0.0), |s, c| (s.0 + c[0], s.1 + c[1]));
            sxy += (c.close - c.open) * (b - a); sxx += (b - a) * (b - a); va += b + a;
        }
        let (lam, vbar) = (if sxx > 0.0 { sxy / sxx } else { 0.0 }, va / sc.candles.len() as f64);
        let rows: Vec<(i64, [f64; 2])> = m.into_iter().collect();
        let (poc, va, hvn, lvn) = profile(&rows)?;
        let lane = |i: usize| sc.lane.get(i).and_then(|r| r.as_ref());
        let d_oi = ix.iter().map(|&i| lane(i).and_then(|r| r.oi)).sum::<Option<f64>>();
        let oi0 = (if i0 > 0 { lane(i0 - 1) } else { None }).or(lane(i0)).and_then(|r| r.lvl);
        let (hi, lo) = ix.iter().fold((f64::MIN, f64::MAX), |a, &i| (a.0.max(sc.candles[i].high), a.1.min(sc.candles[i].low)));
        Some((i0, i1, Stats { n: ix.len(), vol, usd, buy, d_oi, oi0, hi, lo, op: sc.candles[i0].open, cl: sc.candles[i1].close, lam, vbar, poc, va, hvn, lvn, rows }))
    }

    /// 그림 -- 장면 위(측정 박스처럼 맨 위 선 층) · mono = 10px 700 고정폭 글자 폭
    pub fn prims(&mut self, sc: &Scene, asset: &str, tz_off_min: i64, mono: &dyn Fn(&str) -> f64) -> Vec<Prim> {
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
        let (cw, rh) = (250.0, 19.0);
        let tw = cw * 2.0 + 14.0;
        let th = 7.0 * rh + 54.0; // 표 4줄 + 읽기 3줄 + 주석
        let tx = bx0.min(g.ml + g.cw - tw - 8.0).max(g.ml + 4.0);
        let ty = if by0 - 10.0 - th >= top + 4.0 { by0 - 10.0 - th } else { (by1 + 10.0).min(pb - th - 4.0) };
        v.push(Prim::Rect { x: tx, y: ty, w: tw, h: th, c: Col::ChartBg, a: 0.96, rx: 9.0, clip: Clip::No });
        v.push(Prim::StrokeRect { x: tx, y: ty, w: tw, h: th, c: amber, a: 0.45, lw: 1.0, clip: Clip::No });
        v.push(Prim::Text { x: tx + 12.0, y: ty + 18.0, s: "구간 분석".into(), size: 12.0, wt: 700, c: amber, a: 1.0, anchor: Anchor::Start, halo: false, clip: Clip::No });
        v.push(Prim::Text { x: tx + 80.0, y: ty + 18.0, s: "끌어서 다시 고름 · A 켜고 끄기 · Esc 지우기".into(), size: 10.5, wt: 400, c: Col::Muted, a: 1.0, anchor: Anchor::Start, halo: false, clip: Clip::No });
        v.push(Prim::Text { x: tx + tw - 14.0, y: ty + 18.0, s: "×".into(), size: 14.0, wt: 700, c: Col::Muted, a: 1.0, anchor: Anchor::Middle, halo: false, clip: Clip::No });
        self.x_hit = Some([tx + tw - 26.0, ty + 4.0, 24.0, 20.0]);
        for (i, (k, s, c)) in cells.into_iter().enumerate() {
            let (x, y) = (tx + 12.0 + (i % 2) as f64 * cw, ty + 38.0 + (i / 2) as f64 * rh);
            v.push(Prim::Text { x, y, s: k.into(), size: 11.0, wt: 400, c: Col::Muted, a: 1.0, anchor: Anchor::Start, halo: false, clip: Clip::No });
            v.push(Prim::Mono { x: x + cw - 22.0, y, s, size: 11.0, wt: 700, c, a: 1.0, anchor: Anchor::End, halo: false, clip: Clip::No });
        }
        // 읽기 3줄(표 아래 · 가는 선으로 나눔)
        let oi_s = match (st.d_oi, st.oi0) {
            (Some(x), Some(o)) if o > 0.0 => { let q = x / o * 100.0; Some((if q.abs() < 0.1 { 0 } else if q > 0.0 { 1 } else { -1 }, q)) }
            _ => None, // 수준 모르면 %도 «거의 그대로»도 못 정한다
        };
        let (mv, pc) = (st.cl - st.op, 100.0 / st.op.max(1e-9));
        let ry = ty + 38.0 + 4.0 * rh;
        v.push(Prim::Line { pts: vec![[tx + 12.0, ry - 8.0], [tx + tw - 12.0, ry - 8.0]], c: Col::SoftLine, a: 1.0, lw: 1.0, dash: None, clip: Clip::No });
        let lines = read(mv * pc, st.lam * d * pc, mv.abs() < 0.25 * (st.hi - st.lo), d.abs() < 0.1 * st.vol, oi_s, st.vol / st.n as f64 / st.vbar.max(1e-9));
        for (i, (k, s, c)) in lines.into_iter().enumerate() {
            let y = ry + 10.0 + i as f64 * rh;
            v.push(Prim::Text { x: tx + 12.0, y, s: k.into(), size: 11.0, wt: 400, c: Col::Muted, a: 1.0, anchor: Anchor::Start, halo: false, clip: Clip::No });
            v.push(Prim::Text { x: tx + 76.0, y, s, size: 11.0, wt: 500, c, a: 1.0, anchor: Anchor::Start, halo: false, clip: Clip::No });
        }
        v.push(Prim::Text { x: tx + 12.0, y: ry + 10.0 + 3.0 * rh, s: "근거: Kyle 1985 · Cont 등 2014 · Bessembinder–Seguin 1993 · 가격×OI 사분면은 학술 검정 없음".into(), size: 10.0, wt: 400, c: Col::Muted, a: 1.0, anchor: Anchor::Start, halo: false, clip: Clip::No });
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
    fn read_lines() {
        // 체결 몫만큼 내림 + 새 계약(방향 말 안 함)
        let r = read(-0.3, -0.25, false, false, Some((1, 0.2)), 1.0);
        assert!(r[0].1.ends_with("체결만큼: 시장가가 끈 이동") && r[1].1.contains("방향은 없음") && r[2].1.ends_with("평소 수준"));
        // 체결 몫 +0.4% 인데 +0.05% = 흡수 · 거래량 1.5배 = 클 쪽
        let r = read(0.05, 0.4, true, false, Some((1, 0.3)), 1.5);
        assert!(r[0].1.contains("흡수") && r[2].1.contains("변동성이 큰"));
        // 균형 체결인데 움직임 · OI 정리 · 거래량 적음
        let r = read(-0.4, 0.0, false, true, Some((-1, -0.5)), 0.5);
        assert!(r[0].1.contains("체결 없이") && r[1].1.contains("계약 정리") && r[2].1.contains("조용한"));
        // 반대 부호(k < 0) = 흡수 · OI 모름
        let r = read(0.3, -0.2, false, false, None, 1.0);
        assert!(r[0].1.contains("흡수") && r[1].1 == "OI 모름");
    }
}
