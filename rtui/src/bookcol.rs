//! 1단(창 폭 < 1700 · fp.rs split 0) 풋프린트 오른쪽 끝 호가 기둥(BOOK_W 84 · app.js bookInfo 11177 · bookStrip 11257~11368) + 캔들 칸 오른쪽 위 막대 계기 넷
//!   (변동·불균형·지속·이탈 · statsGeo 11224 1단 갈래 · statFrac·statTipHtml 7446) + 두 툴팁(bookTipHtml 11243 · statTipHtml) -- 원본 그리기·값 그대로.
//! 자료 = 원본이 부르는 같은 주소 /api/flow/heatmap?symbol=&cols=300&agg=&mode=rows(refreshFlowHeatmap 5481 · 1초 · agg = 창 봉 × 봉 초 ÷ 300, 1~60) --
//!   rtserve 가 이미 낸다(api3 flow_heatmap: rows·approach·summary·volsig·book). 원본 2단(1920)은 둘 다 안 그린다(BOOK_W 0 · statsGeo 2단 갈래 없음) → 1단 차트만 묻는다(page.rs).
//! ponytail: 빗금 = 45° 선을 칸 안으로 잘라 긋는다(svg pattern userSpaceOnUse 와 같은 격자 x + y = n·√2·간격 · 선 끝 둥글림 차이는 안 맞춤).
use crate::feed::{Kind, Req};
use crate::fp::{Anchor, Clip, Col, Geo, Prim};
use crate::hover::Tc;
use serde_json::Value;
use std::cell::RefCell;

/// 받은 판: 호가 1초(book.q · +매수 −매도) · 행 통계(창 접기 · pers·peak·refill) · 접근행동(4시간 격자) · 요약
#[derive(Default, Clone)]
pub struct Hm { pub asset: String, pub book: Option<(i64, f64, Vec<f64>)>, pub acc: Option<Acc>, pub sm: Option<Value> }
#[derive(Default, Clone)]
pub struct Acc { pub lo: i64, pub bin: f64, pub pers: Option<Vec<f64>>, pub peak: Option<Vec<f64>>, pub refill: Option<Vec<f64>>, pub ap: Option<(i64, f64, Vec<f64>)> }
struct St { at: f64, busy: bool, hm: Option<Hm> }
thread_local! { static ST: RefCell<St> = const { RefCell::new(St { at: f64::NEG_INFINITY, busy: false, hm: None }) }; }

/// 5604 flowHeatmapAgg: 창 전체를 300열에
pub fn agg(bars: f64, bar_s: f64) -> i64 { ((bars * bar_s / 300.0 + 0.5).floor() as i64).clamp(1, 60) }
/// 묻기(1초 · 숨으면 안 묻는다 · 답 전엔 다시 안 묻는다)
pub fn tick(now: f64, hidden: bool, asset: &str, api: &str, agg: i64, out: &mut Vec<Req>) {
    ST.with(|t| {
        let mut s = t.borrow_mut();
        if hidden || (s.busy && now - s.at < 10_000.0) || now - s.at < 1000.0 { return; } // 답이 버려져도(코인 바꾼 뒤 inp stale) 10초 뒤 다시
        (s.busy, s.at) = (true, now);
        out.push(Req::Get { kind: Kind::BookCol, url: format!("{api}/api/flow/heatmap?symbol={asset}usdt&cols=300&agg={agg}&mode=rows") });
    });
}
/// 답 -- 실패 = 지움(원본 catch: latestFlowHeatmap = null)
pub fn on_get(body: Option<&str>, asset: &str) {
    ST.with(|t| { let mut s = t.borrow_mut(); s.busy = false; s.hm = body.and_then(|b| serde_json::from_str::<Value>(b).ok()).map(|j| parse(&j, asset)); });
}
fn f4(v: &Value) -> Option<Vec<f64>> { v.as_str().map(|s| crate::bbm::b64(s).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect()) }
/// 5500~5520: 없는 키는 건너뛴다
pub fn parse(j: &Value, asset: &str) -> Hm {
    let r = &j["rows"];
    let acc = r.is_object().then(|| Acc { lo: r["bin_lo"].as_i64().unwrap_or(0), bin: r["bin_size"].as_f64().unwrap_or(0.0), pers: f4(&r["pers_f4"]), peak: f4(&r["peak_f4"]), refill: f4(&r["refill_f4"]),
        ap: f4(&r["approach_f4"]).map(|a| (r["approach_bin_lo"].as_i64().unwrap_or(0), r["approach_bin_size"].as_f64().unwrap_or(0.0), a)) });
    let b = &j["book"];
    let book = f4(&b["q_f4"]).map(|q| (b["bin_lo"].as_i64().unwrap_or(0), b["bin_size"].as_f64().unwrap_or(0.0), q));
    Hm { asset: asset.into(), book, acc, sm: j["summary"].is_object().then(|| j["summary"].clone()) }
}
pub fn now_hm(asset: &str) -> Option<Hm> { ST.with(|t| t.borrow().hm.clone().filter(|h| h.asset == asset)) }

fn jround(x: f64) -> f64 { (x + 0.5).floor() }
/// JS Math.min(a, b) -- NaN 이 하나라도 있으면 NaN
fn jmin(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) } }

/// 7469 approachAt(hm, price, rowSize) -- 행이 덮는 빈 중 가장 얇아진 값 · 없으면 None
fn approach_at(a: &Acc, price: f64, row: f64) -> Option<f64> {
    let (lo, bin, v) = a.ap.as_ref().filter(|x| x.1 > 0.0)?;
    let mut best: Option<f64> = None;
    let mut q = 0.0;
    while q < row {
        let i = jround((price + q) / bin) as i64 - lo;
        if i >= 0 && (i as usize) < v.len() { let x = v[i as usize]; if x.is_finite() && best.is_none_or(|b| x < b) { best = Some(x); } }
        q += bin;
    }
    best
}

/// 칸 하나(11198~11220): 가운데 가격 · 수량 · 매수 쪽 · 버틴 양 · 재깔림 비 · 접근행동 · 벽(상위 10%) · 빗금 단(−1 = 없음) · 재깔림 순위
#[derive(Debug, Clone)]
pub struct Cell { pub p: f64, pub q: f64, pub bid: bool, pub pers: f64, pub rw: f64, pub apr: Option<f64>, pub wall: bool, pub hatch: i32, pub rw_pct: f64 }
/// 11177 bookInfo -- bs = 행(풋프린트 행과 같은 줄) · cells(넣은 차례) · mx = 가장 큰 수량
pub struct Info { pub bs: f64, pub x0: f64, pub l: f64, pub mx: f64, pub cells: Vec<Cell> }
pub fn info(h: &Hm, row_size: f64, off: f64, y_min: f64, y_max: f64, x0: f64, l: f64) -> Option<Info> {
    let (blo, bin, q) = h.book.as_ref().filter(|b| b.1 > 0.0)?;
    let bs = bin.max(if row_size != 0.0 { row_size } else { *bin });
    let acc_at = |key: &str, p: f64| -> f64 {
        let Some(a) = h.acc.as_ref().filter(|a| a.bin > 0.0) else { return 0.0 };
        let Some(v) = (match key { "pers" => a.pers.as_ref(), "peak" => a.peak.as_ref(), _ => a.refill.as_ref() }) else { return 0.0 };
        let i = jround(p / a.bin) as i64 - a.lo;
        if i >= 0 && (i as usize) < v.len() { v[i as usize] } else { 0.0 }
    };
    // 행 키 → [매수, 매도] 각 [q, pers, peak, refill] (없음 = None) · 넣은 차례
    let mut keys: Vec<i64> = vec![];
    let mut rows: std::collections::HashMap<i64, [Option<[f64; 4]>; 2]> = Default::default();
    for (i, &v) in q.iter().enumerate() {
        if v == 0.0 || v.is_nan() { continue; } // !v
        let p = (*blo + i as i64) as f64 * bin;
        let k = ((p + bin / 2.0 + off + 1e-9) / bs).floor() as i64;
        let r = rows.entry(k).or_insert_with(|| { keys.push(k); [None, None] });
        let s = r[if v > 0.0 { 0 } else { 1 }].get_or_insert([0.0; 4]);
        let qa = v.abs();
        s[0] += qa; s[1] += jmin(qa, acc_at("pers", p)); s[2] += acc_at("peak", p); s[3] += acc_at("refill", p);
    }
    let mut cells: Vec<Cell> = vec![];
    for k in keys {
        let r = rows[&k];
        let p = (k as f64 + 0.5) * bs - off;
        if p + bs / 2.0 < y_min || p - bs / 2.0 > y_max { continue; }
        let bid = r[0].map_or(0.0, |s| s[0]) >= r[1].map_or(0.0, |s| s[0]);
        let s = if bid { r[0] } else { r[1] }.unwrap_or([0.0; 4]); // ponytail: 원본 s = undefined(그 쪽 없음)이면 던진다 -- 매수 0 · 매도 없음 같은 빈 행은 안 생긴다
        cells.push(Cell { p, q: s[0], bid, pers: s[1], rw: if s[2] > 0.0 { s[3] / s[2] } else { 0.0 }, apr: h.acc.as_ref().and_then(|a| approach_at(a, k as f64 * bs - off, bs)), wall: false, hatch: -1, rw_pct: 0.0 });
    }
    if cells.is_empty() { return None; }
    let mx = cells.iter().fold(f64::NEG_INFINITY, |m, c| m.max(c.q));
    let mut qs: Vec<f64> = cells.iter().map(|c| c.q).collect();
    qs.sort_by(f64::total_cmp);
    let p90 = qs[(qs.len() as f64 * 0.9).floor() as usize];
    let mut rws: Vec<f64> = cells.iter().map(|c| c.rw).filter(|x| *x > 0.0).collect();
    rws.sort_by(f64::total_cmp);
    for c in &mut cells {
        c.wall = c.q >= p90;
        if rws.len() >= 2 && c.rw > 0.0 { c.rw_pct = rws.partition_point(|x| *x < c.rw) as f64 / (rws.len() - 1) as f64; }
        c.hatch = if !(c.rw > 0.0) || rws.len() < 4 { -1 } else if c.rw_pct >= 0.75 { 0 } else if c.rw_pct >= 0.5 { 1 } else if c.rw_pct >= 0.25 { 2 } else { 3 };
    }
    Some(Info { bs, x0, l, mx, cells })
}

/// 막대 계기 자리(statsGeo 1단 데스크톱 갈래 11226): sx · 칸 폭 · 이름 바닥선 · 막대 위 · 호버 위·아래
#[derive(Debug, Clone, Copy)]
pub struct Sg { pub sx: f64, pub slot: f64, pub lab_y: f64, pub bar_y: f64, pub y0: f64, pub y1: f64 }
pub fn stats_geo(g: &Geo) -> Sg {
    let rm = jround((280f64).min((g.trade_x0 - g.ml) * 0.3));
    Sg { sx: g.trade_x0 - 12.0 - rm - 100.0, slot: rm / 4.0, lab_y: g.mt - 14.0, bar_y: g.mt - 11.0, y0: g.mt - 24.0, y1: g.mt - 2.0 }
}
const KEYS: [&str; 4] = ["vol", "obi", "persist", "leave"];
const NAME: [&str; 4] = ["변동", "불균형", "지속", "이탈"];
/// 7446 statFrac
fn frac(k: &str, sm: &Value) -> Option<f64> {
    let v = match k { "vol" => sm["vol_pct"].as_f64().map(|x| x / 100.0), "obi" => sm["obi"].as_f64(), "persist" => sm["persist_share"].as_f64(), _ => sm["offtouch_leave_share"].as_f64() };
    v.filter(|x| x.is_finite()).map(|x| x.clamp(-1.0, 1.0))
}

/// 1단 호가 기둥 위치: cBook = w − mr − BOOK_W + 6 · L = BOOK_W − 10(fp.rs c_tpo = cBook − 6 − dt_w)
pub fn col(g: &Geo) -> (f64, f64) { let x0 = g.c_tpo + 6.0 + g.dt_w; (x0, g.w - g.mr + 6.0 - x0 - 10.0) }

/// 그림(원본 svg 층 차례: 막대 계기 → 기둥 바닥선 → 칸마다 겉 · 빗금 · 심 · ◌ · 벽 수량)
pub fn draw(g: &Geo, h: &Hm) -> (Vec<Prim>, Option<Info>) {
    let (x0, l) = col(g);
    let Some(bi) = info(h, g.row_size, g.off, g.y_min, g.y_max, x0, l) else { return (vec![], None) };
    let n = Clip::No;
    let rect = |x: f64, y: f64, w: f64, hh: f64, c: Col, a: f64, rx: f64| Prim::Rect { x, y, w, h: hh, c, a, rx, clip: n };
    let text = |x: f64, y: f64, s: String, c: Col| Prim::Text { x, y, s, size: 9.0, wt: 400, c, a: 1.0, anchor: Anchor::Start, halo: false, clip: n };
    let mut v = vec![];
    if let Some(sm) = h.sm.as_ref().filter(|_| g.trade_x0 > g.ml) { // 휴대폰 앱 아래 칸(플롯 폭 0)엔 위 막대 계기 없음(원본 statsGeo 도 휴대폰 제외)
        let s = stats_geo(g);
        let bw = s.slot - 10.0;
        for (i, k) in KEYS.iter().enumerate() {
            let x = s.sx + i as f64 * s.slot;
            v.push(text(x, s.lab_y, NAME[i].into(), Col::Muted));
            v.push(rect(x, s.bar_y, bw, 7.0, Col::Ink, 0.12, 2.0));
            let Some(f) = frac(k, sm) else { continue };
            let (mut fx, mut fw) = (x, bw * f);
            let mut col = match *k { "vol" => if f >= 0.66 { Col::Amber } else if f >= 0.33 { Col::Ink } else { Col::Muted }, "persist" => Col::Ink, _ => Col::Muted };
            if *k == "obi" {
                let c = x + bw / 2.0;
                let ll = bw / 2.0 * f.abs().min(1.0);
                (fx, fw, col) = (if f >= 0.0 { c } else { c - ll }, ll, if f >= 0.0 { Col::Good } else { Col::Bad });
                v.push(Prim::Line { pts: vec![[c, s.bar_y - 2.0], [c, s.bar_y + 9.0]], c: Col::Ink, a: 0.6, lw: 1.0, dash: None, clip: n });
            }
            v.push(rect(fx, s.bar_y, fw.max(1.0), 7.0, col, 0.95, 2.0));
        }
    }
    let (pt, pb) = (g.mt, g.plot_bottom);
    v.push(Prim::Line { pts: vec![[x0 - 1.0, pt], [x0 - 1.0, pb]], c: Col::SoftLine, a: 1.0, lw: 1.0, dash: None, clip: n });
    const SP: [f64; 4] = [2.6, 4.0, 6.5, 11.0];
    let fmt_q = |q: f64| if q >= 1000.0 { crate::data::to_fixed(q / 1000.0, 1) + "k" } else if q >= 10.0 { crate::data::to_fixed(q, 0) } else { crate::data::to_fixed(q, 1) };
    for c in &bi.cells {
        let (yt, yb) = (pt.max(g.y_at(c.p + bi.bs / 2.0)), pb.min(g.y_at(c.p - bi.bs / 2.0)));
        let len = ((c.q / bi.mx).sqrt() * l).max(1.0);
        let color = if c.bid { Col::Good } else { Col::Bad };
        let rh = (yb - yt - 1.0).max(1.0);
        v.push(rect(x0, yt + 0.5, len, rh, color, 0.3, 0.0));
        let core = if c.pers > 0.0 { ((c.pers / bi.mx).sqrt() * l).max(1.0) } else { 0.0 };
        if c.hatch >= 0 && len - core > 1.0 { v.extend(hatch(x0 + core, yt + 0.5, len - core, rh, SP[c.hatch as usize])); }
        if core > 0.0 { v.push(rect(x0, yt + 0.5, core, rh, color, 0.9, 0.0)); }
        let mut ring_w = 0.0;
        if c.apr.is_some_and(|a| a < 0.8) {
            let rr = (rh / 2.0).clamp(1.8, 3.2);
            v.push(Prim::Ring { x: x0 + len + 1.5 + rr, y: (yt + yb) / 2.0, r: rr, c: Col::Ink, lw: 1.2, clip: n });
            ring_w = 2.0 * rr + 2.0;
        }
        if c.wall { v.push(text((x0 + len + 2.0 + ring_w).min(x0 + l - 12.0), (g.mt + 8.0).max((pb - 2.0).min((yt + yb) / 2.0 + 3.0)), fmt_q(c.q), color)); }
    }
    (v, Some(bi))
}
/// 빗금 무늬(pattern 간격 sp · rotate 45 · 선 0→sp · ink .55 · 굵기 1.1)를 상자 안에: 선 = x + y = n·sp·√2
fn hatch(x: f64, y: f64, w: f64, h: f64, sp: f64) -> Vec<Prim> {
    let d = sp * std::f64::consts::SQRT_2;
    let (lo, hi) = (((x + y) / d).ceil() as i64, ((x + w + y + h) / d).floor() as i64);
    (lo..=hi).filter_map(|n| {
        let c = n as f64 * d;
        let (xa, xb) = ((c - (y + h)).max(x), (c - y).min(x + w));
        (xb > xa).then(|| Prim::Line { pts: vec![[xa, c - xa], [xb, c - xb]], c: Col::Ink, a: 0.55, lw: 1.1, dash: None, clip: Clip::No })
    }).collect()
}

/// 툴팁 줄(글 조각 · 색 · 굵기) -- hover.rs Tip 이 쓴다
pub type Line = Vec<(String, Tc, u16)>;
const COMBOS: [(bool, &str, &str, &str); 6] = [
    (true, "ring", "두꺼운 심 · ○", "멀 때는 버티지만 가격이 오면 빼던 자리 -- 지금 두께를 그대로 믿기 어렵다"),
    (true, "none", "두꺼운 심 · ○ 없음", "창 내내 버텼고 가격이 와도 얇아지지 않았다 -- 가장 «걸려 있는» 모양"),
    (true, "unk", "두꺼운 심 · 모름", "창 내내 버텼지만 4h 동안 가격이 다가온 적이 없어 그때의 행동은 모른다"),
    (false, "ring", "얇은 심 · ○", "이번 창에서도 들락날락했고 다가오면 빼던 자리 -- 벽으로 믿기 가장 어렵다"),
    (false, "none", "얇은 심 · ○ 없음", "자주 바뀌지만 다가와도 얇아지진 않았다 -- 새로 깔리거나 고쳐 거는 호가"),
    (false, "unk", "얇은 심 · 모름", "방금 깔렸고 다가온 이력도 없다 -- 읽을 게 거의 없다"),
];
/// 11243 bookTipHtml(c)
pub fn book_tip(c: &Cell) -> Vec<Line> {
    let thick = c.q > 0.0 && c.pers / c.q >= 0.5;
    let ring = match c.apr { None => "unk", Some(a) if a < 0.8 => "ring", _ => "none" };
    let col = if c.bid { Col::Good } else { Col::Bad };
    let dim = Tc::C(Col::White, 0.5);
    let mut out: Vec<Line> = vec![];
    for (t, r, name, read) in COMBOS {
        if t == thick && r == ring { out.push(vec![(format!("▸ {name}"), Tc::C(col, 1.0), 700)]); out.push(vec![(read.into(), Tc::White, 400)]); }
        else { out.push(vec![(name.into(), dim, 400)]); out.push(vec![(read.into(), dim, 400)]); }
    }
    let rw = if c.rw > 0.0 { format!(" (이 칸 {}배 · 보이는 범위 상위 {}%)", crate::data::to_fixed(c.rw, 1), jround(100.0 * (1.0 - c.rw_pct))) } else { String::new() };
    out.push(vec![(format!("심 두꺼움 = 지금 양의 절반 이상이 창 내내 버팀 · ○ = 최근 4h 가격이 0.35% 안에 왔을 때 두께가 멀 때의 0.8배 미만 · 모름 = 가까울 때와 멀 때를 둘 다 겪지 않음 · 빗금 = 재깔림, 촘촘할수록 자주 다시 채움{rw}. 성격의 서술 · 예측력 안 잼 · 지지·저항 아님"), Tc::C(Col::White, 0.7), 400)]);
    out
}
/// 7451 statTipHtml(k, sm) -- unit = coinUnit · eth 아니면 끝에 검정 안 함 한 줄
pub fn stat_tip(i: usize, sm: &Value, asset: &str, unit: &str) -> Vec<Line> {
    let js = |v: &Value| if v.is_null() { "—".to_string() } else { crate::srl::js(v) };
    let pct = |v: &Value| v.as_f64().map_or("—".into(), |x| format!("{}%", jround(100.0 * x)));
    let win = sm["window_s"].as_f64().filter(|x| *x != 0.0).map_or("차트".into(), |s| format!("{}분", jround(s / 60.0)));
    let (wh, b, dim) = (|s: String| (s, Tc::White, 400u16), |s: String| (s, Tc::White, 700u16), |s: String| (s, Tc::C(Col::White, 0.7), 400u16));
    let mut out: Vec<Line> = match KEYS[i] {
        "vol" => vec![
            vec![b(format!("변동 {}", if sm["vol_pct"].is_null() { "—".into() } else { format!("{}%", js(&sm["vol_pct"])) })), wh(" — 지금이 최근 4시간 중 몇 분위로 시끄러운가(100% = 가장 시끄러움).".into())],
            vec![wh(format!("재료 둘: 직전 300초 실제 가격 변동 {}% 분위 + 호가 재깔림 {}% 분위.", js(&sm["vol_past_pct"]), js(&sm["vol_refill_pct"])))],
            vec![wh("읽는 법: 높을수록 ".into()), b("앞으로 5분이 크게 흔들렸다".into()), wh(" — 상위 20% 는 하위 33% 의 1.77배(|수익률| 중앙 11.5 vs 6.0bp).".into())],
            vec![wh("쓰임: 손절 폭·크기·대기 여부. ".into()), dim("🔴방향은 말하지 않는다 · 7일 실측, 홀드아웃 없음.".into())],
        ],
        "obi" => vec![
            vec![b(format!("불균형 {}", sm["obi"].as_f64().map_or("—".into(), |o| format!("{}{}", if o > 0.0 { "+" } else { "" }, crate::data::to_fixed(o, 2))))),
                 wh(format!(" — 현재가 ±{}% 안에 걸린 (매수 호가 − 매도 호가) ÷ (둘의 합). −1 ~ +1.", if sm["obi_band_pct"].is_null() { "0.5".into() } else { js(&sm["obi_band_pct"]) }))],
            vec![wh("읽는 법: + = 아래(매수) 호가가 두껍다 · − = 위(매도) 호가가 두껍다. 막대는 가운데 0 에서 초록/빨강으로.".into())],
            vec![dim("🔴방향 예측력 없음(실측 상관 +0.03, 신뢰구간 0 포함) · 밴드 폭이 값을 크게 바꾼다(±0.1% 와 ±2% 가 7배).".into())],
        ],
        "persist" => vec![
            vec![b(format!("지속 {}", pct(&sm["persist_share"]))), wh(format!(" — 지금 걸린 호가 중 {win} 창 내내 ")), b("한 번도 안 빠진".into()), wh(" 양의 비율.".into())],
            vec![wh("읽는 법: 높다 = 호가가 오래 버티는 장(같은 주문이 계속 걸려 있다) · 낮다 = 호가를 자주 걸었다 뺐다 하는 장.".into())],
            vec![dim("🔴크기 쪽으론 약하게 반대(지속 높을수록 덜 흔들림, 상관 −0.11) · 방향 예측력 없음.".into())],
        ],
        _ => vec![
            vec![b(format!("이탈 {}", pct(&sm["offtouch_leave_share"]))), wh(format!(" — {win} 창에서 사라진 호가 중 ")), b("체결 없이".into()),
                 wh(format!(" 빠진 비율 ({} · 판정 {}칸).", if crate::srl::truthy(&sm["fill_source"]) { "풋프린트 체결과 대조" } else { "대조 불가" }, js(&sm["offtouch_bins"])))],
            vec![wh("읽는 법: 높다 = 가격이 닿기 전에 호가가 빠지는 장(재호가·허수가 많다) · 낮다 = 사라진 호가가 대부분 실제로 먹혔다.".into())],
            vec![dim("🔴«취소율»이 아니다 — 가격이 닿은 구간은 빠져 있고, 취소와 가격 이동을 구분 못 한다(선물 WS 에 주문 ID 가 없다).".into())],
        ],
    };
    if asset != "eth" { out.push(vec![dim(format!("🔴아래 실측 수치는 ETH 에서 잰 것 — {unit} 에선 검정 안 함."))]); }
    out
}

#[cfg(test)]
mod t {
    use super::*;

    fn fx() -> Value { serde_json::from_str(&std::fs::read_to_string(format!("{}/compare/fixture/bookcol_js.json", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap() }
    fn v(a: &Value) -> Option<Vec<f64>> { a.as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect()) }
    /// 지어낸 입력(fixture in) → Hm(parse 와 같은 꼴 -- f32 로 정확한 수만 쓴다)
    fn hm(i: &Value) -> Hm {
        let (b, r) = (&i["book"], &i["rows"]);
        Hm { asset: "eth".into(), book: Some((b["bin_lo"].as_i64().unwrap(), b["bin_size"].as_f64().unwrap(), v(&b["q"]).unwrap())),
             acc: Some(Acc { lo: r["bin_lo"].as_i64().unwrap(), bin: r["bin_size"].as_f64().unwrap(), pers: v(&r["pers"]), peak: v(&r["peak"]), refill: v(&r["refill"]),
                             ap: v(&r["approach"]).map(|a| (r["approach_bin_lo"].as_i64().unwrap(), r["approach_bin_size"].as_f64().unwrap(), a)) }),
             sm: Some(i["summary"].clone()) }
    }
    /// 원본 1단 기하(chartGeo · w ≥ 1000 → BOOK_W 84 · 체결 기둥 = fp.rs 1단과 같은 식)
    fn geo(g: &Value) -> Geo {
        let n = |k: &str| g[k].as_f64().unwrap();
        let (w, mt, pb, lo, hi) = (n("w"), n("mt"), n("pb"), n("ymin"), n("ymax"));
        let (dt_w, c_book) = (48.0, w - 8.0 - 84.0 + 6.0);
        Geo { w, h: 896.0, ml: n("ml"), mr: 8.0, mt, mb: 28.0, cw: n("cw"), ch: pb - mt, plot_bottom: pb, quad_y: pb + 6.0, lane_top: pb, y_min: lo, y_max: hi, y_span: hi - lo,
              slot: 10.0, x0b: 0.0, bw: 8.0, row_size: 0.0, off: n("off"), row_px: 4.0, current: 0.0, draw_cells: true,
              trade_x0: n("ml") + n("cw"), trade_w: 66.0, dt_w, c_tpo: c_book - 6.0 - dt_w, c_del: 0.0, t_anc: 0.0, x_rr: w - 10.0 }
    }
    fn col(s: &str) -> Col {
        match s { "var(--good)" => Col::Good, "var(--bad)" => Col::Bad, "var(--ink)" => Col::Ink, "var(--muted)" => Col::Muted, "var(--warn)" => Col::Amber, "var(--soft-line)" => Col::SoftLine, x => panic!("모르는 색 {x}") }
    }

    /// 원본 renderCandleSvg 1단(bookStrip 층 · statsGeo)을 헤드리스에서 돌린 정답지(compare/bookcol_layout.py)와 요소 하나씩 ±0.01 -- 빗금 칸은 상자 안 선들로 · 툴팁 글 = statTipHtml
    #[test]
    fn js_parity() {
        let fx = fx();
        let mut n = 0;
        for (k, c) in fx["cases"].as_array().unwrap().iter().enumerate() {
            let (g, h) = (geo(&c["geo"]), hm(&c["in"]));
            let (prims, info) = draw(&g, &h);
            let info = info.unwrap();
            let mut it = prims.iter().peekable();
            for e in c["els"].as_array().unwrap() {
                let a = &e["a"];
                let f = |k: &str| a[k].as_str().map(|s| s.parse::<f64>().unwrap()).unwrap_or(0.0);
                let near = |x: f64, y: f64| (x - y).abs() < 0.01;
                match e["tag"].as_str().unwrap() {
                    "rect" if a["fill"].as_str().unwrap().starts_with("url(") => { // 빗금: 상자 안 45° 선(간격 = 무늬 단)
                        let sp = [2.6, 4.0, 6.5, 11.0][a["fill"].as_str().unwrap()[8..9].parse::<usize>().unwrap()];
                        let (x, y, w, hh) = (f("x"), f("y"), f("width"), f("height"));
                        let mut m = 0;
                        while let Some(Prim::Line { pts, lw, a: al, .. }) = it.peek().copied() {
                            if (*lw - 1.1).abs() > 1e-9 { break; }
                            assert!(pts.iter().all(|p| p[0] >= x - 1e-9 && p[0] <= x + w + 1e-9 && p[1] >= y - 1e-9 && p[1] <= y + hh + 1e-9) && (*al - 0.55).abs() < 1e-9, "경우 {k} 빗금 밖 {pts:?}");
                            let d = sp * std::f64::consts::SQRT_2;
                            assert!((((pts[0][0] + pts[0][1]) / d).round() * d - (pts[0][0] + pts[0][1])).abs() < 1e-6, "격자");
                            m += 1;
                            it.next();
                        }
                        assert!(m > 0 || w * hh < sp * sp, "경우 {k} 빗금 선 없음 {e}");
                    }
                    "rect" => {
                        let Some(Prim::Rect { x, y, w, h, c: cc, a: al, rx, .. }) = it.next() else { panic!("경우 {k} 상자 아님 {e}") };
                        let ea = a["fill-opacity"].as_str().map_or(1.0, |s| s.parse().unwrap());
                        assert!(near(*x, f("x")) && near(*y, f("y")) && near(*w, f("width")) && near(*h, f("height")) && *cc == col(a["fill"].as_str().unwrap()) && near(*al, ea) && near(*rx, f("rx")), "경우 {k}: {x} {y} {w} {h} {cc:?} {al} 대 {e}");
                    }
                    "line" => {
                        let Some(Prim::Line { pts, c: cc, a: al, .. }) = it.next() else { panic!("경우 {k} 선 아님 {e}") };
                        let ea = a["stroke-opacity"].as_str().map_or(1.0, |s| s.parse().unwrap());
                        assert!(near(pts[0][0], f("x1")) && near(pts[0][1], f("y1")) && near(pts[1][0], f("x2")) && near(pts[1][1], f("y2")) && *cc == col(a["stroke"].as_str().unwrap()) && near(*al, ea), "경우 {k}: {pts:?} 대 {e}");
                    }
                    "circle" => {
                        let Some(Prim::Ring { x, y, r, c: cc, lw, .. }) = it.next() else { panic!("경우 {k} 고리 아님 {e}") };
                        assert!(near(*x, f("cx")) && near(*y, f("cy")) && near(*r, f("r")) && *cc == Col::Ink && near(*lw, 1.2), "경우 {k}: {x} {y} {r} 대 {e}");
                    }
                    _ => {
                        let Some(Prim::Text { x, y, s, size, c: cc, .. }) = it.next() else { panic!("경우 {k} 글 아님 {e}") };
                        assert!(near(*x, f("x")) && near(*y, f("y")) && s == e["text"].as_str().unwrap() && near(*size, 9.0) && *cc == col(a["fill"].as_str().unwrap()), "경우 {k}: {x} {y} {s} 대 {e}");
                    }
                }
                n += 1;
            }
            assert!(it.next().is_none(), "경우 {k}: rtui 요소가 더 있다");
            for (i, t) in c["tips"].as_array().unwrap().iter().enumerate() { // statTipHtml(줄 = <br>)
                let mine: Vec<String> = stat_tip(i, h.sm.as_ref().unwrap(), "eth", "ETH").iter().map(|l| l.iter().map(|r| r.0.as_str()).collect()).collect();
                assert_eq!(mine.join("\n"), t.as_str().unwrap(), "경우 {k} 툴팁 {i}");
            }
            assert_eq!(info.bs, 4.0, "호가 빈 4 > 풋프린트 행");
        }
        assert!(n > 40, "{n}");
    }

    /// 양성 대조: 수량 · 행 어긋남(off) · 요약을 바꾸면 그림이 달라진다 · 칸 풀이(두꺼운 심 · ○ / 얇은 심 · 모름) · agg
    #[test]
    fn mutations() {
        let fx = fx();
        let c = &fx["cases"][0];
        let (g, h) = (geo(&c["geo"]), hm(&c["in"]));
        let base = format!("{:?}", draw(&g, &h).0);
        let mut h2 = h.clone();
        if let Some(b) = h2.book.as_mut() { b.2[9] *= 3.0; }
        assert_ne!(format!("{:?}", draw(&g, &h2).0), base, "수량");
        let mut g2 = geo(&c["geo"]);
        g2.off += 1.0;
        assert_ne!(format!("{:?}", draw(&g2, &h).0), base, "행 어긋남");
        let mut h3 = h.clone();
        h3.sm = Some(serde_json::json!({"vol_pct": 10}));
        assert_ne!(format!("{:?}", draw(&g, &h3).0), base, "요약");
        let cell = Cell { p: 0.0, q: 10.0, bid: true, pers: 6.0, rw: 0.0, apr: Some(0.5), wall: false, hatch: -1, rw_pct: 0.0 };
        assert_eq!(book_tip(&cell)[0][0].0, "▸ 두꺼운 심 · ○");
        assert_eq!(book_tip(&Cell { pers: 1.0, apr: None, ..cell })[10][0].0, "▸ 얇은 심 · 모름");
        assert_eq!((agg(36.0, 300.0), agg(288.0, 3600.0), agg(12.0, 60.0)), (36, 60, 2));
    }
}
