//! 층 계단(12-11 사용자 «지지선이 어떻게 돌파되면서 상승/하락했는지» → «지지/저항 1,2,3 으로 바꿔줘» · 카드 머리 단추로 켬/끔): 화면의 지지1 ↔ 저항1(청산맵) 사이 = 층 하나,
//!   종가가 지지를 깨면 빨간 아래층 · 저항을 뚫으면 초록 위층 + 그 자리 라벨(몇 번 · 값 · 깨짐/뚫음 · 꼬리만 닿아 사라졌으면 «닿음»). 읽기용 -- 다음 방향 신호 아님(레벨 돌파 검정 불통과).
//! 지난 지지·저항 = 서버 levels_history(정각마다 그때까지 닫힌 봉만으로 같은 계산 → 다시 안 그린다)를 화면과 같은 함수(ovl::sr_live)로 봉마다 고른 것 · 형성 중 봉으로는 깨짐을 안 정한다.
use crate::data::{Candle, iso_ms, to_fixed};
use crate::fp::{Anchor, Clip, Col, Geo, Prim, Scene};
use serde_json::Value;

thread_local! { static ON: std::cell::Cell<bool> = const { std::cell::Cell::new(true) }; }
pub fn on() -> bool { ON.with(|s| s.get()) }
pub fn set(v: bool) { ON.with(|s| s.set(v)); }
thread_local! { static BTN: std::cell::Cell<bool> = const { std::cell::Cell::new(true) }; }
/// 끌 단추가 있는 배치인가(page.rs -- 1단은 머리 단추가 잠금뿐 → 층도 안 그린다)
pub fn set_btn(v: bool) { BTN.with(|s| s.set(v)); }
pub fn shown() -> bool { on() && BTN.with(|s| s.get()) }

/// 봉이 열릴 때 화면에 있던 (지지1~3, 저항1~3) -- 가까운 순 · 그 시각 청산맵이 없으면 None
type Sr = Option<(Vec<f64>, Vec<f64>)>;
fn sr_at(hist: &[(i64, &Value)], c: &[Candle], i: usize) -> Sr {
    let (known, m) = hist[..hist.partition_point(|q| q.0 <= c[i].time)].last()?;
    let j = c.partition_point(|b| b.time < *known);
    let forming = c[i].partial == Some(true); // 형성 중 봉 = 지금 화면 그대로(그 봉이 지나간 것도 뺀다)
    let px = if forming { c[i].close } else { c[i.checked_sub(1)?].close };
    let (res, sup) = crate::ovl::sr_live(Some(m), px, &c[j.min(i)..i + forming as usize], 1)?;
    let px = |v: Vec<(f64, f64)>| v.into_iter().map(|q| q.0).collect();
    Some((px(sup), px(res)))
}

/// 봉 하나가 지나간 지지(dir −1)·저항(1): (몇 번, 가격)들 · broke = 종가까지 너머(아니면 꼬리만 닿음) · back = 30분 안에 종가가 되돌아옴
struct Hit { i: usize, dir: i32, lv: Vec<(usize, f64)>, broke: bool, back: bool }
impl Hit {
    fn col(&self) -> Col { if self.dir < 0 { Col::Bad } else { Col::Good } }
    fn name(&self, dp: usize) -> String {
        let no: Vec<String> = self.lv.iter().map(|q| q.0.to_string()).collect();
        format!("{}{} {} {}", if self.dir < 0 { "지지" } else { "저항" }, no.join("·"), to_fixed(self.lv.last().unwrap().1, dp), match (self.broke, self.dir) { (false, _) => "닿음", (_, -1) => "깨짐 ↓", _ => "뚫음 ↑" })
    }
}
fn hits(c: &[Candle], sr: &[Sr]) -> Vec<Hit> {
    let mut out = vec![];
    for (i, q) in sr.iter().enumerate() {
        let (b, Some((sup, res))) = (&c[i], q) else { continue };
        if b.partial == Some(true) { continue; }
        for (dir, ls) in [(-1, sup), (1, res)] {
            let past = |x: &Candle, p: f64| if dir < 0 { x.close < p } else { x.close > p };
            let lv: Vec<(usize, f64)> = ls.iter().enumerate().map(|(k, p)| (k + 1, *p)).filter(|q| if dir < 0 { b.low <= q.1 } else { b.high >= q.1 }).collect();
            let (yes, no): (Vec<_>, Vec<_>) = lv.into_iter().partition(|q| past(b, q.1));
            for (lv, broke) in [(yes, true), (no, false)] {
                let Some(p) = lv.first().map(|q| q.1) else { continue };
                let back = broke && c[i + 1..].iter().take_while(|x| x.time <= b.time + 1800).any(|x| !past(x, p));
                out.push(Hit { i, dir, lv, broke, back });
            }
        }
    }
    out
}

struct D<'a> { g: &'a Geo, c: &'a [Candle], s0: usize, n: usize, m: &'a dyn Fn(&str, f64, u16) -> f64, v: Vec<Prim>, used: Vec<[f64; 4]> }
impl D<'_> {
    fn x(&self, i: usize) -> f64 { self.g.x_at(0) + (i as f64 - self.s0 as f64) * self.g.slot + self.g.bw / 2.0 }
    fn y(&self, p: f64) -> f64 { self.g.y_at(p) }
    fn r(&self) -> f64 { self.g.ml + self.g.cw }
    fn vis(&self, i: usize) -> bool { i >= self.s0 && i < self.s0 + self.n }
    fn line(&mut self, pts: Vec<[f64; 2]>, c: Col, a: f64, lw: f64, dash: Option<f64>) { self.v.push(Prim::Line { pts, c, a, lw, dash, clip: Clip::Plot }); }
    fn rect(&mut self, [x, y, w, h]: [f64; 4], c: Col, a: f64, rx: f64) { self.v.push(Prim::Rect { x, y, w, h, c, a, rx, clip: Clip::Plot }); }
    #[allow(clippy::too_many_arguments)]
    fn text(&mut self, x: f64, y: f64, s: &str, size: f64, wt: u16, c: Col, anchor: Anchor, halo: bool) { self.v.push(Prim::Text { x, y, s: s.into(), size, wt, c, a: 1.0, anchor, halo, clip: Clip::Plot }); }
    fn tri(&mut self, x: f64, y: f64, down: bool, c: Col) { let s = if down { 1.0 } else { -1.0 }; self.v.push(Prim::Fill { pts: vec![[x - 9.0, y - s * 6.3], [x + 9.0, y - s * 6.3], [x, y + s * 7.2]], c, a: 1.0, clip: Clip::Plot }); }
    /// 상자 [x0, y0, x1, y1] 가 이미 놓은 글에 안 닿나
    fn free(&self, b: [f64; 4], gap: f64) -> bool { !self.used.iter().any(|u| b[0] < u[2] + gap && b[2] > u[0] - gap && b[1] < u[3] + gap && b[3] > u[1] - gap) }
    /// 깨진 자리(bx, y) 가까이 봉·다른 글과 안 겹치는 자리에 알약
    fn pill(&mut self, bx: f64, y: f64, s: &str, c: Col, up: bool) {
        let w = (self.m)(s, 12.0, 700) + 14.0;
        let at = |cx: f64, cy: f64| [cx - w / 2.0, cy - 10.0, cx + w / 2.0, cy + 10.0];
        let mut best: Option<(f64, f64, f64)> = None;
        for dy in [16.0, 28.0, 44.0, 64.0, 88.0, 116.0] { for sg in [if up { -1.0 } else { 1.0 }, if up { 1.0 } else { -1.0 }] { for k in -40..=40 {
            let (cx, cy) = (bx + k as f64 * 12.0, y + sg * dy);
            let (b, cost) = (at(cx, cy), (k as f64 * 12.0).abs() + dy * 2.0);
            if best.is_some_and(|q| cost >= q.0) || b[0] < self.g.ml + 4.0 || b[2] > self.r() - 4.0 || b[1] < self.g.mt + 60.0 || b[3] > self.g.pb_price() || !self.free(b, 4.0) { continue; }
            if (self.s0..self.s0 + self.n).any(|i| { let (q, x) = (&self.c[i], self.x(i)); b[0] < x + self.g.slot / 2.0 && b[2] > x - self.g.slot / 2.0 && b[1] < self.y(q.low) + 34.0 && b[3] > self.y(q.high) - 16.0 }) { continue; }
            best = Some((cost, cx, cy));
        } } }
        let Some((_, cx, cy)) = best else { return }; // 빈 자리 없음 = 세모만
        let b = at(cx, cy);
        if (cx - bx).abs() > w / 2.0 || (cy - y).abs() > 30.0 { self.line(vec![[bx, y], [bx.clamp(b[0], b[2]), cy]], c, 0.55, 1.0, None); }
        self.used.push(b);
        self.rect([b[0], b[1], w, 20.0], c, 1.0, 5.0);
        self.text(cx, cy + 4.3, s, 12.0, 700, Col::OnFill, Anchor::Middle, false);
    }
}

/// 장면에 얹는다: 층 바탕 = 캔들 뒤 · 세모·라벨 = 맨 위. full = 이 tf 봉 전체 · c = 5분봉 전체 · k = 5분 묶음 수 · map = 1일 청산맵 응답
pub fn add(sc: &mut Scene, full: &[Candle], c: &[Candle], k: i64, map: Option<&Value>, m: &dyn Fn(&str, f64, u16) -> f64) {
    let Some(s0) = sc.candles.first().and_then(|a| full.iter().position(|c| c.time == a.time)) else { return };
    let n = sc.candles.len().min(full.len() - s0);
    let hist: Vec<(i64, &Value)> = map.and_then(|m| m["levels_history"].as_array()).into_iter().flatten()
        .filter_map(|h| Some(((iso_ms(h["levels_known_until"].as_str()?)? / 1000.0) as i64, h))).collect();
    let Some(t0) = hist.first().map(|q| q.0) else { return };
    let c = &c[c.partition_point(|b| b.time < t0)..];
    let sr = memo(&hist, c, map);
    let hs = hits(c, &sr);
    let at = |i: usize| { let t = crate::view::tft(k, c[i].time); full.partition_point(|b| b.time < t) }; // 5분봉 → 이 tf 봉
    let mk = || D { g: &sc.g, c: full, s0, n, m, v: vec![], used: vec![] };
    let (mut bg, mut top) = (mk(), mk());
    // 층 = 지지1·저항1·방향이 같은 봉끼리 한 조각
    let (mut h, mut dir, mut back, mut i0) = (0, 0, false, 0);
    let mut key = None;
    for i in 0..=c.len() {
        while h < hs.len() && hs[h].i < i { if hs[h].broke { (dir, back) = (hs[h].dir, hs[h].back); } h += 1; }
        let now = (i < c.len()).then(|| (dir, back, sr[i].as_ref()));
        if i > 0 && now == key { continue; }
        if let Some((dir, back, Some((sup, res)))) = key {
            let (j0, j1) = (at(i0), if i < c.len() { at(i) } else { full.len() });
            if j1 > s0 && j0 < s0 + n && j1 > j0 {
                let (x0, x1) = (bg.x(j0).max(bg.g.ml), if i == c.len() { bg.r() } else { bg.x(j1).min(bg.r()) });
                let col = if dir < 0 { Col::Bad } else { Col::Good };
                if let (true, Some(lo), Some(hi)) = (dir != 0, sup.first(), res.first()) { let (yl, yh) = (bg.y(*lo), bg.y(*hi)); bg.rect([x0, yh, x1 - x0, yl - yh], col, if back { 0.05 } else { 0.13 }, 0.0); }
                for (ls, col) in [(sup, Col::Good), (res, Col::Bad)] { for (q, p) in ls.iter().enumerate() {
                    let y = bg.y(*p);
                    bg.line(vec![[x0, y], [x1, y]], col, if q == 0 { 0.9 } else { 0.35 }, if q == 0 { 2.0 } else { 1.0 }, None); // 1번 = 굵게 · 2·3번 = 가늘게
                } }
            }
        }
        (i0, key) = (i, now);
    }
    // 라벨 = 뚫린 것 먼저 · 새것부터 열까지(빈 자리가 있을 때) · 나머지는 세모만
    let mut vis: Vec<&Hit> = hs.iter().filter(|q| top.vis(at(q.i))).collect();
    let cnt = |d: i32| vis.iter().filter(|q| q.broke && q.dir == d).map(|q| q.lv.len()).sum::<usize>();
    let s = format!("이 화면: 지지 {}개 깨짐 · 저항 {}개 뚫림", cnt(-1), cnt(1));
    vis.sort_by_key(|q| (!q.broke, std::cmp::Reverse(q.i)));
    for (j, q) in vis.iter().enumerate() {
        let x = top.x(at(q.i));
        let col = if q.broke { q.col() } else { Col::Muted };
        for l in &q.lv { let y = top.y(l.1); top.tri(x, y, (q.dir < 0) == q.broke, col); }
        if j < 10 { let y = top.y(q.lv.last().unwrap().1); top.pill(x, y, &q.name(sc.dp), col, q.dir < 0); }
    }
    top.text(top.r() - 12.0, top.g.pb_price() - 44.0, &s, 13.0, 700, Col::Ink, Anchor::End, true);
    let (bg, top) = (bg.v, top.v);
    sc.insert_before("fg", "brk_bg", bg);
    sc.add("brk", top);
}

/// 닫힌 봉의 지지·저항은 청산맵·봉이 바뀔 때만 다시 고른다(장마다 170봉 × 레벨 칸 전부를 훑지 않게) -- 형성 중 봉만 장마다
fn memo(hist: &[(i64, &Value)], c: &[Candle], map: Option<&Value>) -> Vec<Sr> {
    thread_local! { static M: std::cell::RefCell<(String, Vec<Sr>)> = const { std::cell::RefCell::new((String::new(), vec![])) }; }
    let closed = c.len() - c.last().is_some_and(|b| b.partial == Some(true)) as usize;
    let key = format!("{}|{:?}|{:?}|{closed}", map.map_or(&Value::Null, |m| &m["generated_at"]), c.first().map(|b| (b.time, b.open)), c[..closed].last().map(|b| (b.time, b.close)));
    let mut v = M.with(|m| {
        let mut m = m.borrow_mut();
        if m.0 != key { *m = (key, (0..closed).map(|i| sr_at(hist, c, i)).collect()); }
        m.1.clone()
    });
    v.extend((closed..c.len()).map(|i| sr_at(hist, c, i)));
    v
}

#[cfg(test)]
mod t {
    use super::*;
    use serde_json::json;
    fn bar(i: i64, o: f64, h: f64, l: f64, cl: f64) -> Candle { Candle { time: i * 300, open: o, high: h, low: l, close: cl, ..Default::default() } }
    fn lv(t: &str, sup: &[f64], res: &[f64]) -> Value {
        let f = |v: &[f64]| v.iter().map(|p| json!({"price": p, "weight_pct": 0.5})).collect::<Vec<_>>();
        json!({"warmed_up": true, "levels_known_until": t, "support_levels": f(sup), "resistance_levels": f(res), "heatmap_bins": []})
    }
    fn run(c: &[Candle], h: &[Value]) -> Vec<(usize, String, bool)> {
        let hist: Vec<(i64, &Value)> = h.iter().map(|h| ((iso_ms(h["levels_known_until"].as_str().unwrap()).unwrap() / 1000.0) as i64, h)).collect();
        let sr: Vec<Sr> = (0..c.len()).map(|i| sr_at(&hist, c, i)).collect();
        hits(c, &sr).iter().map(|q| (q.i, q.name(0), q.back)).collect()
    }
    #[test]
    fn labels_follow_the_screen_levels() {
        let h = [lv("1970-01-01T00:00:00+00:00", &[98.0, 96.0, 90.0], &[104.0, 106.0, 110.0]), lv("1970-01-01T01:00:00+00:00", &[94.0, 90.0, 88.0], &[99.0, 104.0, 106.0])];
        let mut c = vec![bar(0, 100.0, 100.5, 99.5, 100.0), bar(1, 100.0, 100.0, 97.5, 98.5), // 지지1(98) 꼬리만
            bar(2, 98.5, 98.5, 89.5, 89.8), // 남은 96·90 이 지지1·2 -- 둘 다 종가로 깨짐
            bar(3, 89.8, 97.0, 89.8, 96.5)]; // 96 위로 되돌아옴
        for i in 4..12 { c.push(bar(i, 96.5, 97.0, 96.0, 96.5)); }
        c.push(bar(12, 96.5, 100.0, 96.5, 99.5)); // 다음 정각의 저항1(99) 뚫음
        let want = [(1, "지지1 98 닿음", false), (2, "지지1·2 90 깨짐 ↓", true), (12, "저항1 99 뚫음 ↑", false)];
        assert_eq!(run(&c, &h).iter().map(|q| (q.0, q.1.as_str(), q.2)).collect::<Vec<_>>(), want);
        c.last_mut().unwrap().partial = Some(true); // 형성 중 봉으로는 안 정한다
        assert_eq!(run(&c, &h).len(), 2);
    }
}
