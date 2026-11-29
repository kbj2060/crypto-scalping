//! 알림 센터 «전진 검증 중» 아이스버그 칩(?card=ice) -- app.js renderIceChip 5634 · 칸 = 알림 센터 <dialog>(640) 안 section.nc-sec(폭 602 · 1920 화면).
//! 자료 = /api/iceberg?asset= 30초(5617 refreshIceberg · ETH·XRP 만 묻는다 · 숨으면 안 묻는다) · 받은 시각(_at)으로 나이를 늘린다(age_s + 흐른 초 > 120 = 멈춤).
//! 자리 = 진짜 index.html 의 알림 센터를 열고 원본 styles.css 로 헤드리스 크로미움에서 잰 값(compare/ice_js.mjs → ice_layout.py → 시험 js_parity).
//! 안 옮긴 것: 알림 센터의 다른 칸(판정 예정일·구독…) · 풋프린트 육각형(iceMarks) · 좁은 화면 폭.
//! ponytail: 받기 실패는 HTTP 코드 없이 «fetch_failed»(접착이 실패 응답을 None 으로 준다 -- 원본은 «HTTP 503» 꼴).
//! ponytail: 상태는 이 파일의 thread_local(acc.rs 와 같은 꼴) -- 공용 Feed 를 안 건드리려고.
use crate::feed::{Kind, Req};
use crate::fp::Col;
use crate::mt::{asc, cont, It, Measure};
use serde_json::Value;
use std::cell::RefCell;

pub const W: f64 = 602.0;
const POLL_MS: f64 = 30_000.0;
const ASSETS: [&str; 2] = ["eth", "xrp"]; // 5615 ICE_ASSETS

/// g = /api/iceberg 응답(+ _at = 받은 시각 ms) · now = Date.now()
pub struct In<'a> { pub g: Option<&'a Value>, pub now: f64 }

fn f(v: &Value) -> f64 { v.as_f64().unwrap_or(f64::NAN) }
fn jr(x: f64) -> f64 { (x + 0.5).floor() }
fn lu(x: f64) -> f64 { (x * 64.0).floor() / 64.0 }
/// 줄 상자 위 → 글 상자 위(반 행간 내림)
fn gt(top: f64, lh: f64, z: f64) -> f64 { top + ((lh - cont(z, false)) / 2.0).floor() }
fn t(v: &mut Vec<It>, x: f64, y: f64, s: impl Into<String>, z: f64, wt: u16, mono: bool, c: Col) { v.push(It::T { x, y, s: s.into(), size: z, wt, mono, ls: 0.0, c, a: 1.0, k: false }); }
/// 12px 문단 줄바꿈(한글은 글자 사이 · 줄 끝 빈칸은 폭에 안 셈)
fn wrap(s: &str, w: f64, m: Measure) -> Vec<String> {
    let ch: Vec<char> = s.chars().collect();
    let wd = |a: usize, mut b: usize| { while b > a && ch[b - 1] == ' ' { b -= 1; } m(&ch[a..b].iter().collect::<String>(), 12.0, 400, false) };
    let (mut out, mut a) = (vec![], 0);
    while a < ch.len() {
        let mut end = ch.len();
        if wd(a, end) > w {
            let mut best = None;
            for q in a + 1..ch.len() { if crate::mt::brk(ch[q - 1], ch[q]) { if wd(a, q) <= w { best = Some(q); } else { break; } } }
            end = best.unwrap_or(ch.len());
        }
        out.push(ch[a..end].iter().collect::<String>().trim_end().to_string());
        a = end;
        while a < ch.len() && ch[a] == ' ' { a += 1; }
    }
    out
}

/// 5634 renderIceChip → (그림, 칸 높이) -- 칸 = h3(14px · 줄 17.5) + 사이 8 + #ncIce(grid 사이 6)
pub fn card(i: &In, m: Measure) -> (Vec<It>, f64) {
    let mut v = vec![];
    t(&mut v, 0.0, gt(0.0, 17.5, 14.0), "전진 검증 중", 14.0, 600, false, Col::Text);
    let y0 = 25.5;
    let Some(g) = i.g else {
        // p.nc-empty: 바깥 여백 12(격자 안이라 안 겹침) + 안쪽 8
        t(&mut v, 0.0, y0 + 20.0, "불러오는 중… (스냅샷 · ETH 에서 30초마다)", 12.0, 400, false, Col::Muted);
        return (v, y0 + 20.0 + cont(12.0, false) + 20.0);
    };
    let ok = g["ok"] == true;
    let at = g["_at"].as_f64().unwrap_or(i.now);
    let age = if ok { f(&g["age_s"]) + (i.now - at) / 1000.0 } else { 0.0 };
    let stale = !ok || age > 120.0;
    let n: Value = if ok { g["n"].clone() } else { 0.into() };
    let target: Value = if ok { g["target"].clone() } else { 150.into() };
    let js = crate::srl::js;
    let xrp = ok && target.is_null();
    // 줄(.nc-ice-row flex baseline): strong 13 · 상태 11 · 오른쪽 b mono 13/1
    let (strong, st, right) = if xrp {
        ("칸별 아이스버그 · XRP", if stale { "멈춤" } else { "표시 전용" }, format!("24h {}건", g["events"].as_array().map_or(0, Vec::len)))
    } else { ("칸별 아이스버그", if stale { "멈춤" } else { "검증 중" }, format!("{}/{}", js(&n), js(&target))) };
    let bm = ((13.0 - cont(13.0, true)) / 2.0).floor() + asc(13.0, true);
    let base = asc(13.0, false).max(asc(11.0, false)).max(bm);
    let rh = (base - asc(13.0, false) + cont(13.0, false)).max(base - asc(11.0, false) + cont(11.0, false)).max(base - bm + 13.0);
    t(&mut v, 0.0, y0 + base - asc(13.0, false), strong, 13.0, 700, false, Col::Text);
    t(&mut v, m(strong, 13.0, 700, false) + 8.0, y0 + base - asc(11.0, false), st, 11.0, 700, false, if stale { Col::Amber } else { Col::Muted });
    let rw = m(&right, 13.0, 700, true);
    t(&mut v, W - rw, y0 + base - asc(13.0, true), right, 13.0, 700, true, Col::Text);
    let mut y = y0 + rh + 6.0;
    let para = |v: &mut Vec<It>, y: &mut f64, s: &str, c: Col| {
        let ls = wrap(s, W, m);
        for (k, l) in ls.iter().enumerate() { t(v, 0.0, gt(*y + 18.0 * k as f64, 18.0, 12.0), l.clone(), 12.0, 400, false, c); }
        *y += 18.0 * ls.len() as f64 + 6.0;
    };
    if xrp {
        para(&mut v, &mut y, "ETH 와 같은 정의를 XRP 0.0001 칸(1틱)에 적용 · 사전등록·판정 없음 · 신호·알림 아님.", Col::Muted);
        return (v, y - 6.0);
    }
    let pct = 100f64.min(jr(f(&n) / f(&target) * 100.0));
    v.push(It::B { x: 0.0, y, w: W, h: 4.0, c: Col::Muted, a: 0.2, rad: 2.0, k: false });
    v.push(It::B { x: 0.0, y, w: lu(W * pct / 100.0), h: 4.0, c: Col::Text, a: 0.7, rad: 0.0, k: true }); // 막대 안(overflow hidden)
    y += 4.0 + 6.0;
    para(&mut v, &mut y, &format!("같은 $0.1 칸에서 30초 동안 보이던 잔량의 2배 넘게 체결됐는데 칸이 버티고 다시 채워진 사건. 연구 28일 23건 · 15분 +7.6bp[2.6, 15.0] — 2026-10-16부터 {}건 모이면 판정합니다. 신호·알림 아님 · 풋프린트 육각형 = 최근 24시간 사건(초록 = 숨은 매수 · 빨강 = 숨은 매도).", js(&target)), Col::Muted);
    if stale {
        let s = if ok { format!("탐지기 {}초째 응답 없음", jr(age)) } else { format!("불러오기 실패: {}", g["reason"].as_str().map_or_else(|| js(&g["reason"]), String::from)) };
        para(&mut v, &mut y, &s, Col::Amber);
    }
    (v, y - 6.0)
}

/// 받아 둔 응답 · 마지막으로 물은 시각
#[derive(Default)]
pub struct Store { g: Option<Value>, asked: Option<f64> }
impl Store {
    pub fn tick(&mut self, now: f64, hidden: bool, api: &str, asset: &str, out: &mut Vec<Req>) {
        if hidden || !ASSETS.contains(&asset) || self.asked.is_some_and(|a| now - a < POLL_MS) { return; }
        self.asked = Some(now);
        out.push(Req::Get { kind: Kind::Ice, url: format!("{api}/api/iceberg?asset={asset}") });
    }
    pub fn on_get(&mut self, body: Option<&str>, now: f64) {
        let mut v = body.and_then(|b| serde_json::from_str::<Value>(b).ok()).filter(Value::is_object).unwrap_or_else(|| serde_json::json!({ "ok": false, "reason": "fetch_failed" }));
        v["_at"] = now.into();
        self.g = Some(v);
    }
}
thread_local! { static ST: RefCell<Option<Store>> = const { RefCell::new(None) }; }
/// ?card=ice 로 켠다(web.rs start)
pub fn start() { ST.with(|s| *s.borrow_mut() = Some(Store::default())); }
pub fn on() -> bool { ST.with(|s| s.borrow().is_some()) }
/// Feed::tick 의 이 카드 몫 -- 켜져 있으면 true
pub fn tick(now: f64, hidden: bool, api: &str, asset: &str, out: &mut Vec<Req>) -> bool { ST.with(|s| s.borrow_mut().as_mut().map(|st| st.tick(now, hidden, api, asset, out)).is_some()) }
pub fn on_get(body: Option<&str>, now: f64) { ST.with(|s| if let Some(st) = s.borrow_mut().as_mut() { st.on_get(body, now); }); }
/// 한 장(Chart::ui 에서) -- 칸 왼쪽 위 = origin · 폭 602
pub fn ui(ch: &mut crate::Chart, ui: &mut eframe::egui::Ui, now: f64) {
    let p = ui.painter();
    if ch.bg.a() > 0 { p.rect_filled(p.clip_rect(), 0.0, ch.bg); }
    let measure = |s: &str, z: f64, wt: u16, mono: bool| if mono { p.layout_no_wrap(s.to_owned(), crate::draw::mono(z as f32, wt), eframe::egui::Color32::WHITE).size().x as f64 } else { crate::draw::measure(p, s, z, wt) };
    ST.with(|s| {
        let b = s.borrow();
        let Some(st) = b.as_ref() else { return };
        let (items, h) = card(&In { g: st.g.as_ref(), now }, &measure);
        let v = crate::mt::prims(&items, &measure);
        crate::draw::paint(p, &v, ch.origin, [0.0, 0.0, W, h], [0.0, 0.0, W, h], 1.0);
    });
    ui.ctx().request_repaint_after(std::time::Duration::from_millis(1000)); // 나이(멈춤)가 흐른다
}

#[cfg(test)]
mod t {
    use super::*;
    use crate::mt::t::{actual, expected, lookup, pair, show};

    fn fx(f: &str) -> Value { serde_json::from_str(&std::fs::read_to_string(format!("{}/compare/fixture/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap() }

    /// 지금 화면의 실제 renderIceChip(compare/ice_js.mjs)이 지은 HTML 을 진짜 알림 센터 + 원본 styles.css 에서 잰 것(compare/ice_layout.py) -- 글·칠 하나씩 짝 · 칸 높이
    #[test]
    fn js_parity() {
        let inp = fx("ice_in.json");
        let js = std::env::var("ICE_JS").map(|p| serde_json::from_str::<Value>(&std::fs::read_to_string(p).unwrap()).unwrap()).unwrap_or_else(|_| fx("ice_js.json"));
        let cases = js["cases"].as_array().unwrap();
        let all: Vec<&Value> = cases.iter().collect();
        let whole = lookup(&all, &js["probe"]);
        // 접두 폭(줄바꿈 재기)은 글자 폭의 최빈값 합 -- 잰 글자 상자는 화소에 붙어 같은 «.» 가 2·3 으로 갈린다(mt 표는 처음 것을 쓴다)
        let mut freq: std::collections::HashMap<(char, u64), std::collections::HashMap<u64, usize>> = Default::default();
        for c in cases { for t in c["texts"].as_array().unwrap() { for q in t["ch"].as_array().into_iter().flatten() {
            let w = f(&q[1]);
            if w > 0.0 { *freq.entry((q[0].as_str().unwrap().chars().next().unwrap(), f(&t["size"]) as u64)).or_default().entry((w * 1000.0) as u64).or_default() += 1; }
        } } }
        let mode = |c: char, z: f64| freq.get(&(c, z as u64)).and_then(|h| h.iter().max_by_key(|q| (q.1, q.0)).map(|q| *q.0 as f64 / 1000.0));
        let m = |s: &str, z: f64, wt: u16, mono: bool| {
            let hit = all.iter().flat_map(|c| c["texts"].as_array().unwrap()).find(|t| t["s"] == s && f(&t["size"]) == z && t["mono"] == mono).map(|t| f(&t["r"][2]));
            hit.or_else(|| (!mono && s.chars().all(|c| mode(c, z).is_some())).then(|| s.chars().map(|c| mode(c, z).unwrap()).sum())).unwrap_or_else(|| whole(s, z, wt, mono))
        };
        let mut n = 0;
        for (k, (s, d)) in inp.as_array().unwrap().iter().zip(cases).enumerate() {
            let g = Some(&s["g"]).filter(|g| !g.is_null());
            let (items, h) = card(&In { g, now: f(&s["now"]) }, &m);
            let (act, _) = actual(&items, &m);
            let (exp, _) = expected(d);
            let (extra, miss, _) = pair(&act, &exp);
            assert!(extra.is_empty() && miss.is_empty(), "입력 {k}\n남은 rtui {}\n{}\n못 찾은 원본 {}\n{}", extra.len(), show(&extra), miss.len(), show(&miss));
            assert!((h - f(&d["h"])).abs() < 0.07 && f(&d["w"]) == W, "입력 {k} 높이 {h} vs {}", d["h"]);
            n += exp.len();
        }
        assert!(n >= 40, "{n}");
    }

    /// 30초 · 숨으면 · ETH·XRP 밖이면 안 묻는다 · 실패 = fetch_failed(받은 시각 실림)
    #[test]
    fn poll() {
        let mut s = Store::default();
        let mut o = vec![];
        s.tick(1e9, true, "", "eth", &mut o);
        s.tick(1e9, false, "", "sol", &mut o);
        assert!(o.is_empty());
        s.tick(1e9, false, "", "xrp", &mut o);
        assert_eq!(o, vec![Req::Get { kind: Kind::Ice, url: "/api/iceberg?asset=xrp".into() }]);
        s.tick(1e9 + 29_999.0, false, "", "xrp", &mut o);
        assert_eq!(o.len(), 1);
        s.on_get(None, 5.0);
        assert_eq!(s.g.as_ref().unwrap()["reason"], "fetch_failed");
        assert_eq!(s.g.as_ref().unwrap()["_at"], 5.0);
    }
}
