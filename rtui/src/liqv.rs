//! 풋프린트 카드 «청산» 보기(liq_profile.js setView("liq") · liq_tab.js build 배치) -- 보기 단추 «청산»을 누르면 차트 자리에 판 다섯:
//!   위 줄 = 남은 매물 일봉별(rem.rs) · 청산맵(liq.rs) / 아래 줄 = 오늘 누적 · 최대 고통 · 코인별 최대 고통(liqx.rs -- 혼자 뜨는 ?card=liqx 도 이 머리·자리).
//! 자리 = 원본 styles.css 를 헤드리스 1920 에서 잰 값(compare/liqv_layout.py → 시험 js_parity): .lq-cols 테 1·반지름 12 · 줄 사이·판 사이 1(바탕 = 선 색) ·
//!   위 줄 flex 1.25 · 아래 줄 flex 1(최소 330) · 판 flex 1.4·1.6 / 0.9·2.1·1.7(바탕 0 = 안쪽 여백 22 부터 · 남는 폭을 나눈다) · 판 안쪽 9 11 8 ·
//!   머리 = 제목 12.5 · 꼬리표 · 오른쪽 붙임 기간 단추(높이 26) 또는 글(높이 18) · 아래 5.
//! 누르기(원본 처리기): 남은 매물 기간 = 지도 기간도 같이 · 지도 기간 1일~1년 · 고통 주기. 자료는 feed.liq_view 가 묻는다(liq-tab 10분 · 지도 · all 10분 · 5분봉 30초).
//! 안 옮김: 지도 원천 «실측 7일»·«HL 고래»(단추 모양만) · 고른 기간 기억(localStorage) · 툴팁 · 좁은 화면(1100 이하 쌓기) · 점선 꼬리표 모서리 둥글기.
use crate::fp::{Clip, Col, Prim};
use crate::mt::{It, Measure};
use eframe::egui::{self, vec2, Pos2};

/// #lqTab 위 = 보기 단추 줄 위 + 45 = 차트 자리(tabs::ROW 44) + 1
pub const Y: f64 = 1.0;
const WINS: [u32; 6] = [7, 30, 60, 90, 180, 365];
const LAD: [(u32, &str); 9] = [(1, "1일"), (7, "7일"), (30, "30일"), (60, "60일"), (90, "90일"), (180, "180일"), (365, "1년"), (0, "실측 7일"), (0, "HL 고래")];
/// 범례 한 줄(.lq-b gap 5 + 10.5 × 1.4) -- 청산맵 범례는 1920 에서 한 줄
pub const LEG1: f64 = 5.0 + 10.5 * 1.4;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Hit { Win(u32), Lad(u32), Pp(&'static str) }

/// 판 하나: 상자 · 머리 높이
#[derive(Clone, Copy, Debug)]
pub struct P { pub r: [f64; 4], pub hh: f64 }
impl P {
    pub fn head(&self) -> [f64; 4] { [self.r[0] + 11.0, self.r[1] + 9.0, self.r[2] - 22.0, self.hh] }
    pub fn body(&self) -> [f64; 4] { [self.r[0] + 11.0, self.r[1] + 9.0 + self.hh + 5.0, self.r[2] - 22.0, self.r[3] - 9.0 - self.hh - 5.0 - 8.0] }
}
/// 한 줄(.lq-row gap 1): 판 바탕 크기 = 안쪽 여백 22(border-box flex-basis 0) + 남는 폭 × flex
fn row(x: f64, y: f64, w: f64, h: f64, grows: &[f64], seg: &[bool]) -> Vec<P> {
    let n = grows.len() as f64;
    let (free, sum) = (w - (n - 1.0) - 22.0 * n, grows.iter().sum::<f64>());
    let mut x = x;
    grows.iter().zip(seg).map(|(g, s)| { let pw = 22.0 + free * g / sum; let p = P { r: [x, y, pw, h], hh: if *s { 26.0 } else { 18.0 } }; x += pw + 1.0; p }).collect()
}
/// 아래 줄 세 판(오늘 누적 · 최대 고통 · 코인별)
pub fn bottom(x: f64, y: f64, w: f64, h: f64) -> Vec<P> { row(x, y, w, h, &[0.9, 2.1, 1.7], &[false, true, false]) }
/// .lq-cols(w×h · 테 1) 안 판 다섯: 남은 매물 · 청산맵 · 오늘 누적 · 최대 고통 · 코인별
pub fn layout(w: f64, h: f64) -> Vec<P> {
    let avail = h - 3.0;
    let bot = (avail / 2.25).max(330.0);
    let top = (avail - bot).max(0.0);
    let mut v = row(1.0, 1.0, w - 2.0, top, &[1.4, 1.6], &[true, true]);
    v.extend(bottom(1.0, 2.0 + top, w - 2.0, bot));
    v
}

thread_local! { static PHONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
/// 휴대폰 앱(rtapp)만 켠다 -- 판 머리를 줄인다(head)
pub fn set_phone(on: bool) { PHONE.with(|p| p.set(on)); }
pub enum Right { Seg(Vec<(String, bool, Option<Hit>)>), Small(String) }
/// 머리 한 줄: 그림(머리 상자 기준) · 점선 꼬리표 테(그림엔 없다) · 누르기 자리
pub struct Head { pub items: Vec<It>, pub dashed: Option<[f64; 4]>, /** 자리 · 단추 · 눌림 */ pub hits: Vec<([f64; 4], Hit, bool)> }
/// header(flex · 가운데 · 사이 7): h4 · .lq-tag(der·est·real) · 오른쪽 붙임 .lq-seg / small
pub fn head(w: f64, hh: f64, title: &str, tag: (&str, &str), right: Right, m: Measure) -> Head {
    let t = |x: f64, y: f64, s: &str, size: f64, wt: u16, mono: bool, c: Col, k: bool| It::T { x, y, s: s.into(), size, wt, mono, ls: 0.0, c, a: 1.0, k };
    let mut v = vec![t(0.0, (hh - 15.0) / 2.0, title, 12.5, 600, false, Col::Text, false)];
    let (tx, ty, tw) = (m(title, 12.5, 600, false) + 7.0, (hh - 18.0) / 2.0, m(tag.0, 10.0, 600, false) + 12.0);
    let real = tag.1 == "real";
    let narrow = PHONE.with(|p| p.get()); // 휴대폰 앱(판 폭 ~390 · set_phone): 꼬리표·누를 수 없는 단추·오른쪽 덧글을 뺀다(제목과 겹친다) -- 데스크톱은 좁은 판(오늘 누적 ~300)도 그대로
    let tag = if narrow { ("", "") } else { tag };
    if real && !narrow { v.push(It::B { x: tx, y: ty, w: tw, h: 18.0, c: Col::Neutral, a: 1.0, rad: 4.0, k: false }); }
    let dashed = if narrow { None } else if tag.1 == "est" { Some([tx, ty, tw, 18.0]) } else { v.push(It::O { x: tx, y: ty, w: tw, h: 18.0, lw: 1.0, c: Col::Neutral, a: if real { 1.0 } else { 0.26 }, rad: 4.0, k: false }); None };
    v.push(t(tx + 6.0, ty + 3.0, tag.0, 10.0, 600, false, if real { Col::OnFill } else { Col::Muted }, false));
    let mut hits = vec![];
    match right {
        Right::Seg(bs) => {
            let bs: Vec<_> = bs.into_iter().filter(|b| !narrow || b.2.is_some()).collect();
            let bw: Vec<f64> = bs.iter().map(|b| m(&b.0, 11.0, 600, true) + 18.0).collect();
            let sh = if narrow { 40.0 } else { 26.0 }; // 12-09 진단 P3: 휴대폰 = 기간 칩 높이 40(손가락 자리 · 판 머리 높이 hh 도 40 으로 받는다)
            let (sw, y) = (4.0 + bw.iter().sum::<f64>() + (bs.len() as f64 - 1.0), (hh - sh) / 2.0);
            v.push(It::B { x: w - sw, y, w: sw, h: sh, c: Col::White, a: 0.06, rad: 999.0, k: false });
            let mut x = w - sw + 2.0;
            for (b, bw) in bs.iter().zip(bw) {
                if b.1 { v.push(It::B { x, y: y + 2.0, w: bw, h: sh - 4.0, c: Col::White, a: 0.16, rad: 999.0, k: false }); }
                v.push(t(x + 9.0, y + (sh - 15.0) / 2.0, &b.0, 11.0, 600, true, if b.1 { Col::Text } else { Col::Muted }, false));
                if let Some(h) = b.2 { hits.push(([x, y + 2.0, bw, sh - 4.0], h, b.1)); }
                x += bw + 1.0;
            }
        }
        Right::Small(s) => if !s.is_empty() && !narrow { v.push(t(w - m(&s, 11.0, 400, false), (hh - 13.0) / 2.0, &s, 11.0, 400, false, Col::Muted, true)); },
    }
    Head { items: v, dashed, hits }
}

/// 판 i 의 머리(지금 상태로): 0 남은 매물 · 1 청산맵 · 2 오늘 누적 · 3 최대 고통 · 4 코인별
pub fn head_of(ch: &crate::Chart, i: usize, w: f64, m: Measure) -> Head {
    let f = &ch.feed;
    let pp = f.liqx.as_ref().map_or("24H", |x| x.pp);
    let seg = |v: Vec<(String, bool, Option<Hit>)>| Right::Seg(v);
    let (title, tag, right) = match i {
        0 => ("남은 매물 일봉별", ("파생·서술", "der"), seg(WINS.iter().map(|w| (if *w == 365 { "1년".into() } else { format!("{w}일") }, ch.rem.win == *w, Some(Hit::Win(*w)))).collect())),
        1 => ("청산맵", ("추정", "est"), seg(LAD.iter().map(|(d, s)| (s.to_string(), *d > 0 && f.liq_days == *d, Some(Hit::Lad(*d)).filter(|_| *d > 0))).collect())),
        2 => {
            let b = f.liq_tab.as_ref().map(|t| &t["band"]).filter(|b| b.is_object());
            let s = match (f.liq_tab.as_ref(), b) { (_, Some(b)) => format!("5분 누적 · 띠 = 지난 {}일", b["n"].as_i64().map_or_else(|| b["n"].to_string(), |v| v.to_string())), (Some(_), None) => "5분 누적 · 비교 띠는 기록 7일부터".into(), _ => "5분 누적".into() };
            ("오늘 누적", ("실측", "real"), Right::Small(s))
        }
        3 => ("최대 고통", ("추정", "est"), seg(crate::liqx::PERS.iter().map(|k| (crate::liqx::plab(k).to_string(), pp == *k, Some(Hit::Pp(k)))).collect())),
        _ => ("코인별 최대 고통", ("추정", "est"), Right::Small(if f.liqx.as_ref().is_some_and(|x| x.coins.is_some()) { format!("{} 주기 · 노란 칸 = 양방향 협공(둘 다 도달 50% 이상)", crate::liqx::plab(pp)) } else { String::new() })),
    };
    head(w, if matches!(right, Right::Seg(_)) { 26.0 } else { 18.0 }, title, tag, right, m)
}

/// liq_tab.js init 의 click: 남은 매물 기간 = 지도 기간도(WINS 는 다 LAD 안) · 지도 기간 · 고통 주기
pub fn press(ch: &mut crate::Chart, h: Hit) {
    match h {
        Hit::Win(w) => { ch.rem.win = w; ch.rem.rv = None; ch.feed.set_liq_days(w); }
        Hit::Lad(d) => ch.feed.set_liq_days(d),
        Hit::Pp(k) => if let Some(x) = ch.feed.liqx.as_mut() { x.pp = k; },
    }
    ch.feed.dirty = true;
}

/// 보기 켜고 끄기(setView) -- 켜면 아랫줄 자료 상태를 만든다(처음 기간 = 원본 기본 60일 · 7일 · 1일 주기)
pub fn set_on(ch: &mut crate::Chart, on: bool) {
    ch.feed.liq_view = on;
    if on {
        ch.feed.liqx.get_or_insert_with(|| crate::liqx::State::new("24H").unwrap());
        if ch.rem.win == 0 { ch.rem.win = 60; }
    }
    ch.feed.dirty = true;
}

/// 판 바탕(선 색 위 차트 바탕 · rad = 바깥 모서리) + 머리 · 누르기 → 누른 단추
pub fn frame(ch: &crate::Chart, ui: &egui::Ui, at: Pos2, cols: [f64; 4], ps: &[(usize, P)], rad: f32) -> Option<Hit> {
    let pa = ui.painter();
    let m = |s: &str, z: f64, wt: u16, mono: bool| if mono { pa.layout_no_wrap(s.to_owned(), crate::draw::mono(z as f32, wt), egui::Color32::WHITE).size().x as f64 } else { crate::draw::measure(pa, s, z, wt) };
    let rr = |r: [f64; 4]| egui::Rect::from_min_size(at + vec2(r[0] as f32, r[1] as f32), vec2(r[2] as f32, r[3] as f32));
    pa.rect_filled(rr(cols), rad, crate::draw::rgba(Col::SoftLine, 1.0));
    let (x1, y1) = (cols[0] + cols[2], cols[1] + cols[3]);
    let ir = (rad - 1.0).max(0.0) as u8;
    let click = ui.input(|i| if i.pointer.primary_clicked() { i.pointer.interact_pos() } else { None });
    let mut hit = None;
    let all = [-1e5, -1e5, 2e5, 2e5];
    HITS.with(|v| v.borrow_mut().clear());
    for (i, p) in ps {
        let r = p.r;
        let near = |a: f64, b: f64| (a - b).abs() < 2.0;
        let (l, t, rt, b) = (near(r[0], cols[0]), near(r[1], cols[1]), near(r[0] + r[2], x1), near(r[1] + r[3], y1));
        let cr = egui::CornerRadius { nw: if l && t { ir } else { 0 }, ne: if rt && t { ir } else { 0 }, sw: if l && b { ir } else { 0 }, se: if rt && b { ir } else { 0 } };
        pa.rect_filled(rr(r), cr, crate::draw::rgba(Col::ChartBg, 1.0));
        let hb = p.head();
        let h = head_of(ch, *i, hb[2], &m);
        let o = at + vec2(hb[0] as f32, hb[1] as f32);
        HITS.with(|v| v.borrow_mut().extend(h.hits.iter().map(|(r, b, on)| ([r[0] + o.x as f64, r[1] + o.y as f64, r[2], r[3]], match b { Hit::Win(w) => format!("Win:{w}"), Hit::Lad(d) => format!("Lad:{d}"), Hit::Pp(k) => format!("Pp:{k}") }, *on))));
        crate::draw::paint(pa, &crate::mt::prims(&h.items, &m), o, all, all, 1.0);
        if let Some(d) = h.dashed {
            let (x, y, w, hh) = (d[0] + 0.5, d[1] + 0.5, d[2] - 1.0, d[3] - 1.0);
            crate::draw::paint(pa, &[Prim::Dashed { pts: vec![[x, y], [x + w, y], [x + w, y + hh], [x, y + hh], [x, y]], c: Col::Neutral, a: 0.26, lw: 1.0, on: 3.0, off: 3.0, clip: Clip::No }], o, all, all, 1.0);
        }
        if let Some(q) = click {
            let (x, y) = ((q.x - o.x) as f64, (q.y - o.y) as f64);
            if let Some(b) = h.hits.iter().find(|(r, _, _)| x >= r[0] && x < r[0] + r[2] && y >= r[1] && y < r[1] + r[3]) { hit = Some(b.1); }
        }
        if let Some(q) = ui.input(|i| i.pointer.hover_pos()) {
            let (x, y) = ((q.x - o.x) as f64, (q.y - o.y) as f64);
            if h.hits.iter().any(|(r, _, _)| x >= r[0] && x < r[0] + r[2] && y >= r[1] && y < r[1] + r[3]) { ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand); }
        }
    }
    hit
}

thread_local! { static HITS: std::cell::RefCell<Vec<([f64; 4], String, bool)>> = const { std::cell::RefCell::new(Vec::new()) }; }
/// 시험(compare/liqv_e2e.py): 지난 장의 기간 단추 자리(화면 px) · 이름(Win:30 · Lad:7 · Pp:1W) · 눌림
pub fn test_hits() -> Vec<([f64; 4], String, bool)> { HITS.with(|v| v.borrow().clone()) }

/// 보기 한 장: at = .lq-cols 왼쪽 위 · w×h = 그 크기
pub fn ui(ch: &mut crate::Chart, ui: &mut egui::Ui, now: f64, at: Pos2, w: f64, h: f64) {
    let ps = layout(w, h);
    if let Some(hit) = frame(ch, ui, at, [0.0, 0.0, w, h], &ps.iter().copied().enumerate().collect::<Vec<_>>(), 12.0) { press(ch, hit); ui.ctx().request_repaint(); }
    let b = ps[0].body();
    let (top, lh) = ch.rem_top_lh(ui, now, b[2]);
    ch.rem_at(ui, now, at + vec2(b[0] as f32, b[1] as f32), b[2], b[3] - top - 5.0 - lh);
    let b = ps[1].body();
    ch.liq_at(ui, at + vec2(b[0] as f32, b[1] as f32), b[2], b[3] - LEG1);
    let bx: Vec<[f64; 4]> = ps[2..].iter().map(P::body).collect();
    ch.liqx_at(ui, now, at, [bx[0], bx[1], bx[2]]);
    ui.ctx().request_repaint_after(std::time::Duration::from_secs(5)); // liq_tab.js tick 5초
}

#[cfg(test)]
mod t {
    use super::*;
    use crate::mt::t::{actual, expected, lookup, pair, r4, show, TOL};
    use serde_json::Value;

    /// 정답지 = 진짜 index.html + 원본 styles.css + 원본 liq_tab.js 를 헤드리스 1920 에서 돌려 잰 것(compare/liqv_layout.py) --
    /// 경우 넷(원본 크기 · rtui 페이지 크기 · 아래 줄 최소 330 · 자료 있음): 판 다섯 상자 · 머리 상자 · .lq-b · .lq-d(남은 매물 = 지표 줄·범례 뺀 · 청산맵 = 범례 한 줄 뺀) ±0.07 ·
    /// 머리 글·칠·테 하나씩 짝(글 x ±0.6 -- 점선 꼬리표는 테로)
    #[test]
    fn js_parity() {
        let js: Value = serde_json::from_str(&std::fs::read_to_string(std::env::var("LIQV_JS").unwrap_or_else(|_| format!("{}/compare/fixture/liqv_js.json", env!("CARGO_MANIFEST_DIR")))).unwrap()).unwrap();
        let lx: Value = serde_json::from_str(&std::fs::read_to_string(format!("{}/compare/fixture/liqx_in.json", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap();
        let outs = js["out"].as_array().unwrap();
        const SECS: [&str; 5] = ["rem", "lad", "tod", "pain", "co"];
        let all: Vec<&Value> = outs.iter().flat_map(|o| SECS.iter().map(move |s| &o[*s]["dump"]).chain(["leg", "kpi"].into_iter().map(move |k| &o[k]))).collect();
        let none = Value::Array(vec![]);
        let m = lookup(&all, &none);
        let m3 = |s: &str, z: f64, wt: u16| m(s, z, wt, false);
        let mut n = 0;
        for (k, (c, o)) in js["cases"].as_array().unwrap().iter().zip(outs).enumerate() {
            let cols = r4(&o["cols"]);
            if k == 0 { assert!((r4(&o["tab"])[1] - crate::tabs::ROW - Y).abs() < TOL, "보기 자리 {:?}", o["tab"]); }
            let ps = layout(cols[2], cols[3]);
            let mut ch = crate::Chart::new(crate::feed::Feed::new("eth", "ETHUSDT", crate::feed::Source::Poll, crate::feed::Urls::default(), false), crate::default_cfg(12.0, 1838.0, 900.0, -540), Pos2::ZERO, egui::Color32::TRANSPARENT);
            set_on(&mut ch, true);
            ch.rem.win = c["win"].as_u64().unwrap() as u32;
            if let Some(d) = c["lad"].as_str().unwrap().parse::<u32>().ok() { ch.feed.liq_days = d; } else { ch.feed.liq_days = 999; }
            ch.feed.liqx.as_mut().unwrap().pp = crate::liqx::PERS.into_iter().find(|p| *p == c["pp"].as_str().unwrap()).unwrap();
            if c["data"] == true {
                ch.feed.liq_tab = Some(lx[0]["tab"].clone());
                ch.feed.liqx.as_mut().unwrap().on_all(Some(&lx[0]["all"].to_string()));
            }
            for (i, s) in SECS.iter().enumerate() {
                let d = &o[*s];
                let near = |a: [f64; 4], e: [f64; 4], what: &str| assert!(a.iter().zip(e).all(|(p, q)| (p - q).abs() < TOL), "경우 {k} {s} {what} {a:?} vs {e:?}");
                near(ps[i].r, r4(&d["p"]), "판");
                near(ps[i].head(), r4(&d["head"]), "머리");
                let b = ps[i].body();
                near(b, r4(&d["b"]), "몸");
                let lqd = match i {
                    0 => { let tab = ch.feed.liq_tab.as_ref(); let kp = crate::rem::kpi(tab, ch.rem.win, crate::liq::price(0.0, tab)); let top = crate::rem::kpi_h(&kp) + 5.0;
                           [b[0], b[1] + top, b[2], b[3] - top - 5.0 - crate::rem::legend(ch.rem.win, None, b[2], 0.0, &m3).1] }
                    1 => [b[0], b[1], b[2], b[3] - LEG1],
                    3 => [b[0] + 250.0, b[1], b[2] - 250.0, b[3]], // .lq-pain-side 236 + 14
                    4 => { let e = r4(&d["d"]); [b[0], b[1], e[2], b[3]] } // 사분면 폭 = 표 폭이 정함(liqx.rs 몫)
                    _ => b,
                };
                near(lqd, r4(&d["d"]), ".lq-d");
                let h = head_of(&ch, i, b[2], &m);
                assert_eq!(h.dashed.is_some(), d["tag"] == "dashed", "경우 {k} {s} 꼬리표 테 꼴 {}", d["tag"]);
                let mut items = h.items.clone();
                if let Some(q) = h.dashed { items.push(It::O { x: q[0], y: q[1], w: q[2], h: q[3], lw: 1.0, c: Col::Neutral, a: 0.26, rad: 4.0, k: false }); }
                let (act, _) = actual(&items, &m);
                let (exp, _) = expected(&d["dump"]);
                let (extra, miss, _) = pair(&act, &exp);
                assert!(extra.is_empty() && miss.is_empty(), "경우 {k} {s} 머리\n남은 rtui {}\n{}\n못 찾은 원본 {}\n{}", extra.len(), show(&extra), miss.len(), show(&miss));
                n += exp.len() + 4;
            }
        }
        assert!(n > 150, "{n}");
        eprintln!("liqv js_parity: 단위 {n}");
    }
    /// 누르기: 남은 매물 기간 = 지도 기간도 · 실측·HL 은 자리 없음 · 고통 주기
    #[test]
    fn press_syncs() {
        let mut ch = crate::Chart::new(crate::feed::Feed::new("eth", "ETHUSDT", crate::feed::Source::Poll, crate::feed::Urls::default(), false), crate::default_cfg(12.0, 1838.0, 900.0, -540), Pos2::ZERO, egui::Color32::TRANSPARENT);
        set_on(&mut ch, true);
        assert_eq!((ch.rem.win, ch.feed.liq_days, ch.feed.liqx.as_ref().unwrap().pp), (60, 7, "24H"));
        press(&mut ch, Hit::Win(30));
        assert_eq!((ch.rem.win, ch.feed.liq_days), (30, 30));
        press(&mut ch, Hit::Lad(1));
        assert_eq!((ch.rem.win, ch.feed.liq_days), (30, 1));
        press(&mut ch, Hit::Pp("1W"));
        assert_eq!(ch.feed.liqx.as_ref().unwrap().pp, "1W");
        let m = |s: &str, _z: f64, _wt: u16, _: bool| s.chars().count() as f64 * 7.0;
        assert_eq!(head_of(&ch, 1, 900.0, &m).hits.len(), 7);
        set_on(&mut ch, false);
        assert!(!ch.feed.liq_view && ch.feed.liqx.is_some());
    }
}
