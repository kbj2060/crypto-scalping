//! 풋프린트 카드 머리 보기·봉 단추(app.js renderChartWindowTabs · liq_profile.js setView 의 모양) -- 혼자 뜨는 풋프린트 페이지 맨 위 줄.
//!   보기 = [풋프린트][체결 버블][청산][틱] · 봉 = [5m][1d][전체▾] + «전체» 목록 [1m][30m][1h][4h](고른 칸이 목록 안이면 «전체» 자리가 그 이름으로 켜진다) · 선택 조각(::before) · 넓힌 창 = 조각 숨김.
//! 누르기(원본 처리기 그대로): 1m = setChartWindow(12, 1, m1) → fp1m.rs · 5m·30m·1h = setChartWindow(12, tfk) + 이동 되돌리기 → 기존 풋프린트 차트(feed 가 /api/footprint 를 바로 다시) · 1d·4h = fpd.rs(일봉·4시간봉 풋프린트 켜고 끄기) ·
//!   «전체» = 목록 열고 닫기(안에서 고르거나 바깥을 누르면 닫힘).
//! 자리·크기 = 원본 styles.css 를 헤드리스 크로미움에서 잰 값(compare/tabs_layout.py → 시험 js_parity): 칸 = 가장 넓은 칸에 맞춘 등폭(grid 1fr) · 칸 안쪽 13 · 트랙 안쪽 3 · 높이 32 ·
//!   두 묶음 사이 18 · 목록 = 오른쪽 끝 붙임 아래 6 · 안쪽 4 · 테 1 · 칸 27 · 간격 2.
//! 보기 «체결 버블» = bbm.rs · «청산» = liqv.rs · «틱» = tick.rs(모두 차트 자리 · 봉 줄 숨김 · 틱은 주문 층이 주문 칸 위로). 안 옮김: 목록 그림자 · 호버 글자 밝기 · 초점 테 · 전체화면 «보기 ▾»·«봉 ▾» 단추(fp-dd) · 좁은 화면 배치.
use crate::fp::Col;
use crate::mt::{It, Measure};
use std::cell::RefCell;

/// 원본 단추 차례(#chartWindowTabs: 줄 5m·1d·전체 · 목록 1m·30m·1h·4h)
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Win { M5, D1, M1, M30, H1, H4 }
const POP: [(Win, &str); 4] = [(Win::M1, "1m"), (Win::M30, "30m"), (Win::H1, "1h"), (Win::H4, "4h")];
const VIEWS: [(&str, &str); 4] = [("fp", "풋프린트"), ("bubble", "체결 버블"), ("liq", "청산"), ("tick", "틱")];
const H: f64 = 32.0;
/// 두 묶음 사이(.chart-head-left gap 18) · 줄 높이 + 차트까지(풋프린트 차트 상자를 이만큼 내린다)
const GAP: f64 = 18.0;
pub const ROW: f64 = 44.0;

pub struct Out { pub view: Vec<It>, pub win: Option<Vec<It>>, pub view_w: f64, pub win_w: f64, pub thumbs: [Option<[f64; 4]>; 2], pub hits: Vec<([f64; 4], Hit)> }
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Hit { View(&'static str), Win(Win), More, /** 전체화면 «보기 ▾»(1)·«봉 ▾»(2) 단추(fp-dd) */ Dd(u8) }

fn tw(m: Measure, s: &str, on: bool) -> f64 { m(s, 11.0, if on { 800 } else { 600 }, false) }
fn txt(v: &mut Vec<It>, x: f64, s: &str, on: bool, y: f64) { v.push(It::T { x, y, s: s.into(), size: 11.0, wt: if on { 800 } else { 600 }, mono: false, ls: 0.0, c: Col::White, a: if on { 1.0 } else { 0.72 }, k: false }); }
/// 트랙 한 줄: (글, 켜짐, «전체» 화살표) → (그림, 폭, 칸 폭)
fn track(m: Measure, bs: &[(String, bool, bool)]) -> (Vec<It>, f64, f64) {
    let cont = |(s, on, more): &(String, bool, bool)| tw(m, s, *on) + if *more { 14.0 } else { 0.0 };
    let cw = bs.iter().map(|b| cont(b) + 26.0).fold(0f64, f64::max);
    let w = 6.0 + bs.len() as f64 * cw;
    let mut v = vec![It::B { x: 0.0, y: 0.0, w, h: H, c: Col::White, a: 0.035, rad: 999.0, k: true }];
    for (i, b) in bs.iter().enumerate() {
        let x = 3.0 + i as f64 * cw + (cw - cont(b)) / 2.0;
        txt(&mut v, x, &b.0, b.1, 9.5);
        if b.2 { v.push(chev(x + tw(m, &b.0, b.1) + 4.0, if b.1 { 1.0 } else { 0.72 })); }
    }
    (v, w, cw)
}
/// «전체» 화살표 svg(10×10 · viewBox 12 · M2.5 4.5 6 8l3.5-3.5 · 굵기 1.8 · 불투명 .7 · 색 = 글자색)
fn chev(x: f64, a: f64) -> It {
    It::S { x, y: 11.0, w: 10.0, h: 10.0, vb: [12.0, 12.0], meet: true, a: 0.7, k: false,
            els: vec![crate::mt::El::Path { segs: vec![vec![[2.5, 4.5], [6.0, 8.0], [9.5, 4.5]]], c: Col::White, a, sw: 1.8, dash: None, ns: false }] }
}

/// 한 장: view = 켜진 보기 · on = 켜진 봉(None = 넓힌 창 · 어느 칸도 아님) · pop = «전체» 목록 열림
/// 펼친 목록이 열려 있나(page.rs 전체화면 Esc -- 원본 .dd-open 이면 Esc 가 그것만 닫는다)
pub fn pop_open() -> bool { ST.with(|s| { let s = s.borrow(); s.pop || s.dd != 0 }) }
/// 전체화면이면 보기·봉 줄 대신 «보기 ▾»·«봉 ▾» 단추(2051 fpDd*) -- 끌 때 펼침도 닫는다(4073 fpDdClose)
pub fn set_wide(on: bool) { ST.with(|s| { let mut s = s.borrow_mut(); s.wide = on; if !on { s.dd = 0; } }); }
pub fn build(view: &str, on: Option<Win>, pop: bool, m: Measure) -> Out {
    let vi = VIEWS.iter().position(|q| q.0 == view).unwrap_or(0);
    let (vv, vw, vcw) = track(m, &VIEWS.iter().enumerate().map(|(i, q)| (q.1.to_string(), i == vi, false)).collect::<Vec<_>>());
    let mut hits: Vec<([f64; 4], Hit)> = VIEWS.iter().enumerate().map(|(i, q)| ([3.0 + i as f64 * vcw, 3.0, vcw, 26.0], Hit::View(q.0))).collect();
    let mut thumbs = [Some([3.0 + vi as f64 * vcw, 3.0, vcw, 26.0]), None];
    if view != "fp" { return Out { view: vv, win: None, view_w: vw, win_w: 0.0, thumbs, hits }; } // 체결 버블·청산·틱 = 봉 줄 숨김
    let in_pop = POP.iter().find(|q| Some(q.0) == on);
    let bar = [("5m".to_string(), on == Some(Win::M5), false), ("1d".to_string(), on == Some(Win::D1), false), (in_pop.map_or("전체", |q| q.1).to_string(), in_pop.is_some(), true)];
    let (mut wv, ww, cw) = track(m, &bar);
    let idx = if in_pop.is_some() { 2 } else { [Win::M5, Win::D1].iter().position(|q| Some(*q) == on).unwrap_or(0) };
    if on.is_some() { thumbs[1] = Some([3.0 + idx as f64 * cw, 3.0, cw, 26.0]); }
    let ox = vw + GAP;
    for (i, h) in [Hit::Win(Win::M5), Hit::Win(Win::D1), Hit::More].into_iter().enumerate() { hits.push(([ox + 3.0 + i as f64 * cw, 3.0, cw, 26.0], h)); }
    if pop {
        let pw = 88f64.max(10.0 + POP.iter().map(|q| tw(m, q.1, Some(q.0) == on) + 24.0).fold(0f64, f64::max));
        let (x, y) = (ww - pw, 38.0);
        wv.push(It::B { x, y, w: pw, h: 124.0, c: Col::Rgb(46, 52, 62), a: 1.0, rad: 12.0, k: false }); // --panel-strong(원본 .92 → 불투명: 아래 잠금 단추가 메뉴 위로 비쳤다 · 12-09 진단 DP3)
        wv.push(It::O { x, y, w: pw, h: 124.0, lw: 1.0, c: Col::Line, a: 1.0, rad: 12.0, k: false });
        for (k, (w, s)) in POP.iter().enumerate() {
            let iy = y + 5.0 + k as f64 * 29.0;
            if Some(*w) == on { wv.push(It::B { x: x + 5.0, y: iy, w: pw - 10.0, h: 27.0, c: Col::White, a: 0.14, rad: 8.0, k: false }); }
            txt(&mut wv, x + 17.0, s, Some(*w) == on, iy + 7.0);
            hits.push(([ox + x + 5.0, iy, pw - 10.0, 27.0], Hit::Win(*w)));
        }
    }
    Out { view: vv, win: Some(wv), view_w: vw, win_w: ww, thumbs, hits }
}

// ── 페이지 ──
#[derive(Default)]
struct St { on: bool, pop: bool, /** 전체화면(page.rs set_wide) · 열린 펼침(0 없음 · 1 보기 · 2 봉) */ wide: bool, dd: u8, view: &'static str, /** 시험(test_hits): 지난 장의 누르기 자리(화면 px) */ hits: Vec<([f64; 4], String)>, /** 한 화면(page.rs): 줄 왼쪽 위 = 차트 상자 + 이것(없으면 차트 바로 위 ROW) */ off: Option<[f32; 2]>, /** 지난 장 줄 폭(보기 + 사이 + 봉) -- page.rs 잠금 단추 자리 */ row_w: f64 }
thread_local! { static ST: RefCell<St> = RefCell::new(St::default()); }
pub fn on() -> bool { ST.with(|s| s.borrow().on) && crate::cur(crate::slot::MAIN) }
/// 주문 층 숨김(원본 ordAltOn · #fpCard.lq-on): 0 = 아님 · 1 = 체결 버블·일봉이 덮음(층·위 줄 숨김 · 상태 줄은 남음) · 2 = 청산 보기(차트 상자째 숨김) -- 틱은 덮개지만 층이 그 위에 산다
pub fn alt() -> u8 { ST.with(|s| { let s = s.borrow(); if !s.on { 0 } else if s.view == "liq" { 2 } else if s.view == "bubble" || (s.view != "tick" && crate::fpd::on()) { 1 } else { 0 } }) }
/// 시험(compare/liqv_e2e.py): 보기·봉 단추 자리 · 이름(View:liq · Win:M5 · More)
pub fn test_hits() -> Vec<([f64; 4], String)> { ST.with(|s| s.borrow().hits.clone()) }
/// 혼자 뜨는 풋프린트 페이지(?card 없음 · 비교 캡처 아님)에서 켠다 -- 차트 상자를 줄 높이만큼 내린다
pub fn enable(ch: &mut crate::Chart) { ST.with(|s| s.borrow_mut().on = true); ch.origin.y += ROW as f32; }
/// 한 화면(page.rs): 줄 자리를 차트 상자 왼쪽 위에서 (dx, dy) -- 차트 상자는 그대로
pub fn place(dx: f32, dy: f32) { ST.with(|s| { let mut s = s.borrow_mut(); s.on = true; s.off = Some([dx, dy]); }); }
/// 지난 장 줄 폭(아직 안 그렸으면 0)
pub fn row_w() -> f64 { ST.with(|s| s.borrow().row_w) }

/// 1975 setChartWindow(12, k) + 1990 chartPanReset · 일봉 끄기(fp_daily.js 1146)
fn set_window(ch: &mut crate::Chart, k: i64, m1: bool, now: f64) {
    crate::fpd::set_on(false, crate::fpd::period(), &ch.feed.asset);
    let was = crate::fp1m::on();
    if m1 != was { crate::fp1m::set_on(m1); }
    let (a, api) = (ch.feed.asset.clone(), ch.feed.urls.api.clone());
    crate::fp1m::tick(now, &a, &api, &mut ch.feed.out); // 1991 refreshFootprint1m() 바로
    let v = &mut ch.view;
    v.fling = None;
    let changed = !(v.bars == 12.0 && v.tf_k == k && m1 == was);
    if changed { (v.bars, v.tf_k) = (12.0, k); }
    if v.pan_end.is_some() || v.pan_y != 0.0 || v.pan_right != 0.0 { v.reset(); }
    if changed { let w = ch.view.want_week(); ch.feed.kick_footprint(now, w); }
    ch.feed.dirty = true;
}

/// 단추 줄 + 누르기 · 일봉·4시간봉이 켜져 있으면 차트 자리에 fpd 를 그리고 true(부르는 쪽은 풋프린트를 안 그린다)
pub fn ui(ch: &mut crate::Chart, ui: &mut eframe::egui::Ui, now: f64) -> bool {
    use eframe::egui::{Id, LayerId, Order, vec2};
    let p = ui.ctx().layer_painter(LayerId::new(Order::Foreground, Id::unique("rtui_tabs")));
    let o = ch.origin + ST.with(|s| s.borrow().off).map_or(vec2(0.0, -ROW as f32), |d| vec2(d[0], d[1]));
    let measure = |s: &str, z: f64, wt: u16, _mono: bool| crate::draw::measure(&p, s, z, wt);
    let daily = crate::fpd::on();
    let on = if daily { Some(if crate::fpd::period() == "4h" { Win::H4 } else { Win::D1 }) }
             else if ch.view.bars > crate::view::FP_BARS { None } else if crate::fp1m::on() { Some(Win::M1) } else { Some(match ch.view.tf_k { 6 => Win::M30, 12 => Win::H1, _ => Win::M5 }) };
    let (pop, view) = ST.with(|s| { let s = s.borrow(); (s.pop, if s.view.is_empty() { "fp" } else { s.view }) });
    let out = build(view, on, pop, &measure);
    let (wide, dd) = ST.with(|s| { let s = s.borrow(); (s.wide, s.dd) });
    // 전체화면(2051): «보기 풋프린트 ▾»·«봉 5m ▾» 단추(.fp-dd · 높이 34 · 안쪽 14 · <i> 10.5px 600 흐림 · 사이 8 · <b> 12px 등폭 자간 .08em · 사이 8 · 화살표 10 · 단추 사이 8)
    //   누르면 그 아래 6(위 40)에 같은 탭 줄(.dd-open · 안쪽 4 · 테 1 · --panel-strong) · 단추 글 = 켜진 탭 글(넓힌 창 = «넓힘») · 보기가 풋프린트가 아니면 «봉» 단추 숨김(fpDdSync)
    let mut wd: Vec<(f64, f64, &str, String)> = vec![];
    if wide {
        let vi = VIEWS.iter().position(|q| q.0 == view).unwrap_or(0);
        let wl = match on { Some(w) => POP.iter().find(|q| q.0 == w).map_or(if w == Win::D1 { "1d" } else { "5m" }, |q| q.1), None => "넓힘" };
        let mb = |s: &str| p.layout_no_wrap(s.to_owned(), crate::draw::mono(12.0, 800), eframe::egui::Color32::WHITE).size().x as f64 + 0.96 * s.chars().count() as f64;
        let mut x = 0.0;
        for (i, b) in [("보기", VIEWS[vi].1.to_string()), ("봉", wl.to_string())].into_iter().enumerate() {
            if i == 1 && view != "fp" { break; }
            let w = 14.0 + measure(b.0, 10.5, 600, false) + 8.0 + mb(&b.1) + 8.0 + 10.0 + 14.0;
            wd.push((x, w, b.0, b.1)); x += w + 8.0;
        }
    }
    let row_w = if wide { wd.last().map_or(0.0, |d| d.0 + d.1) } else { out.view_w + out.win.as_ref().map_or(0.0, |_| GAP + out.win_w) };
    ST.with(|s| s.borrow_mut().row_w = row_w);
    // 누르기 자리: 전체화면 = 단추 둘 + 열린 펼침의 탭(펼침 자리 = 단추 왼쪽 + 2 · 위 42) · 아니면 줄 그대로
    let ddx = |k: u8| wd.get(k as usize - 1).map_or(0.0, |d| d.0);
    let hits: Vec<([f64; 4], Hit)> = if wide {
        let mut h: Vec<([f64; 4], Hit)> = wd.iter().enumerate().map(|(i, d)| ([d.0, 0.0, d.1, 34.0], Hit::Dd(i as u8 + 1))).collect();
        if dd == 1 { h.extend(out.hits.iter().filter(|q| matches!(q.1, Hit::View(_))).map(|(r, k)| ([r[0] + ddx(1) + 2.0, r[1] + 42.0, r[2], r[3]], *k))); }
        if dd == 2 { let sh = ddx(2) + 2.0 - (out.view_w + GAP); h.extend(out.hits.iter().filter(|q| !matches!(q.1, Hit::View(_))).map(|(r, k)| ([r[0] + sh, r[1] + 42.0, r[2], r[3]], *k))); }
        h
    } else { out.hits.clone() };
    ST.with(|s| s.borrow_mut().hits = hits.iter().map(|(r, h)| ([r[0] + o.x as f64, r[1] + o.y as f64, r[2], r[3]], match h { Hit::View(v) => format!("View:{v}"), Hit::Win(w) => format!("Win:{w:?}"), Hit::More => "More".into(), Hit::Dd(k) => format!("Dd:{k}") })).collect());
    let (press, click) = ui.input(|i| (if i.pointer.primary_pressed() { i.pointer.interact_pos() } else { None }, if i.pointer.primary_clicked() { i.pointer.interact_pos() } else { None }));
    let hit = |q: eframe::egui::Pos2| { let (x, y) = ((q.x - o.x) as f64, (q.y - o.y) as f64); hits.iter().find(|(r, _)| x >= r[0] && x < r[0] + r[2] && y >= r[1] && y < r[1] + r[3]).map(|h| h.1) };
    if let Some(q) = press { if pop && !matches!(hit(q), Some(Hit::More) | Some(Hit::Win(_))) { ST.with(|s| s.borrow_mut().pop = false); } } // 바깥 누르기 = 닫기
    // 2072 «.fp-dd 밖 누르기 = 펼침 닫기» -- ponytail: 원본은 «전체 ▾» 를 눌러도 펼침이 닫혀(목록째 숨음) 못 쓰던 것을 여기선 열어 둔다
    if let Some(q) = click { if dd != 0 && !matches!(hit(q), Some(Hit::Dd(_)) | Some(Hit::More)) { ST.with(|s| s.borrow_mut().dd = 0); } }
    if let Some(h) = click.and_then(hit) {
        match h {
            Hit::Dd(k) => ST.with(|s| { let mut s = s.borrow_mut(); s.dd = if s.dd == k { 0 } else { k }; s.pop = false; }),
            Hit::More => ST.with(|s| { let mut s = s.borrow_mut(); s.pop = !s.pop; }),
            Hit::Win(w) => {
                ST.with(|s| s.borrow_mut().pop = false);
                match w {
                    Win::M5 => set_window(ch, 1, false, now), Win::M30 => set_window(ch, 6, false, now), Win::H1 => set_window(ch, 12, false, now), Win::M1 => set_window(ch, 1, true, now),
                    Win::D1 | Win::H4 => { let per = if w == Win::H4 { "4h" } else { "1d" }; let was = daily && crate::fpd::period() == per; crate::fpd::set_on(!was, per, &ch.feed.asset); ch.feed.dirty = true; }
                }
            }
            Hit::View(v) => { ST.with(|s| { let mut s = s.borrow_mut(); s.view = v; s.pop = false; }); crate::bbm::set_on(v == "bubble"); crate::liqv::set_on(ch, v == "liq"); crate::tick::set_on(v == "tick"); ch.feed.dirty = true; } // liq_profile.js setView · 틱 = tick.rs
        }
        ui.ctx().request_repaint();
    }
    if ui.input(|i| i.key_pressed(eframe::egui::Key::Escape)) { ST.with(|s| { let mut s = s.borrow_mut(); s.pop = false; s.dd = 0; }); }
    if let Some(q) = ui.input(|i| i.pointer.hover_pos()) { if hit(q).is_some() { ui.ctx().set_cursor_icon(eframe::egui::CursorIcon::PointingHand); } }
    // 그리기: 트랙 → 조각 → 글(조각이 글 밑)
    let all = [-1e5, -1e5, 2e5, 2e5];
    let draw = |items: &[It], thumb: Option<[f64; 4]>, dx: f64, dy: f64, track: bool| {
        let at = o + vec2(dx as f32, dy as f32);
        let pr = crate::mt::prims(items, &measure);
        if track { crate::draw::paint(&p, &pr[..1], at, all, all, 1.0); }
        if let Some(t) = thumb { crate::draw::paint(&p, &[crate::fp::Prim::Rect { x: t[0], y: t[1], w: t[2], h: t[3], c: Col::White, a: 0.14, rx: 13.0, clip: crate::fp::Clip::No }], at, all, all, 1.0); }
        crate::draw::paint(&p, &pr[1..], at, all, all, 1.0);
    };
    if wide {
        let mut v: Vec<It> = vec![];
        for (i, d) in wd.iter().enumerate() {
            let open = dd == i as u8 + 1;
            v.push(It::T { x: d.0 + 14.0, y: 9.7, s: d.2.into(), size: 10.5, wt: 600, mono: false, ls: 0.0, c: Col::Muted, a: 1.0, k: false });
            let bx = d.0 + 14.0 + measure(d.2, 10.5, 600, false) + 8.0;
            v.push(It::T { x: bx, y: 8.8, s: d.3.clone(), size: 12.0, wt: 800, mono: true, ls: 0.96, c: Col::Text, a: 1.0, k: false });
            let (a, b) = if open { (7.5, 4.0) } else { (4.5, 8.0) };
            v.push(It::S { x: d.0 + d.1 - 24.0, y: 12.0, w: 10.0, h: 10.0, vb: [12.0, 12.0], meet: true, a: 1.0, k: false,
                           els: vec![crate::mt::El::Path { segs: vec![vec![[2.5, a], [6.0, b], [9.5, a]]], c: if open { Col::Text } else { Col::Muted }, a: 1.0, sw: 1.8, dash: None, ns: false }] });
        }
        draw(&v, None, 0.0, 0.0, true); // 첫 그림도 그린다(트랙 바탕 없음)
        let panel = |x: f64, w: f64| { let pv = vec![It::B { x, y: 40.0, w, h: 36.0, c: Col::Rgb(46, 52, 62), a: 1.0, rad: 18.0, k: false }, It::O { x, y: 40.0, w, h: 36.0, lw: 1.0, c: Col::Line, a: 1.0, rad: 18.0, k: false }];
                                      crate::draw::paint(&p, &crate::mt::prims(&pv, &measure), o, all, all, 1.0); };
        if dd == 1 { panel(ddx(1), out.view_w + 4.0); draw(&out.view, out.thumbs[0], ddx(1) + 2.0, 42.0, false); }
        if dd == 2 { if let Some(w) = &out.win { panel(ddx(2), out.win_w + 4.0); draw(w, out.thumbs[1], ddx(2) + 2.0, 42.0, false); } }
    } else {
        draw(&out.view, out.thumbs[0], 0.0, 0.0, true);
        if let Some(w) = &out.win { draw(w, out.thumbs[1], out.view_w + GAP, 0.0, true); }
    }
    if !daily && !matches!(view, "bubble" | "liq" | "tick") { return false; }
    let r = ui.ctx().content_rect();
    let (w, h) = if ch.fill { ((r.width() - 2.0 * ch.origin.x) as f64, (r.height() - ch.origin.y - 8.0) as f64) } else { (ch.cfg.w_all, ch.cfg.h_all) }; // 한 화면 = 차트 상자
    // 1단(split 0 · page.rs Narrow): 교체 영역 = 1초 수급 칸 위까지(fpRegion h = 상자 − 368 − 8 · fp.rs) -- 틱 보기만 상자 전체
    let h = if ch.cfg.split == 0.0 && view != "tick" { h - 376.0 } else { h };
    let pa = ui.painter();
    if ch.bg.a() > 0 { pa.rect_filled(pa.clip_rect(), 0.0, ch.bg); }
    let at = ch.origin;
    let y = crate::liqv::Y as f32;
    if view == "liq" { crate::liqv::ui(ch, ui, now, at + vec2(0.0, y), w, h - y as f64); } // #fpCard.lq-on = 차트·일봉 숨김(styles.css 3323)
    else if view == "tick" { crate::tick::ui(ch, ui, now, at, w, h); } // 틱 보기 = svg 상자 전체(fp_daily.js placeOverlay full)
    else if view == "bubble" { crate::bbm::ui(ch, ui, now, at, w, h); } else { crate::fpd::ui(ch, ui, now, at, w, h); } // 체결 버블 보기 = 일봉은 숨김(styles.css 2794)
    true
}

#[cfg(test)]
mod t {
    use super::*;
    use crate::mt::t::{actual, expected, lookup, pair, show, TOL};
    use serde_json::Value;
    fn fx(f: &str) -> Value { serde_json::from_str(&std::fs::read_to_string(format!("{}/compare/fixture/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap() }

    /// 정답지 = 진짜 index.html + 원본 styles.css 에서 원본 renderChartWindowTabs·setView 를 돌려 잰 것(compare/tabs_layout.py) --
    /// 덩이마다 글·칠·테 하나씩 짝(글 x ±0.6 · 나머지 ±0.07) · 화살표 svg 자리·색 · 선택 조각 자리·숨김 · 덩이 폭·자리 · 목록 자리
    #[test]
    fn js_parity() {
        let js = std::env::var("TABS_JS").map(|p| serde_json::from_str::<Value>(&std::fs::read_to_string(p).unwrap()).unwrap()).unwrap_or_else(|_| fx("tabs_js.json"));
        let outs = js["out"].as_array().unwrap();
        let all: Vec<&Value> = outs.iter().flat_map(|o| ["view", "win"].into_iter().filter_map(move |k| o.get(k))).collect();
        let none = Value::Array(vec![]);
        let m = lookup(&all, &none);
        let mut n = 0;
        for (k, (c, o)) in js["cases"].as_array().unwrap().iter().zip(outs).enumerate() {
            let on = if let Some(d) = c["daily"].as_str() { Some(if d == "4h" { Win::H4 } else { Win::D1 }) } else if c["zoom"] == true { None }
                     else if c["m1"] == true { Some(Win::M1) } else { Some(match c["k"].as_i64().unwrap() { 6 => Win::M30, 12 => Win::H1, _ => Win::M5 }) };
            let b = build(c["view"].as_str().unwrap(), on, c["pop"] == true, &m);
            let pv = crate::mt::t::r4(&o["page"]["view"]);
            for (nm, items, w, th) in [("view", Some(&b.view), b.view_w, b.thumbs[0]), ("win", b.win.as_ref(), b.win_w, b.thumbs[1])] {
                let d = &o[nm];
                let Some(items) = items else { assert!(d.is_null(), "입력 {k} {nm}: 원본은 보인다"); continue };
                assert!((w - d["w"].as_f64().unwrap()).abs() < TOL && (H - d["h"].as_f64().unwrap()).abs() < TOL, "입력 {k} {nm} 폭 {w}");
                // svg(화살표)는 따로: 원본 d 가 상대 명령(l)이라 mt 의 svg 비교 꼴에 안 맞는다
                let mut dd = d.clone();
                let svgs: Vec<Value> = std::mem::take(dd["svgs"].as_array_mut().unwrap());
                // 12-09 진단 DP3: 펼침 판 바탕만 일부러 불투명(원본 .92) -- 대조는 원본 값으로 되돌려 본다
                let plain: Vec<It> = items.iter().filter(|i| !matches!(i, It::S { .. })).cloned()
                    .map(|i| match i { It::B { x, y, w, h, c: Col::Rgb(46, 52, 62), a, rad, k } if a == 1.0 => It::B { x, y, w, h, c: Col::Rgb(46, 52, 62), a: 0.92, rad, k }, o => o }).collect();
                let (act, _) = actual(&plain, &m);
                let (exp, _) = expected(&dd);
                let (extra, miss, _) = pair(&act, &exp);
                assert!(extra.is_empty() && miss.is_empty(), "입력 {k} {nm}\n남은 rtui {}\n{}\n못 찾은 원본 {}\n{}", extra.len(), show(&extra), miss.len(), show(&miss));
                let mine: Vec<&It> = items.iter().filter(|i| matches!(i, It::S { .. })).collect();
                assert_eq!(mine.len(), svgs.len(), "입력 {k} {nm} svg 수");
                for (a, e) in mine.iter().zip(&svgs) {
                    let It::S { x, y, w, h, a: op, els, .. } = a else { unreachable!() };
                    let r = crate::mt::t::r4(&e["r"]);
                    let crate::mt::El::Path { a: ca, .. } = &els[0] else { unreachable!() };
                    let st = &e["els"][0];
                    assert!([*x, *y, *w, *h].iter().zip(r).all(|(p, q)| (p - q).abs() < TOL), "입력 {k} {nm} 화살표 자리 {:?} vs {r:?}", [x, y, w, h]);
                    assert!((op - e["a"].as_f64().unwrap()).abs() < 1e-9 && (ca - st["stroke"][3].as_f64().unwrap()).abs() < 1e-9 && st["sw"] == 1.8 && st["at"]["d"] == "M2.5 4.5 6 8l3.5-3.5", "입력 {k} {nm} 화살표 색 {e}");
                }
                let t = &d["thumb"];
                match th {
                    Some(r) => {
                        let e = [t["l"].as_f64().unwrap() + t["tx"].as_f64().unwrap(), t["t"].as_f64().unwrap(), t["w"].as_f64().unwrap(), t["h"].as_f64().unwrap()];
                        assert!(t["op"] == 1 && r.iter().zip(e).all(|(p, q)| (p - q).abs() < TOL) && t["bg"] == "rgba(255, 255, 255, 0.14)" && t["rad"] == "999px", "입력 {k} {nm} 조각 {r:?} vs {t}");
                    }
                    None => assert!(t["op"] == 0, "입력 {k} {nm} 조각은 숨어야 한다 {t}"),
                }
                n += exp.len() + svgs.len() + 1;
            }
            if let Some(pw) = o["page"]["win"].as_array() {
                assert!((pw[0].as_f64().unwrap() - pv[0] - b.view_w - GAP).abs() < TOL && pw[1] == o["page"]["view"][1], "입력 {k} 봉 줄 자리");
            }
            if let Some(pp) = o["pop"].as_array() { // 목록 = 봉 줄 오른쪽 끝 붙임 · 아래 6
                let pw = crate::mt::t::r4(&o["page"]["win"]);
                assert!((pp[0].as_f64().unwrap() + pp[2].as_f64().unwrap() - pw[0] - pw[2]).abs() < TOL && (pp[1].as_f64().unwrap() - pw[1] - 38.0).abs() < TOL, "입력 {k} 목록 자리");
            }
        }
        assert!(n > 100, "{n}");
        eprintln!("tabs js_parity: 단위 {n}");
    }
    /// 누르기 자리 = 그린 칸 · 목록은 열렸을 때만
    #[test]
    fn hits() {
        let m = |s: &str, _z: f64, wt: u16, _: bool| s.chars().count() as f64 * if wt > 700 { 7.0 } else { 6.5 };
        let b = build("fp", Some(Win::M5), false, &m);
        assert_eq!(b.hits.iter().filter(|h| matches!(h.1, Hit::Win(_) | Hit::More)).count(), 3);
        let b2 = build("fp", Some(Win::H1), true, &m);
        let h1 = b2.hits.iter().find(|h| h.1 == Hit::Win(Win::H1)).unwrap().0;
        assert!(h1[0] > b2.view_w + GAP && h1[1] == 38.0 + 5.0 + 2.0 * 29.0, "{h1:?}");
        assert!(build("bubble", Some(Win::M5), true, &m).win.is_none());
    }
}
