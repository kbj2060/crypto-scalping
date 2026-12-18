//! 주문 층 그리기·손(ord.rs 상태 위 · 한 화면 풋프린트 카드 · ?orders=1 일 때만): 원본 styles.css .fp-line-btn · .lt*(선 도구·들어간 선·초안·peg) · .entry-pop.pm-strip · .ord-stat 의 자리·색을 따라 그린다.
//! 손 = 원본 처리기와 같은 사건: 꼬리표·진입 단추·청산·초안 ✕ = 누르는 순간(pointerdown) · 나머지 단추 = 누르고 같은 자리에서 뗌(click) · 끌기 = 움직임 · 뗌 · 슬라이더 = 값이 바뀔 때마다(input) · Esc.
//!   누른 손(마우스·터치) = 접착 ord_pt(창 pointerdown 잡기 단계) · 터치는 pointerdown·touchstart 두 누름이 와서 한 번만 받는다 · 바깥 누름 = 진입 배지면 막대 열고 닫기(hitSvg) 아니면 닫기.
//!   키보드 = Tab·Shift+Tab 초점(그린 차례 ≈ 원본 DOM 차례 · 강조색 테) · Enter·Space = click detail 0 · 슬라이더 화살표·Home·End = 한 눈금 · 확인 상자는 «제자리로»에 초점.
//! 차트 끌기와 안 겹치게: 지난 장 단추 자리 위 누르기는 차트가 못 받는다(input 이 사건을 지운다 -- inp.rs 와 같은 꼴).
//! ponytail: 글꼴·여백은 원본 CSS 값을 옮겼지만 1px 대조는 안 했다(주문 동작 대조가 먼저) -- 자리를 맞출 때 compare/page_layout.py 에 #fpLineBtn·#lineTool .lt-tk·#ordStat 을 더한다.
use crate::draw::{fid, mono, rgba};
use crate::fp::Col;
use crate::ord::{self, St, line_fmt, nz, truthy};
use eframe::egui::{self, Align2, Color32, Event, FontId, Id, LayerId, Order, Painter, PointerButton, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};
use std::cell::RefCell;

#[derive(Clone, Debug, PartialEq)]
enum A { Toggle(&'static str), Pm, LtTag(&'static str), Go, X, Tx, Rr(f64), Slider(bool, [f32; 4]), LevAuto, Fold(bool), Taker(&'static str), Parked(i64), ParkedX(i64),
    AmTag(&'static str, Option<usize>), Act(bool, &'static str, Option<usize>), Cf(bool), DraftTag, DraftX, PegX, StatX, ECancel, Close(f64), Ep(&'static str, &'static str), EpLeg(&'static str, &'static str, usize), Box }
/// focus = 키보드 초점(Tab · 원본 단추 차례 ≈ 그린 차례) · down = 누른 자리(눌린 동안 -- 터치는 pointerdown·touchstart 가 둘 다 누름을 내 한 번만 받는다) · touch = 다음 누름이 터치(접착 ord_pt) · cfm = 지난 장 확인 상자
#[derive(Default)]
struct Ui { hits: Vec<(Rect, A)>, press: Option<(A, Pos2)>, drag: u8, focus: Option<A>, down: Option<Pos2>, touch: bool, cfm: bool }
thread_local! { static U: RefCell<Ui> = RefCell::new(Ui::default()); }
/// 12-15 사용자 «SLTP 주문창은 드래그로 위치 · 기본은 매수 vs 매도 힘 판 아래»: 선 주문 상자(데스크톱) -- 그린 자리 · 플롯 왼쪽 위 · 끌어 옮긴 자리(플롯 왼쪽 위 기준) · 잡은 점
#[derive(Clone, Copy, Default)]
struct Tb { rect: Option<Rect>, org: Pos2, user: Option<egui::Vec2>, grab: egui::Vec2 }
thread_local! { static TB: std::cell::Cell<Tb> = std::cell::Cell::new(Tb::default()); }
fn tb_on(q: Pos2) -> bool { TB.with(|c| c.get().rect.is_some_and(|r| r.contains(q))) }
/// 접착(index.html): 창 pointerdown(잡기 단계 -- 캔버스보다 먼저)의 pointerType(원본 linePt · entryPop touched 가 보는 것)
pub fn set_pt(pt: &str) { U.with(|u| u.borrow_mut().touch = pt == "touch"); }
/// 키보드로 누를 수 있는 것(원본 button·input · tabindex 0 span 도 초점은 받는다) -- 상자 바탕 빼고 전부
fn focusable(a: &A) -> bool { !matches!(a, A::Box) }
/// 초점 이름(슬라이더는 칸 자리를 빼고 -- 상자가 움직여도 같은 단추)
fn fkey(a: &A) -> String { match a { A::Slider(p, _) => format!("Slider({p})"), a => format!("{a:?}") } }
/// 키보드 Enter·Space(원본 click detail 0): 마우스와 다른 것 = 진입(두 번 확인) · 청산(src ep-key) · 꼬리표·span(✕·PEG·TAKER)·초안 ✕ 는 click 처리기가 없다(아무것도 안 함)
fn key_act(s: &mut St, a: A, now: f64) {
    match a {
        A::Go => s.go_click(0, now),
        A::Close(p) => s.close_click(p, 0, now),
        A::LtTag(_) | A::AmTag(..) | A::DraftTag | A::DraftX | A::Taker(_) | A::Tx | A::ParkedX(_) | A::Slider(..) | A::Box => {}
        a => click(s, a, now),
    }
}
/// 차트 svg 안 y(원본 #fpLineBtn 줄 가운데 = 지표 단추 줄 가운데 · 1920 실측 page 160 − 차트 위 136)
const ROW_DY: f32 = 24.0;
thread_local! { static ROW_ONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
/// 한 화면 1단(page.rs Narrow · 차트 mtTop 12 -- 2단 4): 줄 가운데 = subLegendY + 19 이 8 아래(원본 1440 실측 page 199 − 차트 위 168)
pub fn set_one(on: bool) { ROW_ONE.with(|c| c.set(on)); }
// 폰(rtapp): 선 주문 상자·MANAGE 막대·손절 확인을 차트 밖 «아래 판»으로 -- 차트가 낮아(260px) 상자가 선·꼬리표를 다 덮는다(12-08 실기). dock = 판이 놓일 칸(그 아래 끝에서 위로 쌓는다) · 데스크톱은 안 건다(None = 지금 그대로)
thread_local! { static DOCK: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) }; static DOCK_Y: std::cell::Cell<f32> = const { std::cell::Cell::new(0.0) }; static SHEET: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) }; }
pub fn set_dock(r: Option<Rect>) { DOCK.with(|c| c.set(r)); }
fn dock() -> Option<Rect> { DOCK.with(|c| c.get()) }
/// 지난 장 아래 판 자리(앱이 그 밑 카드·밀기가 누르기를 못 받게 덮는다)
pub fn sheet() -> Option<Rect> { if ord::on() { SHEET.with(|c| c.get()) } else { None } }
/// 아래 판 하나의 자리(높이 h) -- 먼저 잡은 판 위로 쌓인다 · dock 이 없으면 None
fn sheet_at(h: f32) -> Option<Rect> {
    let d = dock()?;
    let b = DOCK_Y.with(|c| c.get());
    let r = Rect::from_min_max(pos2(d.left() + 8.0, b - h), pos2(d.right() - 8.0, b));
    DOCK_Y.with(|c| c.set(r.top() - 6.0));
    SHEET.with(|c| c.set(Some(c.get().map_or(r, |q| q.union(r)))));
    Some(r)
}

/// 이번 장 손: 지난 장 자리로 누르기·끌기·뗌을 상태에 넘기고, 주문 층 위 사건은 지운다(아래 차트가 끌지 않게) -- 차트 ui 앞에서 부른다
pub fn input(ui: &egui::Ui, now: f64) {
    if !ord::on() { return; }
    let hits = U.with(|u| u.borrow().hits.clone());
    let at = |q: Pos2| hits.iter().rev().find(|(r, _)| r.contains(q)).map(|h| h.1.clone());
    let (evs, esc) = ui.input(|i| (i.events.clone(), i.key_pressed(egui::Key::Escape)));
    let mut eat = false;
    for ev in evs {
        match ev {
            Event::PointerButton { pos, button: PointerButton::Primary, pressed: true, .. } => {
                if U.with(|u| u.borrow().down.is_some()) { eat |= at(pos).is_some(); continue; } // 터치 = pointerdown + touchstart 두 번
                let h = at(pos);
                eat |= h.is_some() || U.with(|u| u.borrow().drag != 0);
                let touch = U.with(|u| { let mut u = u.borrow_mut(); u.down = Some(pos); u.focus = None; u.touch });
                ord::with(|s| down(s, h.clone(), pos, touch, now));
                U.with(|u| u.borrow_mut().press = h.map(|a| (a, pos)));
            }
            Event::PointerMoved(pos) => { let d = U.with(|u| u.borrow().drag); if d != 0 { eat = true; ord::with(|s| moved(s, d, pos, now)); } }
            Event::PointerButton { pos, button: PointerButton::Primary, pressed: false, .. } => {
                let Some(p0) = U.with(|u| u.borrow_mut().down.take()) else { eat |= at(pos).is_some(); continue };
                let (d, pr) = U.with(|u| { let mut u = u.borrow_mut(); (std::mem::take(&mut u.drag), u.press.take()) });
                if d != 0 { eat = true; ord::with(|s| match d { 1 => s.tag_up(true, now), 2 => s.armed_up(true), 3 => s.draft_up(true), _ => {} }); }
                let h = at(pos);
                if let Some((a, _)) = pr.filter(|p| Some(&p.0) == h.as_ref()) { eat = true; ord::with(|s| click(s, a, now)); }
                else if h.is_none() && d == 0 { // 문서 click: 차트 진입 배지(가격 칸 ±11px)면 막대 열고 닫기 · 아니면 닫기(entryPopClose)
                    let mv = (pos - p0).length() as f64;
                    ord::with(|s| if !s.badge(pos.x as f64, pos.y as f64, mv) { s.pop = None; });
                }
            }
            _ => {}
        }
    }
    keys(ui, now);
    if esc { ord::with(|s| s.esc()); }
    if eat { ui.ctx().input_mut(|i| i.events.retain(|e| !matches!(e, Event::PointerButton { .. } | Event::PointerMoved(_)))); ui.ctx().request_repaint(); }
    let hov = ui.input(|i| i.pointer.hover_pos());
    if let Some(a) = hov.and_then(at) { crate::shield(ui.ctx()); ui.ctx().set_cursor_icon(match a { A::LtTag(_) | A::AmTag(..) | A::DraftTag => egui::CursorIcon::ResizeVertical, A::Box => if tb_on(hov.unwrap()) { egui::CursorIcon::Grab } else { egui::CursorIcon::Default }, _ => egui::CursorIcon::PointingHand }); }
}
/// 키보드: Tab·Shift+Tab = 다음·앞 단추 · Enter·Space = 누름(click detail 0) · 슬라이더 = 화살표 한 눈금·Home·End -- 다른 입력칸(egui 글칸)에 초점이 있으면 손대지 않는다
fn keys(ui: &egui::Ui, now: f64) {
    use egui::Key;
    if ui.ctx().memory(|m| m.focused().is_some()) { return; }
    let hits: Vec<A> = U.with(|u| u.borrow().hits.iter().map(|h| h.1.clone()).filter(focusable).collect());
    let mut ks = vec![];
    ui.input(|i| for e in &i.events { if let Event::Key { key, pressed: true, modifiers, .. } = e { ks.push((*key, modifiers.shift)); } });
    let mut used = false;
    for (k, sh) in ks {
        let fi = U.with(|u| u.borrow().focus.as_ref().map(fkey)).and_then(|f| hits.iter().position(|h| fkey(h) == f));
        let f = fi.map(|i| hits[i].clone()); // 이번 장 자리(슬라이더 칸은 상자를 따라 움직인다)
        match k {
            Key::Tab if !hits.is_empty() => {
                let i = fi;
                let n = hits.len();
                let j = match (i, sh) { (None, false) => 0, (None, true) => n - 1, (Some(i), false) => (i + 1) % n, (Some(i), true) => (i + n - 1) % n };
                U.with(|u| u.borrow_mut().focus = Some(hits[j].clone())); used = true;
            }
            Key::Enter | Key::Space => if let Some(a) = f { ord::with(|s| key_act(s, a, now)); used = true; },
            Key::ArrowLeft | Key::ArrowRight | Key::ArrowUp | Key::ArrowDown | Key::Home | Key::End => if let Some(A::Slider(pct, _)) = f {
                ord::with(|s| { // input type=range: 한 눈금(step) · 끝
                    let (mn, mx, st) = rng(s, pct);
                    let v = if pct { s.pct } else { s.lev_eff() };
                    let nv = match k { Key::Home => mn, Key::End => mx, Key::ArrowLeft | Key::ArrowDown => v - st, _ => v + st }.clamp(mn, mx);
                    if pct { if nv != s.pct { s.pct_input(nv, now); } } else if nv != v { s.lev_input(nv, now); }
                });
                used = true;
            },
            _ => {}
        }
    }
    // 넘어간 손절 확인 상자가 막 떴으면 «제자리로»에 초점(1137 -- Enter 한 번에 감시 손절이 걸리지 않게)
    let cfm = ord::with(|s| s.edit.as_ref().is_some_and(|e| e.cfm) || s.draft.as_ref().is_some_and(|d| d.cfm)).unwrap_or(false);
    U.with(|u| { let mut u = u.borrow_mut(); if cfm && !u.cfm { u.focus = Some(A::Cf(false)); } u.cfm = cfm; });
    if used { ui.ctx().input_mut(|i| i.events.retain(|e| !matches!(e, Event::Key { key: egui::Key::Tab | egui::Key::Enter | egui::Key::Space | egui::Key::ArrowLeft | egui::Key::ArrowRight | egui::Key::ArrowUp | egui::Key::ArrowDown | egui::Key::Home | egui::Key::End, .. }))); ui.ctx().request_repaint(); }
}
/// 하네스: 키보드 초점 이름(없으면 빈 글)
pub fn focus_name() -> String { U.with(|u| u.borrow().focus.as_ref().map_or(String::new(), |a| format!("{a:?}"))) }
/// 지난 장 주문 층 단추 위인가(차트가 누르기를 안 받는다)
pub fn grabs(q: Pos2) -> bool { ord::on() && U.with(|u| { let u = u.borrow(); u.drag != 0 || u.hits.iter().any(|(r, _)| r.contains(q)) }) }

fn down(s: &mut St, h: Option<A>, q: Pos2, touch: bool, now: f64) {
    let y = q.y as f64;
    let mut d = 0;
    if matches!(h, Some(A::X | A::Tx | A::Rr(_) | A::Slider(..) | A::LevAuto | A::Fold(_) | A::Taker(_))) { s.pt = if touch { "touch" } else { "mouse" }.into(); } // 선 도구 안 누름 = linePt
    match h {
        Some(A::LtTag(k)) => { s.tag_down(k, y, touch, now); d = 1; }
        Some(A::AmTag(k, i)) => { s.armed_down(k, i, y, touch, now); d = 2; }
        Some(A::DraftTag) => { s.draft_down(y); d = 3; }
        Some(A::Go) => if touch { s.go_touch() } else { s.go(now) },
        Some(A::Close(p)) => s.pop_down(touch || dock().is_some(), Some(p), now), // 폰 판 = 마우스(PC 창)여도 누르는 순간 보내지 않는다(두 번 확인)
        Some(A::Ep(..) | A::EpLeg(..)) => s.pop_down(touch, None, now),
        Some(A::DraftX) => s.draft_x(),
        Some(A::Slider(pct, r)) => { slide(s, pct, r, q.x, now); d = if pct { 4 } else { 5 }; U.with(|u| u.borrow_mut().press = None); }
        Some(A::Box) if tb_on(q) => { TB.with(|c| { let mut t = c.get(); t.grab = q - t.rect.unwrap().min; c.set(t); }); d = 6; }
        _ => {}
    }
    U.with(|u| u.borrow_mut().drag = d);
}
fn moved(s: &mut St, d: u8, q: Pos2, now: f64) {
    match d {
        1 => s.tag_move(q.y as f64, now), 2 => s.armed_move(q.y as f64, now), 3 => s.draft_move(q.y as f64),
        6 => TB.with(|c| { let mut t = c.get(); t.user = Some(q - t.grab - t.org); c.set(t); }),
        4 | 5 => if let Some(r) = U.with(|u| u.borrow().hits.iter().find_map(|(_, a)| match a { A::Slider(p, r) if *p == (d == 4) => Some(*r), _ => None })) { slide(s, d == 4, r, q.x, now) },
        _ => {}
    }
}
/// 범위 입력: 칸(min·max·step) 위 값 → 바뀌면 input 처리기
fn slide(s: &mut St, pct: bool, r: [f32; 4], x: f32, now: f64) {
    let (mn, mx, st) = rng(s, pct);
    let f = ((x - r[0]) / r[2]).clamp(0.0, 1.0) as f64;
    let v = (mn + ((f * (mx - mn)) / st).round() * st).min(mn + ((mx - mn) / st).floor() * st);
    if pct { if v != s.pct { s.pct_input(v, now); } } else if v != s.lev_eff() { s.lev_input(v, now); }
}
fn rng(s: &St, pct: bool) -> (f64, f64, f64) { if pct { let m = s.max_pct(); (m.min(5.0), m, 5.0) } else { let lk = s.lev_locked().is_some(); (if lk { 1.0 } else { 5.0 }, s.lev_max, if lk { 1.0 } else { 5.0 }) } }
fn click(s: &mut St, a: A, now: f64) {
    match a {
        A::Go => s.go_click(1, now), // 마우스 = 위 누름이 보냈다(무시) · 터치 = 두 번 확인
        A::Close(p) => if dock().is_none() || s.close_arm(p, now) { s.close_click(p, 1, now) }, // 터치 뒤 click 만 · 폰 = 두 번(첫 누름은 «한 번 더»)
        A::Toggle(w) => s.toggle(w, now),
        A::Pm => s.pm_click(),
        A::X => s.x(false), A::Tx => s.x(true),
        A::Rr(r) => s.rr(r, now),
        A::LevAuto => s.lev_auto_click(now),
        A::Fold(f) => s.fold_click(f),
        A::Taker(k) => s.taker(k, 1, now),
        A::Parked(w) => s.parked_click(w, false), A::ParkedX(w) => s.parked_click(w, true),
        A::Act(add, k, i) => s.act(add, k, i, now),
        A::Cf(go) => s.cf(go),
        A::PegX => s.peg_x(),
        A::StatX => s.stat_x(),
        A::ECancel => s.entry_cancel(now),
        A::Ep(k, act) => { if let Some(pk) = s.pop.clone() { s.ep_line(k, act, &pk, now); } }
        A::EpLeg(act, k, i) => { if let Some(pk) = s.pop.clone() { s.ep_leg(act, k, i, &pk, now); } }
        _ => {}
    }
}

// ── 그리기 ──
/// top = 팝업 층(12-03 사용자 «팝업·드롭다운이 SLTP 선 뒤로 가린다»: MANAGE 막대·손절 확인·선 주문 상자는 선·꼬리표 위 Foreground 층 · 누르기도 먼저) · top_hits = 그 층 누르기 자리
/// ro = 읽기 전용(armed_view · 폰 잠금 중): 손잡이 점·«+ ✕» 없음
struct Pen<'a> { p: &'a Painter, hits: Vec<(Rect, A)>, top: Option<&'a Painter>, top_hits: Vec<(Rect, A)>, ro: bool }
impl<'a> Pen<'a> {
    /// 팝업 하나를 위 층에 그린다(누르기 자리도 위 층 몫으로)
    fn over(&mut self, f: impl FnOnce(&mut Pen<'a>)) {
        let mut q = Pen { p: self.top.unwrap_or(self.p), hits: std::mem::take(&mut self.top_hits), top: None, top_hits: vec![], ro: self.ro };
        f(&mut q);
        self.top_hits = q.hits;
    }
    fn w(&self, s: &str, f: &FontId) -> f32 { self.p.layout_no_wrap(s.to_owned(), f.clone(), Color32::WHITE).size().x }
    fn t(&self, at: Pos2, al: Align2, s: &str, f: FontId, c: Color32) { self.p.text(at, al, s, f, c); }
    fn hit(&mut self, r: Rect, a: A) { self.hits.push((r, a)); }
    /// 알약(테두리 = 글 색 · 바탕 = 차트 바탕 90%) -- 가운데 기준 · 반환 = 상자
    /// 들어간 손절·익절 꼬리표(.lt-tag.lt-mini · 1285 · styles.css 3216): 알약 · 안쪽 2|7|2|5 · 사이 3 · 손잡이 4×8(점 r1.1 · 3×3.7 칸 · .75) · 금액 700 11.5 등폭 ·
    ///   덧말(.lt-m) = «·» + 3 + 글 · 600 · .72 · 높이 19.8 · 칸 «+ ✕» 이 붙으면(has-acts) 오른쪽 모서리 각
    fn atag(&self, c: Pos2, main: &str, ms: &[&str], col: Color32, acts: bool) -> Rect { self.atag_d(c, main, ms, col, acts, false) }
    /// 꼬리표 폭(그리기 전에 자리를 잡을 때 -- 폰은 오른쪽 끝을 안 넘게 민다)
    fn atag_w(&self, main: &str, ms: &[&str]) -> f32 {
        let (f, fm) = (mono(11.5, 700), mono(11.5, 600));
        let dw = self.w("·", &fm);
        ms.iter().fold(1.0 + 5.0 + if self.ro { 2.0 } else { 4.0 + 3.0 } + self.w(main, &f), |w, m| w + (3.0 + dw + 3.0 + self.w(m, &fm))) + (7.0 + 1.0)
    }
    /// dashed = 초안(.lt-draft .lt-tag 끊긴 테 border-style dashed)
    fn atag_d(&self, c: Pos2, main: &str, ms: &[&str], col: Color32, acts: bool, dashed: bool) -> Rect {
        let (f, fm) = (mono(11.5, 700), mono(11.5, 600));
        let dw = self.w("·", &fm);
        let w = self.atag_w(main, ms);
        let r = Rect::from_center_size(c, vec2(w, 19.8));
        let cr = if acts { egui::CornerRadius { nw: 10, sw: 10, ne: 0, se: 0 } } else { egui::CornerRadius::same(10) };
        if dashed { self.p.rect_filled(r, cr, crate::draw::cover(0.9)); dash_rrect(self.p, r, 10.0, col, 3.0, 3.0); }
        else { self.p.rect(r, cr, crate::draw::cover(0.9), Stroke::new(1.0, col), StrokeKind::Inside); }
        let gx = r.left() + 6.0 + 1.5;
        if !self.ro { for dy in [1.85f32, 5.55] { self.p.circle_filled(pos2(gx, r.center().y - 4.0 + dy), 1.1, col.gamma_multiply(0.75)); } }
        let mut x = r.left() + if self.ro { 8.0 } else { 13.0 };
        self.t(pos2(x, r.center().y), Align2::LEFT_CENTER, main, f.clone(), col);
        x += self.w(main, &f);
        let dim = col.gamma_multiply(0.72);
        for m in ms {
            x += 3.0; self.t(pos2(x, r.center().y), Align2::LEFT_CENTER, "·", fm.clone(), dim); x += dw + 3.0;
            self.t(pos2(x, r.center().y), Align2::LEFT_CENTER, m, fm.clone(), dim); x += self.w(m, &fm);
        }
        r
    }
    /// 진입·대기 꼬리표(.lt-tag.en.lt-mini · 893 · 대기 728): 진입선 색 · 테 = 지정가(.lim) 실선 / 아니면 점선(dotted) · 손잡이 · 글 700 11.5 등폭 · 높이 19.8 ·
    ///   덧칸(kind · 앞마다 flex gap 3): 4 = 흐린 덧말(닿을 확률 · 누름 없음 · 반환 상자에 없음) · 0 PEG·TAKER · 3 = 그 바쁨(«…» · 폭은 글 그대로 -- ✕ 가 안 밀린다)(.lt-tkr 왼쪽 6 · 안쪽 1|7 · 테 1 · 10px 700 등폭 자간 .08em · 높이 15 · pg = 진입선 색 · 무장 = 채움) · 1 상자(.lt-unf 10px 700 · 테 55%) · 2 ✕(.lt-tx 왼쪽 4 · 안쪽 0|4 · 800)
    ///   x = 왼쪽 끝(center 면 가운데) · 반환 = (꼬리표 상자, 덧칸 상자들)
    fn etag(&self, x: f32, center: bool, y: f32, text: &str, ex: &[(String, u8, Color32, bool)], col: Color32, solid: bool) -> (Rect, Vec<Rect>) {
        let (f, fk) = (mono(11.5, 700), mono(10.0, 700));
        let ew = |q: &str, k: u8| 3.0 + match k { 0 | 3 => 6.0 + 8.0 + self.w(q, &fk) + 0.8 * q.chars().count() as f32 + 8.0, 1 => 6.0 + 8.0 + self.w(q, &fid(10.0, 700)) + 8.0, 4 => self.w("·", &mono(11.5, 600)) + 3.0 + self.w(q, &mono(11.5, 600)), _ => 4.0 + 4.0 + self.w(q, &mono(11.5, 800)) + 4.0 }; // 3 = .lt-mini flex gap(3216 -- 11-30 빠져 있어 덧칸마다 3px 좁았다)
        let w = 1.0 + 5.0 + 4.0 + 3.0 + self.w(text, &f) + ex.iter().map(|e| ew(&e.0, e.1)).sum::<f32>() + 7.0 + 1.0;
        let r = Rect::from_min_size(pos2(if center { x - w / 2.0 } else { x }, y - 9.9), vec2(w, 19.8));
        if solid { self.p.rect(r, 10.0, crate::draw::cover(0.9), Stroke::new(1.0, col), StrokeKind::Inside); } else { self.p.rect_filled(r, 10.0, crate::draw::cover(0.9)); dash_rrect(self.p, r, 10.0, col, 1.0, 1.5); }
        let gx = r.left() + 6.0 + 1.5;
        for dy in [1.85f32, 5.55] { self.p.circle_filled(pos2(gx, y - 4.0 + dy), 1.1, col.gamma_multiply(0.75)); }
        let mut cx = r.left() + 13.0;
        self.t(pos2(cx, y), Align2::LEFT_CENTER, text, f.clone(), col);
        cx += self.w(text, &f);
        let mut out = vec![];
        for (q, k, c, armed) in ex {
            let wq = ew(q, *k);
            if *k == 4 { // 덧말(.lt-m · atag_d 와 같은 꼴: «·» + 3 + 글 · 600 · .72) -- 12-06 지정가 «15분 안 닿을 확률»
                let (fm, dim) = (mono(11.5, 600), c.gamma_multiply(0.72));
                self.t(pos2(cx + 3.0, y), Align2::LEFT_CENTER, "·", fm.clone(), dim);
                self.t(pos2(cx + 3.0 + self.w("·", &fm) + 3.0, y), Align2::LEFT_CENTER, q, fm, dim);
                cx += wq; continue;
            }
            let b = match k { 2 => Rect::from_min_size(pos2(cx + 7.0, y - 8.0), vec2(wq - 7.0, 16.0)), _ => Rect::from_min_size(pos2(cx + 9.0, y - 7.5), vec2(wq - 9.0, 15.0)) };
            match k {
                0 | 3 => { if *armed { self.p.rect_filled(b, 7.5, *c); } else { self.p.rect_stroke(b, 7.5, Stroke::new(1.0, *c), StrokeKind::Inside); }
                       self.t(b.center(), Align2::CENTER_CENTER, if *k == 3 { "…" } else { q }, fk.clone(), if *armed { rgba(Col::OnFill, 1.0) } else { *c }); }
                1 => { self.p.rect_stroke(b, 7.5, Stroke::new(1.0, c.gamma_multiply(0.55)), StrokeKind::Inside); self.t(b.center(), Align2::CENTER_CENTER, q, fid(10.0, 700), *c); }
                _ => self.t(b.center(), Align2::CENTER_CENTER, q, mono(11.5, 800), *c),
            }
            out.push(b);
            cx += wq;
        }
        (r, out)
    }
    fn pill(&self, c: Pos2, s: &str, col: Color32, dashed: bool, armed: bool) -> Rect {
        let f = mono(11.5, 600);
        let r = Rect::from_center_size(c, vec2(self.w(s, &f) + 18.0, 23.0));
        self.p.rect(r, 11.5, if armed { col.gamma_multiply(0.25) } else { crate::draw::cover(0.9) }, Stroke::new(1.0, col.gamma_multiply(if dashed { 0.6 } else { 1.0 })), StrokeKind::Inside);
        self.t(r.center(), Align2::CENTER_CENTER, s, f, col);
        r
    }
}
/// 둥근 상자 테를 점선으로(CSS border dashed·dotted -- egui 에 없어 둘레 점을 이어 dashed_line) · 둥근 = 모서리 반지름(같음)
fn dash_rrect(p: &Painter, r: Rect, rad: f32, c: Color32, dash: f32, gap: f32) {
    let r = r.shrink(0.5);
    let rad = rad.min(r.width() / 2.0).min(r.height() / 2.0);
    let mut v = vec![];
    for (cx, cy, a0) in [(r.max.x - rad, r.min.y + rad, -90f32), (r.max.x - rad, r.max.y - rad, 0.0), (r.min.x + rad, r.max.y - rad, 90.0), (r.min.x + rad, r.min.y + rad, 180.0)] {
        for k in 0..=8 { let a = (a0 + 90.0 * k as f32 / 8.0).to_radians(); v.push(pos2(cx + rad * a.cos(), cy + rad * a.sin())); }
    }
    v.push(v[0]);
    p.add(egui::Shape::dashed_line(&v, Stroke::new(1.0, c), dash, gap));
}
fn hline(p: &Painter, x0: f32, x1: f32, y: f32, w: f32, c: Color32, dash: bool) {
    if x1 <= x0 { return; }
    if dash { p.add(egui::Shape::dashed_line(&[pos2(x0, y), pos2(x1, y)], Stroke::new(w, c), 5.0, 4.0)); } else { p.line_segment([pos2(x0, y), pos2(x1, y)], Stroke::new(w, c)); }
}

/// 한 장 그리기(차트 ui 뒤) -- o = 차트 svg 왼쪽 위(화면) · g = 지난 그림 자리 · clip = 그릴 칸(앱바 아래)
pub fn paint(ui: &egui::Ui, o: Pos2, g: Option<crate::LastGeo>, svg_w: f32, clip: Rect, now: f64) {
    if !ord::on() { return; }
    let p = ui.ctx().layer_painter(LayerId::new(Order::Middle, Id::unique("rtui_ord"))).with_clip_rect(clip);
    let tp = ui.ctx().layer_painter(LayerId::new(Order::Foreground, Id::unique("rtui_ord_top"))).with_clip_rect(dock().unwrap_or(clip));
    if let Some(d) = dock() { DOCK_Y.with(|c| c.set(d.bottom() - 8.0)); SHEET.with(|c| c.set(None)); }
    TB.with(|c| { let mut t = c.get(); t.rect = None; c.set(t); }); // 이번 장에 상자를 안 그리면 끌 것도 없다
    let mut pen = Pen { p: &p, hits: vec![], top: Some(&tp), top_hits: vec![], ro: false };
    let (tf, alt) = (crate::tick::frame(), crate::tabs::alt()); // 틱 보기 = 주문 칸 자리(ordFrame) · 체결 버블·청산·일봉 = 층 숨김(ordAltOn)
    ord::with(|s| {
        (s.alt, s.tick) = (alt > 0, tf.is_some());
        s.hide_ms = if dock().is_some() { 10000.0 } else { 1000.0 }; // 알림 자동 접힘: 데스크톱 1초(12-15 사용자) · 폰 앱은 그대로 10초
        if let Some((fg, px)) = tf { s.geo = Some(fg); if px > 0.0 { s.price = px; } }
        else if let Some(g) = g { s.geo = Some(geo_of(&g, o)); if g.cur > 0.0 { s.price = g.cur; } }
        s.tick(now);
        if let Some(g) = g.filter(|_| alt < 2) { draw(&mut pen, s, g, o, svg_w, now); } // 청산 보기 = 차트 상자째 숨김(#fpCard.lq-on)
        if let Some(r) = U.with(|u| u.borrow().focus.as_ref().map(fkey)).and_then(|f| pen.hits.iter().chain(&pen.top_hits).find(|h| fkey(&h.1) == f).map(|h| h.0)) { // :focus-visible(2px 강조색 · 2px 밖)
            tp.rect_stroke(r.expand(2.0), 6.0, Stroke::new(2.0, rgba(Col::Accent, 1.0)), StrokeKind::Outside);
        }
        if let Some(d) = s.next_due() { ui.ctx().request_repaint_after(std::time::Duration::from_millis((d - now).clamp(16.0, 60000.0) as u64)); }
        if s.taker_armed(now) || s.edit.as_ref().is_some_and(|e| e.ok_at != 0.0) { ui.ctx().request_repaint_after(std::time::Duration::from_millis(250)); }
    });
    let (mut hits, mut top) = (pen.hits, pen.top_hits);
    hits.sort_by_key(|h| !matches!(h.1, A::Box)); // 상자 바탕(누르기만 막음)은 맨 아래 -- 찾기는 뒤에서부터
    top.sort_by_key(|h| !matches!(h.1, A::Box));
    hits.extend(top); // 12-03 팝업 층 누르기가 선·꼬리표보다 먼저(위에 보이는 것을 누른다)
    U.with(|u| u.borrow_mut().hits = hits);
}

/// 층 그리기 자리: 5분 차트 상자 왼쪽 위(e0·f0 · 틱 보기여도 그 자리)·폭 · 층 자리(ordFrame: 5분 차트 또는 틱 주문 칸) 위·아래 · 플롯 왼·오른쪽 · 띠 오른쪽 끝 · 꼬리표 칸 왼쪽·가운데 · 색
struct Fr { pan: Option<Rect>, e0: f32, f0: f32, svg_w: f32, gy: ord::Geo, top: f32, bot: f32, l: f32, r: f32, rp: f32, x0: f32, cx: f32, good: Color32, bad: Color32, acc: Color32, amb: Color32, mu: Color32, tx: Color32 }
impl Fr {
    /// 값 → 화면 y(층 자리 안으로)
    fn cy(&self, v: f64) -> f32 { (self.gy.y_of(v) as f32).clamp(self.top, self.bot) }
    /// 플롯 폭 선의 왼쪽 시작 -- 왼쪽 위 판 둘(불투명)에 걸리는 높이면 판 오른쪽부터(12-15 사용자 «2개 창을 제일 위 레이어로» · 주문 층은 차트보다 위 층이라 선을 판 뒤에서 끊는다)
    fn lx(&self, y: f32) -> f32 { self.pan.filter(|q| y > q.top() && y < q.bottom()).map_or(self.l, |q| q.right()) }
}

/// 걸린 손절·익절 선 읽기 전용(12-18 펜 메모 «manage 를 눌러야 보이는 sltp 라인을 상시»): 주문 층은 지문을 풀어야 켜지므로, 꺼져 있는 동안 폰 앱이 계좌 응답만으로 그린다.
/// 금액·분할·겹침 정리 = 주문 층과 같은 셈(St::armed_tags) · 누르기 자리·요청 없음(여기서 만든 St 의 할 일은 보내지 않고 버린다) · 화면 밖 값은 선 없이 ↑↓ 꼬리표만(진입가 선과 같은 규칙)
pub fn armed_view(p: &Painter, o: Pos2, g: crate::LastGeo, svg_w: f32, acct: &serde_json::Value, asset: &str) {
    let mut s = St::new(asset, "", 0.0, &serde_json::Value::Null);
    s.acct = serde_json::json!({ "positions": acct["positions"], "bracket_armed": acct["bracket_armed"], "exec_symbols": acct["exec_symbols"], "exec_symbol": acct["exec_symbol"] }); // 체결·원장까지 장마다 베끼지 않게
    (s.price, s.geo) = (g.cur, Some(geo_of(&g, o)));
    if !s.armed_shown() { return; }
    let mut pen = Pen { p, hits: vec![], top: None, top_hits: vec![], ro: true };
    let fr = frame(&s, g, o, svg_w);
    if let Some(a) = s.armed() { armed(&mut pen, &s, &fr, a); }
}
fn geo_of(g: &crate::LastGeo, o: Pos2) -> ord::Geo { ord::Geo { ymax: g.ymax, ymin: g.ymin, mt: g.mt, pb: g.pb, ml: g.ml, cw: g.cw, e: o.x as f64, f: o.y as f64 } }

fn frame(s: &St, g: crate::LastGeo, o: Pos2, svg_w: f32) -> Fr {
    let gy = s.geo.unwrap();
    let (e, f) = (gy.e as f32, gy.f as f32);
    let (l, r) = (e + gy.ml as f32, e + (gy.ml + gy.cw) as f32);
    let x0 = l + (r - l) * 0.58;
    let pan = crate::ovl::board_bottom().filter(|_| !s.tick).map(|b| Rect::from_min_max(pos2(l + 6.0, f + (gy.mt + crate::ovl::board_top()) as f32), pos2(l + 6.0 + crate::dirb::W as f32, f + b as f32)));
    Fr { pan, e0: o.x, f0: o.y, svg_w, gy, top: f + gy.mt as f32, bot: f + gy.pb as f32, l, r,
                  rp: if s.tick { r } else { r.max(o.x + g.side_x as f32) }, // 틱 칸엔 5분 프로파일 띠가 없다
                  x0, cx: x0 + (r - x0) / 2.0,
                  good: rgba(Col::Good, 1.0), bad: rgba(Col::Bad, 1.0), acc: rgba(Col::Accent, 1.0), amb: rgba(Col::Amber, 1.0), mu: rgba(Col::Muted, 1.0), tx: rgba(Col::Text, 1.0) }
}

fn draw(pen: &mut Pen, s: &St, g: crate::LastGeo, o: Pos2, svg_w: f32, now: f64) {
    let fr = frame(s, g, o, svg_w);
    let ok = s.geo.is_some_and(|g| g.ok()) && !s.alt && s.coin_ok();
    // 폰: 차트 위 줄은 안 그린다(아래 도구 줄에 LONG·SHORT·청산·관리가 있다 -- 같은 단추가 차트를 가린다) · 관리 판만
    if !s.alt { if dock().is_none() { line_row(pen, s, g, &fr); } else if s.pop.is_some() { pen.over(|q| pop(q, s, Rect::NOTHING, s.price)); } }
    if !ok { status(pen, s, Rect::from_min_max(pos2(fr.l, fr.top), pos2(fr.r, fr.bot)), now); return; }
    parked(pen, s, &fr);
    if let Some(o) = s.peg.as_ref().filter(|_| s.peg_shown()) { peg_tag(pen, s, &fr, o); }
    if let Some(a) = s.armed() { armed(pen, s, &fr, a); }
    if let Some(d) = s.draft.as_ref().filter(|_| s.draft_shown()) { draft(pen, s, &fr, d); }
    if let Some(t) = s.tool.as_ref().filter(|_| s.tool_shown()) { line_tool(pen, s, &fr, t, now); }
    status(pen, s, Rect::from_min_max(pos2(fr.l, fr.top), pos2(fr.r, fr.bot)), now);
}

/// 차트 위 줄 [LONG | SHORT | MANAGE] -- 체결 버블·일봉이 덮으면 숨김(.fp-line-btn · fp-alt-on)
fn line_row(pen: &mut Pen, s: &St, g: crate::LastGeo, fr: &Fr) {
    let (good, bad, mu, tx) = (fr.good, fr.bad, fr.mu, fr.tx);
    let p = pen.p;
    let price = s.price;
    let cur = s.tool.as_ref().filter(|_| price > 0.0).map_or("", |t| St::line_side(t, price));
    let f12 = mono(12.0, 700);
    let lw = |t: &str| pen.w(t, &f12) + 2.4 * t.chars().count() as f32 + 54.0;
    let pm = s.pm_on();
    let pos = s.pos().cloned();
    let pnl = pos.as_ref().map(|q| { let en = s.entry_usdt(q, price); let sg = if St::pos_key(q).ends_with("SHORT") { -1.0 } else { 1.0 }; if price > 0.0 && en > 0.0 { (price - en) * nz(&q["qty"]).abs() * sg } else { 0.0 } }).unwrap_or(0.0);
    let pm_s = format!("MANAGE  {}${}", if pnl >= 0.0 { "+" } else { "−" }, crate::data::to_fixed(pnl.abs(), 2));
    let nosl = pos.as_ref().is_some_and(|q| { let b = &s.acct["bracket_armed"][St::pos_key(q)]; !(nz(&b["sl_price"]) > 0.0 && !truthy(&b["sl_off"])) });
    let ws = [lw("LONG"), lw("SHORT"), if pm { pen.w(&pm_s, &f12) + 40.0 + if nosl { 60.0 } else { 0.0 } } else { 0.0 }];
    let tw = ws[0] + ws[1] + 8.0 + if pm { ws[2] + 17.0 } else { 0.0 } + 12.0;
    let (mut x, ry) = (fr.e0 + (g.ml + g.cw / 2.0) as f32 - tw / 2.0 + 6.0, fr.f0 + ROW_DY + if ROW_ONE.with(|c| c.get()) { 8.0 } else { 0.0 });
    p.line_segment([pos2(x - 6.0, ry + 17.0), pos2(x - 6.0 + tw, ry + 17.0)], Stroke::new(1.0, rgba(Col::Line, 1.0)));
    for (k, w) in [("LONG", ws[0]), ("SHORT", ws[1])] {
        let rr = Rect::from_min_size(pos2(x, ry - 17.0), vec2(w, 34.0));
        let c = if k == "LONG" { good } else { bad };
        let on = cur == k;
        p.circle_filled(pos2(rr.left() + 23.0, ry), 3.0, c);
        pen.t(pos2(rr.left() + 34.0, ry), Align2::LEFT_CENTER, &k.chars().map(|ch| ch.to_string()).collect::<Vec<_>>().join("\u{200A}"), f12.clone(), if on { c } else { mu });
        if on { p.rect_filled(Rect::from_min_size(pos2(rr.left() + 12.0, ry + 15.0), vec2(w - 24.0, 2.0)), 1.0, c); }
        pen.hit(rr, A::Toggle(k));
        x += w + 8.0;
    }
    if !pm { return; }
    p.line_segment([pos2(x + 4.0, ry - 9.0), pos2(x + 4.0, ry + 9.0)], Stroke::new(1.0, rgba(Col::Line, 1.0)));
    x += 17.0;
    let rr = Rect::from_min_size(pos2(x, ry - 17.0), vec2(ws[2], 34.0));
    pen.t(pos2(rr.left() + 12.0, ry), Align2::LEFT_CENTER, "MANAGE", f12.clone(), if s.pop.is_some() { tx } else { mu });
    let mw = pen.w("MANAGE  ", &f12);
    pen.t(pos2(rr.left() + 12.0 + mw, ry), Align2::LEFT_CENTER, &pm_s[8..], f12.clone(), if pnl >= 0.0 { good } else { bad });
    if nosl { pen.t(pos2(rr.left() + 12.0 + pen.w(&pm_s, &f12) + 8.0, ry), Align2::LEFT_CENTER, "손절 없음", fid(11.0, 700), bad); }
    if dock().is_some() { let c = pos2(rr.right() - 14.0, ry + 1.0); p.add(egui::Shape::convex_polygon(vec![c + vec2(-4.0, -2.5), c + vec2(4.0, -2.5), c + vec2(0.0, 3.0)], mu, Stroke::NONE)); } // 폰: ▾ 글자가 글꼴에 없다
    else { pen.t(pos2(rr.right() - 14.0, ry), Align2::CENTER_CENTER, "▾", fid(11.0, 700), mu); }
    pen.hit(rr, A::Pm);
    if s.pop.is_some() { pen.over(|q| pop(q, s, rr, price)); }
}

/// 꼬리표(진입·손절·익절·지정가·초안)에 그리는 덧말: «15분 37%» → «15m touch 37%»(24h 도 같은 꼴 -- 12-06 펜 메모 «15분 내 닿을 확률 → 15m touch») -- 정답지와 맞대는 ord.rs reach_span 글은 짧은 그대로
fn reach_long(rs: &str) -> String {
    rs.replacen("15분 ", "15m touch ", 1).replacen("24h ", "24h touch ", 1)
}

/// 세워 둔 추가 진입 대기
fn parked(pen: &mut Pen, s: &St, fr: &Fr) {
    let (x0, r, acc) = (fr.x0, fr.r, fr.acc);
    for t in s.parked.iter().filter(|t| t.placed && t.entry > 0.0 && t.asset == s.asset) {
        let y = fr.cy(t.entry);
        hline(pen.p, x0, r, y, 1.0, acc.gamma_multiply(0.8), t.stop_p);
        let lbl = format!("{} 추가{} {}", if t.add_side == "SHORT" { "SHORT" } else { "LONG" }, if t.stop_p { " 감시" } else { "" }, line_fmt(t.entry));
        let rs = reach_long(&s.reach_span(t.entry));
        let ex: Vec<(String, u8, Color32, bool)> = (!rs.is_empty()).then(|| (rs, 4, acc, false)).into_iter().chain([("✕".into(), 2, acc, false)]).collect();
        let (rr, xs) = pen.etag(x0 + (r - x0) * 0.3, true, y, &lbl, &ex, acc, true); // 728 .lt-tag.en.lt-mini.lim.wait-c
        pen.hit(rr, A::Parked(t.wid1()));
        pen.hit(xs[0], A::ParkedX(t.wid1()));
    }
}

/// peg 꼬리표
fn peg_tag(pen: &mut Pen, s: &St, fr: &Fr, o: &ord::Peg) {
    let acc = fr.acc;
    let lbl = format!("peg {} {}/{} {} · {}  {}", if o.side == "LONG" { "롱" } else { "숏" }, ord::num_str(o.filled), ord::num_str(o.qty), s.unit(), if o.price > 0.0 { format!("USDC {}", line_fmt(o.price)) } else { "걸리는 중".into() }, if o.action.is_empty() { "✕" } else { "…" });
    let w = pen.w(&lbl, &fid(12.0, 600)) + 18.0;
    let rr = Rect::from_min_size(pos2(fr.r - 10.0 - w, fr.cy(s.price) - 12.0), vec2(w, 24.0));
    pen.p.rect(rr, 7.0, crate::draw::cover(0.9), Stroke::new(1.0, acc), StrokeKind::Inside);
    pen.t(rr.center(), Align2::CENTER_CENTER, &lbl, fid(12.0, 600), acc);
    pen.hit(rr, A::PegX);
}

/// 들어간 선(s.armed() = 키 · 포지션 · 무장 · 방향)
fn armed(pen: &mut Pen, s: &St, fr: &Fr, (key, pos, b, side): (String, serde_json::Value, serde_json::Value, String)) {
    let (l, r, rp, cx, good, bad, amb, mu) = (fr.l, fr.r, fr.rp, fr.cx, fr.good, fr.bad, fr.amb, fr.mu);
    let p = pen.p;
    let ph = dock().is_some();
    let ed = s.edit.as_ref().filter(|e| s.adrag || e.busy || e.cfm);
    let en = nz(&pos["entry_price"]) / St::armed_basis(&b, 1.0);
    let sgn = if side == "SHORT" { -1.0 } else { 1.0 };
    let adding = s.tool.as_ref().is_some_and(|t| t.add && !t.placed);
    let ye = fr.cy(en);
    if !pen.ro { hline(p, fr.lx(ye), rp, ye, 1.0, fr.acc.gamma_multiply(0.8), false); } // 읽기 전용 = 앱이 진입가 선을 따로 긋는다
    if !adding {
        // 선·띠(제자리) → 꼬리표(겹침 정리 뒤 자리 · 1338)
        let at = s.armed_tags();
        for k in ["tp", "sl"] {
            if truthy(&b[format!("{k}_off")]) { continue; }
            let col = if k == "tp" { good } else { bad };
            let mine: Vec<&ord::ATag> = at.iter().filter(|t| t.k == k).collect();
            let far = if (k == "tp") == (sgn > 0.0) { mine.iter().map(|t| t.v).fold(f64::MIN, f64::max) } else { mine.iter().map(|t| t.v).fold(f64::MAX, f64::min) };
            if !mine.is_empty() && !ph { let y1 = fr.cy(far); p.rect_filled(Rect::from_min_max(pos2(r - 7.0, y1.min(ye)), pos2(r, y1.max(ye))), 0.0, col.gamma_multiply(0.7)); }
            for t in mine.iter().filter(|t| !pen.ro || t.off.is_empty()) { hline(p, fr.lx(fr.cy(t.v)), rp, fr.cy(t.v), 1.5, if t.cross { amb } else { col }, true); }
        }
        let acts_on = !pen.ro && !s.acts_hidden();
        let tags: Vec<(Rect, &'static str, Option<usize>, Color32)> = at.iter().map(|t| {
            let col = if t.cross { amb } else if t.k == "tp" { good } else { bad };
            let rl = if ph { String::new() } else { reach_long(&t.reach) }; // 폰: 닿을 확률 덧말은 뺀다(칩 + «+ ✕» 가 플롯 안에 들어가게)
            let ms: Vec<&str> = [t.pc.as_deref().unwrap_or(""), t.st.as_str(), rl.as_str()].into_iter().filter(|m| !m.is_empty()).collect();
            let main = format!("{}{}", t.off, t.amt);
            let w = pen.atag_w(&main, &ms);
            let x = if ph { cx.min(r - 6.0 - if acts_on { 2.0 * ACT_PH } else { 0.0 } - w / 2.0).max(l + 4.0 + w / 2.0) } else { cx };
            (pen.atag(pos2(x, t.y as f32), &main, &ms, col, acts_on), t.k, t.i, col)
        }).collect();
        let busy = s.edit.as_ref().is_some_and(|e| e.busy);
        for (rr, k, i, _) in &tags { if !busy && !s.tool_blocks_armed() { pen.hit(fat(*rr), A::AmTag(k, *i)); } }
        if acts_on { tag_acts(pen, s, fr, &key, &b, &tags); }
        if let Some(ce) = ed.filter(|q| q.cfm) {
            let i = ce.sli;
            if let Some((rr, ..)) = tags.iter().find(|t| t.1 == "sl" && t.2 == i) { pen.over(|q| cfm(q, &side, ce.sl, *rr, fr.top, fr.bot, fr.e0 + fr.svg_w)); }
        }
    }
    let (nt, nb) = s.anote.clone();
    if !nt.is_empty() { pen.t(pos2(fr.x0 + 6.0, (ye + 16.0).min(fr.bot - 14.0)), Align2::LEFT_CENTER, &nt, fid(11.0, 600), if nb { bad } else { mu }); }
}

/// 폰: ✕ 를 선 둘로(앱의 본문 글꼴 부분집합에 ✕·▾ 가 없어 네모로 나온다)
fn cross(p: &Painter, c: Pos2, col: Color32) {
    let st = Stroke::new(1.6, col);
    p.line_segment([c + vec2(-4.5, -4.5), c + vec2(4.5, 4.5)], st);
    p.line_segment([c + vec2(4.5, -4.5), c + vec2(-4.5, 4.5)], st);
}
/// 폰: 들어간 선 칩 «+ ✕» 한 칸 폭
const ACT_PH: f32 = 38.0;
/// 폰: 누르기 자리를 위아래로 넓힌다(꼬리표 높이 19.8 은 손가락에 좁다 · 그림은 그대로) -- 데스크톱은 그대로
fn fat(r: Rect) -> Rect { if dock().is_some() { r.expand2(vec2(0.0, 7.0)) } else { r } }
/// 칩 «+ ✕»: 칩 오른쪽에 이어 붙은 캡슐 [+ │ ✕](.lt-acts · 시안 A 11-13): 테 = 칩 색 · 왼쪽 테 없음(칩 오른쪽 테가 칸막이) · 오른쪽 끝 둥근 · 칸 26(안쪽 7 · 끝 칸 오른쪽 10) ·
///   칸 사이 = 칩 색 35% · 아이콘 9×9(viewBox 24 · 굵기 2.8 · M12 5v14M5 12h14 / M6 6l12 12M18 6L6 18) · 막힘 .4 · 두 번 누르기 무장 = «지우기?» 빨강 채움 11px 700
fn tag_acts(pen: &mut Pen, s: &St, fr: &Fr, key: &str, b: &serde_json::Value, tags: &[(Rect, &'static str, Option<usize>, Color32)]) {
    let p = pen.p;
    for (rr, k, i, col) in tags {
        let n = St::legs(b, k).map_or(1, |l| l.len());
        let dis = s.acts_dis(key, k, *i);
        let id = match i { None => format!("{k}:off:{key}"), Some(i) => format!("leg:rm:{k}:{i}:{key}") };
        let arm = s.ep_arm == id;
        let c = if dis { col.gamma_multiply(0.4) } else { *col };
        let (h, top) = (rr.height(), rr.top());
        let cw = if dock().is_some() { ACT_PH } else { 26.0 }; // 폰 = 손가락 폭
        let xw = if arm { pen.w("지우기?", &fid(11.0, 700)) + 20.0 } else { cw };
        let aw = if n < 4 { cw } else { 0.0 };
        let cap = Rect::from_min_size(pos2(rr.right() - 1.0, top), vec2(aw + xw + 1.0, h));
        let rad = (h / 2.0).round() as u8;
        let cr = egui::CornerRadius { nw: 0, sw: 0, ne: rad, se: rad };
        p.rect(cap, cr, crate::draw::cover(0.9), Stroke::new(1.0, *col), StrokeKind::Inside);
        let ic = |p: &Painter, ctr: Pos2, plus: bool, c: Color32| {
            let (k, st) = (9.0 / 24.0, Stroke::new(2.8 * 9.0 / 24.0, c));
            let q = |x: f32, y: f32| pos2(ctr.x + (x - 12.0) * k, ctr.y + (y - 12.0) * k);
            if plus { p.line_segment([q(12.0, 5.0), q(12.0, 19.0)], st); p.line_segment([q(5.0, 12.0), q(19.0, 12.0)], st); }
            else { p.line_segment([q(6.0, 6.0), q(18.0, 18.0)], st); p.line_segment([q(18.0, 6.0), q(6.0, 18.0)], st); }
        };
        let mut x = rr.right();
        if n < 4 {
            let a = Rect::from_min_size(pos2(x, top), vec2(cw, h));
            ic(p, a.center(), true, c);
            if !dis { pen.hit(fat(a), A::Act(true, k, None)); }
            x += cw;
            p.line_segment([pos2(x - 0.5, top + 1.0), pos2(x - 0.5, top + h - 1.0)], Stroke::new(1.0, col.gamma_multiply(0.35)));
        }
        let a = Rect::from_min_size(pos2(x, top), vec2(xw, h));
        if arm {
            p.rect_filled(a.shrink(1.0), egui::CornerRadius { nw: 0, sw: 0, ne: rad.saturating_sub(1), se: rad.saturating_sub(1) }, fr.bad);
            pen.t(pos2(a.left() + 10.0, a.center().y), Align2::LEFT_CENTER, "지우기?", fid(11.0, 700), rgba(Col::OnFill, 1.0));
        } else { ic(p, if cw > 26.0 { a.center() } else { pos2(a.left() + 7.0 + 4.5, a.center().y) }, false, c); }
        if !dis { pen.hit(fat(a), A::Act(false, k, *i)); }
    }
}

/// 선 초안
fn draft(pen: &mut Pen, s: &St, fr: &Fr, d: &ord::Draft) {
    let (l, r, mu) = (fr.l, fr.r, fr.mu);
    let p = pen.p;
    let price = s.price;
    let y = fr.cy(d.level);
    let col = if d.cfm { fr.amb } else if d.leg == "sl" { fr.bad } else { fr.good };
    hline(p, fr.lx(y), r, y, 1.5, col.gamma_multiply(0.7), true);
    let name = if d.leg == "sl" { "손절" } else { "익절" };
    let dp = if price > 0.0 { (d.level / price - 1.0) * 100.0 } else { 0.0 };
    let dcx = l + (r - l) * 0.58 + (r - l) * 0.21;
    let ph = dock().is_some();
    let rs = if ph { String::new() } else { reach_long(&s.reach_span(d.level)) };
    let ms: Vec<&str> = if rs.is_empty() { vec![] } else { vec![rs.as_str()] };
    let main = format!("{name} 초안 {} · {}{}%", line_fmt(d.level), if dp >= 0.0 { "+" } else { "−" }, crate::data::to_fixed(dp.abs(), 2));
    let dcx = if ph { let w = pen.atag_w(&main, &ms); dcx.min(r - 34.0 - w / 2.0).max(l + 4.0 + w / 2.0) } else { dcx };
    let rr = pen.atag_d(pos2(dcx, y), &main, &ms, col, false, true); // 1074 .lt-draft .lt-tag.lt-mini(점선 테)
    if !d.busy && !d.cfm { pen.hit(fat(rr), A::DraftTag); }
    let xr = Rect::from_min_size(pos2(rr.right() + 4.0, y - 11.0), vec2(22.0, 22.0));
    p.circle(xr.center(), 10.0, crate::draw::cover(0.9), Stroke::new(1.0, mu));
    pen.t(xr.center(), Align2::CENTER_CENTER, "✕", fid(10.0, 700), mu);
    pen.hit(if ph { xr.expand(7.0) } else { xr }, A::DraftX);
    let nt = s.draft_note();
    if !nt.is_empty() { pen.t(pos2(rr.left(), if y + 26.0 <= fr.bot { y + 18.0 } else { y - 18.0 }), Align2::LEFT_CENTER, &nt, fid(11.0, 600), if d.err.is_empty() { mu } else { fr.bad }); }
    if d.cfm { pen.over(|q| cfm(q, &d.side, d.level, rr, fr.top, fr.bot, fr.e0 + fr.svg_w)); }
}

/// 선 주문 도구(익절·손절 선 · 진입 꼬리표 · 상자)
fn line_tool(pen: &mut Pen, s: &St, fr: &Fr, t: &ord::Lt, now: f64) {
    let (l, r, rp, x0, cx, good, bad, acc, amb, mu) = (fr.l, fr.r, fr.rp, fr.x0, fr.cx, fr.good, fr.bad, fr.acc, fr.amb, fr.mu);
    let p = pen.p;
    let ph = dock().is_some();
    let price = s.price;
    let side = St::line_side(t, price); let lim = t.entry > 0.0; let stp = lim && St::line_stop(t, price); let rf = St::line_ref(t, price);
    let (yp, ynow, yt, ys) = (fr.cy(rf), fr.cy(price), fr.cy(t.tp), fr.cy(t.sl));
    if !t.add {
        if !ph { // 12-10 펜 메모: 폰은 오른쪽 끝 초록·빨강 세로 띠를 뺀다(점선 둘과 꼬리표로 충분 · 마지막 봉을 가린다)
            p.rect_filled(Rect::from_min_max(pos2(r - 7.0, yt.min(yp)), pos2(r, yt.max(yp))), 0.0, good.gamma_multiply(0.7));
            p.rect_filled(Rect::from_min_max(pos2(r - 7.0, ys.min(yp)), pos2(r, ys.max(yp))), 0.0, bad.gamma_multiply(0.7));
        }
        for (k, v, c) in [("tp", t.tp, good), ("sl", t.sl, bad)] {
            let off = s.off_arrow(v);
            if off.is_empty() { hline(p, fr.lx(fr.cy(v)), rp, fr.cy(v), 1.5, c, true); }
            let rs = if ph { String::new() } else { reach_long(&s.reach_span(v)) };
            let ms: Vec<&str> = if rs.is_empty() { vec![] } else { vec![rs.as_str()] };
            let main = format!("{off}{}", s.tag_amt(v));
            let x = if ph { let w = pen.atag_w(&main, &ms); cx.min(r - 6.0 - w / 2.0).max(l + 4.0 + w / 2.0) } else { cx };
            let rr = pen.atag(pos2(x, fr.cy(v)), &main, &ms, c, false); // 876 .lt-tag.lt-mini
            pen.hit(fat(rr), A::LtTag(k));
        }
    }
    hline(p, x0, rp, yp, 1.0, acc.gamma_multiply(if stp { 1.0 } else { 0.8 }), stp);
    if lim { hline(p, x0, rp, ynow, 1.0, mu.gamma_multiply(0.7), true); }
    // 진입 꼬리표(대기면 가운데 · PEG·TAKER·상자·✕ 칸)
    let base = format!("{}{}{}{}", if side == "SHORT" { "SHORT" } else { "LONG" }, if t.add { " 추가" } else { "" }, if stp { " 감시" } else { "" }, if lim { format!(" {}", line_fmt(rf)) } else { String::new() }); // 12-06 지정가·감시면 걸기 전에도 가격
    let mut ex: Vec<(String, u8, Color32, bool)> = vec![];
    let mut acts: Vec<A> = vec![];
    let rs = if lim && !t.trig && !ph { reach_long(&s.reach_span(rf)) } else { String::new() };
    if !rs.is_empty() { ex.push((rs, 4, acc, false)); }
    if lim && t.placed && !t.trig {
        ex.push(("PEG".into(), if t.busy && t.tk_k == "peg" { 3 } else { 0 }, acc, false)); acts.push(A::Taker("peg"));
        let ma = s.taker_armed(now);
        ex.push(("TAKER".into(), if t.busy && t.tk_k != "peg" { 3 } else { 0 }, if ma { bad } else { amb }, ma)); acts.push(A::Taker("market"));
    }
    if lim && t.placed && s.fold { ex.push(("상자".into(), 1, acc, false)); acts.push(A::Fold(false)); }
    if lim && t.placed { ex.push(("✕".into(), 2, acc, false)); acts.push(A::Tx); }
    let wait_c = lim && t.placed;
    let (er, xs) = pen.etag(if wait_c { if ph { (l + r) / 2.0 } else { cx } } else if ph { l + 6.0 } else { x0 + 6.0 }, wait_c, yp, &base, &ex, acc, lim); // 폰: PEG·TAKER·✕ 가 붙으면 플롯 폭을 거의 다 쓴다 → 플롯 가운데
    pen.hit(fat(er), A::LtTag("en"));
    for (b, a) in xs.into_iter().zip(acts) { pen.hit(if ph { b.expand2(vec2(2.0, 9.0)) } else { b }, a); }
    if s.drag.as_ref().is_some_and(|d| d.k == "en") && lim { pen.pill(pos2(r + 8.0 + 40.0, yp), &line_fmt(rf), acc, false, false); }
    // 상자(.lt-tk · 플롯 왼쪽 · 두 꼬리표 띠를 피한 빈 칸)
    if !(t.placed && s.fold) { pen.over(|q| if ph { tool_sheet(q, s, t, now) } else { tool_box(q, s, t, fr, now) }); }
}

/// 넘어간 손절 확인 상자(.lt-cfm · 꼬리표 오른쪽 · 안 들어가면 왼쪽 · 폰 = 아래 판) -- 12-14 공통 알림창 틀(alert)
fn cfm(pen: &mut Pen, side: &str, level: f64, tag: Rect, top: f32, bot: f32, right: f32) {
    let lg = side == "SHORT";
    let al = Al { tone: Tone::Warn, title: format!("손절이 현재가 {}입니다", if lg { "아래" } else { "위" }),
        lines: vec![(format!("이대로 걸면 {}까지 {} 청산하는 감시 손절이 됩니다. {} 때는 이 선이 지켜 주지 않습니다.", line_fmt(level), if lg { "내려와야" } else { "올라와야" }, if lg { "위로 오를" } else { "아래로 빠질" }), false)],
        btns: vec![("제자리로".into(), A::Cf(false), Bk::Plain), ("감시 손절로 걸기".into(), A::Cf(true), Bk::Primary)], close: false };
    let w = CFM_W;
    let h = alert(pen, pos2(0.0, 0.0), w, &al, true);
    let at = sheet_at(alert(pen, pos2(0.0, 0.0), dock().map_or(w, |d| d.width() - 16.0), &al, true)).map_or_else(|| {
        let x = if tag.right() + 12.0 + w + 12.0 <= right { tag.right() + 12.0 } else { (tag.left() - 12.0 - w).max(8.0) };
        (pos2(x, (tag.center().y - 20.0).max(top).min(bot - h)), w)
    }, |r| (r.min, r.width()));
    alert(pen, at.0, at.1, &al, false);
}

/// 선 주문 상자(.lt-tk 252) -- 자리: 끌어 옮긴 자리(플롯 왼쪽 위 기준) · 아니면 왼쪽 위 판(지표 방향 + 매수 vs 매도 힘) 바로 아래 · 플롯 안으로 자른다
fn tool_box(pen: &mut Pen, s: &St, t: &ord::Lt, fr: &Fr, now: f64) {
    let p = pen.p;
    let (w, h) = (252.0f32, 290.0f32);
    let (l, top, bot) = (fr.l, fr.top, fr.bot);
    let org = pos2(l, top);
    let mut tb = TB.with(|c| c.get());
    let def = pos2(l + 6.0, crate::ovl::board_bottom().filter(|_| !s.tick).map_or(top + 8.0, |b| fr.f0 + b as f32 + 8.0));
    let at = tb.user.map_or(def, |u| org + u);
    let (x0, y0) = (at.x.min(fr.r - w).max(l), at.y.min(bot - h).max(top));
    tb.rect = Some(Rect::from_min_size(pos2(x0, y0), vec2(w, h)));
    tb.org = org;
    TB.with(|c| c.set(tb));
    let bx = Rect::from_min_size(pos2(x0, y0), vec2(w, h));
    p.rect(bx, 12.0, crate::draw::cover(0.97), Stroke::new(1.0, rgba(Col::Line, 1.0)), StrokeKind::Inside);
    pen.hit(bx, A::Box);
    let (good, bad, mu, tx) = (rgba(Col::Good, 1.0), rgba(Col::Bad, 1.0), rgba(Col::Muted, 1.0), rgba(Col::Text, 1.0));
    let (ix, iw) = (x0 + 11.0, w - 22.0);
    let side = St::line_side(t, s.price);
    // ✕(위 가운데) · 접기(대기만)
    let xr = Rect::from_center_size(pos2(x0 + w / 2.0, y0 + 15.0), vec2(28.0, 20.0));
    pen.t(xr.center(), Align2::CENTER_CENTER, "✕", fid(13.0, 600), if t.busy { mu.gamma_multiply(0.5) } else { mu });
    if !t.busy { pen.hit(xr, A::X); }
    if t.placed { let fr = Rect::from_min_size(pos2(x0 + w - 8.0 - 42.0, y0 + 6.0), vec2(42.0, 20.0)); p.rect_stroke(fr, 10.0, Stroke::new(1.0, rgba(Col::Line, 1.0)), StrokeKind::Inside); pen.t(fr.center(), Align2::CENTER_CENTER, "접기", fid(10.5, 700), mu); pen.hit(fr, A::Fold(true)); }
    let mut y = y0 + 40.0;
    let (sd, qt) = s.side_view();
    pen.t(pos2(ix, y), Align2::LEFT_CENTER, &sd, fid(12.0, 800), if side == "SHORT" { bad } else if side.is_empty() { tx } else { good });
    pen.t(pos2(ix + iw, y), Align2::RIGHT_CENTER, &qt, mono(12.0, 700), tx);
    y += 22.0;
    // 슬라이더 둘(증거금 % · 배수)
    for pct in [true, false] {
        let (mn, mx, _) = rng(s, pct);
        let lk = s.lev_locked().is_some();
        let dis = t.placed || (!pct && lk);
        if pct { let (v, m) = s.mg_view(); pen.t(pos2(ix, y), Align2::LEFT_CENTER, "증거금", fid(11.5, 600), mu); pen.t(pos2(ix + iw, y), Align2::RIGHT_CENTER, &format!("{v} {m}"), mono(12.0, 700), tx); }
        else {
            pen.t(pos2(ix, y), Align2::LEFT_CENTER, "배수", fid(11.5, 600), mu);
            if !lk { let ar = Rect::from_min_size(pos2(ix + 30.0, y - 9.0), vec2(36.0, 18.0)); let on = s.lev_auto; p.rect(ar, 9.0, if on { rgba(Col::Accent, 0.2) } else { Color32::TRANSPARENT }, Stroke::new(1.0, if on { rgba(Col::Accent, 1.0) } else { rgba(Col::Line, 1.0) }), StrokeKind::Inside); pen.t(ar.center(), Align2::CENTER_CENTER, "자동", fid(10.5, 700), if on { tx } else { mu }); if !t.placed { pen.hit(ar, A::LevAuto); } }
            pen.t(pos2(ix + iw, y), Align2::RIGHT_CENTER, &format!("{}×{}", ord::num_str(s.lev_eff()), if lk { " 기존 포지션" } else { "" }), mono(12.0, 700), tx);
        }
        y += 18.0;
        let v = if pct { s.pct } else { s.lev_eff() };
        let fr = if mx > mn { ((v - mn) / (mx - mn)).clamp(0.0, 1.0) as f32 } else { 0.0 };
        let tr = Rect::from_min_size(pos2(ix, y - 2.0), vec2(iw, 4.0));
        p.rect_filled(tr, 2.0, rgba(Col::Line, 1.0));
        p.rect_filled(Rect::from_min_size(tr.min, vec2(iw * fr, 4.0)), 2.0, rgba(Col::Accent, if dis { 0.4 } else { 1.0 }));
        p.circle_filled(pos2(ix + iw * fr, y), 7.0, rgba(Col::Accent, if dis { 0.4 } else { 1.0 }));
        if !dis { pen.hit(Rect::from_min_size(pos2(ix - 7.0, y - 10.0), vec2(iw + 14.0, 20.0)), A::Slider(pct, [ix, y, iw, 0.0])); }
        y += 22.0;
    }
    let (rt, rb) = s.rr_view();
    let g = p.layout(rt, if rb { fid(12.0, 700) } else { mono(12.0, 700) }, if rb { bad } else { mu }, iw);
    let gh = g.size().y;
    p.galley(pos2(ix, y - 8.0), g, Color32::WHITE);
    y += gh.max(16.0) + 4.0;
    // 손익비 단추 1:1 · 1:1.5 · 1:2 · 1:3
    let bw = (iw - 3.0 * 6.0) / 4.0;
    let rrv = if side.is_empty() { 0.0 } else { let r0 = St::line_ref(t, s.price); ((t.tp - r0) / (t.sl - r0)).abs() };
    for (k, rv) in ord::LINE_RR.iter().enumerate() {
        let b = Rect::from_min_size(pos2(ix + k as f32 * (bw + 6.0), y), vec2(bw, 24.0));
        let on = !side.is_empty() && (rrv - rv).abs() < 0.05;
        let c = if t.placed { mu.gamma_multiply(0.5) } else if on { tx } else { mu };
        p.rect(b, 7.0, if on { rgba(Col::Accent, 0.16) } else { Color32::TRANSPARENT }, Stroke::new(1.0, rgba(Col::Line, 1.0)), StrokeKind::Inside);
        pen.t(b.center(), Align2::CENTER_CENTER, &format!("1:{}", ord::num_str(*rv)), mono(11.5, 700), c);
        if !t.placed { pen.hit(b, A::Rr(*rv)); }
    }
    y += 32.0;
    let (dis, gt) = s.go_view_at(now);
    let gb = Rect::from_min_size(pos2(ix, y), vec2(iw, 38.0));
    let gc = if side == "SHORT" { bad } else { good };
    p.rect(gb, 19.0, gc.gamma_multiply(if dis { 0.045 } else { 0.1 }), Stroke::new(1.5, gc.gamma_multiply(if dis { 0.45 } else { 1.0 })), StrokeKind::Inside);
    pen.t(gb.center(), Align2::CENTER_CENTER, &gt, fid(13.0, 800), gc.gamma_multiply(if dis { 0.45 } else { 1.0 }));
    if !dis { pen.hit(gb, A::Go); }
    let _ = now;
}

/// 폰 선 주문 판(차트 밖 아래 · tool_box 와 같은 칸·같은 사건): 방향·수량·접기·✕ / 증거금 / 배수 / 손익비 글 / 1:n / 진입 -- 줄 높이 36 · 진입 46
fn tool_sheet(pen: &mut Pen, s: &St, t: &ord::Lt, now: f64) {
    let p = pen.p;
    let Some(d) = dock() else { return };
    let iw = d.width() - 16.0 - 28.0;
    let (rt, rb) = s.rr_view();
    let g = p.layout(rt, if rb { fid(12.0, 700) } else { mono(12.0, 700) }, if rb { rgba(Col::Bad, 1.0) } else { rgba(Col::Muted, 1.0) }, iw);
    let gh = g.size().y.max(16.0);
    let Some(bx) = sheet_at(10.0 + 36.0 + 72.0 + 4.0 + gh + 8.0 + 36.0 + 8.0 + 46.0 + 12.0) else { return };
    p.rect(bx, 14.0, crate::draw::cover(0.98), Stroke::new(1.0, rgba(Col::Line, 1.0)), StrokeKind::Inside);
    pen.hit(bx, A::Box);
    let (good, bad, mu, tx) = (rgba(Col::Good, 1.0), rgba(Col::Bad, 1.0), rgba(Col::Muted, 1.0), rgba(Col::Text, 1.0));
    let ix = bx.left() + 14.0;
    let side = St::line_side(t, s.price);
    let mut y = bx.top() + 10.0 + 18.0;
    let (sd, qt) = s.side_view();
    pen.t(pos2(ix, y), Align2::LEFT_CENTER, &sd, fid(13.0, 800), if side == "SHORT" { bad } else if side.is_empty() { tx } else { good });
    let xr = Rect::from_center_size(pos2(bx.right() - 28.0, y), vec2(44.0, 36.0));
    cross(p, xr.center(), if t.busy { mu.gamma_multiply(0.5) } else { mu });
    if !t.busy { pen.hit(xr, A::X); }
    let mut qx = xr.left() - 4.0;
    if t.placed { let fr = Rect::from_min_size(pos2(qx - 52.0, y - 14.0), vec2(52.0, 28.0)); p.rect_stroke(fr, 14.0, Stroke::new(1.0, rgba(Col::Line, 1.0)), StrokeKind::Inside); pen.t(fr.center(), Align2::CENTER_CENTER, "접기", fid(12.0, 700), mu); pen.hit(fr.expand2(vec2(0.0, 4.0)), A::Fold(true)); qx = fr.left() - 10.0; }
    pen.t(pos2(qx, y), Align2::RIGHT_CENTER, &qt, mono(12.5, 700), tx);
    y += 36.0;
    let lk = s.lev_locked().is_some();
    let (lz, vz) = (if lk { 50.0 } else { 92.0 }, 112.0);
    for pct in [true, false] {
        let (mn, mx, _) = rng(s, pct);
        let dis = t.placed || (!pct && lk);
        pen.t(pos2(ix, y), Align2::LEFT_CENTER, if pct { "증거금" } else { "배수" }, fid(12.0, 600), mu);
        if !pct && !lk { let ar = Rect::from_min_size(pos2(ix + 34.0, y - 13.0), vec2(46.0, 26.0)); let on = s.lev_auto; p.rect(ar, 13.0, if on { rgba(Col::Accent, 0.2) } else { Color32::TRANSPARENT }, Stroke::new(1.0, if on { rgba(Col::Accent, 1.0) } else { rgba(Col::Line, 1.0) }), StrokeKind::Inside); pen.t(ar.center(), Align2::CENTER_CENTER, "자동", fid(11.5, 700), if on { tx } else { mu }); if !t.placed { pen.hit(ar.expand2(vec2(2.0, 5.0)), A::LevAuto); } }
        let val = if pct { let (v, m) = s.mg_view(); format!("{v} {m}") } else { format!("{}×{}", ord::num_str(s.lev_eff()), if lk { " 기존 포지션" } else { "" }) };
        pen.t(pos2(ix + iw, y), Align2::RIGHT_CENTER, &val, mono(12.0, 700), tx);
        let (x0, tw) = (ix + lz, iw - lz - vz);
        let v = if pct { s.pct } else { s.lev_eff() };
        let fr = if mx > mn { ((v - mn) / (mx - mn)).clamp(0.0, 1.0) as f32 } else { 0.0 };
        p.rect_filled(Rect::from_min_size(pos2(x0, y - 2.0), vec2(tw, 4.0)), 2.0, rgba(Col::Line, 1.0));
        p.rect_filled(Rect::from_min_size(pos2(x0, y - 2.0), vec2(tw * fr, 4.0)), 2.0, rgba(Col::Accent, if dis { 0.4 } else { 1.0 }));
        p.circle_filled(pos2(x0 + tw * fr, y), 9.0, rgba(Col::Accent, if dis { 0.4 } else { 1.0 }));
        if !dis { pen.hit(Rect::from_min_size(pos2(x0 - 12.0, y - 18.0), vec2(tw + 24.0, 36.0)), A::Slider(pct, [x0, y, tw, 0.0])); }
        y += 36.0;
    }
    y += 4.0 - 18.0;
    p.galley(pos2(ix, y), g, Color32::WHITE);
    y += gh + 8.0;
    let bw = (iw - 3.0 * 8.0) / 4.0;
    let rrv = if side.is_empty() { 0.0 } else { let r0 = St::line_ref(t, s.price); ((t.tp - r0) / (t.sl - r0)).abs() };
    for (k, rv) in ord::LINE_RR.iter().enumerate() {
        let b = Rect::from_min_size(pos2(ix + k as f32 * (bw + 8.0), y), vec2(bw, 36.0));
        let on = !side.is_empty() && (rrv - rv).abs() < 0.05;
        p.rect(b, 9.0, if on { rgba(Col::Accent, 0.16) } else { Color32::TRANSPARENT }, Stroke::new(1.0, rgba(Col::Line, 1.0)), StrokeKind::Inside);
        pen.t(b.center(), Align2::CENTER_CENTER, &format!("1:{}", ord::num_str(*rv)), mono(12.5, 700), if t.placed { mu.gamma_multiply(0.5) } else if on { tx } else { mu });
        if !t.placed { pen.hit(b, A::Rr(*rv)); }
    }
    y += 36.0 + 8.0;
    let (dis, gt) = s.go_view_at(now);
    let gb = Rect::from_min_size(pos2(ix, y), vec2(iw, 46.0));
    let gc = if side == "SHORT" { bad } else { good };
    p.rect(gb, 23.0, gc.gamma_multiply(if dis { 0.045 } else { 0.1 }), Stroke::new(1.5, gc.gamma_multiply(if dis { 0.45 } else { 1.0 })), StrokeKind::Inside);
    pen.t(gb.center(), Align2::CENTER_CENTER, &gt, fid(14.0, 800), gc.gamma_multiply(if dis { 0.45 } else { 1.0 }));
    if !dis { pen.hit(gb, A::Go); }
}

/// MANAGE 막대(.entry-pop.pm-strip · 탭 바로 아래 가운데)
fn pop(pen: &mut Pen, s: &St, tab: Rect, price: f64) {
    let Some(pos) = s.pos().cloned() else { return };
    let p = pen.p;
    let (good, bad, mu, tx) = (rgba(Col::Good, 1.0), rgba(Col::Bad, 1.0), rgba(Col::Muted, 1.0), rgba(Col::Text, 1.0));
    let key = St::pos_key(&pos);
    let b = s.acct["bracket_armed"][&key].clone();
    let short = key.ends_with("SHORT");
    let en = s.entry_usdt(&pos, price); let kb = if en > 0.0 { nz(&pos["entry_price"]) / en } else { 1.0 };
    let qty = nz(&pos["qty"]).abs();
    let liq = if nz(&pos["liquidation_price"]) > 0.0 { nz(&pos["liquidation_price"]) / kb } else { 0.0 };
    // 칸: [방향 수량 · 평단 · 청산가] [청산 25 50 100] [선 칩 …]
    let mut items: Vec<(String, Color32, Option<A>, bool)> = vec![
        (if short { "SHORT".into() } else { "LONG".into() }, if short { bad } else { good }, None, false), (format!("{} {}", ord::num_str(qty), s.unit()), tx, None, false),
        // 12-03 펜 메모 «박스 친 글 제거»: 손익(+$0.80)은 바로 위 MANAGE 단추에 같은 값이 있어 뺐다
        (format!("평단 {} · 청산가 {}", line_fmt(en), if liq > 0.0 { line_fmt(liq) } else { "없음".into() }), mu, None, false), ("│ 청산".into(), mu, None, false)];
    if dock().is_some() && !(nz(&b["sl_price"]) > 0.0 && !truthy(&b["sl_off"])) { items.insert(3, ("손절 없음".into(), bad, None, false)); } // 폰: 차트 위 줄(거기 있던 경고)을 안 그린다
    for v in [25.0, 50.0, 100.0] { let arm = s.ep_arm == format!("close:{v}"); items.push((format!("{}%{}", ord::num_str(v), if arm { " 한 번 더" } else { "" }), bad, Some(A::Close(v)), arm)); } // arm = 폰 두 번 확인(데스크톱은 안 건다)
    if !(truthy(&b) && !truthy(&b["lines"])) {
        items.push(("│ 선".into(), mu, None, false));
        for k in ["sl", "tp"] {
            let name = if k == "tp" { "익절" } else { "손절" };
            let off = !truthy(&b) || St::line_off(&b, k);
            let dis = s.ep_dis(&key, None);
            if off { items.push((format!("+ {name}"), if dis { mu } else { tx }, (!dis).then_some(A::Ep(k, "add")), false)); continue; }
            match St::legs(&b, k) {
                None => {
                    items.push((format!("{name} {}", line_fmt(nz(&b[format!("{k}_level")]))), if k == "tp" { good } else { bad }, None, false));
                    let arm = s.ep_arm == format!("{k}:off:{key}");
                    items.push((if arm { "지우기?".into() } else { "✕".into() }, if arm { bad } else { mu }, (!dis).then_some(A::Ep(k, "off")), arm));
                }
                Some(gs) => {
                    let tw: f64 = gs.iter().map(|q| { let w = nz(&q["w"]); if w == 0.0 { 1.0 } else { w } }).sum();
                    for (i, q) in gs.iter().enumerate() {
                        let dl = s.ep_dis(&key, Some((k, i)));
                        items.push((format!("{name}{} {}", i + 1, line_fmt(nz(&q["level"]))), if k == "tp" { good } else { bad }, None, false));
                        items.push(("−".into(), tx, (!dl).then_some(A::EpLeg("minus", k, i)), false));
                        let w = nz(&q["w"]);
                        items.push((if truthy(&q["merged"]) { "합침".into() } else if truthy(&q["fired"]) { "청산 중".into() } else { format!("{}%", (100.0 * (if w == 0.0 { 1.0 } else { w }) / tw).round()) }, mu, None, false));
                        items.push(("+".into(), tx, (!dl).then_some(A::EpLeg("plus", k, i)), false));
                        let arm = s.ep_arm == format!("leg:rm:{k}:{i}:{key}");
                        items.push((if arm { "지우기?".into() } else { "✕".into() }, if arm { bad } else { mu }, (!dl).then_some(A::EpLeg("rm", k, i)), arm));
                    }
                    let arm = s.ep_arm == format!("{k}:off:{key}");
                    items.push((if arm { "한 번 더".into() } else { format!("{name} 모두 지우기") }, if arm { bad } else { mu }, (!dis).then_some(A::Ep(k, "off")), arm));
                }
            }
        }
        for k in ["sl", "tp"] {
            let name = if k == "tp" { "익절" } else { "손절" };
            let n = St::legs(&b, k).map_or(if !truthy(&b) || St::line_off(&b, k) { 0 } else { 1 }, |l| l.len());
            if (1..4).contains(&n) { let dis = s.ep_dis(&key, None); items.push((format!("+ {name} 나누기"), if dis { mu } else { tx }, (!dis).then_some(A::Ep(k, "add")), false)); }
        }
        if truthy(&b["fired"]) { items.push(("청산 진행 중 — 선을 못 바꿉니다".into(), mu, None, false)); }
    }
    if let Some(d) = dock() { // 폰 = 아래 판: 줄을 나눠(청산 · 선마다 한 줄) 손가락 높이 단추로 -- 한 줄 막대는 화면 폭의 몇 배라 잘린다(12-08 실기)
        let f = fid(13.0, 700);
        let iw = d.width() - 16.0 - 24.0;
        let name = |it: &(String, Color32, Option<A>, bool)| it.0.trim_start_matches("│ ").to_owned();
        let mut rows: Vec<Vec<(usize, f32)>> = vec![vec![]];
        let mut x = 0.0;
        let mut cut = false;
        for (i, it) in items.iter().enumerate() {
            if it.0 == "│ 선" { cut = true; continue; } // 머리 «선» 은 뺀다(줄 하나를 통째로 쓴다 -- 아래 줄마다 이름이 있다)
            let wd = if it.2.is_some() { (pen.w(&name(it), &f) + 24.0).max(44.0) } else { pen.w(&name(it), &f) + 4.0 };
            let brk = it.0.starts_with('│') || it.0.starts_with("청산 진행") || (it.2.is_none() && (it.0.starts_with("손절") || it.0.starts_with("익절")));
            if (std::mem::take(&mut cut) || brk || x + wd > iw) && !rows.last().unwrap().is_empty() { rows.push(vec![]); x = 0.0; }
            rows.last_mut().unwrap().push((i, wd));
            x += wd + 8.0;
        }
        let Some(rr) = sheet_at(rows.len() as f32 * 44.0 + 16.0) else { return };
        p.rect(rr, 14.0, crate::draw::cover(0.98), Stroke::new(1.0, rgba(Col::Line, 1.0)), StrokeKind::Inside);
        pen.hit(rr, A::Box);
        for (k, row) in rows.iter().enumerate() {
            let (mut x, cy) = (rr.left() + 12.0, rr.top() + 8.0 + 22.0 + k as f32 * 44.0);
            for &(i, wd) in row {
                let it = &items[i];
                let b = Rect::from_min_size(pos2(x, cy - 18.0), vec2(wd, 36.0));
                if let Some(a) = &it.2 { p.rect(b, 9.0, if it.3 { bad } else { Color32::TRANSPARENT }, Stroke::new(1.0, if matches!(a, A::Close(_)) { bad } else { rgba(Col::Line, 1.0) }), StrokeKind::Inside); pen.hit(b.expand2(vec2(2.0, 4.0)), a.clone()); }
                if it.0 == "✕" { cross(p, b.center(), it.1); }
                else { pen.t(if it.2.is_some() { b.center() } else { b.left_center() }, if it.2.is_some() { Align2::CENTER_CENTER } else { Align2::LEFT_CENTER }, &name(it), f.clone(), if it.3 { rgba(Col::OnFill, 1.0) } else { it.1 }); }
                x += wd + 8.0;
            }
        }
        return;
    }
    let f = fid(12.0, 700);
    let ws: Vec<f32> = items.iter().map(|it| pen.w(&it.0, &f) + if it.2.is_some() { 18.0 } else { 6.0 }).collect();
    // 묶음(│ 청산 · │ 선) 앞은 18 띄움: 청산 25·50·100(마우스 = 누르는 순간 청산)이 손절·익절 단추와 붙어 있었다
    let gap = |it: &(String, Color32, Option<A>, bool)| if it.0.starts_with('│') { 18.0 } else { 6.0 };
    let w = ws.iter().sum::<f32>() + items.iter().map(gap).sum::<f32>() + 18.0;
    let x0 = (tab.center().x - w / 2.0).max(8.0);
    let rr = Rect::from_min_size(pos2(x0, tab.bottom() + 8.0), vec2(w, 40.0));
    p.rect(rr, 10.0, crate::draw::cover(0.98), Stroke::new(1.0, rgba(Col::Line, 1.0)), StrokeKind::Inside);
    pen.hit(rr, A::Box);
    let mut x = x0 + 9.0;
    for (it, wd) in items.iter().zip(&ws) {
        if it.0.starts_with('│') { x += 12.0; }
        let b = Rect::from_min_size(pos2(x, rr.top() + 7.0), vec2(*wd, 26.0));
        if let Some(a) = &it.2 { p.rect(b, 7.0, if it.3 { bad } else { Color32::TRANSPARENT }, Stroke::new(1.0, if matches!(a, A::Close(_)) { bad } else { rgba(Col::Line, 1.0) }), StrokeKind::Inside); pen.hit(b, a.clone()); }
        pen.t(b.center(), Align2::CENTER_CENTER, &it.0, f.clone(), if it.3 { rgba(Col::OnFill, 1.0) } else { it.1 });
        x += wd + 6.0;
    }
}

/// 차트 위 상태 알림(#ordStat · 결과·대기·한 줄) -- 12-14 사용자 «SL/TP 알림창 디자인» · 알림마다 따로 뜬 카드(공통 틀 alert) · ✕ = 전부 닫기(stat_x)
/// area = 차트 상자(화면) -- 자리는 시안마다(A 가운데 위 · B 오른쪽 위 · C 가운데 위 넓은 띠)
fn status(pen: &mut Pen, s: &St, area: Rect, _now: f64) {
    let notes: Vec<&ord::Note> = [&s.wait, &s.res, &s.say].into_iter().filter(|n| !n.hidden).collect();
    if notes.is_empty() { return; }
    let w = dock().map_or(340.0, |d| (d.width() - 16.0).min(340.0)); // 폰 = 화면 폭 안
    let x = (area.right() - w - 14.0).max(area.left() + 8.0);
    let mut y = area.top() + 10.0;
    for (k, n) in notes.iter().enumerate() {
        let mut al = note_al(&n.text, &n.tone, n.btn.as_ref());
        al.close = k == 0;
        y += alert(pen, pos2(x, y), w, &al, false) + 8.0;
    }
}

// ── 공통 알림창 틀(12-14 사용자 시안 B: 상태 머리 띠 카드) ──
const CFM_W: f32 = 300.0;
#[derive(Clone, Copy, PartialEq, Debug)]
enum Tone { Ok, Bad, Live, Info, Warn }
#[derive(Clone, Copy, PartialEq, Debug)]
enum Bk { Plain, Primary, Armed, Off }
/// 알림 하나: 제목 · 세부 줄들(글, 빨강?) · 단추들 · ✕
#[derive(Debug)]
struct Al { tone: Tone, title: String, lines: Vec<(String, bool)>, btns: Vec<(String, A, Bk)>, close: bool }
/// 상태 글 → 알림: « ｜ » 로 덩이 · 첫 덩이의 « — »(실패면 «: » 도) 앞 = 제목 · 🔴·⚠ 가 든 덩이 = 빨강 줄(그림 글자는 뺀다 -- 부분집합 글꼴에 없다)
fn note_al(text: &str, tone: &str, btn: Option<&(String, bool, bool)>) -> Al {
    let bad = tone == "bad" || text.contains('🔴') || text.contains('⚠') || btn.is_some_and(|b| b.0.contains('🔴') || b.0.contains('⚠'));
    let clean = |x: &str| x.replace(['✅', '🔴', '⚠'], "").trim().to_string();
    let mut segs = text.split(" ｜ ");
    let first = segs.next().unwrap_or("");
    let cut = first.find(" — ").map(|i| (i, 5)).or_else(|| if bad { first.find(": ").map(|i| (i, 2)) } else { None });
    let (title, rest) = cut.map_or((first, ""), |(i, n)| (&first[..i], &first[i + n..]));
    let mut lines: Vec<(String, bool)> = vec![];
    if !rest.is_empty() { lines.push((clean(rest), rest.contains('🔴') || rest.contains('⚠'))); }
    for g in segs { lines.push((clean(g), g.contains('🔴') || g.contains('⚠'))); }
    let tone = if bad { Tone::Bad } else if tone == "live" { Tone::Live } else if text.contains("취소") { Tone::Info } else { Tone::Ok };
    let btns = btn.map(|(l, dis, arm)| (clean(l), A::ECancel, if *arm { Bk::Armed } else if *dis { Bk::Off } else { Bk::Plain })).into_iter().collect();
    Al { tone, title: clean(title), lines, btns, close: false }
}
fn tone_col(t: Tone) -> Color32 { rgba(match t { Tone::Ok => Col::Good, Tone::Bad => Col::Bad, Tone::Live | Tone::Warn => Col::Amber, Tone::Info => Col::Muted }, 1.0) }
fn tone_word(t: Tone) -> &'static str { match t { Tone::Ok => "완료", Tone::Bad => "실패", Tone::Live => "진행 중", Tone::Info => "알림", Tone::Warn => "확인 필요" } }
/// 상태 그림(글자 그림 대신 선으로): 완료 = 체크 · 실패 = ✕ · 진행 = 고리 + 점 · 알림 = i · 확인 = !
fn icon(p: &Painter, c: Pos2, r: f32, t: Tone, col: Color32) {
    let st = Stroke::new((r * 0.2).max(1.6), col);
    let q = |dx: f32, dy: f32| pos2(c.x + dx * r, c.y + dy * r);
    match t {
        Tone::Ok => { p.line_segment([q(-0.45, 0.02), q(-0.12, 0.35)], st); p.line_segment([q(-0.12, 0.35), q(0.48, -0.3)], st); }
        Tone::Bad => { p.line_segment([q(-0.36, -0.36), q(0.36, 0.36)], st); p.line_segment([q(-0.36, 0.36), q(0.36, -0.36)], st); }
        Tone::Live => { p.circle_stroke(c, r * 0.48, st); p.circle_filled(c, r * 0.18, col); }
        Tone::Info | Tone::Warn => {
            let (a, b, d) = if t == Tone::Warn { (-0.5, 0.12, 0.42) } else { (-0.08, 0.5, -0.38) };
            p.line_segment([q(0.0, a), q(0.0, b)], st); p.circle_filled(q(0.0, d), st.width * 0.62, col);
        }
    }
}
/// 단추(알약 · 높이 = 폰 36 / 데스크톱 28) -- 반환 = 폭
fn abtn(pen: &mut Pen, r: Rect, lab: &str, a: &A, k: Bk, tone: Color32) {
    let (fill, edge, tc) = match k {
        Bk::Plain => (Color32::TRANSPARENT, rgba(Col::HoverLine, 1.0), rgba(Col::Text, 1.0)),
        Bk::Primary => (tone.gamma_multiply(0.18), tone, tone),
        Bk::Armed => (rgba(Col::Bad, 0.9), rgba(Col::Bad, 1.0), rgba(Col::OnFill, 1.0)),
        Bk::Off => (Color32::TRANSPARENT, rgba(Col::Line, 1.0), rgba(Col::Muted, 0.6)),
    };
    pen.p.rect(r, r.height() / 2.0, fill, Stroke::new(1.0, edge), StrokeKind::Inside);
    pen.t(r.center(), Align2::CENTER_CENTER, lab, fid(12.0, 700), tc);
    if k != Bk::Off { pen.hit(r, a.clone()); }
}
fn shadow(p: &Painter, r: Rect, rad: f32) { p.add(egui::epaint::Shadow { offset: [0, 12], blur: 32, spread: 0, color: Color32::from_rgba_unmultiplied(0, 0, 0, 92) }.as_shape(r, rad)); }
/// 알림 하나 그리기(dry = 높이만 잰다): 머리 띠(상태 그림·상태 말·✕ · 상태색 옅은 바탕) + 제목 + 세부 줄 + 단추 줄(같은 폭) -- 반환 = 높이
fn alert(pen: &mut Pen, o: Pos2, w: f32, al: &Al, dry: bool) -> f32 {
    let (p, tc) = (pen.p, tone_col(al.tone));
    let bh = if dock().is_some() { 36.0 } else { 28.0 };
    let (tf, df) = (fid(14.0, 800), fid(11.5, 500));
    let line_c = |bad: bool| if bad { rgba(Col::Bad, 1.0) } else { rgba(Col::Muted, 1.0) };
    let iw = w - 28.0;
    let tg = p.layout(al.title.clone(), tf, rgba(Col::Text, 1.0), iw);
    let lg: Vec<_> = al.lines.iter().map(|(l, bad)| p.layout(l.clone(), df.clone(), line_c(*bad), iw)).collect();
    let hh = 30.0;
    let body = 12.0 + tg.size().y + lg.iter().map(|g| g.size().y + 6.0).sum::<f32>() + if al.btns.is_empty() { 12.0 } else { 12.0 + bh + 12.0 };
    let h = hh + body;
    if dry { return h; }
    let r = Rect::from_min_size(o, vec2(w, h));
    shadow(p, r, 12.0);
    p.rect(r, 12.0, crate::draw::cover(0.98), Stroke::new(1.0, rgba(Col::Line, 1.0)), StrokeKind::Inside);
    p.rect_filled(Rect::from_min_size(o + vec2(1.0, 1.0), vec2(w - 2.0, hh - 1.0)), egui::CornerRadius { nw: 11, ne: 11, sw: 0, se: 0 }, tc.gamma_multiply(0.1));
    p.line_segment([pos2(o.x + 1.0, o.y + hh), pos2(o.x + w - 1.0, o.y + hh)], Stroke::new(1.0, rgba(Col::SoftLine, 1.0)));
    pen.hit(r, A::Box);
    icon(p, pos2(o.x + 21.0, o.y + hh / 2.0), 7.0, al.tone, tc);
    pen.t(pos2(o.x + 34.0, o.y + hh / 2.0), Align2::LEFT_CENTER, tone_word(al.tone), fid(11.5, 800), tc);
    if al.close { close_x(pen, pos2(o.x + w - 18.0, o.y + hh / 2.0)); }
    let mut y = o.y + hh + 12.0;
    let th = tg.size().y;
    p.galley(pos2(o.x + 14.0, y), tg, Color32::WHITE);
    y += th + 6.0;
    for g in lg { let gh = g.size().y; p.galley(pos2(o.x + 14.0, y), g, Color32::WHITE); y += gh + 6.0; }
    if !al.btns.is_empty() {
        let n = al.btns.len() as f32;
        let bw = (iw - 8.0 * (n - 1.0)) / n;
        for (k, (lab, a, kind)) in al.btns.iter().enumerate() { abtn(pen, Rect::from_min_size(pos2(o.x + 14.0 + k as f32 * (bw + 8.0), y + 6.0), vec2(bw, bh)), lab, a, *kind, tc); }
    }
    h
}
/// ✕(선으로 · 누름 자리 28) = 상태 알림 전부 닫기
fn close_x(pen: &mut Pen, c: Pos2) {
    let st = Stroke::new(1.5, rgba(Col::Muted, 1.0));
    pen.p.line_segment([c + vec2(-4.5, -4.5), c + vec2(4.5, 4.5)], st);
    pen.p.line_segment([c + vec2(-4.5, 4.5), c + vec2(4.5, -4.5)], st);
    pen.hit(Rect::from_center_size(c, vec2(28.0, 28.0)), A::StatX);
}

/// 하네스(compare/ord_e2e.py): 이름 붙은 단추 자리(화면 px · 지난 장) -- [이름, x, y, w, h]
pub fn test_hits() -> String {
    U.with(|u| {
        let v: Vec<serde_json::Value> = u.borrow().hits.iter().map(|(r, a)| serde_json::json!([format!("{a:?}"), r.left(), r.top(), r.width(), r.height()])).collect();
        serde_json::Value::Array(v).to_string()
    })
}

#[cfg(test)]
mod t {
    use super::*;
    /// 대기 꼬리표(가운데 정렬): PEG·TAKER 바쁨(«…») 전후로 꼬리표 폭·✕ 자리가 그대로(12-01 -- 전엔 TAKER 바쁨에 27.2px 줄어 ✕ 가 13.6px 왼쪽으로 와 손 밑에 놓였다)
    /// 12-14 알림창 틀: « — » 앞 = 제목 · « ｜ » 덩이 = 줄 · 🔴 줄 = 빨강(그림 글자 뺌) · 실패면 «: » 도 제목 끝 · 상태 = 실패 > 진행 > 취소 알림 > 완료 · 무장 단추 = Armed
    #[test]
    fn note_splits_title_lines_tone() {
        let a = note_al("손절선 걸림 1,466.10", "", None);
        assert_eq!((a.tone, a.title.as_str(), a.lines.len()), (Tone::Ok, "손절선 걸림 1,466.10", 0));
        let a = note_al("지정가 대기 끝 — 체결 0.3 ｜ 끝난 대기 — 감시 · 🔴정리 실패: x", "live", Some(&("대기 취소".into(), false, true)));
        assert_eq!((a.tone, a.title.as_str()), (Tone::Bad, "지정가 대기 끝")); // 🔴 = 실패가 진행보다 먼저
        assert_eq!(a.lines, vec![("체결 0.3".to_string(), false), ("끝난 대기 — 감시 · 정리 실패: x".to_string(), true)]);
        assert_eq!(a.btns[0].2, Bk::Armed);
        let a = note_al("익절 나눔 못 바꿈: 시간 초과", "bad", None);
        assert_eq!((a.title.as_str(), a.lines[0].0.as_str()), ("익절 나눔 못 바꿈", "시간 초과"));
        assert_eq!(note_al("대기 취소 — 남은 수량 안 삼", "", None).tone, Tone::Info);
        assert_eq!(note_al("x: y", "", None).title, "x: y"); // 실패 아니면 «: » 로 안 가른다
    }
    #[test]
    /// 폰 청산 두 번 확인: 첫 누름 = 무장만 · 같은 단추 다시 = 통과 · 다른 단추 = 그쪽으로 다시 무장
    fn close_needs_two() {
        let mut s = St::new("eth", "", 0.0, &serde_json::Value::Null);
        assert!(!s.close_arm(50.0, 0.0));
        assert!(!s.close_arm(100.0, 1.0), "다른 단추는 처음부터");
        assert!(s.close_arm(100.0, 2.0));
        assert!(!s.close_arm(100.0, 3.0), "나간 뒤에는 다시 처음부터");
    }
    #[test]
    fn busy_keeps_x() {
        let ctx = crate::new_ctx();
        let mut got = vec![];
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let pen = Pen { p: ui.painter(), hits: vec![], top: None, top_hits: vec![], ro: false };
            let c = Color32::WHITE;
            for (pk, tk) in [(0, 0), (0, 3), (3, 0)] {
                let ex = [("PEG".to_string(), pk, c, false), ("TAKER".to_string(), tk, c, false), ("✕".to_string(), 2, c, false)];
                let (r, xs) = pen.etag(800.0, true, 300.0, "SHORT 3,010.00", &ex, c, true);
                got.push((r, xs[2]));
            }
        });
        out.textures_delta.clear();
        for g in &got[1..] { assert_eq!((g.0.left(), g.0.width(), g.1.left()), (got[0].0.left(), got[0].0.width(), got[0].1.left()), "바쁨 전후 ✕ x"); }
        eprintln!("✕ x = {} (바쁨 전후 차이 0.0px)", got[0].1.left());
    }
    /// 읽기 전용 손익절 선(폰 잠금 중): 금액 꼬리표 둘 · 화면 밖 = 화살표 · 주문 층은 꺼진 채 · 누르기 자리는 안 생긴다 · 걸린 선이 없거나 지운 선이면 안 그린다
    #[test]
    fn armed_view_is_read_only() {
        let g = crate::LastGeo { ml: 0.0, cw: 400.0, mt: 10.0, pb: 510.0, ymin: 2900.0, ymax: 3100.0, cur: 3001.0, ..Default::default() };
        let acct = |b: serde_json::Value| serde_json::json!({"exec_symbols": {"eth": "ETHUSDC"}, "positions": [{"symbol": "ETHUSDC", "side": "LONG", "qty": 0.5, "entry_price": 3000.0}], "bracket_armed": {"ETHUSDC:LONG": b}});
        let draw = |a: serde_json::Value| {
            let ctx = crate::new_ctx();
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| armed_view(ui.painter(), Pos2::ZERO, g, 400.0, &a, "eth"));
            out.textures_delta.clear();
            out.shapes.iter().filter_map(|s| if let egui::Shape::Text(t) = &s.shape { Some(t.galley.text().to_string()) } else { None }).collect::<Vec<_>>()
        };
        let b = serde_json::json!({"lines": true, "tp_level": 3080.0, "sl_level": 2950.0, "sl_up": false, "tp_resting": true});
        assert_eq!(draw(acct(b.clone())), ["+$40.0", "−$25.0"]);
        let mut far = b.clone(); far["sl_level"] = 2800.0.into();
        assert_eq!(draw(acct(far)), ["+$40.0", "↓ −$100.0"]);
        let mut off = b.clone(); off["sl_off"] = serde_json::json!({"at": 1});
        assert_eq!(draw(acct(off)), ["+$40.0"]);
        assert!(draw(acct(serde_json::Value::Null)).is_empty());
        assert!(!ord::on() && U.with(|u| u.borrow().hits.is_empty()));
    }
    /// 닿을 확률 덧말(kind 4): 꼬리표는 그만큼 넓어지고, 누름 상자 수·순서는 그대로(✕ 가 마지막 상자)
    #[test]
    fn reach_note() {
        let ctx = crate::new_ctx();
        let mut got = vec![];
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let pen = Pen { p: ui.painter(), hits: vec![], top: None, top_hits: vec![], ro: false };
            let c = Color32::WHITE;
            let x = ("✕".to_string(), 2, c, false);
            let a = pen.etag(100.0, false, 300.0, "LONG 3,010.00", &[x.clone()], c, true);
            let b = pen.etag(100.0, false, 300.0, "LONG 3,010.00", &[("15분 37%".to_string(), 4, c, false), x], c, true);
            let fm = mono(11.5, 600);
            got.push((a, b, 3.0 + pen.w("·", &fm) + 3.0 + pen.w("15분 37%", &fm)));
        });
        out.textures_delta.clear();
        let (a, b, w) = &got[0];
        assert_eq!((a.1.len(), b.1.len()), (1, 1));
        assert_eq!((reach_long("15분 37%"), reach_long("24h <1%"), reach_long("")), ("15m touch 37%".to_string(), "24h touch <1%".to_string(), String::new()));
        assert!((b.0.width() - a.0.width() - w).abs() < 0.01 && (b.1[0].left() - a.1[0].left() - w).abs() < 0.01 && *w > 40.0, "{a:?} {b:?} {w}");
    }
}
