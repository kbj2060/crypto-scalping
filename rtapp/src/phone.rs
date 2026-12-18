//! 휴대폰 배치(docs/android_app_design_20261206.md §3) -- rtui 카드를 폰 화면에 놓는다. rtui 는 차트만 그리고(fp::Cfg::phone), 단추·탭은 여기서.
//! 세로: 머리 줄(코인 · 보기 · 도구 · 봉 · 전체화면) → 차트 → 주문 줄(MANAGE·LONG·SHORT) → 아래 탭 5. 가로: 머리 줄 하나에 도구까지 넣고 나머지는 전부 차트.
//! 서버 연결(A1) 전이라 보이는 것은 합성 자료다 -- 연결이 있어야 하는 것(보기 전환·주문·다른 탭)은 잠근 모양으로만 두고 가짜 숫자는 그리지 않는다.
use eframe::egui::{self, Align2, Color32, CornerRadius, Painter, Pos2, Rect, Sense, Stroke, StrokeKind, UiBuilder, pos2, vec2};
use rtui::{draw::{fid, rgba, DISPLAY}, fp::Col};

/// 페이지 바닥(DESIGN night-desk) · 차트 바탕(rtui 가 칠한다)
pub const NIGHT: Color32 = Color32::from_rgb(0x16, 0x1a, 0x22);
pub const CHART_BG: Color32 = Color32::from_rgb(0x1e, 0x22, 0x29);
/// 손가락 자리 최소(44pt) · 줄 높이
const HIT: f32 = 44.0;
const BAR_H: f32 = 52.0; // 세로 머리 = 한 줄(12-10 펜 메모: 코인 · 보기 · 도구 · 봉 · 전체화면)
pub const VIEWS: [&str; 3] = ["풋프린트", "청산", "틱"]; // 12-10 펜 메모: 체결 버블은 휴대폰에서 뺐다
const TOOL_H: f32 = 64.0; // 12-09 진단 M1: LONG·SHORT 48 을 줄 위쪽에(위 4 · 아래 탭 줄과 12)
const HELD_H: f32 = 36.0; // 보유 종목 줄(칩 높이 28)
const NAV_H: f32 = 64.0;
const PAD: f32 = 14.0;
const GAP: f32 = 8.0; // 줄 안 단추 사이
const GRIP: f32 = 24.0; // 첫 화면 맨 아래 손잡이 자리(시간축 밑 빈 띠)
const LANES: f32 = 142.0; // 풋프린트 가격 칸 밑(바닥 레인 108 + 틈 6 + 시간축 28 -- rtui fp::geo 1단)
/// 볼 수 있는 코인(rtui::asset_cfg 차례 -- 웹 코인 탭과 같은 여덟)
pub use rtui::inp::ASSETS; // 12-07 5종목(웹과 같은 목록)
pub const TABS: [&str; 5] = ["풋프린트", "매크로", "뉴스", "옵션", "계좌"];
/// 봉(웹 tabs.rs 와 같은 여섯): 1m = rtui fp1m · 5m·30m·1h = 차트 tf_k · 4h·1d = 일봉·4시간봉 풋프린트(rtui fpd)
const TFS: [&str; 6] = ["1m", "5m", "30m", "1h", "4h", "1d"];
/// 지표·도구 판에서 빼는 스위치: rtui 에 그림이 없다(웹에서도 흐린 칩 · inp.rs 머리말)
const NO_DRAW: [&str; 8] = ["ema5", "ema20", "vwma", "smma21", "smma50", "bb", "wvwap", "vsess"];

/// 한 장의 자리(화면 pt) -- 세로·가로가 같은 구조체를 채운다
#[derive(Debug, PartialEq)]
pub struct Lay { pub bar: Rect, pub chart: Rect, pub tools: Option<Rect>, pub nav: Option<Rect> }

/// top·bottom = 상태 표시줄·제스처 줄 여백. 가로(폭 > 높이)는 도구 줄·아래 탭이 없다(머리 줄이 도구를 든다)
pub fn lay(full: Rect, top: f32, bottom: f32) -> Lay {
    let (x0, x1) = (full.min.x, full.max.x);
    let row = |y: f32, h: f32| Rect::from_min_max(pos2(x0, y), pos2(x1, y + h));
    let bar = row(full.min.y + top, if full.width() > full.height() { HIT } else { BAR_H });
    if full.width() > full.height() { return Lay { bar, chart: Rect::from_min_max(bar.left_bottom(), full.max), tools: None, nav: None }; }
    let nav = row(full.max.y - bottom - NAV_H, NAV_H + bottom);
    let tools = row(nav.min.y - TOOL_H, TOOL_H);
    Lay { bar, chart: Rect::from_min_max(bar.left_bottom(), tools.right_top()), tools: Some(tools), nav: Some(nav) }
}

/// plot = 지난 장 가격 플롯 자리(여기서 시작한 끌기·휠은 차트 몫 -- 페이지를 안 민다) · demo_now = 합성 카드 자료가 지어진 시각(ms · 낡음 판정이 안 걸리게)
pub struct Phone { /** 전체화면(가로로 돌려 차트만) · 앱에 바라는 것: 전체화면 켜고 끄기 · 코인 바꾸기(lib.rs 가 하고 비운다) · 코인 고르기 판 열림 */ pub full: bool, pub want_full: Option<bool>, pub want_asset: Option<&'static str>, pub pick: bool, /** 봉 고르기 판 · 지표·도구 판 열림 */ pub pick_tf: bool, pub sheet: bool,
    /** 나머지 탭 넷(매크로·뉴스·옵션·계좌) 카드 -- 서버 연결일 때만 */ pub tabs: Option<[rtui::Chart; 4]>, /** 탭 카드의 지난 장 높이 */ pub tab_h: [f32; 4], /** 지난 장에 쌓은 구역들(화면 상자 · 카드 자리 → 화면 변환 · 몇째 그림) -- 누르기를 카드 자리로 되돌린다 */ pub taps: Vec<(Rect, egui::emath::TSTransform, usize)>,
    pub chart: rtui::Chart, pub tab: usize, pub note: Option<&'static str>, /** 누른 주문 방향(lib.rs 가 지문 확인 뒤 주문 층에 넘기고 비운다) */ pub want_side: Option<&'static str>, pub plot: Rect, pub demo_now: f64, /** 새 판 알림 글(lib.rs 가 채운다) · 눌렀다(lib.rs 가 받아서 설치 화면으로 넘기고 비운다) */ pub upd: Option<&'static str>, pub want_upd: bool,
    /// 서버 연결(glue.rs)일 때: 아래 카드 셋(1초 수급 · 시장 맥락 · 예측)은 제 자료 줄을 가진 카드 · 지금 시각(ms) · 머리 줄 연결 꼬리표. 없으면 합성 자료
    pub side: Option<[rtui::Chart; 3]>, pub now: f64, pub tag: Option<(String, Col)>, /** 차트를 길게 눌러 캔들 정보를 보는 중 */ pub peek: bool, /** 보기(VIEWS) · 틱 보기에서 고른 칸 */ pub view: usize, pub tick_n: usize, /** 청산 보기 밖에서 맡아 두는 아랫줄 자료 */ pub liqx: Option<rtui::liqx::State>, /** 한 번 밀어 둘 자리(캡처용 · 쓰면 비운다) */ pub jump: Option<f32>, /** 열린 «?» 설명(제목) -- 아래에서 올라오는 판 */ pub help: Option<String> }

/// 전체화면 단추 그림: 모서리 꺾쇠 넷(켜짐 = 안쪽으로 꺾인 꺾쇠 + 강조 테)
fn full_icon(p: &Painter, b: Rect, on: bool) {
    p.rect(b, CornerRadius::same(9), rgba(if on { Col::Accent } else { Col::Lift }, if on { 0.16 } else { 0.04 }), Stroke::new(1.0, rgba(if on { Col::Accent } else { Col::Line }, if on { 0.7 } else { 1.0 })), StrokeKind::Inside);
    let (c, st) = (b.center(), Stroke::new(1.6, rgba(if on { Col::Ink } else { Col::Text }, 1.0)));
    for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let (o, i) = (if on { 3.5 } else { 8.0 }, if on { 8.0 } else { 3.5 }); // 꺾쇠 꼭짓점 · 팔 끝
        let k = c + vec2(sx * o, sy * o);
        p.line_segment([k, pos2(c.x + sx * i, k.y)], st);
        p.line_segment([k, pos2(k.x, c.y + sy * i)], st);
    }
}

/// 아래 탭 아이콘(22 상자 · 선 1.6): 캔들 · 지구 · 기사 · 스마일 곡선 · 지갑
fn nav_icon(p: &Painter, c: Pos2, i: usize, col: Color32) {
    let st = Stroke::new(1.6, col);
    let l = |a: (f32, f32), b: (f32, f32)| p.line_segment([c + vec2(a.0, a.1), c + vec2(b.0, b.1)], st);
    let bx = |x: f32, y: f32, w: f32, h: f32, rad: u8| p.rect_stroke(Rect::from_min_size(c + vec2(x, y), vec2(w, h)), CornerRadius::same(rad), st, StrokeKind::Middle);
    match i {
        0 => for (x, y0, y1, b0, b1) in [(-7.0, -6.0, 8.0, -2.0, 5.0), (0.0, -9.0, 6.0, -6.0, 1.0), (7.0, -7.0, 9.0, -3.0, 6.0)] { l((x, y0), (x, y1)); p.rect_filled(Rect::from_min_max(c + vec2(x - 2.5, b0), c + vec2(x + 2.5, b1)), 1.0, col); },
        1 => { p.circle_stroke(c, 9.0, st); l((-9.0, 0.0), (9.0, 0.0)); p.add(egui::epaint::EllipseShape::stroke(c, vec2(4.0, 9.0), st)); }
        2 => { bx(-9.0, -8.0, 18.0, 16.0, 3); l((-5.0, -3.5), (5.0, -3.5)); l((-5.0, 0.5), (5.0, 0.5)); l((-5.0, 4.5), (1.0, 4.5)); }
        3 => { p.add(egui::Shape::line((0..=12).map(|k| { let x = k as f32 * 1.5 - 9.0; c + vec2(x, 6.0 - x * x * 0.16) }).collect(), st)); l((-9.0, 9.0), (9.0, 9.0)); l((0.0, 3.0), (0.0, 9.0)); }
        _ => { bx(-9.0, -6.0, 18.0, 14.0, 3); l((-9.0, -1.5), (9.0, -1.5)); p.circle_filled(c + vec2(4.5, 3.5), 1.6, col); }
    }
}

fn txt(p: &Painter, at: egui::Pos2, a: Align2, s: &str, size: f32, wt: u16, c: Color32) -> Rect { p.text(at, a, s, fid(size, wt), c) }
fn tap(ui: &egui::Ui, r: Rect, id: &str) -> bool { ui.interact(r, ui.scope_id().with(id), Sense::click()).clicked() }
/// 12-09 진단 M1: 누르는 자리 = 그 칸 폭 × 줄 높이(48 이 안 되면 위아래로 48 까지)
fn hit48(x: egui::Rangef, row: Rect) -> Rect { Rect::from_x_y_ranges(x, row.y_range()).expand2(vec2(0.0, ((48.0 - row.height()) / 2.0).max(0.0))) }
/// 줄 안 단추 가운데 높이: 줄이 56 넘게 높으면(도구 줄) 위에서 28 -- 아래 탭 줄과 떨어지게
fn mid_y(row: Rect) -> f32 { row.min.y + (row.height() / 2.0).min(28.0) }

/// 칩(DESIGN chip · chip-on): 보이는 높이 30 · 누르는 자리는 줄 높이 전체. 반환 = (눌림, 오른쪽 끝)
fn chip(ui: &egui::Ui, x: f32, row: Rect, label: &str, on: bool, id: &str) -> (bool, f32) {
    let p = ui.painter();
    let w = p.layout_no_wrap(label.to_owned(), fid(12.5, 700), Color32::WHITE).size().x + 22.0;
    let r = Rect::from_center_size(pos2(x + w / 2.0, mid_y(row)), vec2(w, 30.0));
    let (fill, line, ink) = if on { (rgba(Col::Amber, 0.13), rgba(Col::Amber, 0.45), rgba(Col::Amber, 1.0)) } else { (rgba(Col::Lift, 0.05), rgba(Col::Line, 1.0), rgba(Col::Muted, 1.0)) };
    p.rect(r, CornerRadius::same(7), fill, Stroke::new(1.0, line), StrokeKind::Inside);
    txt(p, r.center(), Align2::CENTER_CENTER, label, 12.5, 700, ink);
    (tap(ui, hit48(r.x_range(), row), id), r.max.x)
}

/// 머리 줄 단추(caret = 지금 값 + 아래 화살표): 오른쪽 끝 x 에서 · 반환 = (눌림, 왼쪽 끝)
fn drop_btn(ui: &egui::Ui, right: f32, row: Rect, label: &str, caret: bool, on: bool, id: &str) -> (bool, f32) {
    let p = ui.painter();
    let w = p.layout_no_wrap(label.to_owned(), fid(12.5, 700), Color32::WHITE).size().x + if caret { 36.0 } else { 22.0 };
    let b = Rect::from_min_max(pos2(right - w, row.center().y - 16.0), pos2(right, row.center().y + 16.0));
    p.rect(b, CornerRadius::same(10), rgba(if on { Col::Accent } else { Col::Lift }, if on { 0.16 } else { 0.04 }), Stroke::new(1.0, rgba(if on { Col::Accent } else { Col::Line }, if on { 0.7 } else { 1.0 })), StrokeKind::Inside);
    txt(p, pos2(b.min.x + 11.0, b.center().y), Align2::LEFT_CENTER, label, 12.5, 700, rgba(Col::Ink, 1.0));
    let c = pos2(b.max.x - 14.0, b.center().y + 1.0);
    if caret { p.add(egui::Shape::convex_polygon(vec![c + vec2(-4.0, -2.0), c + vec2(4.0, -2.0), c + vec2(0.0, 3.0)], rgba(Col::Muted, 1.0), Stroke::NONE)); }
    (tap(ui, hit48(b.x_range(), row), id), b.min.x)
}
/// 고르기 판(한 줄 · 밖을 누르면 닫힌다 -- top 위는 그 판을 여는 단추 자리라 안 닫는다): 반환 = (고른 칸, 닫아야 하나)
fn pick_row(ui: &egui::Ui, top: f32, labels: &[&str], on: Option<usize>, id: &'static str) -> (Option<usize>, bool) {
    let full = ui.ctx().content_rect();
    let p = ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new(id)));
    p.rect_filled(full, 0.0, Color32::from_black_alpha(120));
    let (cols, gap) = (labels.len(), 8.0);
    let w = full.width().min(480.0) - 2.0 * PAD;
    let cw = (w - gap * (cols - 1) as f32) / cols as f32;
    let panel = Rect::from_min_size(pos2(full.min.x + PAD - 8.0, top), vec2(w + 16.0, HIT + 16.0));
    p.rect(panel, CornerRadius::same(12), Color32::from_rgb(0x23, 0x28, 0x31), Stroke::new(1.0, rgba(Col::Line, 1.0)), StrokeKind::Inside);
    let mut hit = None;
    for (i, s) in labels.iter().enumerate() {
        let cell = Rect::from_min_size(panel.min + vec2(8.0 + i as f32 * (cw + gap), 8.0), vec2(cw, HIT));
        let sel = on == Some(i);
        p.rect(cell, CornerRadius::same(9), rgba(if sel { Col::Accent } else { Col::Lift }, if sel { 0.16 } else { 0.05 }), Stroke::new(1.0, rgba(if sel { Col::Accent } else { Col::Line }, if sel { 0.7 } else { 1.0 })), StrokeKind::Inside);
        p.text(cell.center(), Align2::CENTER_CENTER, s, fid(if s.len() > 5 { 10.5 } else { 12.5 }, 700), rgba(if sel { Col::Ink } else { Col::Text }, 1.0));
        if ui.interact(cell, egui::Id::new((id, i)), Sense::click()).clicked() { hit = Some(i); }
    }
    let out = ui.input(|i| i.pointer.any_click()) && !ui.input(|i| i.pointer.interact_pos()).is_some_and(|q| panel.contains(q) || q.y < top);
    (hit, out || hit.is_some())
}

/// LONG·SHORT(DESIGN button-long/short: 채우지 않는 알약 · 방향색 글자와 테) -- locked = 45% 투명(입력이 잠긴 모양)
fn side_btn(ui: &egui::Ui, x: egui::Rangef, row: Rect, label: &str, c: Col, locked: bool, id: &str) -> bool {
    let p = ui.painter();
    let k = if locked { 0.45 } else { 1.0 };
    let (cy, hh) = (mid_y(row), (row.height() / 2.0 - 6.0).min(24.0)); // 12-09 진단 M1: 주문 줄 = 높이 48 · 가로 머리 줄(44) = 옆 단추와 같은 32(누르는 자리는 줄 높이)
    let r = Rect::from_x_y_ranges(x, cy - hh..=cy + hh);
    p.rect(r, CornerRadius::same(hh as u8), rgba(Col::Lift, 0.04 * k), Stroke::new(1.0, rgba(c, 0.45 * k)), StrokeKind::Inside);
    txt(p, r.center(), Align2::CENTER_CENTER, label, 13.0, 800, rgba(c, k));
    tap(ui, hit48(x, row), id)
}

/// 한 덩이 테 안에 칸 여럿(고른 칸만 밝은 면) -- x0 = 왼쪽 끝 · max_w = 쓸 수 있는 폭(모자라면 칸 여백을 줄인다). 반환 = (누른 칸, 오른쪽 끝 x)
fn seg(ui: &egui::Ui, x0: f32, max_w: f32, row: Rect, labels: &[&str], on: usize, id: &str) -> (Option<usize>, f32) {
    let p = ui.painter();
    let mut ws: Vec<f32> = labels.iter().map(|s| p.layout_no_wrap((*s).to_owned(), fid(12.5, 700), Color32::WHITE).size().x).collect();
    let pad = ((max_w - ws.iter().sum::<f32>()) / ws.len() as f32).clamp(8.0, 20.0);
    ws.iter_mut().for_each(|w| *w += pad);
    let w: f32 = ws.iter().sum();
    let b = Rect::from_min_max(pos2(x0, row.center().y - 16.0), pos2(x0 + w, row.center().y + 16.0));
    p.rect(b, CornerRadius::same(10), rgba(Col::Lift, 0.04), Stroke::new(1.0, rgba(Col::Line, 1.0)), StrokeKind::Inside);
    let (mut hit, mut cx) = (None, x0);
    for (i, s) in labels.iter().enumerate() {
        let cell = Rect::from_min_size(pos2(cx, b.min.y), vec2(ws[i], b.height()));
        if i == on { p.rect(cell.shrink(3.0), CornerRadius::same(7), rgba(Col::Accent, 0.16), Stroke::new(1.0, rgba(Col::Accent, 0.7)), StrokeKind::Inside); }
        txt(p, cell.center(), Align2::CENTER_CENTER, s, 12.5, 700, rgba(if i == on { Col::Ink } else { Col::Muted }, 1.0));
        if tap(ui, hit48(cell.x_range(), row), &format!("{id}{i}")) { hit = Some(i); }
        cx += ws[i];
    }
    (hit, x0 + w)
}
fn seg_view(ph: &mut Phone, ui: &egui::Ui, x: f32, max_w: f32, row: Rect) -> f32 {
    let (hit, x1) = seg(ui, x, max_w, row, &VIEWS, ph.view, "view");
    if let Some(v) = hit.filter(|v| *v != ph.view) { ph.set_view(v); }
    x1
}

/// 플롯에서 시작한 끌기는 플롯 몫: 끌기를 받는 위젯을 플롯 위에 얹어 밀기 영역(ScrollArea)이 그 끌기를 못 잡게 한다(차트는 사건을 직접 읽는다).
/// 전엔 누른 자리를 보고 밀기를 껐다 켰는데, egui 는 지난 장 위젯으로 누르기를 나눠서 떼는 순간 페이지가 같이 튀었다(e2e page_scrolls_*)
fn grab(ui: &egui::Ui, plot: Rect) { if plot.is_positive() { ui.interact(plot, ui.scope_id().with("plot-grab"), Sense::drag()); } }

/// 진입가 선(12-11 사용자 «앱 풋프린트에 진입가격이 안 보인다»): 보유분마다 강조색 실선 + 왼쪽 값 -- 주문 층(지문) 잠금과 무관 · 보이는 가격 밖이면 선 없이 그쪽 끝에 ↑↓ 값만
fn entry_lines(p: &Painter, o: Pos2, g: &rtui::LastGeo, es: &[(bool, f64)]) {
    let c = rgba(Col::Accent, 1.0);
    let (l, top, bot) = (o.x + g.ml as f32, o.y + g.mt as f32, o.y + g.pb as f32);
    for (long, v) in es {
        let y = top + ((g.ymax - v) / (g.ymax - g.ymin)) as f32 * (bot - top);
        if !y.is_finite() { continue; }
        let off = if y < top { "↑ " } else if y > bot { "↓ " } else { "" };
        if off.is_empty() { p.line_segment([pos2(l, y), pos2(l + g.cw as f32, y)], Stroke::new(1.5, c)); }
        let gal = p.layout_no_wrap(format!("{off}{} 진입 {}", if *long { "롱" } else { "숏" }, rtui::ord::line_fmt(*v)), fid(11.0, 700), c);
        let b = Rect::from_min_size(pos2(l + 4.0, y.clamp(top + 10.0, bot - 10.0) - 9.0), vec2(gal.size().x + 12.0, 18.0));
        p.rect(b, CornerRadius::same(5), rtui::draw::cover(0.9), Stroke::new(1.0, c), StrokeKind::Inside);
        p.galley(b.center() - gal.size() / 2.0, gal, c);
    }
}

/// 손익절 선(12-18 펜 메모 «MANAGE 를 눌러야 보이는데 상시로»): 주문 층이 잠긴 동안만 읽기 전용으로 -- 풀리면 주문 층이 같은 선을 끌 수 있게 그린다.
///   모양 = 주문 층 선과 같게(점선 · 익절 초록 · 손절 빨강 · 닿으면 손익 알약) · 알약은 플롯 45% 자리(왼쪽 진입가 꼬리표 · 오른쪽 지지·저항 꼬리표·현재가 알약과 안 겹치게) · 보이는 가격 밖이면 그쪽 끝에 ↑↓ 알약만
fn bracket_lines(p: &Painter, o: Pos2, g: &rtui::LastGeo, bs: &[(bool, f64, f64, Option<f64>)]) {
    let (l, top, bot) = (o.x + g.ml as f32, o.y + g.mt as f32, o.y + g.pb as f32);
    let mut tags = vec![];
    for (tp, v, pnl, share) in bs {
        let c = rgba(if *tp { Col::Good } else { Col::Bad }, 1.0);
        let y = top + ((g.ymax - v) / (g.ymax - g.ymin)) as f32 * (bot - top);
        if !y.is_finite() { continue; }
        let off = if y < top { "↑ " } else if y > bot { "↓ " } else { "" };
        if off.is_empty() { p.extend(egui::Shape::dashed_line(&[pos2(l, y), pos2(l + g.cw as f32, y)], Stroke::new(1.5, c), 6.0, 5.0)); }
        let sh = share.map_or(String::new(), |s| format!(" · {}%", (s * 100.0).round()));
        tags.push((y.clamp(top + 10.0, bot - 10.0), y, c, format!("{off}{}${}{sh}", if *pnl >= 0.0 { "+" } else { "−" }, rtui::data::to_fixed(pnl.abs(), 1))));
    }
    // 겹침 정리(ord.rs armed_tags 와 같은 꼴): 위→아래 한 번 · 아래→위 한 번 -- 화면 밖 분할 조각이 한 자리에 포개지지 않게
    tags.sort_by(|a, b| a.1.total_cmp(&b.1)); // 화면 밖 조각도 실제 가격 차례(먼 익절이 더 바깥)
    for k in 1..tags.len() { tags[k].0 = tags[k].0.max(tags[k - 1].0 + 24.0); }
    for k in (0..tags.len()).rev() { let hi = if k + 1 < tags.len() { tags[k + 1].0 - 24.0 } else { bot - 10.0 }; tags[k].0 = tags[k].0.min(hi); }
    for (y, _, c, s) in tags {
        let gal = p.layout_no_wrap(s, rtui::draw::mono(11.5, 700), c);
        let b = Rect::from_center_size(pos2(l + g.cw as f32 * 0.45, y), vec2(gal.size().x + 16.0, 20.0));
        p.rect(b, CornerRadius::same(10), rtui::draw::cover(0.9), Stroke::new(1.0, c), StrokeKind::Inside);
        p.galley(b.center() - gal.size() / 2.0, gal, c);
    }
}

impl Phone {
    pub fn ui(&mut self, ui: &mut egui::Ui, top: f32, bottom: f32, cpu_ms: Option<f32>) {
        let full = ui.ctx().content_rect();
        let had_help = self.help.is_some(); // 이번 장에 연 판은 같은 누르기로 안 닫는다
        let l = lay(full, top, bottom);
        ui.painter().rect_filled(full, 0.0, NIGHT);
        // 도구 줄은 풋프린트 탭 것 -- 나머지 탭은 그 자리까지 내용
        let body = Rect::from_min_max(l.chart.min, pos2(l.chart.max.x, l.nav.map_or(l.chart.max.y, |n| n.min.y)));
        if self.tab == 0 {
            // 보유 종목 줄(세로 화면 · 포지션이나 알릴 것(끊김 · 새 판)이 있을 때만): 머리 줄 바로 아래 한 줄 -- 그만큼 차트가 내려간다
            let held = if l.tools.is_some() { rtui::acct::chips(self.chart.feed.acct.as_ref(), &self.chart.feed.prices) } else { vec![] };
            let hh = if l.tools.is_some() && (!held.is_empty() || self.upd.is_some() || !self.word().0.is_empty()) { HELD_H } else { 0.0 };
            if hh > 0.0 { self.held(ui, Rect::from_min_size(l.chart.min, vec2(l.chart.width(), hh)), &held); }
            let l = Lay { chart: Rect::from_min_max(l.chart.min + vec2(0.0, hh), l.chart.max), ..l };
            self.flow(ui, l.chart);
            // 주문 아래 판(rtui ordui · 차트 밖) 밑의 카드·밀기가 그 누르기·끌기를 같이 받지 않게 덮는다
            if let Some(r) = rtui::ordui::sheet().filter(|_| self.view == 0) { ui.interact(r, ui.scope_id().with("ord-sheet"), Sense::click_and_drag()); }
        } else if self.tabs.is_some() { self.shrunk(ui, body); } else { self.empty(ui, body); }
        self.bar(ui, &l, cpu_ms);
        if let Some(r) = l.tools { if self.tab == 0 { self.tools(ui, r.shrink2(vec2(PAD, 0.0))); } }
        if let Some(r) = l.nav { self.nav(ui, r, bottom); }
        if self.pick { self.picker(ui, &l); }
        if self.pick_tf && self.tab == 0 && self.view == 2 { // 틱 크기 고르기
            let names = rtui::tick::SIZES.map(|n| n.to_string());
            let (hit, close) = pick_row(ui, l.bar.max.y + 2.0, &names.each_ref().map(|s| s.as_str()), rtui::tick::SIZES.iter().position(|n| *n == self.tick_n), "tick-pick");
            if let Some(i) = hit { self.tick_n = rtui::tick::SIZES[i]; }
            if close { self.pick_tf = false; }
        } else if self.pick_tf && self.tab == 0 { // 봉 고르기: 일봉·4시간봉은 그 자료가 있는 종목만(rtui fpd::asset_on)
            let n = if rtui::fpd::asset_on(&self.chart.feed.asset) { 6 } else { 4 };
            let (hit, close) = pick_row(ui, l.bar.max.y + 2.0, &TFS[..n], Some(self.tf_now()), "tf-pick");
            if let Some(i) = hit { self.set_tf(i); }
            if close { self.pick_tf = false; }
        }
        if self.sheet && self.tab == 0 { self.tool_sheet(ui, &l); }
        if self.help.is_some() { self.help_sheet(ui, had_help); }
    }

    /// «?» 설명 판(아래에서 · 화면 폭 · 높이 ≤ 화면 60%) -- 아무 데나 누르면 닫힌다(뒤로도)
    fn help_sheet(&mut self, ui: &mut egui::Ui, had: bool) {
        let Some(title) = self.help.clone() else { return };
        let full = ui.ctx().content_rect();
        let p = ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("help-sheet")));
        p.rect_filled(full, 0.0, Color32::from_black_alpha(120));
        let w = full.width() - 2.0 * PAD;
        let mut job = egui::text::LayoutJob::simple(rtui::help::body(&title).unwrap_or("").to_owned(), fid(13.0, 400), rgba(Col::Text, 1.0), w - 24.0);
        job.sections.iter_mut().for_each(|s| s.format.line_height = Some(13.0 * 1.6));
        let g = ui.ctx().fonts_mut(|f| f.layout_job(job));
        let h = (16.0 + 22.0 + 12.0 + g.size().y + 16.0 + 30.0).min(full.height() * 0.6);
        let b = Rect::from_min_max(pos2(full.min.x, full.max.y - h), full.max);
        p.rect(b, CornerRadius { nw: 16, ne: 16, sw: 0, se: 0 }, Color32::from_rgb(0x23, 0x28, 0x31), Stroke::new(1.0, rgba(Col::Line, 1.0)), StrokeKind::Inside);
        txt(&p, b.min + vec2(PAD + 12.0, 16.0), Align2::LEFT_TOP, &title, 15.0, 700, rgba(Col::Ink, 1.0));
        txt(&p, pos2(b.max.x - PAD - 12.0, b.min.y + 16.0), Align2::RIGHT_TOP, "닫기", 13.0, 600, rgba(Col::Muted, 1.0));
        let body = Rect::from_min_max(b.min + vec2(PAD + 12.0, 50.0), b.max - vec2(PAD, 30.0));
        p.with_clip_rect(body).galley(body.min, g, Color32::WHITE);
        ui.interact(full, egui::Id::new("help-sheet-cover"), Sense::click_and_drag()); // 뒤 카드·밀기가 같이 받지 않게
        if had && ui.input(|i| i.pointer.any_click()) { self.help = None; }
    }

    /// 풋프린트 탭 = 모바일 대시보드와 같은 세로 흐름: 차트 → 아래 프로파일 칸(rtui fp::PROF_PANEL) → 1초 수급 → 시장 맥락 → 예측.
    /// 첫 화면 = 차트가 꽉 채운다(12-10 펜 메모) -- 프로파일부터는 밀어 본다: 가격 칸 안 끌기는 차트 몫이라 바닥 레인·시간축에서 민다(맨 아래 손잡이를 누르면 내려간다).
    /// ponytail: 차트는 화면 좌표의 누르기를 직접 읽는다 -- 차트가 도구 줄·탭 밑으로 밀려 들어간 채 그 줄을 누르면 차트도 같이 받는다(툴팁이 뜰 수 있음). 거슬리면 rtui Chart 에 입력 상자를 넘긴다
    fn flow(&mut self, ui: &mut egui::Ui, view: Rect) {
        if self.view == 2 { // 틱: 고른 한 칸이 화면 전부(밀기 없음 -- 칸 안 끌기·확대가 그대로) · rtui 는 위 44 를 단추 줄 자리로 비운다 → 그만큼 올려 그린다
            ui.painter().rect_filled(view, 0.0, CHART_BG);
            rtui::tick::set_solo((view.width() <= view.height()).then_some(self.tick_n)); // 가로 = 다섯 칸 격자 전부
            let now = ui.input(|i| i.time) * 1000.0;
            ui.scope_builder(UiBuilder::new().max_rect(view), |ui| { ui.set_clip_rect(view); rtui::tick::ui(&mut self.chart, ui, now, view.min - vec2(0.0, 38.0), view.width() as f64, view.height() as f64 + 38.0); });
            if self.side.is_none() { self.chart.feed.out.clear(); } // 서버 연결 전: 물을 곳이 없다
            return;
        }
        let land = view.width() > view.height();
        let panel = rtui::fp::PROF_PANEL as f32;
        let chart_h = if land { view.height() } else { view.height().max(360.0) } + panel;
        // 일봉·4시간봉 풋프린트 = 차트 자리를 덮는다(웹 tabs.rs 와 같은 갈래 · 아래 프로파일 칸 없음 · 주문 선 없음) · 맨 아래 24 = 미는 자리
        let alt = rtui::fpd::on();
        let box_h = if alt { chart_h - panel - if land { 0.0 } else { GRIP } } else { chart_h };
        let zone = Rect::from_min_max(self.plot.min, self.plot.max + vec2(0.0, if alt { 0.0 } else { LANES })).intersect(view); // 차트 그림 전부(가격 칸 + 레인)
        let in_plot = ui.input(|i| i.pointer.press_origin().or(i.pointer.hover_pos())).is_some_and(|q| zone.contains(q));
        // 캔들 정보·«지표 방향» 판 = 차트를 길게 누르는 동안만(0.35초 · 그 전에 10px 넘게 움직이면 끌기) -- 누른 채 움직이면 차트는 서고 십자선만 따라간다
        let (down, from, at, held) = ui.input(|i| (i.pointer.primary_down(), i.pointer.press_origin(), i.pointer.interact_pos(), i.pointer.press_start_time().map_or(0.0, |t| i.time - t)));
        self.peek = down && !alt && !self.sheet && ui.ctx().multi_touch().is_none() && from.zip(at).is_some_and(|(a, b)| zone.contains(a) && !rtui::ordui::grabs(a) && (self.peek || (held > 0.35 && a.distance(b) < 10.0)));
        if self.peek { ui.input_mut(|i| i.events.retain(|e| !matches!(e, egui::Event::PointerMoved(_)))); } else if down && in_plot { ui.ctx().request_repaint(); }
        rtui::set_quiet(!self.peek);
        let src = egui::scroll_area::ScrollSource { scroll_bar: false, drag: egui::scroll_area::DragScroll::Always, mouse_wheel: !in_plot };
        ui.scope_builder(UiBuilder::new().max_rect(view), |ui| {
            ui.set_clip_rect(view);
            ui.painter().rect_filled(view, 0.0, CHART_BG); // 바탕은 여기서 한 번(카드마다 rtui 가 칠하면 앞 카드를 덮는다 -- Chart::bg 는 투명)
            // 스크롤 막대는 안 둔다: 폰 오른쪽 끝 8px 을 누르면 막대가 받아 페이지가 튄다(시험 option_scope_chips 가 찾음)
            let mut sa = egui::ScrollArea::vertical().scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden);
            if let Some(y) = self.jump.take() { sa = sa.vertical_scroll_offset(y); }
            sa.auto_shrink(false).scroll_source(src).scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden).show(ui, |ui| {
                let w = ui.available_width();
                if self.view == 1 { self.liq_flow(ui, w, view); return; }
                let full = self.full && land; // 전체화면 = 차트가 화면 전부(아래 칸·카드는 세로 화면에서)
                let r = ui.allocate_exact_size(vec2(w, if full { view.height() } else { box_h + if alt && !land { GRIP } else { 0.0 } }), Sense::hover()).0;
                let r = Rect::from_min_size(r.min, vec2(w, box_h));
                self.plot = Rect::from_min_max(r.min, r.max - vec2(0.0, if alt { if land { 0.0 } else { GRIP } } else { panel + if full { 0.0 } else { LANES } })).intersect(view);
                grab(ui, self.plot);
                let (now, t, c) = (if self.side.is_some() { self.now } else { self.demo_now }, self.now, &mut self.chart);
                (c.origin, c.cfg.w_all, c.cfg.h_all) = (r.min, w as f64, chart_h as f64);
                rtui::ordui::set_dock(Some(view)); // 폰: 주문 상자·관리 창 = 차트 밖 아래 판(도구 줄 바로 위)
                if alt { ui.scope(|ui| { ui.set_clip_rect(r.intersect(view)); let (o, w, h) = (r.min, w as f64, box_h as f64); rtui::fpd::ui(c, ui, t, o, w, h); }); }
                else {
                    rtui::ordui::input(ui, t); // 주문 층(켜져 있을 때만) -- 그 단추·꼬리표 위 누르기는 차트가 안 받는다(page.rs 와 같은 순서)
                    ui.scope(|ui| { ui.set_clip_rect(r.intersect(view)); c.ui(ui, t); });
                }
                if let Some(g) = if alt { rtui::fpd::geo() } else { c.geo } {
                    let p = ui.painter().with_clip_rect(r.intersect(view));
                    if !rtui::ord::on() { bracket_lines(&p, r.min, &g, &rtui::acct::brackets(c.feed.acct.as_ref(), &c.feed.asset)); }
                    entry_lines(&p, r.min, &g, &rtui::acct::entries(c.feed.acct.as_ref(), &c.feed.asset));
                }
                rtui::ordui::paint(ui, c.origin, if alt { None } else { c.geo }, w, r.intersect(view), t); // 덮는 보기 = 주문 층 숨김(웹 ordAltOn)
                if full { return; }
                if !land { // 손잡이: 아래에 더 있다는 표시 · 누르면 한 화면 내려간다
                    let g = Rect::from_min_max(pos2(r.min.x, r.min.y + view.height() - GRIP), pos2(r.max.x, r.min.y + view.height()));
                    ui.painter().rect_filled(Rect::from_center_size(pos2(g.center().x, g.max.y - 4.0), vec2(36.0, 3.0)), CornerRadius::same(2), rgba(Col::Muted, 0.55));
                    if tap(ui, g, "grip") { ui.scroll_with_delta(vec2(0.0, 60.0 - view.height())); }
                }
                let mut side = self.side.as_mut();
                // 아래 카드: rtui 카드를 폰 폭으로 그대로(1초 수급 · 시장 맥락 ①② · ⑤ 예측 줄 -- 데스크톱 오른쪽 칸과 같은 것)
                let mut card = |ui: &mut egui::Ui, i: usize, title: &str, h: Option<f32>, draw: &mut dyn FnMut(&mut rtui::Chart, &mut egui::Ui) -> f32| {
                    let c: &mut rtui::Chart = match side.as_mut() { Some(s) => &mut s[i], None => &mut *c };
                    let at = ui.cursor().min + vec2(PAD, 22.0);
                    txt(ui.painter(), at, Align2::LEFT_BOTTOM, title, 11.0, 700, rgba(Col::Muted, 1.0));
                    (c.origin, c.cfg.w_all) = (at + vec2(0.0, 8.0), (w - 2.0 * PAD) as f64);
                    if let Some(h) = h { c.cfg.h_all = h as f64; }
                    let h = draw(c, ui);
                    ui.allocate_space(vec2(w, 30.0 + h + 10.0));
                };
                card(ui, 0, "1초 수급", Some(300.0), &mut |c, ui| { c.ui_s1(ui); 300.0 });
                card(ui, 1, "시장 맥락", None, &mut |c, ui| { c.ui_mc(ui); rtui::mc::H as f32 });
                card(ui, 2, "예측", None, &mut |c, ui| c.ui_dirs(ui, now) as f32);
            });
        });
    }

    /// «청산» 보기: rtui 판 다섯(liqv.rs)을 한 줄로 쌓는다(원본 좁은 화면도 쌓기) -- 남은 매물 · 청산맵 · 오늘 누적 · 최대 고통 · 코인별
    fn liq_flow(&mut self, ui: &mut egui::Ui, w: f32, view: Rect) {
        use rtui::liqv::{self, P};
        const HS: [(f64, f64); 5] = [(354.0, 40.0), (454.0, 40.0), (250.0, 18.0), (354.0, 40.0), (360.0, 18.0)]; // 12-09 진단 P3: 기간 칩 판 머리 26 → 40(판 높이도 그만큼)
        let total: f64 = HS.iter().map(|h| h.0 + 1.0).sum::<f64>() + 1.0;
        let at = ui.allocate_exact_size(vec2(w, total as f32), Sense::hover()).0.min;
        let mut y = 1.0;
        let ps: Vec<(usize, P)> = HS.iter().enumerate().map(|(i, (h, hh))| { let p = P { r: [1.0, y, w as f64 - 2.0, *h], hh: *hh }; y += h + 1.0; (i, p) }).collect();
        let (now, c) = (if self.side.is_some() { self.now } else { self.demo_now }, &mut self.chart);
        if let Some(hit) = liqv::frame(c, ui, at, [0.0, 0.0, w as f64, total], &ps, 0.0) { liqv::press(c, hit); }
        let o = |b: [f64; 4]| at + vec2(b[0] as f32, b[1] as f32);
        let b = ps[0].1.body();
        let (top, lh) = c.rem_top_lh(ui, now, b[2]);
        self.plot = Rect::from_min_size(o(b), vec2(b[2] as f32, b[3] as f32)).intersect(view); // 남은 매물 그림은 끌어 옮긴다 -- 거기서 시작한 끌기는 페이지를 안 민다
        grab(ui, self.plot);
        c.rem_at(ui, now, o(b), b[2], b[3] - top - 5.0 - lh);
        let b = ps[1].1.body();
        c.liq_at(ui, o(b), b[2], b[3] - liqv::LEG1);
        c.liqx_at(ui, now, at, [ps[2].1.body(), ps[3].1.body(), ps[4].1.body()]);
    }

    /// 연결 꼬리표(글 · 색): 글이 비면 «연결됨» = 초록 점
    fn word(&self) -> (String, Col) { self.tag.clone().unwrap_or(("합성 자료".into(), Col::Amber)) }
    /// 머리 줄 하나: 코인 이름 · 연결 점 | 보기 | (가로면 주문) 도구 · 봉 · 전체화면 -- 세로의 긴 꼬리표·새 판 칩은 아래 보유 줄에
    fn bar(&mut self, ui: &mut egui::Ui, l: &Lay, cpu_ms: Option<f32>) {
        let (r, p) = (l.bar, ui.painter().clone());
        p.rect_filled(Rect::from_min_max(pos2(r.min.x, r.min.y - 200.0), r.max), 0.0, NIGHT); // 상태 표시줄 밑까지 같은 바닥
        let (land, y1) = (l.tools.is_none(), r.center().y);
        let live = self.side.is_some();
        // 풋프린트 탭 = 코인 이름이 제목 · 나머지 탭 = 탭 이름이 제목(코인은 오른쪽 칩)
        let unit = self.chart.cfg.unit.clone();
        let name = txt(&p, pos2(r.min.x + PAD, y1), Align2::LEFT_CENTER, if self.tab == 0 { &unit } else { TABS[self.tab] }, 20.0, DISPLAY, rgba(Col::Ink, 1.0));
        // 코인 바꾸기: 이름을 누르면 고르기 판(서버 연결일 때만 -- 합성 자료는 ETH 하나)
        let name = if live && self.tab == 0 { let c = pos2(name.max.x + 9.0, y1 + 1.0); p.add(egui::Shape::convex_polygon(vec![c + vec2(-4.5, -2.5), c + vec2(4.5, -2.5), c + vec2(0.0, 3.0)], rgba(Col::Muted, 1.0), Stroke::NONE));
            let hit = Rect::from_min_max(pos2(r.min.x, y1 - HIT / 2.0), pos2(c.x + 12.0, y1 + HIT / 2.0));
            if tap(ui, hit, "asset") { self.pick = !self.pick; }
            Rect::from_min_max(name.min, pos2(c.x + 6.0, name.max.y)) } else { name };
        // 거짓 없는 꼬리표: 서버 연결 상태(glue::Link) · 연결이 없으면 «합성 자료» -- 프레임 시간은 A0 통과 기준이라 같이 적는다
        let (word, col) = self.word();
        let tight = self.tab == 0 && !land; // 세로 풋프린트: 한 줄에 다 들어가게 점은 이름 화살표 위 · 글은 보유 줄
        // 연결됨(글 없음) = 초록 점 하나 · 나머지 상태는 글로(무엇이 잘못됐는지 읽혀야 한다)
        let mut x = if tight { p.circle_filled(pos2(name.max.x - if live { 0.0 } else { -6.0 } + 1.0, y1 - 8.0), 3.0, rgba(col, 1.0)); name.max.x + 12.0 } else if word.is_empty() { p.circle_filled(pos2(name.max.x + 13.0, y1 + 1.0), 3.5, rgba(col, 1.0)); name.max.x + 28.0 } else {
            let tag = cpu_ms.map_or(word.to_owned(), |m| format!("{word} · {m:.1}ms"));
            txt(&p, pos2(name.max.x + 10.0, y1 + 1.0), Align2::LEFT_CENTER, &tag, 11.0, 600, rgba(col, 1.0)).max.x + 12.0 };
        // 새 판 알림: 연결 꼬리표 옆 칩 -- 누르면 받아서 설치 화면으로
        if let Some(s) = self.upd.filter(|_| !tight) { let (hit, x1) = chip(ui, x, Rect::from_min_max(pos2(r.min.x, y1 - HIT / 2.0), pos2(r.max.x, y1 + HIT / 2.0)), s, true, "upd"); self.want_upd |= hit; x = x1 + 10.0; }
        if self.tab != 0 {
            if live { // 코인 칩: 보이는 높이 32 · 누르는 자리 48
                let w = p.layout_no_wrap(unit.clone(), fid(12.5, 700), Color32::WHITE).size().x + 34.0;
                let b = Rect::from_min_max(pos2(r.max.x - PAD - w, y1 - 16.0), pos2(r.max.x - PAD, y1 + 16.0));
                p.rect(b, CornerRadius::same(16), rgba(Col::Lift, 0.05), Stroke::new(1.0, rgba(Col::Line, 1.0)), StrokeKind::Inside);
                txt(&p, pos2(b.min.x + 12.0, y1), Align2::LEFT_CENTER, &unit, 12.5, 700, rgba(Col::Text, 1.0));
                let c = pos2(b.max.x - 14.0, y1 + 1.0);
                p.add(egui::Shape::convex_polygon(vec![c + vec2(-4.0, -2.0), c + vec2(4.0, -2.0), c + vec2(0.0, 3.0)], rgba(Col::Muted, 1.0), Stroke::NONE));
                if tap(ui, b.expand2(vec2(4.0, 8.0)), "asset") { self.pick = !self.pick; }
            }
            return;
        }
        // 오른쪽 끝부터 [전체화면][봉·틱 크기][도구](가로면 [SHORT][LONG][MANAGE]) · 왼쪽 = 이름 · 보기
        let mut right = r.max.x - PAD;
        if self.view != 1 {
            let b = Rect::from_center_size(pos2(r.max.x - PAD - 17.0, y1), vec2(34.0, 34.0));
            full_icon(&p, b, self.full);
            if tap(ui, b.expand(5.0), "full") { self.want_full = Some(!self.full); }
            right = b.min.x - GAP;
        }
        if self.view == 0 {
            // 봉 = 단추 하나(지금 봉) → 여섯 칸 판 -- 여섯을 줄에 펴면 보기 넷과 같이 폰 폭에 안 들어간다
            let (hit, x0) = drop_btn(ui, right, r, TFS[self.tf_now()], true, self.pick_tf, "tf");
            if hit { (self.pick_tf, self.sheet) = (!self.pick_tf, false); }
            // 도구(구간 분석 · 청산맵 · 차트 지표) 판
            let (hit, x0) = drop_btn(ui, x0 - GAP, r, "도구", false, self.sheet, "tools");
            if hit { (self.sheet, self.pick_tf) = (!self.sheet, false); }
            right = x0 - GAP;
        } else if self.view == 2 && !land {
            // 틱 크기도 단추 하나 → 판(다섯 칸을 펴면 보기 넷과 겹친다)
            let (hit, x0) = drop_btn(ui, right, r, &format!("{}틱", self.tick_n), true, self.pick_tf, "tick");
            if hit { self.pick_tf = !self.pick_tf; }
            right = x0 - GAP;
        }
        seg_view(self, ui, x, right - x, r);
        if land && self.view != 2 { self.sides(ui, right - 3.0 * 80.0 - 2.0 * 12.0, right, r); }
    }

    /// 폰 «뒤로» 한 번: 안쪽부터 하나만 닫는다. false = 닫을 것이 없다(앱이 뒤로 물러난다)
    pub fn back(&mut self) -> bool {
        if self.help.take().is_some() { return true; }
        if self.pick_tf || self.sheet { (self.pick_tf, self.sheet) = (false, false); return true; }
        match back_of(self.pick, self.full, self.tab == 0 && self.view == 0) {
            Back::Pick => self.pick = false,
            Back::Full => self.want_full = Some(false),
            Back::Home => if self.tab != 0 { self.tab = 0; } else { self.set_view(0); },
            Back::Leave => return false,
        }
        true
    }

    /// 보기 바꾸기: rtui 의 «청산» 보기 자료 상태·틱 보기 켜기를 같이 맞춘다
    pub fn set_view(&mut self, v: usize) {
        (self.view, self.pick_tf) = (v, false);
        // rtui Chart::ui 는 feed.liqx 가 있으면 «청산 아랫줄» 카드로 빠진다 -- 청산 보기일 때만 들려 준다
        if v == 1 { self.chart.feed.liqx = self.liqx.take().or(self.chart.feed.liqx.take()); } else if let Some(x) = self.chart.feed.liqx.take() { self.liqx = Some(x); }
        rtui::liqv::set_on(&mut self.chart, v == 1);
        rtui::tick::set_on(v == 2);
        rtui::tick::set_solo(Some(self.tick_n));
    }

    /// 지금 봉(TFS 차례)
    pub fn tf_now(&self) -> usize { if rtui::fpd::on() { if rtui::fpd::period() == "4h" { 4 } else { 5 } } else if rtui::fp1m::on() { 0 } else { match self.chart.view.tf_k { 6 => 2, 12 => 3, _ => 1 } } }
    /// 봉 바꾸기(웹 tabs.rs set_window · 일봉 켜기와 같은 일)
    pub fn set_tf(&mut self, i: usize) {
        let a = self.chart.feed.asset.clone();
        if i >= 4 { rtui::fpd::set_on(true, if i == 4 { "4h" } else { "1d" }, &a); }
        else { rtui::fpd::set_on(false, rtui::fpd::period(), &a); rtui::fp1m::set_on(i == 0); self.chart.view.tf_button([1, 1, 6, 12][i]); self.chart.view.bars = BARS; }
        self.chart.feed.dirty = true;
    }
    /// 지표·도구 판: 구간 분석 · 청산맵(기간) · 차트 지표 켜고 끄기(웹 «지표» 팝업과 같은 스위치 -- rtui inp mcLine · 켠 것은 앱 저장에 남는다) · 밖을 누르면 닫힌다
    fn tool_sheet(&mut self, ui: &mut egui::Ui, l: &Lay) {
        let full = ui.ctx().content_rect();
        let p = ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("tool-sheet")));
        let w = full.width().min(480.0) - 2.0 * PAD;
        // 칸(글 · 켜짐 · 이름) -- None = 묶음 나눔(도구 | 지표)
        let mut items: Vec<Option<(String, bool, String)>> = vec![Some(("구간 분석".into(), rtui::rng::on(), "rng".into())), Some(("청산맵".into(), rtui::liqcol::shown(), "liqmap".into()))];
        if rtui::liqcol::shown() { for d in rtui::liqcol::DAYS { items.push(Some((format!("{d}일"), rtui::liqcol::win() == d, format!("win{d}")))); } }
        items.push(None);
        for c in rtui::inp::CHIPS.iter().filter(|c| !NO_DRAW.contains(&c.1)) { items.push(Some((c.2.into(), rtui::inp::line_on(c.1), c.1.into()))); }
        let (mut cells, mut x, mut y, mut cut) = (vec![], 0.0, 0.0, 0.0);
        for it in &items {
            let Some((s, on, k)) = it else { x = 0.0; y += HIT + 13.0; cut = y - 6.5; continue };
            let cw = p.layout_no_wrap(s.clone(), fid(12.5, 700), Color32::WHITE).size().x + 26.0;
            if x + cw > w { x = 0.0; y += HIT; }
            cells.push((x, y, cw, s, *on, k));
            x += cw + 8.0;
        }
        let h = y + HIT + 16.0;
        let top = l.bar.max.y + 2.0; // 여는 단추(머리 줄) 바로 아래
        let panel = Rect::from_min_size(pos2(full.min.x + PAD - 8.0, top), vec2(w + 16.0, h));
        p.rect(panel, CornerRadius::same(14), Color32::from_rgb(0x23, 0x28, 0x31), Stroke::new(1.0, rgba(Col::Line, 1.0)), StrokeKind::Inside);
        p.line_segment([pos2(panel.min.x + 8.0, top + 8.0 + cut), pos2(panel.max.x - 8.0, top + 8.0 + cut)], Stroke::new(1.0, rgba(Col::Line, 1.0)));
        let mut hit = None;
        for (x, y, cw, s, on, k) in cells {
            let cell = Rect::from_min_size(panel.min + vec2(8.0 + x, 8.0 + y), vec2(cw, HIT));
            let b = cell.shrink2(vec2(0.0, 6.0));
            let (fill, line, ink) = if on { (rgba(Col::Amber, 0.13), rgba(Col::Amber, 0.45), rgba(Col::Amber, 1.0)) } else { (rgba(Col::Lift, 0.05), rgba(Col::Line, 1.0), rgba(Col::Muted, 1.0)) };
            p.rect(b, CornerRadius::same(8), fill, Stroke::new(1.0, line), StrokeKind::Inside);
            p.text(b.center(), Align2::CENTER_CENTER, s, fid(12.5, 700), ink);
            if ui.interact(cell, egui::Id::new(("tool-sheet", k.as_str())), Sense::click()).clicked() { hit = Some(k.clone()); }
        }
        match hit.as_deref() {
            Some("rng") => { rtui::rng::set(!rtui::rng::on()); if !rtui::rng::on() { self.chart.rng.clear(); } }
            Some("liqmap") => rtui::liqcol::set_shown(!rtui::liqcol::shown()),
            Some(k) => if let Some(d) = k.strip_prefix("win").and_then(|d| d.parse().ok()) { rtui::liqcol::set_win(d); } else { rtui::inp::with(|s| s.toggle(k)); self.chart.feed.dirty = true; },
            None => {}
        }
        // 밖 누르기 = 닫기(판을 여는 칩이 있는 줄은 빼고 -- 그 칩이 닫는다)
        let own = |q: Pos2| panel.contains(q) || q.y < l.bar.max.y;
        if ui.input(|i| i.pointer.any_click()) && !ui.input(|i| i.pointer.interact_pos()).is_some_and(own) { self.sheet = false; }
    }
    /// 보유 종목 줄: 종목·방향 · 진입 비율(증거금 ÷ 잔고) · 수익률 · 손익 -- 웹 앱바 전광판(rtui acct::chips)과 같은 값 · 많으면 옆으로 민다 · 누르면 그 종목으로
    fn held(&mut self, ui: &mut egui::Ui, row: Rect, cs: &[rtui::acct::Chip]) {
        ui.painter().rect_filled(row, 0.0, NIGHT);
        // 줄 앞: 연결 문제(끊김 · 인증 실패 …) · 새 판 칩
        let (mut x, (word, col)) = (row.min.x + PAD, self.word());
        if !word.is_empty() { x = txt(ui.painter(), pos2(x, row.center().y), Align2::LEFT_CENTER, &word, 11.0, 600, rgba(col, 1.0)).max.x + GAP; }
        if let Some(s) = self.upd { let (hit, x1) = chip(ui, x, row, s, true, "upd"); self.want_upd |= hit; x = x1 + GAP; }
        let rest = Rect::from_min_max(pos2(x, row.min.y), row.max);
        ui.scope_builder(UiBuilder::new().max_rect(rest.with_max_x(row.max.x - PAD)), |ui| {
            ui.set_clip_rect(rest);
            egui::ScrollArea::horizontal().id_salt("held").scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden).show(ui, |ui| ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                for c in cs {
                    let (col, m) = (rgba(c.c, 1.0), rtui::draw::mono(12.0, 700));
                    let parts = [(Some(c.label.clone()), fid(12.5, 700), rgba(Col::Text, 1.0)), (c.ratio.clone(), rtui::draw::mono(12.0, 600), rgba(Col::Muted, 1.0)), (Some(c.val.clone()), m, col)]; // 종목 · 진입 비율(증거금 ÷ 잔고 -- 12-18 펜 메모 «진입비율도» · 손익보다 옅게) · 손익
                    let gs: Vec<_> = parts.into_iter().filter_map(|(s, f, k)| Some(ui.painter().layout_no_wrap(s?, f, k))).collect();
                    let w = gs.iter().map(|g| g.size().x + 8.0).sum::<f32>() + 12.0;
                    let (r, resp) = ui.allocate_exact_size(vec2(w, row.height()), Sense::click());
                    let b = r.shrink2(vec2(0.0, 4.0));
                    let on = self.chart.feed.asset == c.a;
                    ui.painter().rect(b, 8.0, if on { rgba(Col::Line, 0.5) } else { Color32::TRANSPARENT }, Stroke::new(1.0, rgba(Col::Line, 1.0)), StrokeKind::Inside);
                    let mut x = b.left() + 10.0;
                    for g in gs { let s = g.size(); ui.painter().galley(pos2(x, b.center().y - s.y / 2.0), g, Color32::WHITE); x += s.x + 8.0; }
                    if resp.clicked() { if on { if self.side.is_some() { self.manage(); } } else if let Some(a) = ASSETS.iter().find(|a| **a == c.a) { self.want_asset = Some(a); } } // 보는 종목 칩 = 청산·관리 판
                }
            }));
        });
    }
    /// 청산·관리 판 열기: 판은 풋프린트 차트 위에 뜬다 -- 다른 보기·일봉이면 풋프린트로 돌아와서
    fn manage(&mut self) { self.set_view(0); if rtui::fpd::on() { self.set_tf(1); } self.want_side = Some("MANAGE"); }
    /// 주문 단추 셋 [MANAGE][LONG][SHORT] -- x0~x1 을 똑같이 나눈다(12-10 펜 메모 «안분정렬») · 포지션이 없어도 MANAGE 자리는 남긴다(흐리게 -- LONG·SHORT 가 옮겨 다니지 않게)
    fn sides(&mut self, ui: &egui::Ui, x0: f32, x1: f32, row: Rect) {
        let off = self.side.is_none(); // 서버 연결 전 = 흐리게
        let w = (x1 - x0 - 2.0 * 12.0) / 3.0;
        let at = |k: f32| { let x = x0 + k * (w + 12.0); egui::Rangef::new(x, x + w) };
        let has = rtui::acct::chips(self.chart.feed.acct.as_ref(), &self.chart.feed.prices).iter().any(|c| c.a == self.chart.feed.asset);
        let m = side_btn(ui, at(0.0), row, "MANAGE", Col::Text, off || !has, "manage");
        let b = side_btn(ui, at(1.0), row, "LONG", Col::Good, off, "long");
        let a = side_btn(ui, at(2.0), row, "SHORT", Col::Bad, off, "short");
        if !(a || b || m) { return; }
        // 주문 = rtui 주문 층(차트 위 선 -- 웹과 같은 것). 잠겨 있으면 지문부터(lib.rs pump)
        if self.side.is_none() { self.note = Some("서버에 연결돼야 주문할 수 있습니다"); return; }
        if m && !has { self.note = Some("이 종목은 포지션이 없습니다"); return; }
        if m { self.manage(); return; }
        if self.view != 0 || rtui::fpd::on() { self.note = Some("주문 선은 풋프린트 보기(1시간봉까지)에서 엽니다"); return; }
        self.want_side = Some(if a { "SHORT" } else { "LONG" });
    }

    /// 주문 줄(엄지 자리): MANAGE·LONG·SHORT · 잠긴 단추를 누르면 줄 위에 이유 한 줄
    fn tools(&mut self, ui: &mut egui::Ui, row: Rect) {
        let right = row.max.x;
        ui.painter().rect_filled(row.expand2(vec2(PAD, 0.0)), 0.0, NIGHT);
        self.sides(ui, row.min.x, right, row);
        if let Some(s) = self.note {
            let p = ui.painter();
            let g = p.layout_no_wrap(s.to_owned(), fid(11.5, 600), rgba(Col::Text, 1.0));
            let b = Rect::from_min_size(pos2(right - g.size().x - 20.0, row.min.y - 34.0), g.size() + vec2(20.0, 14.0));
            p.rect(b, CornerRadius::same(8), Color32::from_rgb(0x2e, 0x34, 0x3e), Stroke::new(1.0, rgba(Col::Line, 1.0)), StrokeKind::Inside);
            p.galley(b.min + vec2(10.0, 7.0), g, Color32::WHITE);
            if ui.input(|i| i.pointer.any_pressed()) && !ui.rect_contains_pointer(row) { self.note = None; }
        }
    }

    /// 코인 고르기 판: 머리 줄 아래 두 줄 × 네 칸 · 밖을 누르면 닫힌다
    fn picker(&mut self, ui: &mut egui::Ui, l: &Lay) {
        let cur = ASSETS.iter().position(|a| *a == self.chart.feed.asset);
        let (hit, close) = pick_row(ui, l.bar.min.y + 46.0, &ASSETS.map(|a| rtui::asset_cfg(a).map_or("", |c| c.2)), cur, "asset-pick");
        if let Some(i) = hit.filter(|i| Some(*i) != cur) { self.want_asset = Some(ASSETS[i]); }
        if close { self.pick = false; }
    }

    /// 아래 탭 5(데스크톱 레일과 같은 차례) -- 그린 아이콘 + 이름 · 고른 탭 = 아이콘 뒤 알약 + 밝은 글(Material 탐색 줄)
    fn nav(&mut self, ui: &mut egui::Ui, r: Rect, bottom: f32) {
        let p = ui.painter().clone();
        p.rect_filled(r, 0.0, NIGHT);
        p.hline(r.x_range(), r.min.y, Stroke::new(1.0, rgba(Col::SoftLine, 1.0)));
        let w = r.width() / TABS.len() as f32;
        for (i, s) in TABS.iter().enumerate() {
            let cell = Rect::from_min_size(pos2(r.min.x + w * i as f32, r.min.y), vec2(w, r.height() - bottom));
            let (on, c) = (self.tab == i, pos2(cell.center().x, r.min.y + 22.0));
            if on { p.rect_filled(Rect::from_center_size(c, vec2(56.0, 28.0)), CornerRadius::same(14), rgba(Col::Accent, 0.18)); }
            nav_icon(&p, c, i, rgba(if on { Col::Ink } else { Col::Muted }, 1.0));
            txt(&p, pos2(c.x, r.min.y + 48.0), Align2::CENTER_CENTER, s, 11.0, if on { 800 } else { 600 }, rgba(if on { Col::Ink } else { Col::Muted }, 1.0));
            if tap(ui, cell, s) { self.tab = i; self.note = None; }
        }
    }

    /// 나머지 탭 = rtui 카드(데스크톱과 같은 코드·글자)를 화면 밖 자리에 제 폭으로 그린 뒤, 구역(Slice)별로 잘라 세로로 쌓는다(휴대폰 배치 = tab_plan).
    /// 구역 = 카드 안 상자 하나 또는 여럿(옆으로 이어 붙임 -- 표의 이름 칸 + 뒤쪽 칸). 폭에 맞춰 줄이되 SCALE_MAX 까지만 키운다. 위아래 = 밀기.
    /// 카드 안 누르기: 화면을 누른 자리를 지난 장 구역 변환으로 카드 자리(FAR)로 되돌려 rtui::set_tap 으로 넘긴다(그 그림을 그리는 동안만).
    /// ponytail: 누르기 한 번만 넘긴다 -- 카드 안 목록 밀기(뉴스 목록·계좌 그날 목록 휠)·길게 누르기 툴팁은 아직 없다
    fn shrunk(&mut self, ui: &mut egui::Ui, r: Rect) {
        const FAR: Pos2 = pos2(0.0, 30000.0);
        const BIG: f32 = 4000.0;
        let (i, now) = (self.tab - 1, self.now);
        let Some(ch) = self.tabs.as_mut().map(|t| &mut t[i]) else { return };
        let ready = self.tab_h[i] > 300.0; // 캡처용 밀기(jump)는 카드 높이를 안 다음 장부터
        let (mut widths, mut slices) = tab_plan(i, self.tab_h[i]);
        // 자리 재기용(개발): RTAPP_FULL=폭 → 카드 전체를 그 폭으로 한 구역(넓은 창에서 캡처해 구역 자리를 잰다)
        if let Some(w) = std::env::var("RTAPP_FULL").ok().and_then(|v| v.parse::<f32>().ok()) { (widths, slices) = (vec![w as f64], vec![(0, vec![[0.0, 0.0, w + 40.0, 1400.0]])]); }
        let ctx = ui.ctx().clone();
        rtui::help::phone_frame();
        let tap = ui.input(|i| if i.pointer.primary_clicked() { i.pointer.interact_pos() } else { None }).filter(|q| r.contains(*q) && !self.pick && self.help.is_none())
            // 구역 사이 틈(위아래 9)을 누른 것도 가까운 구역 것으로 본다 -- 낮은 칩의 누르는 자리가 구역 밖으로 넓어진다
            .and_then(|q| self.taps.iter().find(|t| t.0.contains(q)).or_else(|| self.taps.iter().find(|t| t.0.expand2(vec2(0.0, 9.0)).contains(q))).map(|t| (t.2, t.1.inverse() * q)));
        // 12-09 진단 P1: «?» 를 누르면 아래 판으로 설명(데스크톱 팝업은 화면 밖 좌표라 못 뜬다) -- 그 누르기는 카드에 안 넘긴다
        if let Some(t) = tap.and_then(|t| rtui::help::title_at(t.1)) { self.help = Some(t); }
        let tap = tap.filter(|_| self.help.is_none());
        // 카드 그리기(폭마다 한 번) → 그 그림을 걷어 둔다
        let mut shots: Vec<Vec<(Rect, Rect, egui::Shape)>> = vec![]; // (카드가 건 자르기 상자 · 그림 테두리 · 그림)
        for (j, &w) in widths.iter().enumerate() {
            let layer = egui::LayerId::new(egui::Order::Background, ui.id().with(("tabdraw", i, j)));
            let clip = Rect::from_min_size(FAR - vec2(50.0, 50.0), vec2(BIG, BIG));
            (ch.origin, ch.cfg.w_all) = (FAR, w);
            rtui::help::origin(FAR);
            // 누르기가 이 그림 것이면 먼저 한 번 그냥 그린다: 카드는 «지난 그림»의 단추 자리로 누르기를 읽는데, 같은 카드를 여러 폭으로 그리면 지난 그림이 다른 폭의 것이다
            let hit = tap.filter(|t| t.0 == j).map(|t| t.1);
            rtui::set_plain(true);
            let mut h = 0.0;
            for pass in [None, hit].into_iter().skip(if hit.is_some() { 0 } else { 1 }) {
            ctx.graphics_mut(|g| { std::mem::take(g.entry(layer)); });
            rtui::set_tap(pass);
            h = ui.scope_builder(UiBuilder::new().layer_id(layer).max_rect(clip), |ui| {
                ui.set_clip_rect(clip);
                match i {
                    0 => { ch.cfg.h_all = 0.0; if let Some(m) = ch.feed.mt.as_mut() { m.one = true; } ch.ui_mt(ui, now); ch.feed.mt.as_ref().map_or(0.0, |m| m.h) }
                    1 => { ch.cfg.h_all = 9000.0; rtui::news::ui(ch, ui, now); rtui::news::peek(|s| s.list[1] + s.list[3] + 16.0).unwrap_or(0.0) } // 폰 배치: 카드 높이 = 목록 바닥
                    2 => { ch.cfg.h_all = 560.0; ch.ui_opt(ui, now) }
                    _ => { ch.cfg.h_all = 9000.0; rtui::acc::ui(ch, ui, now); rtui::acc::peek(|s| s.ph_h).unwrap_or(0.0) } // 폰 배치: 카드가 알려 주는 높이
                }
            }).inner;
            }
            rtui::set_tap(None);
            rtui::set_plain(false);
            if j == 0 && h > 0.0 { self.tab_h[i] = h as f32; }
            let list = ctx.graphics_mut(|g| std::mem::take(g.entry(layer)));
            shots.push(list.all_entries().map(|c| (c.clip_rect, c.shape.visual_bounding_rect(), c.shape.clone())).collect());
        }
        // 구역 쌓기
        let avail = r.width() - 2.0 * EDGE;
        let sized: Vec<(f32, f32, f32)> = slices.iter().map(|(_, parts)| {
            let (tw, th) = (parts.iter().map(|q| q[2]).sum::<f32>() + SEAM * (parts.len() - 1) as f32, parts.iter().map(|q| q[3]).fold(0.0, f32::max));
            let s = (avail / tw).min(SCALE_MAX);
            (s, tw * s, th * s)
        }).collect();
        // 글 칸이 있는 화면은 아래에 빈 자리를 둔다(맨 아래 메모 칸도 키보드 위로 올라올 수 있게) -- 쓰는 동안만 두면 «저장»을 누르는 순간 초점이 풀려 화면이 도로 내려가 단추를 놓친다
        let (api, extra) = (ch.feed.urls.api.clone(), if i == 3 { rtui::acc::inputs_h() } else { 0.0 });
        let pad = if extra > 0.0 { r.height() * 0.7 } else { 0.0 };
        let total = sized.iter().map(|q| q.2 + GAP_Y).sum::<f32>() + 24.0 + extra + pad;
        let mut taps = vec![];
        ui.scope_builder(UiBuilder::new().max_rect(r), |ui| {
            ui.set_clip_rect(r);
            let mut sa = egui::ScrollArea::vertical().id_salt(("tabflow", i));
            if ready && let Some(y) = self.jump.take() { sa = sa.vertical_scroll_offset(y); }
            sa.auto_shrink([false, false]).scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden).show(ui, |ui| {
                let (area, _) = ui.allocate_exact_size(vec2(r.width(), total), Sense::hover());
                let view = ui.clip_rect();
                let mut y = area.min.y + 10.0;
                for (k, ((j, parts), (s, _, h))) in slices.iter().zip(&sized).enumerate() {
                    let mut x = area.min.x + EDGE;
                    if y + h >= view.min.y && y <= view.max.y {
                        for (m, q) in parts.iter().enumerate() {
                            let src = Rect::from_min_size(FAR + vec2(q[0], q[1]), vec2(q[2], q[3]));
                            let tf = egui::emath::TSTransform::new(pos2(x, y) - src.min.to_vec2() * *s - Pos2::ZERO, *s);
                            let clip = src.intersect(tf.inverse() * view);
                            let layer = egui::LayerId::new(egui::Order::Middle, ui.id().with(("tabpart", i, k, m)));
                            ctx.graphics_mut(|g| { let pl = g.entry(layer); for (c0, b, sh) in &shots[*j] { let c = clip.intersect(*c0); if c.is_positive() && b.intersects(c) { pl.add(c, sh.clone()); } } });
                            ctx.set_transform_layer(layer, tf);
                            taps.push((tf * clip, tf, *j));
                            x += (q[2] + SEAM) * s;
                        }
                    }
                    y += h + GAP_Y;
                }
                // push_id: 글 칸 id 가 앞선 위젯 수에 따라 장마다 달라지면 누른 다음 장에 초점이 풀린다
                if extra > 0.0 { ui.push_id("acc-inputs", |ui| rtui::acc::inputs(ui, pos2(area.min.x + EDGE, y), avail as f64, now, &api)); }
            });
        });
        self.taps = taps;
    }

    /// 아직 서버가 없어 못 그리는 탭 -- 가짜 숫자 대신 무엇이 올 자리인지와 언제 보이는지만
    fn empty(&self, ui: &mut egui::Ui, r: Rect) {
        let p = ui.painter();
        let what = ["", "금리·달러·지수 흐름과 오늘 발표", "코인·매크로 기사와 다음 24시간 일정", "예상 폭·딜러 감마·행사가 사다리", "순자산·오늘 손익·포지션·달력"][self.tab];
        let t = txt(p, pos2(r.min.x + PAD + 6.0, r.min.y + 56.0), Align2::LEFT_TOP, TABS[self.tab], 24.0, DISPLAY, rgba(Col::Ink, 1.0));
        let w = txt(p, t.left_bottom() + vec2(0.0, 10.0), Align2::LEFT_TOP, what, 14.0, 400, rgba(Col::Text, 1.0));
        txt(p, w.left_bottom() + vec2(0.0, 8.0), Align2::LEFT_TOP, "서버에 연결되면 여기에 표시됩니다.", 12.5, 400, rgba(Col::Muted, 1.0));
    }
}

#[derive(PartialEq, Debug)]
pub enum Back { Pick, Full, Home, Leave }
/// «뒤로»가 닫는 차례: 코인 고르기 판 → 전체화면(가로) → 다른 탭·보기(풋프린트 첫 화면으로) → 앱 밖
pub fn back_of(pick: bool, full: bool, home: bool) -> Back {
    if pick { Back::Pick } else if full { Back::Full } else if !home { Back::Home } else { Back::Leave }
}

/// 구역 쌓기: 화면 옆 여백 · 구역 사이 · 이어 붙인 상자 사이 · 키우는 한도
const EDGE: f32 = 10.0;
const GAP_Y: f32 = 18.0;
const SEAM: f32 = 10.0;
const SCALE_MAX: f32 = 1.12;
/// 카드가 폰 배치로 그리는 폭(화면 392 → 배율 ≈ 1.05)
const MT_W: f32 = 372.0;
const OPT_W: f32 = 376.0;
const ACC_W: f32 = 392.0;

type Slice = (usize, Vec<[f32; 4]>);
/// 탭 i 의 휴대폰 배치 = (카드를 그릴 폭들, 구역들[(몇째 그림, 카드 안 상자 x·y·폭·높이 …)]). h = 지난 장 카드 높이.
/// 매크로: 폭 402 로 그리면 표 앞 네 칸(지표~위치)과 아래 상세가 폰 폭에 맞게 놓인다(mt.rs cols 최소 폭: 104·66·118·84 | 52×4 | 96 · 사이 10) -- 뒤쪽 칸(국면·편향·수신)은 이름 칸과 이어 붙여 한 구역 더.
/// 뉴스: 왼쪽 요약 칸 380 | 오른쪽 목록 칸(폭 − 412). 옵션·계좌: 폭 1065 그림의 칸을 실측 자리로 자른다 --
/// ponytail: 옵션·계좌 자리는 12-06 캡처에서 잰 고정값(내용 줄 수가 크게 바뀌면 어긋난다) -- rtui 가 칸 자리를 내주면 그 값으로
fn tab_plan(i: usize, h: f32) -> (Vec<f64>, Vec<Slice>) {
    let one = |j: usize, q: [f32; 4]| (j, vec![q]);
    match i {
        0 => (vec![MT_W as f64], vec![one(0, [0.0, 0.0, MT_W, h.max(300.0)])]), // 매크로: 카드가 폰 배치로 그린다(rtui mt.rs body_ph) -- 한 구역
        1 => (vec![380.0], vec![one(0, [-4.0, 30.0, 388.0, (h - 30.0).max(300.0)])]), // 뉴스: 카드가 폰 배치로 그린다(rtui news.rs body 의 plain 갈래 · 폭 = 요약 폭 380)
        // 옵션: 머리 · 지금(예상 폭) · 행사가 사다리 · 블록 거래 · 심리 · 실현 감마 · 만기 · 순매수 흐름 -- 글 칸은 폭 1352 그림(칸이 넓어 글이 덜 겹친다) · 그림 칸은 폭 1065 그림(덜 줄어든다)
        // 코인 = 카드가 폰 배치로 그린다(rtui opt.rs card 의 ph 갈래) -- 한 구역 · 주식(CBOE) 판은 아직 잘라 붙이기
        // 12-09 진단 M4: 위 0~54 는 데스크톱 제목 자리(빈 띠) -- 묵은 값 경고(54~70)부터 자른다
        2 if !rtui::opt::is_eq() => (vec![OPT_W as f64], vec![one(0, [9.0, 54.0, OPT_W - 18.0, (h - 54.0).max(300.0)])]),
        2 => (vec![1065.0, 1352.0], vec![one(0, [16.0, 28.0, 380.0, 34.0]), one(1, [14.0, 64.0, 350.0, 390.0]), one(0, [300.0, 66.0, 436.0, 650.0]), one(1, [936.0, 64.0, 404.0, 380.0]), one(1, [936.0, 514.0, 404.0, 200.0]),
            one(1, [14.0, 514.0, 350.0, 70.0]), one(0, [12.0, 724.0, 512.0, 232.0]), one(0, [542.0, 724.0, 566.0, 232.0])]),
        // 계좌: 카드가 폰 배치로 그린다(rtui acc.rs body 의 ph 갈래 · 폭 392 = 배율 1) -- 한 구역 · 메모·오답노트 글 칸은 그 아래(inputs)
        _ => (vec![ACC_W as f64], vec![one(0, [0.0, 0.0, ACC_W, h.max(120.0)])]),
    }
}

/// 처음 보이는 봉 수 -- 12-10 펜 메모: 5분봉 2시간치(다른 봉도 같은 수)
pub const BARS: f64 = 24.0;

#[cfg(test)]
mod t {
    use super::*;
    #[test]
    fn back_closes_innermost_first() {
        assert_eq!(back_of(true, true, false), Back::Pick);
        assert_eq!(back_of(false, true, false), Back::Full);
        assert_eq!(back_of(false, false, false), Back::Home);
        assert_eq!(back_of(false, false, true), Back::Leave);
    }
    #[test]
    fn rows_tile_without_gaps() {
        // 세로: 머리 → 차트 → 도구 → 탭이 빈틈·겹침 없이 화면을 채우고, 누르는 줄은 44pt 이상
        let l = lay(Rect::from_min_size(pos2(0.0, 0.0), vec2(412.0, 915.0)), 40.0, 16.0);
        let (tools, nav) = (l.tools.unwrap(), l.nav.unwrap());
        assert_eq!((l.bar.min.y, l.bar.max.y), (40.0, l.chart.min.y));
        assert_eq!((l.chart.max.y, tools.max.y, nav.max.y), (tools.min.y, nav.min.y, 915.0));
        assert!(l.bar.height() >= HIT && tools.height() >= HIT && nav.height() - 16.0 >= HIT);
        assert!(l.chart.height() > 915.0 * 0.7, "차트가 화면의 대부분");
        // 가로: 도구 줄·아래 탭 없이 머리 줄 밑이 전부 차트
        let l = lay(Rect::from_min_size(pos2(0.0, 0.0), vec2(915.0, 412.0)), 0.0, 0.0);
        assert!(l.tools.is_none() && l.nav.is_none());
        assert_eq!((l.chart.min.y, l.chart.max.y), (HIT, 412.0));
    }
}
