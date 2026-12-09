//! «?» 설명 팝업(app.js 6670 helpOpen · styles.css .help-dlg) -- Macro(.mt-q) · Option(.opt-q) · 시장 맥락·News(.mc-q) 단추가 공유하는 팝업 하나.
//! 단추를 그리는 모듈이 그 장에 reg(상자, 제목) · 한 화면(page.rs)이 장 처음에 지난 장 단추로 누르기를 받고 끝에 그린다.
//! 데스크톱 자리 = «?» 바로 아래(모자라면 위) · 화면 안 · 폭 380 · 닫기 = ✕ · Esc · 바깥 누르기(그 누르기는 아래로 안 간다 -- 원본 showModal 바깥 = backdrop).
//! 글 = help_tips.rs(app.js 글 그대로 -- compare/help_tips.mjs 가 만든다). ponytail: 실현 감마 코인별 글(rg_btc …) · mcTipOf 코인별 고래 경계는 안 갈라 ETH 글.
use crate::fp::Col;
use eframe::egui::{self, Color32, Event, Id, LayerId, Order, Pos2, Rect, Stroke, pos2, vec2};
use std::cell::RefCell;

#[path = "help_tips.rs"]
mod tips;

/// 단추 제목 → (글 묶음, 열쇠) -- 원본 helpAttrs(key) 자리
fn key(title: &str) -> Option<(&'static str, &'static str)> {
    Some(match title {
        "지금 국면" => ("mt", "co"), "13주 뒤 편향" => ("mt", "lead"), "세는 규칙" => ("mt", "sum"), "감시" => ("mt", "watch"),
        "예상 폭" => ("opt", "move"), "실현 감마" => ("opt", "rg"), "행사가 사다리" => ("opt", "ladder"), "심리" => ("opt", "mood"),
        "블록 거래 · 지난 24시간" => ("opt", "blocks"), "오늘 큰 체결 · 주식 환산 상위" => ("opt", "eqflow"), "오늘 체결 누적 · 콜·풋" => ("opt", "eqflow2"),
        "옵션 순매수 흐름 · 지난 24시간" => ("opt", "flow"), "옵션 만기 · 지금 ~ +120h" => ("opt", "lane"),
        "⑤ 다음 24시간" => ("mc", "when"), "⑤ 예측 · 지금에서 멀리" => ("mc", "q_fc"),
        "① 레버리지 과열?" => ("mc", "q_lev"), "② 누가 밀고 있나 · 30분" => ("mc", "q_flow"), "④ 벽 · 교차 · 위치" => ("mc", "q_wall"), // 1단 시장 맥락(mc::wide)
        _ => return None,
    })
}
pub fn body(title: &str) -> Option<&'static str> { let (g, k) = key(title)?; tips::TIPS.iter().find(|t| t.0 == g && t.1 == k).map(|t| t.2) }

#[derive(Default)]
struct St { on: bool, o: Pos2, btns: Vec<(Rect, String)>, last: Vec<(Rect, String)>, open: Option<(String, Rect)> }
thread_local! { static ST: RefCell<St> = RefCell::default(); }

/// 그리는 모듈의 좌표 원점(화면) -- reg 가 더한다
pub fn origin(o: Pos2) { ST.with(|s| s.borrow_mut().o = o); }
/// 이 장의 «?» 단추(원점 기준 상자 · 제목 = 단추 글자) -- 글이 없는 제목은 안 받는다
pub fn reg(x: f64, y: f64, w: f64, h: f64, title: &str) {
    if body(title).is_none() || !ST.with(|s| s.borrow().on) { return; } // 한 화면(input 을 부르는 곳)만 -- 혼자 뜨는 카드는 안 쌓는다
    ST.with(|s| { let mut s = s.borrow_mut(); let r = Rect::from_min_size(s.o + vec2(x as f32, y as f32), vec2(w as f32, h as f32)); s.btns.push((r, title.to_owned())); });
}
pub fn is_open() -> bool { ST.with(|s| s.borrow().open.is_some()) }
/// 12-09 진단 P1 휴대폰(rtapp): 화면 밖에 그린 탭 카드의 «?» -- 장마다 한 번(단추 받기 켬 · 지난 장 단추를 last 로) · 그 좌표로 누른 단추 제목
pub fn phone_frame() { ST.with(|s| { let mut s = s.borrow_mut(); s.on = true; s.last = std::mem::take(&mut s.btns); }); }
pub fn title_at(q: Pos2) -> Option<String> { ST.with(|s| s.borrow().last.iter().find(|(b, _)| b.contains(q)).map(|b| b.1.clone())) }

const W: f32 = 380.0;
/// 팝업 상자(화면) -- 단추 아래 6(모자라면 위) · 왼쪽 = 단추 왼쪽 · 화면 안 8
fn rect(ctx: &egui::Context, title: &str, b: Rect) -> (Rect, std::sync::Arc<egui::Galley>, std::sync::Arc<egui::Galley>) {
    let sr = ctx.content_rect();
    let mut job = egui::text::LayoutJob::simple(body(title).unwrap_or("").to_owned(), crate::draw::fid(11.5, 400), crate::draw::rgba(Col::Muted, 1.0), W - 28.0);
    job.sections.iter_mut().for_each(|s| s.format.line_height = Some(11.5 * 1.6));
    let g = ctx.fonts_mut(|f| f.layout_job(job));
    let tg = ctx.fonts_mut(|f| f.layout(title.to_owned(), crate::draw::fid(12.5, 700), crate::draw::rgba(Col::Text, 1.0), W - 14.0 - 6.0 - 30.0 - 8.0));
    let h = (10.0 + (6.0 + tg.size().y).max(30.0) + 2.0 + 4.0 + g.size().y + 14.0).min(sr.height() * 0.7).min(560.0);
    let x = b.left().min(sr.width() - W - 8.0).max(8.0);
    let y = if b.bottom() + 6.0 + h <= sr.height() - 8.0 { b.bottom() + 6.0 } else { (b.top() - 6.0 - h).max(8.0) };
    (Rect::from_min_size(pos2(x, y), vec2(W, h)), tg, g)
}

/// 장 처음: 지난 장 «?» 누르기 = 열기 · 열려 있으면 ✕·바깥 누르기·Esc = 닫기(그 누르기는 지운다 -- 아래 카드가 못 받게)
pub fn input(ui: &egui::Ui) {
    let ctx = ui.ctx();
    // 누름(press) 순간에 판정하고 그 누름을 지운다(이벤트 + 포인터 상태) -- 뗄 때 아래 카드에 «누르기»가 안 생긴다(원본 showModal 의 backdrop)
    let (click, esc) = ui.input(|i| (if i.pointer.primary_pressed() { i.pointer.interact_pos() } else { None }, i.key_pressed(egui::Key::Escape)));
    let hov = ui.input(|i| i.pointer.hover_pos());
    ST.with(|s| {
        let mut s = s.borrow_mut();
        s.on = true;
        s.last = std::mem::take(&mut s.btns);
        let consume = if let Some((t, b)) = s.open.clone() {
            let (r, ..) = rect(ctx, &t, b);
            let x = Rect::from_min_size(pos2(r.right() - 6.0 - 30.0, r.top() + 10.0), vec2(30.0, 30.0));
            if hov.is_some_and(|q| x.contains(q)) { ctx.set_cursor_icon(egui::CursorIcon::PointingHand); }
            if esc || click.is_some_and(|q| !r.contains(q) || x.contains(q)) { s.open = None; }
            click.is_some() // 열린 동안 누름은 아래로 안 간다(모달)
        } else if let Some((b, t)) = click.and_then(|q| s.last.iter().find(|(b, _)| b.contains(q)).cloned()) {
            s.open = Some((t, b));
            true
        } else {
            if hov.is_some_and(|q| s.last.iter().any(|(b, _)| b.contains(q))) { ctx.set_cursor_icon(egui::CursorIcon::PointingHand); }
            false
        };
        if consume { ctx.input_mut(|i| { i.events.retain(|e| !matches!(e, Event::PointerButton { .. })); i.pointer = Default::default(); }); }
    });
}

/// 장 끝: 열린 팝업(맨 앞 층)
pub fn paint(ctx: &egui::Context) {
    let Some((t, b)) = ST.with(|s| s.borrow().open.clone()) else { return };
    let (r, tg, g) = rect(ctx, &t, b);
    let p = ctx.layer_painter(LayerId::new(Order::Tooltip, Id::unique("rtui_help")));
    let lt = crate::inp::light();
    p.add(egui::epaint::Shadow { offset: [0, 12], blur: 32, spread: 0, color: Color32::from_rgba_unmultiplied(0, 0, 0, 92) }.as_shape(r, 12.0));
    p.rect(r, 12.0, if lt { Color32::from_rgb(0xdf, 0xe4, 0xee) } else { Color32::from_rgb(0x16, 0x1a, 0x22) }, Stroke::new(1.0, crate::draw::rgba(Col::Line, 1.0)), egui::StrokeKind::Inside);
    let (opt, th) = (key(&t).is_some_and(|k| k.0 == "opt"), tg.size().y);
    p.galley_with_override_text_color(pos2(r.left() + 14.0, r.top() + 16.0), tg, if opt { Color32::from_rgb(0x8f, 0xd0, 0xc8) } else { crate::draw::rgba(Col::Text, 1.0) });
    let xc = pos2(r.right() - 6.0 - 15.0, r.top() + 25.0);
    for d in [vec2(-4.0, -4.0), vec2(4.0, -4.0)] { p.line_segment([xc + d, xc - d], Stroke::new(1.5, crate::draw::rgba(Col::Muted, 1.0))); }
    let top = r.top() + 10.0 + (6.0 + th).max(30.0) + 2.0 + 4.0;
    p.with_clip_rect(r.shrink(1.0)).galley(pos2(r.left() + 14.0, top), g, Color32::WHITE);
}

#[cfg(test)]
mod t {
    /// 단추 제목마다 원본 글이 있다(제목 표 ↔ help_tips.rs)
    #[test]
    fn every_title_has_text() {
        for t in ["지금 국면", "13주 뒤 편향", "세는 규칙", "감시", "예상 폭", "실현 감마", "행사가 사다리", "심리", "블록 거래 · 지난 24시간", "옵션 순매수 흐름 · 지난 24시간", "옵션 만기 · 지금 ~ +120h", "⑤ 다음 24시간", "⑤ 예측 · 지금에서 멀리"] {
            assert!(super::body(t).is_some_and(|b| b.len() > 40), "{t}");
        }
        assert!(super::body("없는 제목").is_none());
    }
}
