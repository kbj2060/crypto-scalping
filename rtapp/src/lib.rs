//! rtapp -- 트레이딩룸 안드로이드 앱. 설계 = docs/android_app_design_20261206.md.
//! A0(지금): rtui 풋프린트 한 장을 합성 픽스처로 폰에 띄운다 -- 폰 성능·한글·두 손가락 확대 확인용. 접착(통신)·휴대폰 배치·주문은 A1 부터.
use eframe::egui::{self, Align2, Color32, Event, FontId, MouseWheelSource, MouseWheelUnit, TouchPhase, pos2, vec2};

// ponytail: 상태 표시줄 여백 고정 40pt(egui-winit 은 안드로이드 안전 영역을 안 준다) -- 잘리는 기종이 있으면 MainActivity 에서 JNI 로 실제 값
const TOP: f32 = if cfg!(target_os = "android") { 40.0 } else { 0.0 };
const BG: Color32 = Color32::from_rgb(0x1e, 0x22, 0x29);
/// 두 손가락 벌리기 배율(자연로그) → 휠 px. ponytail: 손에 맞는 값은 폰에서 보고 고친다
const PINCH_PX: f32 = 300.0;

/// 두 손가락 벌리기 → rtui 가 아는 입력(휠). 배율 1 이면 사건 없음
pub fn pinch_wheel(zoom: f32) -> Option<Event> {
    (zoom > 0.0 && zoom != 1.0).then(|| Event::MouseWheel {
        unit: MouseWheelUnit::Point, delta: vec2(0.0, zoom.ln() * PINCH_PX), phase: TouchPhase::Move,
        source: MouseWheelSource::Unknown, modifiers: Default::default(),
    })
}

struct A0 { app: rtui::App, shot: Option<String>, frames: u32 }

impl eframe::App for A0 {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if let Some(e) = ctx.multi_touch().and_then(|m| pinch_wheel(m.zoom_delta)) { ctx.input_mut(|i| i.events.push(e)); }
        self.app.ui(ui, frame);
        // 판독 줄(A0 통과 기준: 프레임 시간) -- 다른 것이 다시 그릴 때만 바뀐다
        let r = ctx.content_rect();
        let ms = frame.info().cpu_usage.map_or("–".into(), |s| format!("{:.1}", s * 1000.0));
        ui.painter().text(pos2(8.0, r.max.y - 4.0), Align2::LEFT_BOTTOM,
            format!("{:.0}×{:.0} pt · ppp {:.2} · cpu {ms} ms", r.width(), r.height(), ctx.pixels_per_point()), FontId::monospace(10.0), Color32::GRAY);
        if let Some(path) = self.shot.clone() {
            self.frames += 1;
            if self.frames < 2 { ctx.request_repaint(); } // 첫 장은 글꼴 배치 -- 둘째 장을 찍는다
            if self.frames == 2 { ctx.request_screenshot(move |img| { save_png(&path, &img); std::process::exit(0); }); }
        }
    }
}

#[cfg(not(target_os = "android"))]
fn save_png(path: &str, img: &egui::ColorImage) {
    let mut e = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(path).expect("png 만들기")), img.size[0] as u32, img.size[1] as u32);
    e.set_color(png::ColorType::Rgba);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().and_then(|mut w| w.write_image_data(img.as_raw())).expect("png 쓰기");
}
#[cfg(target_os = "android")]
fn save_png(_: &str, _: &egui::ColorImage) {}

fn a0(cc: &eframe::CreationContext, shot: Option<String>) -> A0 {
    cc.egui_ctx.set_fonts(rtui::draw::fonts());
    rtui::draw::canvas_like(&cc.egui_ctx);
    let mut cfg = rtui::default_cfg(12.0, 412.0, 800.0, -540);
    cfg.split = 0.0; // 오른쪽 칸 없음(1단)
    let mut chart = rtui::Chart::from_json(include_str!("../../rtui/compare/fixture/footprint.json"), include_str!("../../rtui/compare/fixture/market-history.json"), cfg, pos2(0.0, TOP), BG);
    chart.fill = true;
    A0 { app: rtui::App { chart, last: None, now: || 0.0 }, shot, frames: 0 }
}

fn options() -> eframe::NativeOptions {
    eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([412.0, 915.0]).with_decorations(false).with_title("트레이딩룸"),
        #[cfg(not(target_os = "android"))]
        renderer: eframe::Renderer::Glow, // WSLg 에서 되는 것
        #[cfg(target_os = "android")]
        renderer: eframe::Renderer::Wgpu, // GameActivity + wgpu = 11-20 사용자 폰에서 확인한 조합
        ..Default::default()
    }
}

/// PC 창(412×915) · shot = 둘째 장을 png 로 찍고 끝
pub fn run(shot: Option<String>) -> eframe::Result {
    eframe::run_native("트레이딩룸", options(), Box::new(|cc| Ok(Box::new(a0(cc, shot)))))
}

#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
fn android_main(app: winit::platform::android::activity::AndroidApp) {
    let mut o = options();
    o.android_app = Some(app);
    eframe::run_native("트레이딩룸", o, Box::new(|cc| Ok(Box::new(a0(cc, None))))).unwrap();
}

#[cfg(test)]
mod t {
    use super::*;
    #[test]
    fn pinch() {
        assert!(pinch_wheel(1.0).is_none());
        let dy = |z| match pinch_wheel(z) { Some(Event::MouseWheel { delta, .. }) => delta.y, _ => panic!() };
        assert!(dy(1.1) > 0.0 && dy(0.9) < 0.0); // 벌리면 휠 위(확대) · 오므리면 아래
        assert!((dy(2.0) + dy(0.5)).abs() < 1e-3); // 벌렸다 오므리면 제자리
    }
}
