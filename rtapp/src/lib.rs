//! rtapp -- 트레이딩룸 안드로이드 앱. 설계 = docs/android_app_design_20261206.md.
//! 지금: 휴대폰 배치(phone.rs)에 rtui 풋프린트 차트를 합성 픽스처로 띄운다 -- 접착(통신)·주문은 A1 부터.
pub mod phone;
use eframe::egui::{self, Event, MouseWheelSource, MouseWheelUnit, TouchPhase, pos2, vec2};

// ponytail: 상태 표시줄 여백 고정 40pt(egui-winit 은 안드로이드 안전 영역을 안 준다) -- 잘리는 기종이 있으면 MainActivity 에서 JNI 로 실제 값
const TOP: f32 = if cfg!(target_os = "android") { 40.0 } else { 0.0 };
// ponytail: 아래 제스처 줄 여백도 고정 -- 위와 같이 JNI 로
const BOTTOM: f32 = if cfg!(target_os = "android") { 16.0 } else { 0.0 };
/// 두 손가락 벌리기 배율(자연로그) → 휠 px. ponytail: 손에 맞는 값은 폰에서 보고 고친다
const PINCH_PX: f32 = 300.0;

/// 두 손가락 벌리기 → rtui 가 아는 입력(휠). 배율 1 이면 사건 없음
pub fn pinch_wheel(zoom: f32) -> Option<Event> {
    (zoom > 0.0 && zoom != 1.0).then(|| Event::MouseWheel {
        unit: MouseWheelUnit::Point, delta: vec2(0.0, zoom.ln() * PINCH_PX), phase: TouchPhase::Move,
        source: MouseWheelSource::Unknown, modifiers: Default::default(),
    })
}

struct App { ph: phone::Phone, shot: Option<String>, frames: u32 }

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if let Some(e) = ctx.multi_touch().and_then(|m| pinch_wheel(m.zoom_delta)) { ctx.input_mut(|i| i.events.push(e)); }
        self.ph.ui(ui, TOP, BOTTOM, frame.info().cpu_usage.map(|s| s * 1000.0));
        if let Some(path) = self.shot.clone() {
            self.frames += 1;
            if self.frames < 3 { ctx.request_repaint(); } // 첫 장은 글꼴 배치 -- 셋째 장을 찍는다
            if self.frames == 3 { ctx.request_screenshot(move |img| { save_png(&path, &img); std::process::exit(0); }); }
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

fn get_of(v: &serde_json::Value, k: &str) -> Option<serde_json::Value> { Some(v[k].clone()).filter(|v| !v.is_null()) }

fn new_app(cc: &eframe::CreationContext, shot: Option<String>, tab: usize) -> App {
    cc.egui_ctx.set_fonts(rtui::draw::fonts());
    rtui::draw::canvas_like(&cc.egui_ctx);
    let mut cfg = rtui::default_cfg(phone::BARS, 412.0, 700.0, -540);
    (cfg.split, cfg.phone) = (0.0, true); // 1단 · 휴대폰 기하(옆 기둥 좁힘 · 호가 띠 없음)
    let mut chart = rtui::Chart::from_json(include_str!("../../rtui/compare/fixture/footprint.json"), include_str!("../../rtui/compare/fixture/market-history.json"), cfg, pos2(0.0, 0.0), eframe::egui::Color32::TRANSPARENT);
    chart.view.bars = phone::BARS;
    // 아래 카드의 합성 자료 = rtui 시험 입력(지어낸 값 · 서버 연결 A1 전까지 -- 머리 줄 «합성 자료» 꼬리표가 알린다)
    let fx = |s: &str| serde_json::from_str::<serde_json::Value>(s).unwrap();
    let f = &mut chart.feed;
    for m in fx(include_str!("../../rtui/compare/fixture/s1_in.json")).as_array().unwrap() { f.s1.apply(m); }
    f.mc = Some(fx(include_str!("../../rtui/compare/fixture/mc_in.json"))[0].clone());
    let d = fx(include_str!("../../rtui/compare/fixture/fc_in.json"))[0].clone();
    let get = |k: &str| Some(d[k].clone()).filter(|v| !v.is_null());
    (f.fc, f.dirs, f.pred) = ([get("trend"), get("dir4h"), get("rb"), get("rr"), None], get("dirShort"), get("pred"));
    if let Some(px) = d["price"].as_f64() { f.prices.insert(f.asset.clone(), px); }
    let demo_now = d["now"].as_f64().unwrap_or(0.0);
    // «청산» 보기·청산 기둥·틱 보기 합성 자료(같은 시험 입력)
    let lx = fx(include_str!("../../rtui/compare/fixture/liqx_in.json"))[0].clone();
    let lq = fx(include_str!("../../rtui/compare/fixture/liq_in.json"));
    (f.liq_tab, f.liq_map) = (get_of(&lx, "tab"), get_of(&lq[0], "map"));
    if let Some(t) = f.liq_tab.as_mut() { t["remain"] = fx(include_str!("../../rtui/compare/fixture/rem_in.json"))[0]["tab"]["remain"].clone(); }
    f.on_fpl_map(0, Some(&lq[2]["map"].to_string()));
    let mut x = rtui::liqx::State::new("24H").unwrap();
    x.on_all(Some(&lx["all"].to_string()));
    x.on_bars(Some(&serde_json::json!({ "bars": lx["bars"] }).to_string()));
    rtui::tick::demo(&fx(include_str!("../../rtui/compare/fixture/tick_in.json"))[8]);
    let env = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<f32>().ok()); // 캡처용: RTAPP_SCROLL(밀어 둘 px) · RTAPP_VIEW(보기 번호)
    rtui::liqv::set_phone(true);
    let mut ph = phone::Phone { chart, tab, note: None, plot: eframe::egui::Rect::NOTHING, demo_now, view: 0, tick_n: 2000, liqx: Some(x), jump: env("RTAPP_SCROLL") };
    ph.set_view(env("RTAPP_VIEW").map_or(0, |v| v as usize));
    App { ph, shot, frames: 0 }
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

/// PC 창(w×h · 기본 412×915) · shot = 셋째 장을 png 로 찍고 끝 · tab = 처음 탭
pub fn run(shot: Option<String>, size: [f32; 2], tab: usize) -> eframe::Result {
    let mut o = options();
    o.viewport = o.viewport.with_inner_size(size);
    eframe::run_native("트레이딩룸", o, Box::new(move |cc| Ok(Box::new(new_app(cc, shot, tab)))))
}

#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
fn android_main(app: winit::platform::android::activity::AndroidApp) {
    let mut o = options();
    o.android_app = Some(app);
    eframe::run_native("트레이딩룸", o, Box::new(|cc| Ok(Box::new(new_app(cc, None, 0))))).unwrap();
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
