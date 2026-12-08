//! PC 창: cargo run -p rtapp [-- shot <png> [폭 높이 [탭]]]   (WSLg 는 GALLIUM_DRIVER=llvmpipe)
fn main() -> eframe::Result {
    let a: Vec<String> = std::env::args().collect();
    let n = |i: usize, d: f32| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    main::run((a.get(1).map(String::as_str) == Some("shot")).then(|| a[2].clone()), [n(3, 412.0), n(4, 915.0)], n(5, 0.0) as usize)
}
