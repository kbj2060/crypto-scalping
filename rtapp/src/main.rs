//! PC 창: cargo run -p rtapp [-- shot <png>]   (WSLg 는 GALLIUM_DRIVER=llvmpipe)
fn main() -> eframe::Result {
    let a: Vec<String> = std::env::args().collect();
    main::run((a.get(1).map(String::as_str) == Some("shot")).then(|| a[2].clone()))
}
