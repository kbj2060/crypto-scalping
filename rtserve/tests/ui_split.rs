//! 기기별 갈라 보내기(docs/rtui_device_split_design_20261129.md): pick_ui 표 + 127.0.0.1 통합(Location·Set-Cookie·no-store·head 교정 줄 스위치).
//! 화면 쪽 최종 pathname 은 tools/ui_split_e2e.py(헤드리스 크로미움).
mod common;

use rtserve::{pick_ui, UI_JS, UI_RUST};

const IPHONE: &str = "Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1";
const ANDROID: &str = "Mozilla/5.0 (Linux; Android 14; SM-S921N) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36";
const IPAD_MAC: &str = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Safari/605.1.15";
const WIN: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

#[test]
fn pick_ui_table() {
    // (UA, 휴대폰 토큰이 있나) -- 아이패드-맥 UA 는 토큰 없음(서버 추측 = rtui · 화면 쪽 pointer:coarse 가 고친다)
    let uas = [(IPHONE, true), (ANDROID, true), (IPAD_MAC, false), (WIN, false), ("", false)];
    let mut n = 0;
    for (ua, mobi) in uas {
        for ch in [Some("?1"), Some("?0"), None] {
            for cookie in [None, Some("rust"), Some("js")] {
                for query in [None, Some("rust"), Some("js"), Some("auto"), Some("bogus")] {
                    let pref = match query {
                        Some(q @ ("rust" | "js")) => Some(q),
                        Some("auto") => None,
                        _ => cookie,
                    };
                    let want = match pref {
                        Some("rust") => UI_RUST,
                        Some("js") => UI_JS,
                        _ if mobi || ch == Some("?1") => UI_JS,
                        _ => UI_RUST,
                    };
                    assert_eq!(pick_ui(ua, ch, cookie, query), want, "ua={ua:?} ch={ch:?} cookie={cookie:?} query={query:?}");
                    n += 1;
                }
            }
        }
    }
    assert_eq!(n, 5 * 3 * 3 * 5);
    // 손으로 적은 줄(위 기대 규칙이 pick_ui 를 베꼈어도 잡히게)
    assert_eq!(pick_ui(WIN, None, None, None), "/rtweb/");
    assert_eq!(pick_ui(IPHONE, None, None, None), "/dashboard/live/");
    assert_eq!(pick_ui(WIN, Some("?1"), None, None), "/dashboard/live/");
    assert_eq!(pick_ui(ANDROID, Some("?0"), None, None), "/dashboard/live/"); // ?0 은 UA 토큰을 못 이긴다(순서: ?1 만 판정)
    assert_eq!(pick_ui(IPHONE, Some("?1"), Some("rust"), None), "/rtweb/"); // 양성 대조: 쿠키 rust + 휴대폰 = rtui
    assert_eq!(pick_ui(WIN, None, Some("js"), None), "/dashboard/live/");
    assert_eq!(pick_ui(IPHONE, None, Some("rust"), Some("auto")), "/dashboard/live/"); // auto = 쿠키 무시
    assert_eq!(pick_ui(IPAD_MAC, None, None, None), "/rtweb/");
}

fn hdr<'a>(g: &'a common::Got, k: &str) -> Vec<&'a str> {
    g.headers.iter().filter(|(a, _)| a.eq_ignore_ascii_case(k)).map(|(_, v)| v.as_str()).collect()
}

fn get(addr: std::net::SocketAddr, path: &str, h: &[(&str, &str)]) -> common::Got {
    common::request(addr, "GET", path, &h.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect::<Vec<_>>())
}

const INDEX: &str = "<head>\n<meta name=\"viewport\">\n<script id=\"ui-split\" data-on=\"0\">x</script>\n</head>";

#[test]
fn http_split_on() {
    let (addr, root) = common::start_with(&Default::default(), 1_700_000_000_000_000_000, 1.7e9, "eth", "uisplit_on", |c| c.ui_split = true);
    std::fs::write(root.join("dashboard/live/index.html"), INDEX).unwrap();
    // (주소, 헤더, Location, Set-Cookie)
    let cases: [(&str, Vec<(&str, &str)>, &str, Option<&str>); 12] = [
        ("/", vec![("User-Agent", WIN)], "/rtweb/", None),
        ("/", vec![], "/rtweb/", None),
        ("/", vec![("User-Agent", IPHONE)], "/dashboard/live/", None),
        ("/", vec![("User-Agent", ANDROID)], "/dashboard/live/", None),
        ("/", vec![("User-Agent", WIN), ("Sec-CH-UA-Mobile", "?1")], "/dashboard/live/", None),
        ("/", vec![("User-Agent", IPHONE), ("Cookie", "CF_Authorization=abc; ui=rust")], "/rtweb/", None),
        ("/", vec![("User-Agent", WIN), ("Cookie", "ui=js")], "/dashboard/live/", None),
        ("/?ui=rust", vec![("User-Agent", IPHONE)], "/rtweb/", Some("ui=rust; Max-Age=31536000; Path=/; SameSite=Lax")),
        ("/?ui=auto", vec![("User-Agent", IPHONE), ("Cookie", "ui=rust")], "/dashboard/live/", Some("ui=; Max-Age=0; Path=/; SameSite=Lax")),
        ("/dashboard/live/?ui=rust", vec![("User-Agent", IPHONE)], "/dashboard/live/", Some("ui=rust; Max-Age=31536000; Path=/; SameSite=Lax")),
        ("/rtweb/?asset=sol&ui=js&x=1", vec![], "/rtweb/?asset=sol&x=1", Some("ui=js; Max-Age=31536000; Path=/; SameSite=Lax")),
        ("/dashboard/live/index.html?ui=auto", vec![], "/dashboard/live/index.html", Some("ui=; Max-Age=0; Path=/; SameSite=Lax")),
    ];
    for (path, h, loc, set) in cases {
        let g = get(addr, path, &h);
        assert_eq!((g.status, hdr(&g, "location")), (302, vec![loc]), "{path} {h:?}");
        assert_eq!(hdr(&g, "cache-control"), vec!["no-store"], "{path}");
        assert_eq!(hdr(&g, "vary"), vec!["Cookie, Sec-CH-UA-Mobile, User-Agent"], "{path}");
        assert_eq!(hdr(&g, "set-cookie"), set.into_iter().collect::<Vec<_>>(), "{path}");
    }
    // 직접 연 주소는 존중: 쿠키 rust + /dashboard/live/ = 화면 그대로(교정 줄은 켜진 채로 · 쿠키가 있어 화면에서도 안 넘어감) · 모르는 ui 값 = 손대지 않음
    for (path, h) in [("/dashboard/live/", vec![("User-Agent", WIN), ("Cookie", "ui=rust")]), ("/dashboard/live/?ui=bogus", vec![("User-Agent", WIN)])] {
        let g = get(addr, path, &h);
        assert_eq!(g.status, 200, "{path}");
        assert!(String::from_utf8_lossy(&g.body).contains(r#"<script id="ui-split" data-on="1">"#), "{path}: 교정 줄 켬");
    }
    let g = common::request(addr, "POST", "/", &[]);
    assert_eq!(g.status, 405, "POST / 는 그대로");
}

#[test]
fn http_split_off_rollback() {
    let (addr, root) = common::start_with(&Default::default(), 1_700_000_000_000_000_000, 1.7e9, "eth", "uisplit_off", |c| c.ui_split = false);
    std::fs::write(root.join("dashboard/live/index.html"), INDEX).unwrap();
    for h in [vec![("User-Agent", WIN)], vec![("User-Agent", IPHONE), ("Cookie", "ui=rust")]] {
        let g = get(addr, "/?ui=rust", &h);
        assert_eq!((g.status, hdr(&g, "location"), hdr(&g, "set-cookie")), (302, vec!["/dashboard/live/"], vec![]), "{h:?}");
        assert!(hdr(&g, "cache-control").is_empty(), "끔 = 예전 바이트 그대로");
    }
    let g = get(addr, "/dashboard/live/?ui=rust", &[("User-Agent", WIN)]);
    assert_eq!(g.status, 200);
    assert!(String::from_utf8_lossy(&g.body).contains(r#"<script id="ui-split" data-on="0">"#), "끔 = 교정 줄도 꺼진 채");
}
